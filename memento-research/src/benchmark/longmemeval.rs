//! LongMemEval-S retrieval benchmark adapter.
//!
//! The official protocol builds a fresh session index for every question. We
//! mirror that isolation for Memento instead of leaking unrelated histories
//! through one global store. The lexical comparator reproduces the upstream
//! `rank_bm25.BM25Okapi` session baseline without a Python or GPU dependency.

use super::runtime::IsolatedDaemon;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const CUTOFFS: [usize; 4] = [1, 3, 5, 10];
const BM25_K1: f64 = 1.5;
const BM25_B: f64 = 0.75;
const BM25_EPSILON: f64 = 0.25;

#[derive(Debug, Deserialize)]
struct DatasetCase {
    question_id: String,
    question_type: String,
    question: String,
    #[serde(default)]
    answer_session_ids: Vec<String>,
    haystack_session_ids: Vec<String>,
    haystack_sessions: Vec<Vec<Turn>>,
    #[serde(default)]
    question_date: String,
    #[serde(default)]
    haystack_dates: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Turn {
    role: String,
    content: String,
    #[serde(default)]
    has_answer: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct QueryResponse {
    results: Vec<QueryResult>,
}

#[derive(Debug, Deserialize)]
struct QueryResult {
    source_path: String,
}

#[derive(Debug, Serialize)]
struct Report {
    schema_version: u32,
    benchmark: &'static str,
    track: String,
    engine_version: &'static str,
    platform: String,
    dataset_file: String,
    dataset_sha256: String,
    dataset_cases: usize,
    scored_cases: usize,
    excluded_abstention: usize,
    excluded_without_targets: usize,
    question_type_filter: Option<String>,
    top_k: usize,
    memento_ranking_sha256: String,
    official_flat_bm25_ranking_sha256: String,
    protocol: Protocol,
    memento: SystemSummary,
    official_flat_bm25: SystemSummary,
    comparison: Comparison,
    by_question_type: BTreeMap<String, CategoryComparison>,
    per_case: Vec<CaseReport>,
}

#[derive(Debug, Serialize)]
struct Protocol {
    fresh_store_per_question: bool,
    granularity: &'static str,
    indexed_roles: &'static str,
    answer_label: &'static str,
    abstention_scored: bool,
    timestamp_aware: bool,
    memento_timestamp_metadata: &'static str,
    comparator_timestamp_metadata: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct SystemSummary {
    cases: usize,
    recall_any_at: BTreeMap<usize, f64>,
    recall_all_at: BTreeMap<usize, f64>,
    ndcg_at: BTreeMap<usize, f64>,
    macro_session_recall_at: BTreeMap<usize, f64>,
    mrr: f64,
    query_latency_ms: LatencySummary,
    cold_query_latency_ms: Option<LatencySummary>,
    ingest_latency_ms: Option<LatencySummary>,
}

#[derive(Debug, Clone, Serialize)]
struct LatencySummary {
    total: f64,
    average: f64,
    p50: f64,
    p95: f64,
    p99: f64,
}

#[derive(Debug, Serialize)]
struct Comparison {
    recall_any_at_delta: BTreeMap<usize, f64>,
    recall_all_at_delta: BTreeMap<usize, f64>,
    ndcg_at_delta: BTreeMap<usize, f64>,
    mrr_delta: f64,
    memento_only_hits_at_5: usize,
    bm25_only_hits_at_5: usize,
}

#[derive(Debug, Serialize)]
struct CategoryComparison {
    memento: SystemSummary,
    official_flat_bm25: SystemSummary,
}

#[derive(Debug, Clone, Serialize)]
struct CaseReport {
    question_id: String,
    question_type: String,
    haystack_sessions: usize,
    relevant_sessions: usize,
    memento_top_sessions: Vec<usize>,
    bm25_top_sessions: Vec<usize>,
    memento: CaseSystemResult,
    official_flat_bm25: CaseSystemResult,
    memento_cold_query_ms: f64,
    memento_query_ms: f64,
    memento_ingest_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
struct CaseSystemResult {
    relevant_ranks: Vec<usize>,
    recall_any_at: BTreeMap<usize, f64>,
    recall_all_at: BTreeMap<usize, f64>,
    ndcg_at: BTreeMap<usize, f64>,
    session_recall_at: BTreeMap<usize, f64>,
    reciprocal_rank: f64,
}

#[derive(Default)]
struct SummaryAccumulator {
    cases: usize,
    recall_any: BTreeMap<usize, f64>,
    recall_all: BTreeMap<usize, f64>,
    ndcg: BTreeMap<usize, f64>,
    session_recall: BTreeMap<usize, f64>,
    reciprocal_rank: f64,
    query_latencies: Vec<f64>,
    cold_query_latencies: Vec<f64>,
    ingest_latencies: Vec<f64>,
}

impl SummaryAccumulator {
    fn add(&mut self, result: &CaseSystemResult) {
        self.cases += 1;
        add_metrics(&mut self.recall_any, &result.recall_any_at);
        add_metrics(&mut self.recall_all, &result.recall_all_at);
        add_metrics(&mut self.ndcg, &result.ndcg_at);
        add_metrics(&mut self.session_recall, &result.session_recall_at);
        self.reciprocal_rank += result.reciprocal_rank;
    }

    fn finish(&self, include_runtime: bool) -> SystemSummary {
        SystemSummary {
            cases: self.cases,
            recall_any_at: average_metrics(&self.recall_any, self.cases),
            recall_all_at: average_metrics(&self.recall_all, self.cases),
            ndcg_at: average_metrics(&self.ndcg, self.cases),
            macro_session_recall_at: average_metrics(&self.session_recall, self.cases),
            mrr: divide(self.reciprocal_rank, self.cases),
            query_latency_ms: summarize_latencies(&self.query_latencies),
            cold_query_latency_ms: include_runtime
                .then(|| summarize_latencies(&self.cold_query_latencies)),
            ingest_latency_ms: include_runtime.then(|| summarize_latencies(&self.ingest_latencies)),
        }
    }
}

pub struct RunConfig<'a> {
    pub dataset: &'a str,
    pub work_dir: &'a str,
    pub top_k: usize,
    pub limit: Option<usize>,
    pub question_id: Option<&'a str>,
    pub question_type: Option<&'a str>,
    pub report: &'a str,
    pub keep_work: bool,
    pub timestamp_aware: bool,
}

pub async fn run(config: RunConfig<'_>) -> Result<()> {
    let RunConfig {
        dataset,
        work_dir,
        top_k,
        limit,
        question_id,
        question_type,
        report,
        keep_work,
        timestamp_aware,
    } = config;
    anyhow::ensure!(top_k >= 5, "--top-k must be at least 5");
    anyhow::ensure!(top_k <= 50, "--top-k must not exceed 50");

    let dataset_path = fs::canonicalize(super::expand_tilde(dataset))
        .with_context(|| format!("Could not resolve LongMemEval dataset {dataset}"))?;
    let dataset_sha256 = sha256_file(&dataset_path)?;
    let reader = BufReader::new(
        File::open(&dataset_path)
            .with_context(|| format!("Could not open {}", dataset_path.display()))?,
    );
    let all_cases: Vec<DatasetCase> = serde_json::from_reader(reader)
        .with_context(|| format!("Invalid LongMemEval JSON at {}", dataset_path.display()))?;
    let dataset_cases = all_cases.len();

    let excluded_abstention = all_cases.iter().filter(|case| is_abstention(case)).count();
    let excluded_without_targets = all_cases
        .iter()
        .filter(|case| !is_abstention(case) && !has_usable_targets(case))
        .count();
    let eligible = all_cases
        .into_iter()
        .filter(|case| !is_abstention(case) && has_usable_targets(case))
        .filter(|case| question_id.is_none_or(|question_id| case.question_id == question_id))
        .filter(|case| {
            question_type.is_none_or(|question_type| case.question_type == question_type)
        })
        .collect::<Vec<_>>();
    let cases = sample_evenly(eligible, limit);
    anyhow::ensure!(!cases.is_empty(), "No scoreable LongMemEval cases selected");

    let report_path = PathBuf::from(report);
    if let Some(parent) = report_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let progress_path = report_path.with_extension("progress.jsonl");
    let mut progress = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&progress_path)?;

    let run_id = format!(
        "run-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    );
    let run_root = PathBuf::from(work_dir).join(run_id);
    fs::create_dir_all(&run_root)?;

    println!("LongMemEval-S retrieval track");
    println!("dataset cases: {dataset_cases}");
    println!("scoreable cases selected: {}", cases.len());
    println!("top-k: {top_k}");
    println!(
        "track: {}",
        if timestamp_aware {
            "native timestamp-aware diagnostic"
        } else {
            "official flat retrieval"
        }
    );

    let mut memento_summary = SummaryAccumulator::default();
    let mut bm25_summary = SummaryAccumulator::default();
    let mut category_accumulators =
        BTreeMap::<String, (SummaryAccumulator, SummaryAccumulator)>::new();
    let mut per_case = Vec::with_capacity(cases.len());
    let mut memento_only_hits_at_5 = 0;
    let mut bm25_only_hits_at_5 = 0;

    for (case_index, case) in cases.iter().enumerate() {
        let case_dir = run_root.join(format!("{:04}-{}", case_index, case.question_id));
        let corpus_dir = case_dir.join("corpus");
        let data_dir = case_dir.join("store");
        fs::create_dir_all(&corpus_dir)?;

        let corpus = session_corpus(case);
        let relevant = relevant_indices(case)?;
        let source_indices = write_session_documents(
            &corpus_dir,
            &corpus,
            timestamp_aware.then_some(case.haystack_dates.as_slice()),
        )?;

        let bm25_started = Instant::now();
        let bm25_ranking = official_bm25_ranking(&corpus, &case.question);
        let bm25_query_ms = bm25_started.elapsed().as_secs_f64() * 1_000.0;
        let bm25_result = score_ranking(&bm25_ranking, &relevant, top_k);

        let daemon = IsolatedDaemon::start(&data_dir).await?;
        let ingest_started = Instant::now();
        let sync_body = serde_json::json!({
            "source": "folder",
            "path": fs::canonicalize(&corpus_dir)?.display().to_string(),
        });
        daemon.post("/sync", &sync_body.to_string()).await?;
        let ingest_ms = ingest_started.elapsed().as_secs_f64() * 1_000.0;

        let mut query_body = serde_json::json!({
            "query": case.question,
            "top_k": top_k,
        });
        if timestamp_aware {
            let reference_date =
                normalize_dataset_date(&case.question_date).with_context(|| {
                    format!(
                        "Invalid question_date for timestamp-aware case {}",
                        case.question_id
                    )
                })?;
            query_body["reference_date"] = serde_json::Value::String(reference_date);
        }
        let cold_started = Instant::now();
        let cold_response = daemon.post("/query", &query_body.to_string()).await?;
        let cold_query_ms = cold_started.elapsed().as_secs_f64() * 1_000.0;
        let cold: QueryResponse = serde_json::from_str(&cold_response)?;
        let memento_ranking = response_ranking(&cold, &source_indices);

        let warm_started = Instant::now();
        let warm_response = daemon.post("/query", &query_body.to_string()).await?;
        let warm_query_ms = warm_started.elapsed().as_secs_f64() * 1_000.0;
        let warm: QueryResponse = serde_json::from_str(&warm_response)?;
        let warm_ranking = response_ranking(&warm, &source_indices);
        anyhow::ensure!(
            memento_ranking == warm_ranking,
            "Memento ranking changed between cold and warm query for {}",
            case.question_id
        );
        daemon.stop()?;

        let memento_result = score_ranking(&memento_ranking, &relevant, top_k);
        let memento_hit = metric_at(&memento_result.recall_any_at, 5) > 0.0;
        let bm25_hit = metric_at(&bm25_result.recall_any_at, 5) > 0.0;
        memento_only_hits_at_5 += usize::from(memento_hit && !bm25_hit);
        bm25_only_hits_at_5 += usize::from(bm25_hit && !memento_hit);

        memento_summary.add(&memento_result);
        memento_summary.query_latencies.push(warm_query_ms);
        memento_summary.cold_query_latencies.push(cold_query_ms);
        memento_summary.ingest_latencies.push(ingest_ms);
        bm25_summary.add(&bm25_result);
        bm25_summary.query_latencies.push(bm25_query_ms);

        let category = category_accumulators
            .entry(case.question_type.clone())
            .or_default();
        category.0.add(&memento_result);
        category.0.query_latencies.push(warm_query_ms);
        category.0.cold_query_latencies.push(cold_query_ms);
        category.0.ingest_latencies.push(ingest_ms);
        category.1.add(&bm25_result);
        category.1.query_latencies.push(bm25_query_ms);

        let case_report = CaseReport {
            question_id: case.question_id.clone(),
            question_type: case.question_type.clone(),
            haystack_sessions: corpus.len(),
            relevant_sessions: relevant.len(),
            memento_top_sessions: memento_ranking.clone(),
            bm25_top_sessions: bm25_ranking.iter().take(top_k).copied().collect(),
            memento: memento_result,
            official_flat_bm25: bm25_result,
            memento_cold_query_ms: cold_query_ms,
            memento_query_ms: warm_query_ms,
            memento_ingest_ms: ingest_ms,
        };
        serde_json::to_writer(&mut progress, &case_report)?;
        progress.write_all(b"\n")?;
        progress.flush()?;
        per_case.push(case_report);

        if !keep_work {
            fs::remove_dir_all(&case_dir).with_context(|| {
                format!(
                    "Could not remove generated benchmark case {}",
                    case_dir.display()
                )
            })?;
        }

        if (case_index + 1) % 10 == 0 || case_index + 1 == cases.len() {
            println!(
                "progress {}/{} — Memento any@5 {:.1}% · BM25 any@5 {:.1}%",
                case_index + 1,
                cases.len(),
                divide(
                    *memento_summary.recall_any.get(&5).unwrap_or(&0.0),
                    memento_summary.cases
                ) * 100.0,
                divide(
                    *bm25_summary.recall_any.get(&5).unwrap_or(&0.0),
                    bm25_summary.cases
                ) * 100.0,
            );
        }
    }

    if !keep_work && run_root.read_dir()?.next().is_none() {
        fs::remove_dir(&run_root)?;
    }

    let memento = memento_summary.finish(true);
    let official_flat_bm25 = bm25_summary.finish(false);
    let comparison = Comparison {
        recall_any_at_delta: subtract_metrics(
            &memento.recall_any_at,
            &official_flat_bm25.recall_any_at,
        ),
        recall_all_at_delta: subtract_metrics(
            &memento.recall_all_at,
            &official_flat_bm25.recall_all_at,
        ),
        ndcg_at_delta: subtract_metrics(&memento.ndcg_at, &official_flat_bm25.ndcg_at),
        mrr_delta: memento.mrr - official_flat_bm25.mrr,
        memento_only_hits_at_5,
        bm25_only_hits_at_5,
    };
    let by_question_type = category_accumulators
        .into_iter()
        .map(|(category, (memento, bm25))| {
            (
                category,
                CategoryComparison {
                    memento: memento.finish(true),
                    official_flat_bm25: bm25.finish(false),
                },
            )
        })
        .collect();
    let memento_ranking_sha256 = ranking_sha256(&per_case, true);
    let official_flat_bm25_ranking_sha256 = ranking_sha256(&per_case, false);
    let report_data = Report {
        schema_version: 5,
        benchmark: "LongMemEval-S cleaned",
        track: if timestamp_aware {
            "session retrieval (native timestamp-aware diagnostic)"
        } else {
            "session retrieval (official flat protocol)"
        }
        .to_string(),
        engine_version: env!("CARGO_PKG_VERSION"),
        platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        dataset_file: dataset_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("longmemeval_s_cleaned.json")
            .to_string(),
        dataset_sha256,
        dataset_cases,
        scored_cases: per_case.len(),
        excluded_abstention,
        excluded_without_targets,
        question_type_filter: question_type.map(str::to_string),
        top_k,
        memento_ranking_sha256,
        official_flat_bm25_ranking_sha256,
        protocol: Protocol {
            fresh_store_per_question: true,
            granularity: "session",
            indexed_roles: "user only (official flat-retrieval protocol)",
            answer_label: "answer_session_ids",
            abstention_scored: false,
            timestamp_aware,
            memento_timestamp_metadata: if timestamp_aware {
                "haystack_dates encoded in generated source filenames; question_date supplied as reference_date"
            } else {
                "not indexed"
            },
            comparator_timestamp_metadata: "not indexed (official flat BM25)",
        },
        memento,
        official_flat_bm25,
        comparison,
        by_question_type,
        per_case,
    };
    fs::write(&report_path, serde_json::to_string_pretty(&report_data)?)?;

    println!("report: {}", report_path.display());
    println!(
        "Memento any@5: {:.1}% · BM25 any@5: {:.1}% · delta {:+.1} pp",
        metric_at(&report_data.memento.recall_any_at, 5) * 100.0,
        metric_at(&report_data.official_flat_bm25.recall_any_at, 5) * 100.0,
        metric_at(&report_data.comparison.recall_any_at_delta, 5) * 100.0,
    );
    println!(
        "Memento nDCG@10: {:.3} · BM25 nDCG@10: {:.3}",
        metric_at(&report_data.memento.ndcg_at, 10),
        metric_at(&report_data.official_flat_bm25.ndcg_at, 10),
    );

    Ok(())
}

fn is_abstention(case: &DatasetCase) -> bool {
    case.question_id.contains("_abs") || case.answer_session_ids.is_empty()
}

fn has_usable_targets(case: &DatasetCase) -> bool {
    !case.answer_session_ids.is_empty()
        && case
            .haystack_sessions
            .iter()
            .flatten()
            .any(|turn| turn.role == "user" && turn.has_answer == Some(true))
}

fn sample_evenly<T>(values: Vec<T>, limit: Option<usize>) -> Vec<T> {
    let Some(limit) = limit else {
        return values;
    };
    if limit >= values.len() {
        return values;
    }
    if limit == 0 {
        return Vec::new();
    }
    let last = values.len() - 1;
    let selected = (0..limit)
        .map(|sample| sample * last / limit.saturating_sub(1).max(1))
        .collect::<HashSet<_>>();
    values
        .into_iter()
        .enumerate()
        .filter_map(|(index, value)| selected.contains(&index).then_some(value))
        .collect()
}

fn session_corpus(case: &DatasetCase) -> Vec<String> {
    case.haystack_sessions
        .iter()
        .map(|session| {
            session
                .iter()
                .filter(|turn| turn.role == "user")
                .map(|turn| turn.content.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

fn relevant_indices(case: &DatasetCase) -> Result<HashSet<usize>> {
    let answer_ids = case.answer_session_ids.iter().collect::<HashSet<_>>();
    let relevant = case
        .haystack_session_ids
        .iter()
        .enumerate()
        .filter_map(|(index, session_id)| answer_ids.contains(session_id).then_some(index))
        .collect::<HashSet<_>>();
    anyhow::ensure!(
        !relevant.is_empty(),
        "No answer_session_ids found in haystack for {}",
        case.question_id
    );
    Ok(relevant)
}

fn write_session_documents(
    corpus_dir: &Path,
    corpus: &[String],
    session_dates: Option<&[String]>,
) -> Result<HashMap<String, usize>> {
    if let Some(session_dates) = session_dates {
        anyhow::ensure!(
            session_dates.len() == corpus.len(),
            "haystack_dates length {} does not match haystack_sessions length {}",
            session_dates.len(),
            corpus.len()
        );
    }
    let mut paths = HashMap::new();
    for (index, content) in corpus.iter().enumerate() {
        let filename = match session_dates {
            Some(dates) => {
                let date = normalize_dataset_date(&dates[index]).with_context(|| {
                    format!(
                        "Invalid haystack date for session {index}: {}",
                        dates[index]
                    )
                })?;
                format!("{date}-session-{index:04}.txt")
            }
            None => format!("session-{index:04}.txt"),
        };
        let path = corpus_dir.join(filename);
        let content = if content.trim().is_empty() {
            "[empty user session]"
        } else {
            content
        };
        fs::write(&path, content)?;
        paths.insert(fs::canonicalize(path)?.display().to_string(), index);
    }
    Ok(paths)
}

/// LongMemEval timestamps begin with `YYYY/MM/DD`; Memento's temporal metadata
/// parser consumes the equivalent date prefix in generated filenames.
fn normalize_dataset_date(value: &str) -> Option<String> {
    let prefix = value.get(..10)?;
    let bytes = prefix.as_bytes();
    if bytes.get(4) != Some(&b'/')
        || bytes.get(7) != Some(&b'/')
        || !bytes
            .iter()
            .enumerate()
            .all(|(index, byte)| matches!(index, 4 | 7) || byte.is_ascii_digit())
    {
        return None;
    }
    let year = prefix.get(..4)?.parse::<u32>().ok()?;
    let month = prefix.get(5..7)?.parse::<u32>().ok()?;
    let day = prefix.get(8..10)?.parse::<u32>().ok()?;
    if !(1900..=2100).contains(&year) || !(1..=12).contains(&month) {
        return None;
    }
    let max_day = match month {
        4 | 6 | 9 | 11 => 30,
        2 if year.is_multiple_of(400) || (year.is_multiple_of(4) && !year.is_multiple_of(100)) => {
            29
        }
        2 => 28,
        _ => 31,
    };
    (day >= 1 && day <= max_day).then(|| format!("{year:04}-{month:02}-{day:02}"))
}

fn response_ranking(
    response: &QueryResponse,
    source_indices: &HashMap<String, usize>,
) -> Vec<usize> {
    response
        .results
        .iter()
        .filter_map(|result| {
            let canonical = fs::canonicalize(&result.source_path)
                .unwrap_or_else(|_| PathBuf::from(&result.source_path))
                .display()
                .to_string();
            source_indices.get(&canonical).copied()
        })
        .collect()
}

fn ranking_sha256(cases: &[CaseReport], memento: bool) -> String {
    let mut hasher = Sha256::new();
    for case in cases {
        hasher.update((case.question_id.len() as u64).to_le_bytes());
        hasher.update(case.question_id.as_bytes());
        let ranking = if memento {
            &case.memento_top_sessions
        } else {
            &case.bm25_top_sessions
        };
        hasher.update((ranking.len() as u64).to_le_bytes());
        for session in ranking {
            hasher.update((*session as u64).to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

fn official_bm25_ranking(corpus: &[String], query: &str) -> Vec<usize> {
    let tokenized = corpus
        .iter()
        .map(|document| document.split(' ').map(str::to_string).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let document_count = tokenized.len();
    let average_length =
        tokenized.iter().map(Vec::len).sum::<usize>() as f64 / document_count.max(1) as f64;
    let mut document_frequency = HashMap::<String, usize>::new();
    for document in &tokenized {
        let unique = document.iter().collect::<HashSet<_>>();
        for token in unique {
            *document_frequency.entry(token.clone()).or_default() += 1;
        }
    }
    let mut idf = document_frequency
        .into_iter()
        .map(|(term, frequency)| {
            let frequency = frequency as f64;
            let value = ((document_count as f64 - frequency + 0.5) / (frequency + 0.5)).ln();
            (term, value)
        })
        .collect::<HashMap<_, _>>();
    let average_idf = idf.values().sum::<f64>() / idf.len().max(1) as f64;
    let epsilon = BM25_EPSILON * average_idf;
    for value in idf.values_mut() {
        if *value < 0.0 {
            *value = epsilon;
        }
    }

    let mut scores = vec![0.0; document_count];
    for term in query.split(' ') {
        let Some(term_idf) = idf.get(term) else {
            continue;
        };
        for (index, document) in tokenized.iter().enumerate() {
            let frequency = document
                .iter()
                .filter(|token| token.as_str() == term)
                .count() as f64;
            if frequency == 0.0 {
                continue;
            }
            let length = document.len() as f64;
            let denominator =
                frequency + BM25_K1 * (1.0 - BM25_B + BM25_B * length / average_length.max(1.0));
            scores[index] += term_idf * frequency * (BM25_K1 + 1.0) / denominator;
        }
    }
    let mut ranking = (0..document_count).collect::<Vec<_>>();
    ranking.sort_by(|left, right| {
        scores[*right]
            .total_cmp(&scores[*left])
            .then_with(|| right.cmp(left))
    });
    ranking
}

fn score_ranking(ranking: &[usize], relevant: &HashSet<usize>, top_k: usize) -> CaseSystemResult {
    let mut recall_any_at = BTreeMap::new();
    let mut recall_all_at = BTreeMap::new();
    let mut ndcg_at = BTreeMap::new();
    let mut session_recall_at = BTreeMap::new();
    for cutoff in CUTOFFS.into_iter().filter(|cutoff| *cutoff <= top_k) {
        let recalled = ranking
            .iter()
            .take(cutoff)
            .filter(|index| relevant.contains(index))
            .copied()
            .collect::<HashSet<_>>();
        recall_any_at.insert(cutoff, f64::from(!recalled.is_empty()));
        recall_all_at.insert(cutoff, f64::from(recalled.len() == relevant.len()));
        session_recall_at.insert(cutoff, recalled.len() as f64 / relevant.len() as f64);
        ndcg_at.insert(cutoff, ndcg(ranking, relevant, cutoff));
    }
    let relevant_ranks = ranking
        .iter()
        .take(top_k)
        .enumerate()
        .filter_map(|(rank, index)| relevant.contains(index).then_some(rank + 1))
        .collect::<Vec<_>>();
    let reciprocal_rank = relevant_ranks
        .first()
        .map(|rank| 1.0 / *rank as f64)
        .unwrap_or(0.0);
    CaseSystemResult {
        relevant_ranks,
        recall_any_at,
        recall_all_at,
        ndcg_at,
        session_recall_at,
        reciprocal_rank,
    }
}

fn ndcg(ranking: &[usize], relevant: &HashSet<usize>, cutoff: usize) -> f64 {
    let actual = ranking
        .iter()
        .take(cutoff)
        .enumerate()
        .map(|(rank, index)| discounted_gain(rank, f64::from(relevant.contains(index))))
        .sum::<f64>();
    let ideal = (0..relevant.len().min(cutoff))
        .map(|rank| discounted_gain(rank, 1.0))
        .sum::<f64>();
    if ideal <= f64::EPSILON {
        0.0
    } else {
        actual / ideal
    }
}

// Mirrors the upstream eval_utils.py convention, including its undiscounted
// first and second positions.
fn discounted_gain(rank: usize, relevance: f64) -> f64 {
    if rank == 0 {
        relevance
    } else {
        relevance / ((rank + 1) as f64).log2()
    }
}

fn add_metrics(total: &mut BTreeMap<usize, f64>, values: &BTreeMap<usize, f64>) {
    for (cutoff, value) in values {
        *total.entry(*cutoff).or_default() += value;
    }
}

fn average_metrics(values: &BTreeMap<usize, f64>, count: usize) -> BTreeMap<usize, f64> {
    values
        .iter()
        .map(|(cutoff, value)| (*cutoff, divide(*value, count)))
        .collect()
}

fn subtract_metrics(
    left: &BTreeMap<usize, f64>,
    right: &BTreeMap<usize, f64>,
) -> BTreeMap<usize, f64> {
    left.iter()
        .map(|(cutoff, value)| (*cutoff, *value - right.get(cutoff).copied().unwrap_or(0.0)))
        .collect()
}

fn metric_at(values: &BTreeMap<usize, f64>, cutoff: usize) -> f64 {
    values.get(&cutoff).copied().unwrap_or(0.0)
}

fn divide(value: f64, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        value / count as f64
    }
}

fn summarize_latencies(values: &[f64]) -> LatencySummary {
    if values.is_empty() {
        return LatencySummary {
            total: 0.0,
            average: 0.0,
            p50: 0.0,
            p95: 0.0,
            p99: 0.0,
        };
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let total = sorted.iter().sum::<f64>();
    LatencySummary {
        total,
        average: total / sorted.len() as f64,
        p50: percentile(&sorted, 0.50),
        p95: percentile(&sorted, 0.95),
        p99: percentile(&sorted, 0.99),
    }
}

fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * quantile).ceil() as usize;
    sorted[index]
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoring_matches_official_any_all_and_ndcg_convention() {
        let relevant = HashSet::from([1, 3]);
        let result = score_ranking(&[0, 1, 2, 3], &relevant, 10);

        assert_eq!(metric_at(&result.recall_any_at, 1), 0.0);
        assert_eq!(metric_at(&result.recall_any_at, 3), 1.0);
        assert_eq!(metric_at(&result.recall_all_at, 3), 0.0);
        assert_eq!(metric_at(&result.recall_all_at, 5), 1.0);
        assert!((metric_at(&result.ndcg_at, 5) - 0.75).abs() < 1e-9);
    }

    #[test]
    fn bm25_prefers_query_term_match() {
        let corpus = vec![
            "nothing useful".to_string(),
            "cobalt hummingbird".to_string(),
        ];
        assert_eq!(official_bm25_ranking(&corpus, "cobalt")[0], 1);
    }

    #[test]
    fn even_sample_keeps_requested_size() {
        assert_eq!(sample_evenly((0..100).collect(), Some(10)).len(), 10);
    }

    #[test]
    fn longmemeval_timestamps_become_valid_date_prefixes() {
        assert_eq!(
            normalize_dataset_date("2023/05/30 (Tue) 23:40"),
            Some("2023-05-30".to_string())
        );
        assert_eq!(normalize_dataset_date("2023/02/29 (Wed) 00:00"), None);
        assert_eq!(normalize_dataset_date("not-a-date"), None);
    }

    #[test]
    fn ranking_checksum_changes_only_with_identity_or_order() {
        let case = |question_id: &str, ranking: Vec<usize>| CaseReport {
            question_id: question_id.to_string(),
            question_type: "test".to_string(),
            haystack_sessions: 2,
            relevant_sessions: 1,
            memento_top_sessions: ranking.clone(),
            bm25_top_sessions: ranking,
            memento: score_ranking(&[0], &HashSet::from([0]), 10),
            official_flat_bm25: score_ranking(&[0], &HashSet::from([0]), 10),
            memento_cold_query_ms: 0.0,
            memento_query_ms: 0.0,
            memento_ingest_ms: 0.0,
        };
        let original = vec![case("a", vec![0, 1])];
        let same = vec![case("a", vec![0, 1])];
        let reordered = vec![case("a", vec![1, 0])];

        assert_eq!(ranking_sha256(&original, true), ranking_sha256(&same, true));
        assert_ne!(
            ranking_sha256(&original, true),
            ranking_sha256(&reordered, true)
        );
    }
}
