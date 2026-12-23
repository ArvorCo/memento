//! LoCoMo dialog-turn evidence retrieval benchmark adapter.
//!
//! Each of the ten conversations becomes one isolated Memento store. Dialog
//! turns are the retrieval unit, matching the public RAG dialog protocol. The
//! reader/generation score is intentionally out of scope: this track measures
//! whether the annotated evidence turns survive a bounded retrieval page.

use super::locomo_metrics::{
    divide, metric_at, score_ranking, subtract_metrics, Bm25Index, CaseMetrics, SummaryAccumulator,
    SystemSummary,
};
use super::runtime::IsolatedDaemon;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Deserialize)]
struct Sample {
    sample_id: String,
    conversation: BTreeMap<String, Value>,
    qa: Vec<Question>,
}

#[derive(Debug, Clone, Deserialize)]
struct Question {
    question: String,
    category: u8,
    #[serde(default)]
    evidence: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Turn {
    speaker: String,
    dia_id: String,
    text: String,
    #[serde(default)]
    blip_caption: Option<String>,
}

#[derive(Debug)]
struct DialogTurn {
    dia_id: String,
    content: String,
    date_prefix: String,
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
    track: &'static str,
    engine_version: &'static str,
    platform: String,
    dataset_file: String,
    dataset_sha256: String,
    dataset_license: &'static str,
    dataset_conversations: usize,
    dataset_questions: usize,
    scored_questions: usize,
    excluded_without_evidence: usize,
    category_filter: Option<u8>,
    top_k: usize,
    memento_ranking_sha256: String,
    bm25_ranking_sha256: String,
    evidence_normalization: EvidenceNormalization,
    protocol: Protocol,
    published_dragon_dialog_recall_percent: PublishedDragon,
    memento: SystemSummary,
    bm25: SystemSummary,
    comparison: Comparison,
    by_category: BTreeMap<String, CategoryComparison>,
    per_case: Vec<CaseReport>,
}

#[derive(Debug, Serialize)]
struct Protocol {
    fresh_store_per_conversation: bool,
    granularity: &'static str,
    indexed_content: &'static str,
    date_handling: &'static str,
    image_handling: &'static str,
    relevance_label: &'static str,
    evidence_metric: &'static str,
    answer_generation_scored: bool,
}

#[derive(Debug, Default, Serialize)]
struct EvidenceNormalization {
    raw_labels: usize,
    normalized_dialog_ids: usize,
    rewritten_labels: usize,
    dropped_fragments: usize,
}

#[derive(Debug, Serialize)]
struct PublishedDragon {
    source: &'static str,
    note: &'static str,
    overall_at: BTreeMap<usize, f64>,
    by_category_at_5: BTreeMap<String, f64>,
    by_category_at_10: BTreeMap<String, f64>,
}

#[derive(Debug, Serialize)]
struct Comparison {
    recall_any_at_delta: BTreeMap<usize, f64>,
    recall_all_at_delta: BTreeMap<usize, f64>,
    macro_evidence_recall_at_delta: BTreeMap<usize, f64>,
    ndcg_at_delta: BTreeMap<usize, f64>,
    mrr_delta: f64,
    memento_only_hits_at_5: usize,
    bm25_only_hits_at_5: usize,
}

#[derive(Debug, Serialize)]
struct CategoryComparison {
    category_id: u8,
    memento: SystemSummary,
    bm25: SystemSummary,
}

#[derive(Debug, Serialize)]
struct CaseReport {
    case_id: String,
    sample_id: String,
    question_index: usize,
    category_id: u8,
    category: &'static str,
    question: String,
    evidence_dialog_ids: Vec<String>,
    memento_top_dialog_ids: Vec<String>,
    bm25_top_dialog_ids: Vec<String>,
    memento: CaseMetrics,
    bm25: CaseMetrics,
    memento_query_ms: f64,
    bm25_query_ms: f64,
}

pub struct RunConfig<'a> {
    pub dataset: &'a str,
    pub work_dir: &'a str,
    pub top_k: usize,
    pub limit: Option<usize>,
    pub category: Option<u8>,
    pub report: &'a str,
    pub keep_work: bool,
}

pub async fn run(config: RunConfig<'_>) -> Result<()> {
    anyhow::ensure!(
        (5..=50).contains(&config.top_k),
        "--top-k must be between 5 and 50"
    );
    if let Some(category) = config.category {
        anyhow::ensure!(
            (1..=5).contains(&category),
            "--category must be between 1 and 5"
        );
    }

    let dataset_path = fs::canonicalize(super::expand_tilde(config.dataset))
        .with_context(|| format!("Could not resolve LoCoMo dataset {}", config.dataset))?;
    let dataset_sha256 = sha256_file(&dataset_path)?;
    let samples: Vec<Sample> = serde_json::from_reader(BufReader::new(File::open(&dataset_path)?))
        .with_context(|| format!("Invalid LoCoMo JSON at {}", dataset_path.display()))?;
    let dataset_questions = samples.iter().map(|sample| sample.qa.len()).sum::<usize>();
    let turns_by_sample = samples
        .iter()
        .map(dialog_turns)
        .collect::<Result<Vec<_>>>()?;
    let available_by_sample = turns_by_sample
        .iter()
        .map(|turns| {
            turns
                .iter()
                .map(|turn| turn.dia_id.clone())
                .collect::<HashSet<_>>()
        })
        .collect::<Vec<_>>();
    let eligible = samples
        .iter()
        .enumerate()
        .flat_map(|(sample_index, sample)| {
            let available = &available_by_sample[sample_index];
            sample
                .qa
                .iter()
                .enumerate()
                .filter_map(move |(question_index, question)| {
                    let evidence = normalize_evidence(&question.evidence, available, None);
                    (config
                        .category
                        .is_none_or(|category| question.category == category)
                        && !evidence.is_empty())
                    .then_some((sample_index, question_index))
                })
        })
        .collect::<Vec<_>>();
    let selected = sample_evenly(eligible, config.limit)
        .into_iter()
        .collect::<HashSet<_>>();
    anyhow::ensure!(
        !selected.is_empty(),
        "No scoreable LoCoMo questions selected"
    );
    let excluded_without_evidence = samples
        .iter()
        .enumerate()
        .flat_map(|(sample_index, sample)| {
            let available = &available_by_sample[sample_index];
            sample.qa.iter().filter(move |question| {
                config
                    .category
                    .is_none_or(|category| question.category == category)
                    && normalize_evidence(&question.evidence, available, None).is_empty()
            })
        })
        .count();

    let report_path = PathBuf::from(config.report);
    if let Some(parent) = report_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let run_id = format!(
        "run-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    );
    let run_root = PathBuf::from(config.work_dir).join(run_id);
    fs::create_dir_all(&run_root)?;

    println!("LoCoMo dialog-turn evidence retrieval track");
    println!("conversations: {}", samples.len());
    println!("dataset questions: {dataset_questions}");
    println!("scoreable questions selected: {}", selected.len());
    println!("top-k: {}", config.top_k);

    let mut memento_summary = SummaryAccumulator::default();
    let mut bm25_summary = SummaryAccumulator::default();
    let mut categories = BTreeMap::<u8, (SummaryAccumulator, SummaryAccumulator)>::new();
    let mut evidence_normalization = EvidenceNormalization::default();
    let mut per_case = Vec::with_capacity(selected.len());
    let mut memento_only_hits_at_5 = 0;
    let mut bm25_only_hits_at_5 = 0;

    for (sample_index, sample) in samples.iter().enumerate() {
        let selected_questions = sample
            .qa
            .iter()
            .enumerate()
            .filter(|(question_index, _)| selected.contains(&(sample_index, *question_index)))
            .collect::<Vec<_>>();
        if selected_questions.is_empty() {
            continue;
        }

        let sample_dir = run_root.join(format!(
            "{:02}-{}",
            sample_index,
            safe_name(&sample.sample_id)
        ));
        let corpus_dir = sample_dir.join("corpus");
        let data_dir = sample_dir.join("store");
        fs::create_dir_all(&corpus_dir)?;
        let turns = &turns_by_sample[sample_index];
        let source_ids = write_turn_documents(&corpus_dir, turns)?;
        let available = &available_by_sample[sample_index];
        let bm25_corpus = turns
            .iter()
            .map(|turn| turn.content.clone())
            .collect::<Vec<_>>();
        let bm25 = Bm25Index::build(&bm25_corpus);

        let daemon = IsolatedDaemon::start(&data_dir).await?;
        let ingest_started = Instant::now();
        daemon
            .post(
                "/sync",
                &serde_json::json!({
                    "source": "folder",
                    "path": fs::canonicalize(&corpus_dir)?.display().to_string(),
                })
                .to_string(),
            )
            .await?;
        let ingest_ms = ingest_started.elapsed().as_secs_f64() * 1_000.0;
        memento_summary.add_ingest_latency(ingest_ms);

        for (question_index, question) in selected_questions {
            let evidence = normalize_evidence(
                &question.evidence,
                available,
                Some(&mut evidence_normalization),
            );
            let relevant = evidence.iter().cloned().collect::<HashSet<_>>();

            let bm25_started = Instant::now();
            let bm25_indices = bm25.rank(&question.question);
            let bm25_query_ms = bm25_started.elapsed().as_secs_f64() * 1_000.0;
            let bm25_ranking = bm25_indices
                .iter()
                .take(config.top_k)
                .map(|index| turns[*index].dia_id.clone())
                .collect::<Vec<_>>();

            let query_started = Instant::now();
            let response = daemon
                .post(
                    "/query",
                    &serde_json::json!({
                        "query": question.question,
                        "top_k": config.top_k,
                    })
                    .to_string(),
                )
                .await?;
            let memento_query_ms = query_started.elapsed().as_secs_f64() * 1_000.0;
            let response: QueryResponse = serde_json::from_str(&response)?;
            let memento_ranking = response_ranking(&response, &source_ids);

            let memento_result = score_ranking(&memento_ranking, &relevant, config.top_k);
            let bm25_result = score_ranking(&bm25_ranking, &relevant, config.top_k);
            let memento_hit = metric_at(&memento_result.recall_any_at, 5) > 0.0;
            let bm25_hit = metric_at(&bm25_result.recall_any_at, 5) > 0.0;
            memento_only_hits_at_5 += usize::from(memento_hit && !bm25_hit);
            bm25_only_hits_at_5 += usize::from(bm25_hit && !memento_hit);

            memento_summary.add(&memento_result);
            memento_summary.add_query_latency(memento_query_ms);
            bm25_summary.add(&bm25_result);
            bm25_summary.add_query_latency(bm25_query_ms);
            let category = categories.entry(question.category).or_default();
            category.0.add(&memento_result);
            category.0.add_query_latency(memento_query_ms);
            category.1.add(&bm25_result);
            category.1.add_query_latency(bm25_query_ms);

            per_case.push(CaseReport {
                case_id: format!("{}:{question_index}", sample.sample_id),
                sample_id: sample.sample_id.clone(),
                question_index,
                category_id: question.category,
                category: category_name(question.category),
                question: question.question.clone(),
                evidence_dialog_ids: evidence,
                memento_top_dialog_ids: memento_ranking,
                bm25_top_dialog_ids: bm25_ranking,
                memento: memento_result,
                bm25: bm25_result,
                memento_query_ms,
                bm25_query_ms,
            });

            if per_case.len() % 200 == 0 || per_case.len() == selected.len() {
                println!(
                    "progress {}/{} — Memento evidence R@5 {:.1}% · BM25 {:.1}%",
                    per_case.len(),
                    selected.len(),
                    divide(
                        memento_summary.evidence_recall_total(5),
                        memento_summary.cases(),
                    ) * 100.0,
                    divide(bm25_summary.evidence_recall_total(5), bm25_summary.cases(),) * 100.0,
                );
            }
        }
        daemon.stop()?;

        if !config.keep_work {
            fs::remove_dir_all(&sample_dir)?;
        }
    }

    if !config.keep_work && run_root.read_dir()?.next().is_none() {
        fs::remove_dir(&run_root)?;
    }

    let memento = memento_summary.finish(true);
    let bm25 = bm25_summary.finish(false);
    let comparison = Comparison {
        recall_any_at_delta: subtract_metrics(&memento.recall_any_at, &bm25.recall_any_at),
        recall_all_at_delta: subtract_metrics(&memento.recall_all_at, &bm25.recall_all_at),
        macro_evidence_recall_at_delta: subtract_metrics(
            &memento.macro_evidence_recall_at,
            &bm25.macro_evidence_recall_at,
        ),
        ndcg_at_delta: subtract_metrics(&memento.ndcg_at, &bm25.ndcg_at),
        mrr_delta: memento.mrr - bm25.mrr,
        memento_only_hits_at_5,
        bm25_only_hits_at_5,
    };
    let by_category = categories
        .into_iter()
        .map(|(category, (memento, bm25))| {
            (
                category_name(category).to_string(),
                CategoryComparison {
                    category_id: category,
                    memento: memento.finish(false),
                    bm25: bm25.finish(false),
                },
            )
        })
        .collect();
    let report_data = Report {
        schema_version: 1,
        benchmark: "LoCoMo",
        track: "dialog-turn evidence retrieval",
        engine_version: env!("CARGO_PKG_VERSION"),
        platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        dataset_file: dataset_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("locomo10.json")
            .to_string(),
        dataset_sha256,
        dataset_license: "CC BY-NC 4.0 (dataset is downloaded locally, not redistributed)",
        dataset_conversations: samples.len(),
        dataset_questions,
        scored_questions: per_case.len(),
        excluded_without_evidence,
        category_filter: config.category,
        top_k: config.top_k,
        memento_ranking_sha256: ranking_sha256(&per_case, true),
        bm25_ranking_sha256: ranking_sha256(&per_case, false),
        evidence_normalization,
        protocol: Protocol {
            fresh_store_per_conversation: true,
            granularity: "individual dialog turn",
            indexed_content: "timestamp + speaker + public turn text + available BLIP caption",
            date_handling:
                "public session timestamp is indexed in text and normalized into source metadata",
            image_handling:
                "images are unavailable; public BLIP captions are appended when present",
            relevance_label: "normalized QA evidence dialog IDs",
            evidence_metric: "mean fraction of labeled evidence dialog IDs retrieved in top-k",
            answer_generation_scored: false,
        },
        published_dragon_dialog_recall_percent: published_dragon(),
        memento,
        bm25,
        comparison,
        by_category,
        per_case,
    };
    fs::write(&report_path, serde_json::to_string_pretty(&report_data)?)?;

    println!("report: {}", report_path.display());
    println!(
        "Memento evidence R@5: {:.1}% · BM25: {:.1}% · published DRAGON dialog: 56.7%",
        metric_at(&report_data.memento.macro_evidence_recall_at, 5) * 100.0,
        metric_at(&report_data.bm25.macro_evidence_recall_at, 5) * 100.0,
    );
    println!(
        "Memento any@5: {:.1}% · all@10: {:.1}% · nDCG@10 {:.3}",
        metric_at(&report_data.memento.recall_any_at, 5) * 100.0,
        metric_at(&report_data.memento.recall_all_at, 10) * 100.0,
        metric_at(&report_data.memento.ndcg_at, 10),
    );
    Ok(())
}

fn dialog_turns(sample: &Sample) -> Result<Vec<DialogTurn>> {
    let mut turns = Vec::new();
    for session_index in 1..=100 {
        let session_key = format!("session_{session_index}");
        let Some(session) = sample.conversation.get(&session_key) else {
            continue;
        };
        let date_key = format!("session_{session_index}_date_time");
        let date = sample
            .conversation
            .get(&date_key)
            .and_then(Value::as_str)
            .with_context(|| format!("{} lacks {date_key}", sample.sample_id))?;
        let date_prefix = normalize_session_date(date)
            .with_context(|| format!("Invalid LoCoMo session date: {date}"))?;
        let session_turns: Vec<Turn> = serde_json::from_value(session.clone())
            .with_context(|| format!("Invalid {session_key} in {}", sample.sample_id))?;
        for turn in session_turns {
            let mut content = format!("({date}) {} said, \"{}\"", turn.speaker, turn.text);
            if let Some(caption) = turn
                .blip_caption
                .filter(|caption| !caption.trim().is_empty())
            {
                content.push_str(&format!("\n[shares {caption}]"));
            }
            turns.push(DialogTurn {
                dia_id: normalize_dialog_id(&turn.dia_id).with_context(|| {
                    format!("Invalid dialog id {} in {}", turn.dia_id, sample.sample_id)
                })?,
                content,
                date_prefix: date_prefix.clone(),
            });
        }
    }
    anyhow::ensure!(
        !turns.is_empty(),
        "{} has no dialog turns",
        sample.sample_id
    );
    let unique = turns
        .iter()
        .map(|turn| &turn.dia_id)
        .collect::<HashSet<_>>();
    anyhow::ensure!(
        unique.len() == turns.len(),
        "{} contains duplicate dialog IDs",
        sample.sample_id
    );
    Ok(turns)
}

fn write_turn_documents(
    corpus_dir: &Path,
    turns: &[DialogTurn],
) -> Result<HashMap<String, String>> {
    let mut source_ids = HashMap::new();
    for (index, turn) in turns.iter().enumerate() {
        let path = corpus_dir.join(format!(
            "{}-turn-{index:04}-{}.txt",
            turn.date_prefix,
            safe_name(&turn.dia_id)
        ));
        fs::write(&path, &turn.content)?;
        source_ids.insert(
            fs::canonicalize(path)?.display().to_string(),
            turn.dia_id.clone(),
        );
    }
    Ok(source_ids)
}

fn response_ranking(response: &QueryResponse, source_ids: &HashMap<String, String>) -> Vec<String> {
    response
        .results
        .iter()
        .filter_map(|result| {
            let canonical = fs::canonicalize(&result.source_path)
                .unwrap_or_else(|_| PathBuf::from(&result.source_path))
                .display()
                .to_string();
            source_ids.get(&canonical).cloned()
        })
        .collect()
}

fn normalize_evidence(
    raw: &[String],
    available: &HashSet<String>,
    mut stats: Option<&mut EvidenceNormalization>,
) -> Vec<String> {
    let mut normalized = Vec::new();
    if let Some(stats) = stats.as_deref_mut() {
        stats.raw_labels += raw.len();
    }
    for label in raw {
        let cleaned = label.replace(['(', ')', ';', ','], " ");
        let mut label_ids = Vec::new();
        for fragment in cleaned.split_whitespace() {
            let repaired = fragment
                .strip_prefix("D:")
                .map(|rest| format!("D{rest}"))
                .unwrap_or_else(|| fragment.to_string());
            match normalize_dialog_id(&repaired) {
                Some(dialog_id) if available.contains(&dialog_id) => label_ids.push(dialog_id),
                _ => {
                    if let Some(stats) = stats.as_deref_mut() {
                        stats.dropped_fragments += 1;
                    }
                }
            }
        }
        if let Some(stats) = stats.as_deref_mut() {
            if label_ids.len() != 1 || label_ids.first().is_some_and(|id| id != label) {
                stats.rewritten_labels += 1;
            }
        }
        normalized.extend(label_ids);
    }
    normalized.sort_by_key(|id| dialog_id_parts(id).unwrap_or((usize::MAX, usize::MAX)));
    normalized.dedup();
    if let Some(stats) = stats {
        stats.normalized_dialog_ids += normalized.len();
    }
    normalized
}

fn normalize_dialog_id(value: &str) -> Option<String> {
    let value = value.trim_matches(|ch: char| matches!(ch, '(' | ')' | ',' | ';'));
    let (session, turn) = dialog_id_parts(value)?;
    Some(format!("D{session}:{turn}"))
}

fn dialog_id_parts(value: &str) -> Option<(usize, usize)> {
    let rest = value.strip_prefix('D')?;
    let (session, turn) = rest.split_once(':')?;
    if session.is_empty() || turn.is_empty() || turn.contains(':') {
        return None;
    }
    Some((session.parse().ok()?, turn.parse().ok()?))
}

fn normalize_session_date(value: &str) -> Option<String> {
    let tokens = value.split_whitespace().collect::<Vec<_>>();
    let on = tokens.iter().position(|token| *token == "on")?;
    let day = tokens.get(on + 1)?.trim_matches(',').parse::<u32>().ok()?;
    let month = match tokens
        .get(on + 2)?
        .trim_matches(',')
        .to_ascii_lowercase()
        .as_str()
    {
        "january" => 1,
        "february" => 2,
        "march" => 3,
        "april" => 4,
        "may" => 5,
        "june" => 6,
        "july" => 7,
        "august" => 8,
        "september" => 9,
        "october" => 10,
        "november" => 11,
        "december" => 12,
        _ => return None,
    };
    let year = tokens.get(on + 3)?.trim_matches(',').parse::<u32>().ok()?;
    if !(1900..=2100).contains(&year) || day == 0 || day > days_in_month(year, month) {
        return None;
    }
    Some(format!("{year:04}-{month:02}-{day:02}"))
}

fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        4 | 6 | 9 | 11 => 30,
        2 if year.is_multiple_of(400) || (year.is_multiple_of(4) && !year.is_multiple_of(100)) => {
            29
        }
        2 => 28,
        _ => 31,
    }
}

fn safe_name(value: &str) -> String {
    let safe = value
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>();
    safe.trim_matches('-').to_string()
}

fn category_name(category: u8) -> &'static str {
    match category {
        1 => "multi-hop",
        2 => "temporal",
        3 => "open-domain",
        4 => "single-hop",
        5 => "adversarial",
        _ => "unknown",
    }
}

fn ranking_sha256(cases: &[CaseReport], memento: bool) -> String {
    let mut hasher = Sha256::new();
    for case in cases {
        hasher.update((case.case_id.len() as u64).to_le_bytes());
        hasher.update(case.case_id.as_bytes());
        let ranking = if memento {
            &case.memento_top_dialog_ids
        } else {
            &case.bm25_top_dialog_ids
        };
        for dialog_id in ranking {
            hasher.update((dialog_id.len() as u64).to_le_bytes());
            hasher.update(dialog_id.as_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

fn published_dragon() -> PublishedDragon {
    PublishedDragon {
        source: "LoCoMo ACL 2024 paper, Table 3, DRAGON dialog retrieval",
        note: "Reference only: the paper includes all questions and its raw evidence quirks; Memento excludes empty labels and normalizes noncanonical labels.",
        overall_at: BTreeMap::from([(5, 56.7), (10, 66.2), (25, 76.7), (50, 82.7)]),
        by_category_at_5: BTreeMap::from([
            ("single-hop".to_string(), 68.0),
            ("multi-hop".to_string(), 35.4),
            ("temporal".to_string(), 70.4),
            ("open-domain".to_string(), 33.1),
            ("adversarial".to_string(), 43.9),
        ]),
        by_category_at_10: BTreeMap::from([
            ("single-hop".to_string(), 77.7),
            ("multi-hop".to_string(), 46.6),
            ("temporal".to_string(), 77.3),
            ("open-domain".to_string(), 40.8),
            ("adversarial".to_string(), 54.7),
        ]),
    }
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
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn category_ids_match_the_public_locomo_taxonomy() {
        assert_eq!(category_name(1), "multi-hop");
        assert_eq!(category_name(2), "temporal");
        assert_eq!(category_name(3), "open-domain");
        assert_eq!(category_name(4), "single-hop");
        assert_eq!(category_name(5), "adversarial");
    }

    #[test]
    fn public_session_dates_become_iso_metadata() {
        assert_eq!(
            normalize_session_date("1:56 pm on 8 May, 2023"),
            Some("2023-05-08".to_string())
        );
        assert_eq!(
            normalize_session_date("12:00 pm on 29 February, 2023"),
            None
        );
    }

    #[test]
    fn malformed_public_evidence_is_recovered_when_unambiguous() {
        let available = HashSet::from([
            "D8:6".to_string(),
            "D9:17".to_string(),
            "D11:26".to_string(),
        ]);
        assert_eq!(
            normalize_evidence(&["D8:6; D9:17".to_string()], &available, None),
            vec!["D8:6".to_string(), "D9:17".to_string()]
        );
        assert_eq!(
            normalize_evidence(&["D:11:26".to_string()], &available, None),
            vec!["D11:26".to_string()]
        );
    }

    #[test]
    fn evidence_metrics_reward_complete_multi_turn_retrieval() {
        let relevant = HashSet::from(["D1:1".to_string(), "D2:2".to_string()]);
        let result = score_ranking(
            &["D1:1".to_string(), "D3:1".to_string(), "D2:2".to_string()],
            &relevant,
            10,
        );
        assert_eq!(metric_at(&result.evidence_recall_at, 1), 0.5);
        assert_eq!(metric_at(&result.evidence_recall_at, 5), 1.0);
        assert_eq!(metric_at(&result.recall_all_at, 5), 1.0);
        assert!(metric_at(&result.ndcg_at, 5) > 0.8);
    }
}
