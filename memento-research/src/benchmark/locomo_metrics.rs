//! Scoring and the in-process lexical comparator for LoCoMo.

use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

const CUTOFFS: [usize; 5] = [1, 5, 10, 25, 50];
const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;

#[derive(Debug, Clone, Serialize)]
pub(super) struct SystemSummary {
    pub(super) cases: usize,
    pub(super) recall_any_at: BTreeMap<usize, f64>,
    pub(super) recall_all_at: BTreeMap<usize, f64>,
    pub(super) macro_evidence_recall_at: BTreeMap<usize, f64>,
    pub(super) ndcg_at: BTreeMap<usize, f64>,
    pub(super) mrr: f64,
    pub(super) query_latency_ms: LatencySummary,
    pub(super) ingest_latency_ms: Option<LatencySummary>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct LatencySummary {
    pub(super) total: f64,
    pub(super) average: f64,
    pub(super) p50: f64,
    pub(super) p95: f64,
    pub(super) p99: f64,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct CaseMetrics {
    pub(super) relevant_ranks: Vec<usize>,
    pub(super) recall_any_at: BTreeMap<usize, f64>,
    pub(super) recall_all_at: BTreeMap<usize, f64>,
    pub(super) evidence_recall_at: BTreeMap<usize, f64>,
    pub(super) ndcg_at: BTreeMap<usize, f64>,
    pub(super) reciprocal_rank: f64,
}

#[derive(Default)]
pub(super) struct SummaryAccumulator {
    cases: usize,
    recall_any: BTreeMap<usize, f64>,
    recall_all: BTreeMap<usize, f64>,
    evidence_recall: BTreeMap<usize, f64>,
    ndcg: BTreeMap<usize, f64>,
    reciprocal_rank: f64,
    query_latencies: Vec<f64>,
    ingest_latencies: Vec<f64>,
}

impl SummaryAccumulator {
    pub(super) fn add(&mut self, result: &CaseMetrics) {
        self.cases += 1;
        add_metrics(&mut self.recall_any, &result.recall_any_at);
        add_metrics(&mut self.recall_all, &result.recall_all_at);
        add_metrics(&mut self.evidence_recall, &result.evidence_recall_at);
        add_metrics(&mut self.ndcg, &result.ndcg_at);
        self.reciprocal_rank += result.reciprocal_rank;
    }

    pub(super) fn add_query_latency(&mut self, latency_ms: f64) {
        self.query_latencies.push(latency_ms);
    }

    pub(super) fn add_ingest_latency(&mut self, latency_ms: f64) {
        self.ingest_latencies.push(latency_ms);
    }

    pub(super) fn cases(&self) -> usize {
        self.cases
    }

    pub(super) fn evidence_recall_total(&self, cutoff: usize) -> f64 {
        self.evidence_recall.get(&cutoff).copied().unwrap_or(0.0)
    }

    pub(super) fn finish(&self, include_ingest: bool) -> SystemSummary {
        SystemSummary {
            cases: self.cases,
            recall_any_at: average_metrics(&self.recall_any, self.cases),
            recall_all_at: average_metrics(&self.recall_all, self.cases),
            macro_evidence_recall_at: average_metrics(&self.evidence_recall, self.cases),
            ndcg_at: average_metrics(&self.ndcg, self.cases),
            mrr: divide(self.reciprocal_rank, self.cases),
            query_latency_ms: summarize_latencies(&self.query_latencies),
            ingest_latency_ms: include_ingest.then(|| summarize_latencies(&self.ingest_latencies)),
        }
    }
}

pub(super) struct Bm25Index {
    term_frequencies: Vec<HashMap<String, usize>>,
    lengths: Vec<usize>,
    average_length: f64,
    idf: HashMap<String, f64>,
}

impl Bm25Index {
    pub(super) fn build(corpus: &[String]) -> Self {
        let tokenized = corpus
            .iter()
            .map(|content| tokenize(content))
            .collect::<Vec<_>>();
        let lengths = tokenized.iter().map(Vec::len).collect::<Vec<_>>();
        let average_length = lengths.iter().sum::<usize>() as f64 / lengths.len().max(1) as f64;
        let mut document_frequency = HashMap::<String, usize>::new();
        let term_frequencies = tokenized
            .iter()
            .map(|document| {
                let mut frequencies = HashMap::new();
                for token in document {
                    *frequencies.entry(token.clone()).or_default() += 1;
                }
                for term in frequencies.keys() {
                    *document_frequency.entry(term.clone()).or_default() += 1;
                }
                frequencies
            })
            .collect::<Vec<_>>();
        let document_count = tokenized.len() as f64;
        let idf = document_frequency
            .into_iter()
            .map(|(term, frequency)| {
                let frequency = frequency as f64;
                let value = (1.0 + (document_count - frequency + 0.5) / (frequency + 0.5)).ln();
                (term, value)
            })
            .collect();
        Self {
            term_frequencies,
            lengths,
            average_length,
            idf,
        }
    }

    pub(super) fn rank(&self, query: &str) -> Vec<usize> {
        let mut query_terms = tokenize(query);
        query_terms.sort_unstable();
        query_terms.dedup();
        let mut scores = vec![0.0; self.term_frequencies.len()];
        for (index, frequencies) in self.term_frequencies.iter().enumerate() {
            for term in &query_terms {
                let Some(frequency) = frequencies.get(term).copied() else {
                    continue;
                };
                let Some(idf) = self.idf.get(term).copied() else {
                    continue;
                };
                let frequency = frequency as f64;
                let length = self.lengths[index] as f64;
                let denominator = frequency
                    + BM25_K1 * (1.0 - BM25_B + BM25_B * length / self.average_length.max(1.0));
                scores[index] += idf * frequency * (BM25_K1 + 1.0) / denominator;
            }
        }
        let mut ranking = (0..scores.len()).collect::<Vec<_>>();
        ranking.sort_by(|left, right| {
            scores[*right]
                .total_cmp(&scores[*left])
                .then_with(|| left.cmp(right))
        });
        ranking
    }
}

pub(super) fn score_ranking(
    ranking: &[String],
    relevant: &HashSet<String>,
    top_k: usize,
) -> CaseMetrics {
    let mut recall_any_at = BTreeMap::new();
    let mut recall_all_at = BTreeMap::new();
    let mut evidence_recall_at = BTreeMap::new();
    let mut ndcg_at = BTreeMap::new();
    for cutoff in CUTOFFS.into_iter().filter(|cutoff| *cutoff <= top_k) {
        let recalled = ranking
            .iter()
            .take(cutoff)
            .filter(|id| relevant.contains(*id))
            .cloned()
            .collect::<HashSet<_>>();
        recall_any_at.insert(cutoff, f64::from(!recalled.is_empty()));
        recall_all_at.insert(cutoff, f64::from(recalled.len() == relevant.len()));
        evidence_recall_at.insert(cutoff, recalled.len() as f64 / relevant.len() as f64);
        ndcg_at.insert(cutoff, ndcg(ranking, relevant, cutoff));
    }
    let relevant_ranks = ranking
        .iter()
        .take(top_k)
        .enumerate()
        .filter_map(|(rank, id)| relevant.contains(id).then_some(rank + 1))
        .collect::<Vec<_>>();
    let reciprocal_rank = relevant_ranks
        .first()
        .map(|rank| 1.0 / *rank as f64)
        .unwrap_or(0.0);
    CaseMetrics {
        relevant_ranks,
        recall_any_at,
        recall_all_at,
        evidence_recall_at,
        ndcg_at,
        reciprocal_rank,
    }
}

fn ndcg(ranking: &[String], relevant: &HashSet<String>, cutoff: usize) -> f64 {
    let actual = ranking
        .iter()
        .take(cutoff)
        .enumerate()
        .filter(|(_, id)| relevant.contains(*id))
        .map(|(rank, _)| 1.0 / ((rank + 2) as f64).log2())
        .sum::<f64>();
    let ideal = (0..relevant.len().min(cutoff))
        .map(|rank| 1.0 / ((rank + 2) as f64).log2())
        .sum::<f64>();
    if ideal <= f64::EPSILON {
        0.0
    } else {
        actual / ideal
    }
}

fn tokenize(text: &str) -> Vec<String> {
    text.nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .collect::<String>()
        .to_lowercase()
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|term| !term.is_empty())
        .map(str::to_string)
        .collect()
}

fn add_metrics(target: &mut BTreeMap<usize, f64>, values: &BTreeMap<usize, f64>) {
    for (cutoff, value) in values {
        *target.entry(*cutoff).or_default() += value;
    }
}

fn average_metrics(values: &BTreeMap<usize, f64>, count: usize) -> BTreeMap<usize, f64> {
    values
        .iter()
        .map(|(cutoff, value)| (*cutoff, divide(*value, count)))
        .collect()
}

pub(super) fn subtract_metrics(
    left: &BTreeMap<usize, f64>,
    right: &BTreeMap<usize, f64>,
) -> BTreeMap<usize, f64> {
    left.iter()
        .map(|(cutoff, value)| (*cutoff, *value - right.get(cutoff).copied().unwrap_or(0.0)))
        .collect()
}

pub(super) fn metric_at(values: &BTreeMap<usize, f64>, cutoff: usize) -> f64 {
    values.get(&cutoff).copied().unwrap_or(0.0)
}

pub(super) fn divide(value: f64, count: usize) -> f64 {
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

#[cfg(test)]
mod tests {
    use super::*;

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
