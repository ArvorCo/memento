use super::lexical_index::LexicalCandidate;
use super::*;

pub(super) fn merge_literal_candidates(
    rich: &mut Vec<LexicalCandidate>,
    literal: &[LexicalCandidate],
) {
    let mut existing = rich
        .iter()
        .map(|candidate| candidate.chunk_idx)
        .collect::<HashSet<_>>();
    rich.extend(
        literal
            .iter()
            .filter(|candidate| existing.insert(candidate.chunk_idx))
            .copied(),
    );
}

/// Collapses passage candidates into a deterministic lexical document order.
pub(super) fn lexical_document_order(
    candidates: &[LexicalCandidate],
    index: &LexicalIndex,
) -> Vec<DocId> {
    let mut scores = HashMap::<DocId, f64>::new();
    for candidate in candidates {
        let Some(doc_id) = index.document_id_for_chunk(candidate.chunk_idx) else {
            continue;
        };
        let score = (candidate.lexical_score * 0.8) + (candidate.query_coverage * 0.2);
        scores
            .entry(doc_id)
            .and_modify(|current| *current = current.max(score))
            .or_insert(score);
    }
    let mut ranked = scores.into_iter().collect::<Vec<_>>();
    ranked.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    ranked.into_iter().map(|(doc_id, _)| doc_id).collect()
}

/// Reciprocal-rank fusion of the rich Memento rank and a literal lexical view.
///
/// Rank fusion is scale-free: semantic, structural, and BM25 scores do not
/// need artificial calibration. The richer rank receives twice the authority,
/// while exact wording can recover evidence that a later reranker displaced.
pub(super) fn fuse_literal_ranking(
    rankings: &mut [(String, DocId, f64, usize)],
    literal_doc_ids: &[DocId],
) {
    if rankings.is_empty() || literal_doc_ids.is_empty() {
        return;
    }
    const RANK_CONSTANT: f64 = 5.0;
    const MEMENTO_WEIGHT: f64 = 2.0;
    let rich_ranks = rankings
        .iter()
        .enumerate()
        .map(|(rank, (_, doc_id, _, _))| (*doc_id, rank + 1))
        .collect::<HashMap<_, _>>();
    let literal_ranks = literal_doc_ids
        .iter()
        .enumerate()
        .map(|(rank, doc_id)| (*doc_id, rank + 1))
        .collect::<HashMap<_, _>>();
    rankings.sort_by(|left, right| {
        let score = |doc_id: DocId| {
            let rich = rich_ranks.get(&doc_id).copied().unwrap_or(usize::MAX / 2) as f64;
            let literal = literal_ranks
                .get(&doc_id)
                .copied()
                .unwrap_or(usize::MAX / 2) as f64;
            (MEMENTO_WEIGHT / (RANK_CONSTANT + rich)) + (1.0 / (RANK_CONSTANT + literal))
        };
        score(right.1)
            .total_cmp(&score(left.1))
            .then_with(|| left.0.cmp(&right.0))
    });
    for index in 1..rankings.len() {
        rankings[index].2 = rankings[index].2.min(rankings[index - 1].2);
    }
}

/// Fuses the rich document rank with a speaker-aware conversational passage.
///
/// A larger rank constant makes this a consensus signal rather than a brittle
/// top-one override. The existing Memento rank retains twice the authority.
pub(super) fn fuse_contextual_passage_ranking(
    rankings: &mut [(String, DocId, f64, usize)],
    passage_doc_ids: &[DocId],
) {
    if rankings.is_empty() || passage_doc_ids.is_empty() {
        return;
    }
    const RANK_CONSTANT: f64 = 60.0;
    const MEMENTO_WEIGHT: f64 = 3.0;
    let rich_ranks = rankings
        .iter()
        .enumerate()
        .map(|(rank, (_, doc_id, _, _))| (*doc_id, rank + 1))
        .collect::<HashMap<_, _>>();
    let passage_ranks = passage_doc_ids
        .iter()
        .enumerate()
        .map(|(rank, doc_id)| (*doc_id, rank + 1))
        .collect::<HashMap<_, _>>();
    let fused_score = |doc_id: DocId| {
        let rich = rich_ranks.get(&doc_id).copied().unwrap_or(usize::MAX / 2) as f64;
        let passage = passage_ranks
            .get(&doc_id)
            .copied()
            .unwrap_or(usize::MAX / 2) as f64;
        (MEMENTO_WEIGHT / (RANK_CONSTANT + rich)) + (1.0 / (RANK_CONSTANT + passage))
    };
    let max_original_score = rankings
        .iter()
        .map(|(_, _, score, _)| *score)
        .fold(0.0, f64::max);
    rankings.sort_by(|left, right| {
        fused_score(right.1)
            .total_cmp(&fused_score(left.1))
            .then_with(|| left.0.cmp(&right.0))
    });
    let max_fused_score = rankings
        .first()
        .map(|(_, doc_id, _, _)| fused_score(*doc_id))
        .unwrap_or(0.0);
    for ranking in rankings.iter_mut() {
        if max_fused_score > f64::EPSILON {
            ranking.2 = ranking
                .2
                .max(max_original_score * fused_score(ranking.1) / max_fused_score);
        }
    }
    for index in 1..rankings.len() {
        rankings[index].2 = rankings[index].2.min(rankings[index - 1].2);
    }
}

/// Inserts a bounded transcript window after a protected precision prefix.
///
/// Context documents retain their graph-derived scores; this function only
/// gives them a deterministic result-page lane. Documents absent from the
/// candidate pool are ignored, so retrieval remains bounded by the postings
/// and graph stages rather than scanning the collection.
pub(super) fn promote_sequence_context(
    rankings: &mut [(String, DocId, f64, usize)],
    context_doc_ids: &[DocId],
    protected_prefix: usize,
) {
    if rankings.len() <= protected_prefix || context_doc_ids.is_empty() {
        return;
    }
    let context_order = context_doc_ids
        .iter()
        .enumerate()
        .map(|(rank, doc_id)| (*doc_id, rank))
        .collect::<HashMap<_, _>>();
    let original_order = rankings
        .iter()
        .enumerate()
        .map(|(rank, (_, doc_id, _, _))| (*doc_id, rank))
        .collect::<HashMap<_, _>>();
    rankings[protected_prefix..].sort_by(|left, right| {
        match (context_order.get(&left.1), context_order.get(&right.1)) {
            (Some(left_rank), Some(right_rank)) => left_rank.cmp(right_rank),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => original_order[&left.1].cmp(&original_order[&right.1]),
        }
    });
    for index in protected_prefix.max(1)..rankings.len() {
        rankings[index].2 = rankings[index].2.min(rankings[index - 1].2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_consensus_can_promote_displaced_exact_evidence() {
        let mut rankings = vec![
            ("semantic".to_string(), 1, 0.9, 0),
            ("exact".to_string(), 2, 0.8, 0),
            ("other".to_string(), 3, 0.7, 0),
        ];

        fuse_literal_ranking(&mut rankings, &[2, 3]);

        assert_eq!(rankings[0].1, 2);
        assert!(rankings.windows(2).all(|pair| pair[0].2 >= pair[1].2));
    }

    #[test]
    fn sequence_context_gets_a_lane_after_the_protected_prefix() {
        let mut rankings = (1..=8)
            .map(|doc_id| (doc_id.to_string(), doc_id, 1.0 - doc_id as f64 / 10.0, 0))
            .collect::<Vec<_>>();

        promote_sequence_context(&mut rankings, &[5, 7, 2], 3);

        assert_eq!(
            rankings
                .iter()
                .map(|(_, doc_id, _, _)| *doc_id)
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 5, 7, 4, 6, 8]
        );
        assert!(rankings.windows(2).all(|pair| pair[0].2 >= pair[1].2));
    }

    #[test]
    fn contextual_passage_consensus_can_recover_an_answer_document() {
        let mut rankings = vec![
            ("rich-first".to_string(), 1, 0.9, 0),
            ("answer".to_string(), 2, 0.2, 0),
            ("other".to_string(), 3, 0.8, 0),
        ];

        fuse_contextual_passage_ranking(&mut rankings, &[2, 3]);

        assert_eq!(rankings[0].1, 2);
        assert!(rankings.windows(2).all(|pair| pair[0].2 >= pair[1].2));
    }
}
