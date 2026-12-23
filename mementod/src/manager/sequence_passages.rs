use super::document_graph::{is_question_prompt, sequential_record_key};
use super::*;
use crate::morphology::english_semantic_forms;

const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;
const SPEAKER_MATCH_BONUS: f64 = 3.0;

#[derive(Debug, Clone, Copy)]
struct PassagePosting {
    passage_index: usize,
    term_frequency: u32,
}

#[derive(Debug)]
struct PassageDocument {
    doc_id: DocId,
    length: u32,
}

/// Rebuildable BM25 view over atomic conversational passages.
///
/// Each record keeps its own source identity, but a direct answer also indexes
/// the preceding question. This models the passage boundary explicitly: a
/// query can retrieve the answer-bearing turn even when its lexical clue lives
/// in the prompt. The index is local, deterministic, and uses inverted
/// postings, so query work is proportional to matching terms rather than the
/// number of memories.
#[derive(Debug, Default)]
pub(super) struct SequencePassageIndex {
    passages: Vec<PassageDocument>,
    postings: HashMap<String, Vec<PassagePosting>>,
    idf: HashMap<String, f64>,
    speakers: HashMap<String, Vec<usize>>,
    average_length: f64,
}

impl SequencePassageIndex {
    pub fn build(documents: &[StoredDocument]) -> Self {
        let mut sequences = HashMap::<String, Vec<(u64, &StoredDocument)>>::new();
        for document in documents {
            let Some((sequence, position)) = sequential_record_key(&document.source_path) else {
                continue;
            };
            sequences
                .entry(sequence)
                .or_default()
                .push((position, document));
        }

        let mut records = Vec::<(&StoredDocument, Option<&str>)>::new();
        for sequence in sequences.values_mut() {
            sequence.sort_by_key(|(position, document)| (*position, document.doc_id));
            for (index, (position, document)) in sequence.iter().enumerate() {
                let prompt = index.checked_sub(1).and_then(|previous_index| {
                    let (previous_position, previous) = sequence[previous_index];
                    (position.saturating_sub(previous_position) == 1
                        && is_question_prompt(&previous.canonical_text))
                    .then_some(previous.canonical_text.as_str())
                });
                records.push((*document, prompt));
            }
        }
        records.sort_by_key(|(document, _)| document.doc_id);

        let mut index = Self::default();
        let mut document_frequency = HashMap::<String, usize>::new();
        let mut total_length = 0_u64;
        for (document, prompt) in records {
            let mut terms = expanded_terms(utterance_text(&document.canonical_text));
            if let Some(prompt) = prompt {
                terms.extend(expanded_terms(utterance_text(prompt)));
            }
            let length = terms.len() as u32;
            total_length += u64::from(length);
            let passage_index = index.passages.len();
            let speaker = extract_speaker(&document.canonical_text);
            if let Some(speaker) = &speaker {
                index
                    .speakers
                    .entry(speaker.clone())
                    .or_default()
                    .push(passage_index);
            }
            index.passages.push(PassageDocument {
                doc_id: document.doc_id,
                length,
            });

            let mut frequencies = HashMap::<String, u32>::new();
            for term in terms {
                *frequencies.entry(term).or_default() += 1;
            }
            for (term, term_frequency) in frequencies {
                *document_frequency.entry(term.clone()).or_default() += 1;
                index
                    .postings
                    .entry(term)
                    .or_default()
                    .push(PassagePosting {
                        passage_index,
                        term_frequency,
                    });
            }
        }

        let count = index.passages.len();
        index.average_length = total_length as f64 / count.max(1) as f64;
        let count = count as f64;
        index.idf = document_frequency
            .into_iter()
            .map(|(term, frequency)| {
                let frequency = frequency as f64;
                let idf = (1.0 + (count - frequency + 0.5) / (frequency + 0.5)).ln();
                (term, idf)
            })
            .collect();
        index
    }

    pub fn rank(&self, query: &str, query_terms: &[String], limit: usize) -> Vec<(DocId, f64)> {
        if self.passages.is_empty() || query_terms.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut expanded_query = query_terms
            .iter()
            .flat_map(|term| {
                let mut forms = english_semantic_forms(term);
                forms.push(term.clone());
                forms
            })
            .collect::<Vec<_>>();
        expanded_query.sort_unstable();
        expanded_query.dedup();

        let mut scores = HashMap::<usize, f64>::new();
        for term in expanded_query {
            let Some(postings) = self.postings.get(&term) else {
                continue;
            };
            let idf = self.idf.get(&term).copied().unwrap_or(0.0);
            for posting in postings {
                let passage = &self.passages[posting.passage_index];
                let frequency = f64::from(posting.term_frequency);
                let length = f64::from(passage.length);
                let denominator = frequency
                    + BM25_K1 * (1.0 - BM25_B + BM25_B * length / self.average_length.max(1.0));
                *scores.entry(posting.passage_index).or_default() +=
                    idf * frequency * (BM25_K1 + 1.0) / denominator;
            }
        }

        let folded_query = format!(" {} ", ascii_fold(query));
        for (speaker, passage_indices) in &self.speakers {
            if !folded_query.contains(&format!(" {speaker} ")) {
                continue;
            }
            for passage_index in passage_indices {
                *scores.entry(*passage_index).or_default() += SPEAKER_MATCH_BONUS;
            }
        }

        let mut ranking = scores
            .into_iter()
            .filter(|(_, score)| *score > 0.0)
            .map(|(passage_index, score)| {
                (self.passages[passage_index].doc_id, score, passage_index)
            })
            .collect::<Vec<_>>();
        ranking.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.2.cmp(&right.2))
        });
        ranking.truncate(limit);
        let max_score = ranking.first().map(|(_, score, _)| *score).unwrap_or(0.0);
        ranking
            .into_iter()
            .map(|(doc_id, score, _)| {
                let normalized = if max_score <= f64::EPSILON {
                    0.0
                } else {
                    score / max_score
                };
                (doc_id, normalized)
            })
            .collect()
    }
}

fn expanded_terms(content: &str) -> Vec<String> {
    tokenize_folded_text(content)
        .into_iter()
        .flat_map(|term| {
            let mut forms = english_semantic_forms(&term);
            forms.push(term);
            forms
        })
        .collect()
}

fn utterance_text(content: &str) -> &str {
    content
        .split_once(" said, \"")
        .map(|(_, utterance)| utterance)
        .unwrap_or(content)
}

fn extract_speaker(content: &str) -> Option<String> {
    let (prefix, _) = content.split_once(" said, \"")?;
    let speaker = prefix
        .rsplit_once(") ")
        .map(|(_, value)| value)
        .unwrap_or(prefix);
    let speaker = tokenize_folded_text(speaker).join(" ");
    (!speaker.is_empty()).then_some(speaker)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(doc_id: DocId, position: u64, content: &str) -> StoredDocument {
        StoredDocument {
            doc_id,
            source_path: format!("/memory/session-turn-{position:04}.txt"),
            canonical_text: content.to_string(),
            title: None,
        }
    }

    #[test]
    fn direct_reply_inherits_prompt_terms_without_losing_its_identity() {
        let index = SequencePassageIndex::build(&[
            document(1, 1, "(2025-01-01) Ana said, \"Which camera do you use?\""),
            document(2, 2, "(2025-01-01) Bia said, \"The silver one.\""),
            document(3, 3, "(2025-01-01) Ana said, \"My camera bag is heavy.\""),
        ]);

        let ranking = index.rank("Which camera does Bia use?", &["camera".to_string()], 3);

        assert_eq!(ranking.first().map(|(doc_id, _)| *doc_id), Some(2));
    }

    #[test]
    fn a_sequence_gap_does_not_copy_an_unrelated_prompt() {
        let index = SequencePassageIndex::build(&[
            document(1, 1, "(2025-01-01) Ana said, \"Which camera do you use?\""),
            document(3, 3, "(2025-01-01) Bia said, \"The silver one.\""),
        ]);

        let ranking = index.rank("camera", &["camera".to_string()], 3);

        assert_eq!(ranking.first().map(|(doc_id, _)| *doc_id), Some(1));
    }

    #[test]
    fn speaker_metadata_breaks_equal_lexical_ties() {
        let index = SequencePassageIndex::build(&[
            document(1, 1, "(2025-01-01) Ana said, \"I camped by the lake.\""),
            document(2, 2, "(2025-01-01) Bia said, \"I camped by the coast.\""),
        ]);

        let ranking = index.rank("Where has Bia camped?", &["camped".to_string()], 2);

        assert_eq!(ranking.first().map(|(doc_id, _)| *doc_id), Some(2));
    }
}
