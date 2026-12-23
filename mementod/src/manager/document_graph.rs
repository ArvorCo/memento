use super::sequence_passages::SequencePassageIndex;
use super::*;
use crate::text_utils::ascii_fold;
use libmemento::sync::graph::extract_wikilinks;

const RESTART_PROBABILITY: f64 = 0.25;
const WALK_STEPS: usize = 3;
const BACKLINK_WEIGHT: f64 = 0.35;
const SEQUENCE_WEIGHT: f64 = 0.70;
const SEQUENCE_CONTEXT_RADIUS: usize = 2;

/// Rebuildable document-link graph used for query-local propagation.
///
/// The graph deliberately stays outside the canonical file format: wikilinks are
/// source data, so this view can be reconstructed after upgrades without a
/// migration. Edges are directed, with a weaker reverse edge for backlinks.
#[derive(Debug, Default)]
pub(super) struct DocumentGraph {
    adjacency: HashMap<DocId, Vec<(DocId, f64)>>,
    sequence_context: HashMap<DocId, Vec<DocId>>,
    question_responses: HashMap<DocId, DocId>,
    sequence_passages: SequencePassageIndex,
    edge_count: usize,
    sequence_edge_count: usize,
}

impl DocumentGraph {
    pub fn build(documents: &[StoredDocument]) -> Self {
        let mut exact = HashMap::<String, DocId>::new();
        let mut stems = HashMap::<String, Vec<DocId>>::new();
        let mut paths = HashMap::<DocId, &str>::new();
        let mut question_prompts = HashSet::<DocId>::new();

        for document in documents {
            exact.insert(canonical_path(&document.source_path), document.doc_id);
            stems
                .entry(path_stem(&document.source_path))
                .or_default()
                .push(document.doc_id);
            paths.insert(document.doc_id, &document.source_path);
            if is_question_prompt(&document.canonical_text) {
                question_prompts.insert(document.doc_id);
            }
        }
        for doc_ids in stems.values_mut() {
            doc_ids.sort_unstable();
            doc_ids.dedup();
        }

        let mut weighted_edges = HashMap::<(DocId, DocId), f64>::new();
        for document in documents {
            if document.canonical_text.is_empty() {
                continue;
            }
            for link in extract_wikilinks(&document.source_path, &document.canonical_text) {
                let Some(target) =
                    resolve_target(&document.source_path, &link.target, &exact, &stems)
                else {
                    continue;
                };
                if target == document.doc_id {
                    continue;
                }
                weighted_edges
                    .entry((document.doc_id, target))
                    .and_modify(|weight| *weight = weight.max(1.0))
                    .or_insert(1.0);
                weighted_edges
                    .entry((target, document.doc_id))
                    .and_modify(|weight| *weight = weight.max(BACKLINK_WEIGHT))
                    .or_insert(BACKLINK_WEIGHT);
            }
        }

        // Atomic transcript/feed records commonly encode their stable order as
        // `turn-0001` in the source name. Connect consecutive records without
        // copying neighbor text into either document: the graph can resolve a
        // reply or pronoun while lexical evidence remains uncontaminated.
        let mut sequences = HashMap::<String, Vec<(u64, DocId)>>::new();
        let mut sequence_edges = HashSet::<(DocId, DocId)>::new();
        let mut sequence_context = HashMap::<DocId, Vec<DocId>>::new();
        let mut question_responses = HashMap::<DocId, DocId>::new();
        for document in documents {
            if let Some((sequence, position)) = sequential_record_key(&document.source_path) {
                sequences
                    .entry(sequence)
                    .or_default()
                    .push((position, document.doc_id));
            }
        }
        for records in sequences.values_mut() {
            records.sort_unstable();
            for pair in records.windows(2) {
                let [(left_position, left), (right_position, right)] = pair else {
                    continue;
                };
                if right_position.saturating_sub(*left_position) != 1 || left == right {
                    continue;
                }
                if question_prompts.contains(left) {
                    question_responses.insert(*left, *right);
                }
                for edge in [
                    ((*left, *right), SEQUENCE_WEIGHT),
                    ((*right, *left), SEQUENCE_WEIGHT),
                ] {
                    sequence_edges.insert(edge.0);
                    weighted_edges
                        .entry(edge.0)
                        .and_modify(|weight| *weight = weight.max(edge.1))
                        .or_insert(edge.1);
                }
            }
            for (index, (position, doc_id)) in records.iter().enumerate() {
                let mut context = Vec::with_capacity(SEQUENCE_CONTEXT_RADIUS * 2);
                for distance in 1..=SEQUENCE_CONTEXT_RADIUS {
                    for neighbor_index in [index.checked_add(distance), index.checked_sub(distance)]
                        .into_iter()
                        .flatten()
                    {
                        let Some((neighbor_position, neighbor_doc_id)) =
                            records.get(neighbor_index)
                        else {
                            continue;
                        };
                        if neighbor_position.abs_diff(*position) == distance as u64 {
                            context.push(*neighbor_doc_id);
                        }
                    }
                }
                if !context.is_empty() {
                    sequence_context.insert(*doc_id, context);
                }
            }
        }

        let mut adjacency = HashMap::<DocId, Vec<(DocId, f64)>>::new();
        for ((source, target), weight) in weighted_edges {
            if paths.contains_key(&source) && paths.contains_key(&target) {
                adjacency.entry(source).or_default().push((target, weight));
            }
        }
        for neighbors in adjacency.values_mut() {
            neighbors.sort_by_key(|(doc_id, _)| *doc_id);
        }
        let edge_count = adjacency.values().map(Vec::len).sum();
        let sequence_passages = SequencePassageIndex::build(documents);
        Self {
            adjacency,
            sequence_context,
            question_responses,
            sequence_passages,
            edge_count,
            sequence_edge_count: sequence_edges.len(),
        }
    }

    pub fn edge_count(&self) -> usize {
        self.edge_count
    }

    pub fn has_sequence_edges(&self) -> bool {
        self.sequence_edge_count > 0
    }

    /// Returns a deterministic local window around high-confidence records.
    ///
    /// Immediate following records come first because transcript questions are
    /// commonly followed by their answer. Previous records and distance-two
    /// context remain available for pronouns and multi-turn facts. Seeds never
    /// appear in the returned lane and duplicate windows collapse by first hit.
    pub fn sequence_context(&self, seeds: &[DocId], limit: usize) -> Vec<DocId> {
        if seeds.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut seen = seeds.iter().copied().collect::<HashSet<_>>();
        let mut context = Vec::with_capacity(limit);
        for seed in seeds {
            let Some(neighbors) = self.sequence_context.get(seed) else {
                continue;
            };
            for neighbor in neighbors {
                if seen.insert(*neighbor) {
                    context.push(*neighbor);
                    if context.len() == limit {
                        return context;
                    }
                }
            }
        }
        context
    }

    /// Returns direct replies to question-like sequence records.
    ///
    /// Atomic conversation stores often separate a prompt from its answer.
    /// Lexical retrieval then finds the prompt while the fact itself lives in
    /// the next record. This deterministic edge exposes that answer without
    /// copying neighboring text into the index or scanning the collection.
    pub fn question_responses(&self, seeds: &[DocId], limit: usize) -> Vec<DocId> {
        if seeds.is_empty() || limit == 0 {
            return Vec::new();
        }
        let seed_set = seeds.iter().copied().collect::<HashSet<_>>();
        let mut seen = HashSet::new();
        seeds
            .iter()
            .filter_map(|seed| self.question_responses.get(seed).copied())
            .filter(|response| !seed_set.contains(response) && seen.insert(*response))
            .take(limit)
            .collect()
    }

    pub fn passage_ranking(
        &self,
        query: &str,
        query_terms: &[String],
        limit: usize,
    ) -> Vec<(DocId, f64)> {
        self.sequence_passages.rank(query, query_terms, limit)
    }

    /// Personalized PageRank over the small neighborhood reachable from lexical
    /// seeds. This is bounded by a fixed iteration count and does no vault scan.
    pub fn spread(&self, seeds: &[(DocId, f64)], limit: usize) -> HashMap<DocId, f64> {
        if seeds.is_empty() || limit == 0 || self.adjacency.is_empty() {
            return HashMap::new();
        }

        let mut restart = BTreeMap::<DocId, f64>::new();
        for (doc_id, score) in seeds {
            if *score > 0.0 {
                restart
                    .entry(*doc_id)
                    .and_modify(|current| *current = current.max(*score))
                    .or_insert(*score);
            }
        }
        normalize_mass(&mut restart);
        let mut current = restart.clone();

        for _ in 0..WALK_STEPS {
            let mut next = restart
                .iter()
                .map(|(doc_id, mass)| (*doc_id, mass * RESTART_PROBABILITY))
                .collect::<BTreeMap<_, _>>();
            for (source, mass) in &current {
                let Some(neighbors) = self.adjacency.get(source) else {
                    *next.entry(*source).or_default() += mass * (1.0 - RESTART_PROBABILITY);
                    continue;
                };
                let total_weight = neighbors.iter().map(|(_, weight)| *weight).sum::<f64>();
                if total_weight <= f64::EPSILON {
                    continue;
                }
                for (target, weight) in neighbors {
                    *next.entry(*target).or_default() +=
                        mass * (1.0 - RESTART_PROBABILITY) * weight / total_weight;
                }
            }
            current = next;
        }

        let max_score = current.values().copied().fold(0.0, f64::max);
        let mut ranked = current.into_iter().collect::<Vec<_>>();
        ranked.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.0.cmp(&right.0))
        });
        ranked.truncate(limit);
        ranked
            .into_iter()
            .map(|(doc_id, score)| {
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

fn normalize_mass(values: &mut BTreeMap<DocId, f64>) {
    let total = values.values().sum::<f64>();
    if total > f64::EPSILON {
        for value in values.values_mut() {
            *value /= total;
        }
    }
}

fn resolve_target(
    source_path: &str,
    target: &str,
    exact: &HashMap<String, DocId>,
    stems: &HashMap<String, Vec<DocId>>,
) -> Option<DocId> {
    let canonical_target = canonical_path(target);
    if let Some(doc_id) = exact.get(&canonical_target) {
        return Some(*doc_id);
    }

    if let Some(parent) = Path::new(source_path).parent() {
        let relative = canonical_path(&parent.join(target).to_string_lossy());
        if let Some(doc_id) = exact.get(&relative) {
            return Some(*doc_id);
        }
    }

    let mut suffix_matches = exact
        .iter()
        .filter(|(path, _)| path.ends_with(&format!("/{canonical_target}")))
        .map(|(_, doc_id)| *doc_id);
    let suffix_match = suffix_matches.next();
    if suffix_match.is_some() && suffix_matches.next().is_none() {
        return suffix_match;
    }

    let stem = path_stem(target);
    stems
        .get(&stem)
        .filter(|doc_ids| doc_ids.len() == 1)
        .and_then(|doc_ids| doc_ids.first().copied())
}

fn canonical_path(path: &str) -> String {
    let mut normalized = path.replace('\\', "/").trim().to_lowercase();
    if normalized.ends_with(".md") {
        normalized.truncate(normalized.len() - 3);
    }
    normalized.trim_matches('/').to_string()
}

fn path_stem(path: &str) -> String {
    let value = Path::new(path)
        .file_stem()
        .or_else(|| Path::new(path).file_name())
        .map(|value| ascii_fold(&value.to_string_lossy()))
        .unwrap_or_else(|| ascii_fold(path));
    value
        .replace(['-', '_'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) fn sequential_record_key(path: &str) -> Option<(String, u64)> {
    let normalized = path.replace('\\', "/");
    let file_name = normalized.rsplit('/').next()?;
    let marker = file_name.match_indices("turn-").find_map(|(index, _)| {
        (index == 0 || !file_name.as_bytes()[index - 1].is_ascii_alphanumeric()).then_some(index)
    })?;
    let digits = file_name[marker + "turn-".len()..]
        .chars()
        .take_while(|character| character.is_ascii_digit())
        .collect::<String>();
    if digits.is_empty() {
        return None;
    }
    let position = digits.parse().ok()?;
    let parent = normalized
        .rsplit_once('/')
        .map(|(parent, _)| parent)
        .unwrap_or("");
    let prefix = file_name[..marker].trim_end_matches(['-', '_']);
    Some((
        format!("{}:{}", ascii_fold(parent), ascii_fold(prefix)),
        position,
    ))
}

pub(super) fn is_question_prompt(content: &str) -> bool {
    content.contains('?')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(doc_id: DocId, path: &str, content: &str) -> StoredDocument {
        StoredDocument {
            doc_id,
            source_path: path.to_string(),
            canonical_text: content.to_string(),
            title: None,
        }
    }

    #[test]
    fn graph_resolves_unique_wikilinks_and_backlinks() {
        let graph = DocumentGraph::build(&[
            document(1, "/vault/projects/launch.md", "See [[Legal Brief]]."),
            document(2, "/vault/reference/legal-brief.md", "Evidence"),
        ]);

        assert_eq!(graph.edge_count(), 2);
        assert!(!graph.has_sequence_edges());
        let spread = graph.spread(&[(1, 1.0)], 10);
        assert!(spread.get(&2).copied().unwrap_or(0.0) > 0.0);
    }

    #[test]
    fn ambiguous_stems_do_not_create_false_edges() {
        let graph = DocumentGraph::build(&[
            document(1, "/vault/source.md", "See [[Index]]."),
            document(2, "/vault/a/index.md", "A"),
            document(3, "/vault/b/index.md", "B"),
        ]);

        assert_eq!(graph.edge_count(), 0);
        assert!(!graph.has_sequence_edges());
    }

    #[test]
    fn sequential_turn_records_get_bidirectional_edges_without_text_rewriting() {
        let graph = DocumentGraph::build(&[
            document(1, "/memory/2023-05-01-turn-0001-D1-1.txt", "Question"),
            document(2, "/memory/2023-05-01-turn-0002-D1-2.txt", "Answer"),
            document(3, "/memory/2023-06-01-turn-0003-D2-1.txt", "New session"),
        ]);

        assert_eq!(graph.edge_count(), 2);
        assert!(graph.has_sequence_edges());
        assert!(graph.spread(&[(1, 1.0)], 5).contains_key(&2));
        assert!(!graph.spread(&[(1, 1.0)], 5).contains_key(&3));
    }

    #[test]
    fn sequence_context_prefers_following_turns_and_respects_gaps() {
        let graph = DocumentGraph::build(&[
            document(1, "/memory/chat-turn-0001.txt", "One?"),
            document(2, "/memory/chat-turn-0002.txt", "Two"),
            document(3, "/memory/chat-turn-0003.txt", "Three?"),
            document(4, "/memory/chat-turn-0004.txt", "Four"),
            document(6, "/memory/chat-turn-0006.txt", "Six"),
        ]);

        assert_eq!(graph.sequence_context(&[2], 10), vec![3, 1, 4]);
        assert_eq!(graph.sequence_context(&[2, 3], 2), vec![1, 4]);
        assert!(!graph.sequence_context(&[4], 10).contains(&6));
        assert_eq!(graph.question_responses(&[1, 3], 10), vec![2, 4]);
        assert!(graph.question_responses(&[2, 4], 10).is_empty());
        assert!(graph.question_responses(&[4], 10).is_empty());
    }

    #[test]
    fn turn_marker_requires_a_filename_boundary() {
        assert!(sequential_record_key("/memory/return-0001.txt").is_none());
        assert_eq!(
            sequential_record_key(r"C:\memory\session-turn-0001.txt").map(|(_, position)| position),
            Some(1)
        );
    }
}
