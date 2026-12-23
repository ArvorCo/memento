//! Semantic retrieval from learned co-occurrence matrix.
//!
//! This module provides algorithms for retrieving semantically related token pairs
//! from a learned semantic matrix using eigenspace projections and BM25-inspired scoring.
//!
//! # Architecture
//!
//! The retrieval process follows these steps:
//! 1. **Query Projection**: Project query tokens into eigenspace
//! 2. **Vocabulary Scoring**: Score all vocabulary tokens by semantic similarity
//! 3. **Top-N Selection**: Select top-scored tokens above threshold
//! 4. **Pair Retrieval**: Retrieve co-occurrence pairs for top tokens
//! 5. **Ranking**: Rank pairs by combined score (semantic + co-occurrence)
//!
//! # Mathematical Foundation
//!
//! Given query tokens `q = [q₁, q₂, ..., qₙ]`:
//!
//! 1. **Query Projection** into eigenspace:
//!    ```text
//!    v_query = Σᵢ U[qᵢ, :] / ||Σᵢ U[qᵢ, :]||
//!    ```
//!
//! 2. **Token Scoring** via cosine similarity:
//!    ```text
//!    score(t) = cos_sim(v_query, U[t, :]) * λ₀/(Σ λᵢ)
//!    ```
//!
//! 3. **Combined Relevance**:
//!    ```text
//!    relevance = α·semantic_sim + β·cooccurrence_weight + γ·recency
//!    ```
//!    Default weights: α=0.5, β=0.3, γ=0.2
//!
//! # Performance
//!
//! - **Time Complexity**: O(vocab × k + m log m) where k=eigenspace dimensions, m=retrieved pairs
//! - **Space Complexity**: O(nnz + vocab × k) for sparse matrix + eigenvectors
//! - **Target Latency**: < 50ms (p95) for vocab_size=10K
//!
//! # Example
//!
//! ```no_run
//! use libmemento::matrix::{SemanticMatrix, RetrievalConfig};
//!
//! let mut matrix = SemanticMatrix::new(10_000);
//! // ... populate matrix ...
//!
//! let query_tokens = vec![42, 123, 456];
//! let config = RetrievalConfig::default();
//!
//! let results = matrix.retrieve_related(&query_tokens, &config)?;
//! for result in results.iter().take(10) {
//!     println!("({}, {}): {:.3}", result.token_a, result.token_b, result.relevance_score);
//! }
//! # Ok::<(), libmemento::matrix::SemanticMatrixError>(())
//! ```

use nalgebra::{DMatrix, DVector};
use sprs::CsMat;
use std::collections::HashMap;

/// Retrieved token pair with relevance scores.
///
/// Represents a semantically related pair of tokens discovered through
/// eigenspace projection and co-occurrence analysis.
#[derive(Debug, Clone)]
pub struct RetrievalResult {
    /// First token ID
    pub token_a: usize,

    /// Second token ID
    pub token_b: usize,

    /// Combined relevance score [0, 1]
    ///
    /// Computed as weighted combination of semantic similarity,
    /// co-occurrence weight, and recency (if available).
    pub relevance_score: f64,

    /// Semantic similarity to query (eigenspace) [0, 1]
    pub semantic_score: f64,

    /// Co-occurrence weight from matrix [0, ∞)
    pub cooccurrence_score: f64,
}

/// Scored token for intermediate ranking.
///
/// Used internally during vocabulary scoring phase.
#[derive(Debug, Clone)]
pub struct TokenScore {
    /// Token ID
    pub token_id: usize,

    /// Semantic similarity score [0, 1]
    pub score: f64,
}

/// Bounded personalized diffusion over the sparse token co-occurrence graph.
///
/// This complements the global eigenspace with a local association signal. A
/// restart term keeps probability mass anchored to the query, while the
/// frontier bound makes query cost depend on a small neighborhood rather than
/// the complete vocabulary.
#[derive(Debug, Clone, Copy)]
pub struct GraphDiffusionConfig {
    /// Probability of returning to the original query tokens at every step.
    pub restart_probability: f64,
    /// Number of sparse propagation steps.
    pub steps: usize,
    /// Maximum active token nodes retained between propagation steps.
    pub frontier_size: usize,
    /// Maximum associated tokens returned after excluding query seeds.
    pub top_k: usize,
}

impl Default for GraphDiffusionConfig {
    fn default() -> Self {
        Self {
            restart_probability: 0.35,
            steps: 4,
            frontier_size: 512,
            top_k: 64,
        }
    }
}

/// Propagates query mass through the current sparse token graph.
///
/// The update is a bounded personalized PageRank iteration:
///
/// `r_(t+1) = alpha * seed + (1 - alpha) * P^T * r_t`
///
/// where `P` is the row-normalized positive co-occurrence matrix. Results are
/// normalized by the strongest non-seed association, so downstream retrieval
/// receives a stable `[0, 1]` recall signal regardless of graph size.
pub fn diffuse_tokens(
    compressed: &CsMat<f64>,
    query_tokens: &[usize],
    config: &GraphDiffusionConfig,
) -> Vec<TokenScore> {
    if query_tokens.is_empty()
        || compressed.rows() == 0
        || compressed.cols() == 0
        || config.steps == 0
        || config.frontier_size == 0
        || config.top_k == 0
    {
        return Vec::new();
    }

    let mut seeds = query_tokens
        .iter()
        .copied()
        .filter(|token_id| *token_id < compressed.rows())
        .collect::<Vec<_>>();
    seeds.sort_unstable();
    seeds.dedup();
    if seeds.is_empty() {
        return Vec::new();
    }

    let restart = config.restart_probability.clamp(0.05, 0.95);
    let seed_mass = 1.0 / seeds.len() as f64;
    // Lazily compute symmetric degree normalization only for nodes touched by
    // the bounded local walk instead of scanning the full vocabulary matrix.
    let mut inv_sqrt_degrees = HashMap::<usize, f64>::new();
    let get_inv_sqrt_degree = |node: usize, cache: &mut HashMap<usize, f64>| -> f64 {
        if let Some(&cached) = cache.get(&node) {
            return cached;
        }
        let degree = compressed
            .outer_view(node)
            .map(|row| {
                row.iter()
                    .filter(|(neighbor, weight)| *neighbor != node && **weight > 0.0)
                    .map(|(_, weight)| *weight)
                    .sum::<f64>()
            })
            .unwrap_or(0.0);
        let value = 1.0 / degree.max(1e-12).sqrt();
        cache.insert(node, value);
        value
    };
    let mut ranks = seeds
        .iter()
        .map(|token_id| (*token_id, seed_mass))
        .collect::<HashMap<_, _>>();

    for _ in 0..config.steps {
        let mut next = seeds
            .iter()
            .map(|token_id| (*token_id, restart * seed_mass))
            .collect::<HashMap<_, _>>();

        for (token_id, mass) in &ranks {
            let Some(row) = compressed.outer_view(*token_id) else {
                continue;
            };
            let mut transition_norm = 0.0;
            for (neighbor, weight) in row.iter() {
                if neighbor == *token_id || *weight <= 0.0 {
                    continue;
                }
                transition_norm += *weight * get_inv_sqrt_degree(neighbor, &mut inv_sqrt_degrees);
            }
            if transition_norm <= f64::EPSILON {
                continue;
            }
            let transferable = (1.0 - restart) * *mass / transition_norm;
            for (neighbor, weight) in row.iter() {
                if neighbor == *token_id || *weight <= 0.0 {
                    continue;
                }
                let inv_sqrt = get_inv_sqrt_degree(neighbor, &mut inv_sqrt_degrees);
                *next.entry(neighbor).or_default() += transferable * (*weight) * inv_sqrt;
            }
        }

        let mut bounded = next.into_iter().collect::<Vec<_>>();
        bounded.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        bounded.truncate(config.frontier_size.max(seeds.len()));
        ranks = bounded.into_iter().collect();
    }

    let seed_set = seeds.into_iter().collect::<std::collections::HashSet<_>>();
    let mut associated = ranks
        .into_iter()
        .filter(|(token_id, score)| !seed_set.contains(token_id) && *score > 0.0)
        .collect::<Vec<_>>();
    associated.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    associated.truncate(config.top_k);
    let max_score = associated.first().map(|(_, score)| *score).unwrap_or(0.0);
    if max_score <= f64::EPSILON {
        return Vec::new();
    }

    associated
        .into_iter()
        .map(|(token_id, score)| TokenScore {
            token_id,
            score: (score / max_score).clamp(0.0, 1.0),
        })
        .collect()
}

/// Retrieval configuration parameters.
///
/// Controls the retrieval algorithm's behavior including thresholds,
/// limits, and scoring weights.
#[derive(Debug, Clone)]
pub struct RetrievalConfig {
    /// Maximum number of results to return
    ///
    /// Algorithm will return at most this many token pairs,
    /// sorted by relevance (descending).
    pub top_k: usize,

    /// Minimum relevance score threshold [0, 1]
    ///
    /// Pairs with relevance below this threshold are filtered out.
    pub min_score: f64,

    /// Number of top tokens to consider for pair retrieval
    ///
    /// After vocabulary scoring, select top-N tokens for
    /// co-occurrence pair retrieval. Higher values = more comprehensive
    /// but slower retrieval.
    pub projection_k: usize,

    /// Recency weight [0, 1]
    ///
    /// Weight for recency factor in combined score.
    /// Currently unused (future enhancement).
    pub recency_weight: f64,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            top_k: 50,
            min_score: 0.1,
            projection_k: 100,
            recency_weight: 0.2,
        }
    }
}

/// Project query tokens into eigenspace.
///
/// # Algorithm
///
/// For query tokens q₁, q₂, ..., qₙ:
/// 1. Sum eigenvector contributions: v_query = Σᵢ eigenvectors[qᵢ]
/// 2. Normalize: v_query / ||v_query||
///
/// # Arguments
///
/// * `tokens` - Query token IDs
/// * `eigenvectors` - Matrix eigenvectors (vocab_size × k)
/// * `k` - Number of eigenspace dimensions
///
/// # Returns
///
/// Normalized query projection vector (k-dimensional)
///
/// # Time Complexity
///
/// O(|tokens| × k)
pub fn project_tokens_to_eigenspace(
    tokens: &[usize],
    eigenvectors: &DMatrix<f64>,
    k: usize,
) -> DVector<f64> {
    let mut projection = DVector::zeros(k);

    // Sum eigenvector contributions
    for &token_id in tokens {
        if token_id < eigenvectors.nrows() {
            for j in 0..k {
                projection[j] += eigenvectors[(token_id, j)];
            }
        }
    }

    // Normalize
    let norm = projection.norm();
    if norm > 1e-10 {
        projection /= norm;
    }

    projection
}

/// Fast zero-allocation vocabulary scoring using precomputed row-major unit eigenvectors.
///
/// Produces a dense `Vec<f64>` indexed by `token_id`, avoiding per-token heap
/// allocations, column-major cache misses, and repeated norm computations.
pub fn score_vocabulary_fast(
    query_projection: &DVector<f64>,
    eigen: &crate::matrix::eigen::EigenDecomposition,
    vocab_size: usize,
) -> Vec<f64> {
    let index = eigen.row_major_unit_index();
    let count = vocab_size.min(index.rows);
    let k = query_projection.len().min(index.cols);
    if count == 0 || k == 0 {
        return Vec::new();
    }

    let q_norm = query_projection.norm();
    if q_norm < 1e-10 {
        return vec![0.0; count];
    }
    let eigenvalue_sum: f64 = eigen.eigenvalues.iter().sum();
    let eigenvalue_weight = if eigenvalue_sum > 1e-10 {
        eigen.eigenvalues[0] / eigenvalue_sum
    } else {
        1.0
    };
    let inv_q_norm = 1.0 / q_norm;
    let q_unit: Vec<f64> = query_projection
        .iter()
        .take(k)
        .map(|&v| v * inv_q_norm)
        .collect();

    let mut scores = Vec::with_capacity(count);
    let stride = index.cols;
    for token_id in 0..count {
        let row = &index.unit_rows[token_id * stride..token_id * stride + k];
        let mut dot = 0.0;
        for j in 0..k {
            dot += row[j] * q_unit[j];
        }
        scores.push(dot.clamp(-1.0, 1.0) * eigenvalue_weight);
    }
    scores
}

/// Select top-N tokens from a dense score slice in O(V + N log N) time.
pub fn select_top_tokens_fast(
    scores: &[f64],
    top_n: usize,
    min_similarity: f64,
) -> Vec<TokenScore> {
    if top_n == 0 || scores.is_empty() {
        return Vec::new();
    }
    let mut filtered: Vec<TokenScore> = scores
        .iter()
        .enumerate()
        .filter_map(|(token_id, &score)| {
            (score >= min_similarity).then_some(TokenScore { token_id, score })
        })
        .collect();
    let cmp = |a: &TokenScore, b: &TokenScore| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.token_id.cmp(&b.token_id))
    };
    if filtered.len() > top_n {
        filtered.select_nth_unstable_by(top_n, cmp);
        filtered.truncate(top_n);
    }
    filtered.sort_by(cmp);
    filtered
}

/// Retrieve co-occurrence pairs using O(1) dense score slice lookup.
pub fn retrieve_cooccurrence_pairs_fast(
    top_tokens: &[TokenScore],
    compressed: &CsMat<f64>,
    token_scores: &[f64],
    config: &RetrievalConfig,
) -> Vec<RetrievalResult> {
    let mut pairs = Vec::new();
    let alpha = 0.5;
    let beta = 0.3;

    for token_score in top_tokens {
        let token_a = token_score.token_id;
        let score_a = token_score.score;
        if token_a >= compressed.rows() {
            continue;
        }
        let Some(row) = compressed.outer_view(token_a) else {
            continue;
        };
        for (token_b, &weight) in row.iter() {
            if weight < config.min_score {
                continue;
            }
            let score_b = token_scores.get(token_b).copied().unwrap_or(0.0);
            let semantic_similarity = (score_a + score_b) * 0.5;
            let normalized_cooc = weight / (1.0 + weight);
            let relevance_score = alpha * semantic_similarity + beta * normalized_cooc;
            if relevance_score >= config.min_score {
                pairs.push(RetrievalResult {
                    token_a,
                    token_b,
                    relevance_score,
                    semantic_score: semantic_similarity,
                    cooccurrence_score: normalized_cooc,
                });
            }
        }
    }
    pairs
}

/// Score all vocabulary tokens by semantic similarity to query.
///
/// # Algorithm
///
/// For each token t in vocabulary:
/// 1. Extract token eigenvector: v_t = eigenvectors[t, :]
/// 2. Compute cosine similarity: sim = cos(v_query, v_t)
/// 3. Weight by eigenvalue importance: score = sim × λ₀/(Σ λᵢ)
///
/// # Arguments
///
/// * `query_projection` - Query vector in eigenspace
/// * `eigenvectors` - Matrix eigenvectors
/// * `eigenvalues` - Matrix eigenvalues (for weighting)
/// * `vocab_size` - Total vocabulary size
///
/// # Returns
///
/// Vector of `TokenScore` (token_id, score) pairs
///
/// # Time Complexity
///
/// O(vocab_size × k)
pub fn score_vocabulary_tokens(
    query_projection: &DVector<f64>,
    eigenvectors: &DMatrix<f64>,
    eigenvalues: &DVector<f64>,
    vocab_size: usize,
) -> Vec<TokenScore> {
    let k = query_projection.len();
    let mut scores = Vec::with_capacity(vocab_size);

    // Eigenvalue weighting (emphasize dominant modes)
    let eigenvalue_sum: f64 = eigenvalues.iter().sum();
    let eigenvalue_weight = if eigenvalue_sum > 1e-10 {
        eigenvalues[0] / eigenvalue_sum
    } else {
        1.0
    };

    for token_id in 0..vocab_size {
        if token_id >= eigenvectors.nrows() {
            break;
        }

        // Extract token eigenvector as owned DVector
        let token_projection: DVector<f64> =
            DVector::from_iterator(k, (0..k).map(|j| eigenvectors[(token_id, j)]));

        // Compute cosine similarity
        let similarity = cosine_similarity_dvector(query_projection, &token_projection);

        // Weight by eigenvalue importance
        let weighted_score = similarity * eigenvalue_weight;

        scores.push(TokenScore {
            token_id,
            score: weighted_score,
        });
    }

    scores
}

/// Select top-N tokens above similarity threshold.
///
/// # Arguments
///
/// * `scores` - Token scores from vocabulary scoring
/// * `top_n` - Number of top tokens to select
/// * `min_similarity` - Minimum score threshold
///
/// # Returns
///
/// Top-N scored tokens sorted by score (descending)
///
/// # Time Complexity
///
/// O(vocab × log(vocab)) for sorting
pub fn select_top_tokens(
    scores: &[TokenScore],
    top_n: usize,
    min_similarity: f64,
) -> Vec<TokenScore> {
    let mut filtered: Vec<TokenScore> = scores
        .iter()
        .filter(|ts| ts.score >= min_similarity)
        .cloned()
        .collect();

    // Sort by score descending
    filtered.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Take top-N
    filtered.into_iter().take(top_n).collect()
}

/// Retrieve co-occurrence pairs for top tokens.
///
/// # Algorithm
///
/// For each top-scored token t:
/// 1. Find all (t, u) pairs with M[t, u] > threshold
/// 2. Compute combined semantic score: (score(t) + score(u))/2
/// 3. Compute relevance: α·semantic + β·cooccurrence
///
/// # Arguments
///
/// * `top_tokens` - Top-scored tokens from vocabulary
/// * `compressed` - Compressed sparse matrix (CSR format)
/// * `token_scores` - Score lookup map
/// * `config` - Retrieval configuration
///
/// # Returns
///
/// Vector of `RetrievalResult` pairs
///
/// # Time Complexity
///
/// O(top_n × avg_degree)
pub fn retrieve_cooccurrence_pairs(
    top_tokens: &[TokenScore],
    compressed: &CsMat<f64>,
    token_scores: &std::collections::HashMap<usize, f64>,
    config: &RetrievalConfig,
) -> Vec<RetrievalResult> {
    let mut pairs = Vec::new();

    // Scoring weights
    let alpha = 0.5; // Semantic weight
    let beta = 0.3; // Co-occurrence weight
    let _gamma = config.recency_weight; // Recency (future)

    for token_score in top_tokens {
        let token_a = token_score.token_id;
        let score_a = token_score.score;

        // Get row for this token (if exists)
        if token_a >= compressed.rows() {
            continue;
        }

        let row = compressed.outer_view(token_a).unwrap();

        // Iterate over non-zero co-occurrences
        for (token_b, &weight) in row.iter() {
            if weight < config.min_score {
                continue;
            }

            // Get semantic score for token_b
            let score_b = token_scores.get(&token_b).copied().unwrap_or(0.0);

            // Combined semantic similarity
            let semantic_similarity = (score_a + score_b) / 2.0;

            // Normalize co-occurrence weight to [0, 1] (simple sigmoid)
            let normalized_cooc = weight / (1.0 + weight);

            // Combined relevance score
            let relevance_score = alpha * semantic_similarity + beta * normalized_cooc;

            pairs.push(RetrievalResult {
                token_a,
                token_b,
                relevance_score,
                semantic_score: semantic_similarity,
                cooccurrence_score: normalized_cooc,
            });
        }
    }

    pairs
}

/// Rank pairs by combined score and return top-K.
///
/// # Arguments
///
/// * `pairs` - Retrieved pairs to rank
/// * `config` - Retrieval configuration
///
/// # Returns
///
/// Top-K pairs sorted by relevance (descending)
///
/// # Time Complexity
///
/// O(m log m) where m = number of pairs
pub fn rank_pairs(
    mut pairs: Vec<RetrievalResult>,
    config: &RetrievalConfig,
) -> Vec<RetrievalResult> {
    pairs.retain(|p| p.relevance_score >= config.min_score);
    let cmp = |a: &RetrievalResult, b: &RetrievalResult| {
        b.relevance_score
            .total_cmp(&a.relevance_score)
            .then_with(|| a.token_a.cmp(&b.token_a))
            .then_with(|| a.token_b.cmp(&b.token_b))
    };
    if pairs.len() > config.top_k {
        pairs.select_nth_unstable_by(config.top_k, cmp);
        pairs.truncate(config.top_k);
    }
    pairs.sort_by(cmp);
    pairs
}

/// Compute cosine similarity between two DVector instances.
///
/// # Arguments
///
/// * `a` - First vector
/// * `b` - Second vector
///
/// # Returns
///
/// Cosine similarity in [-1, 1], clamped
///
/// # Time Complexity
///
/// O(k) where k = vector dimension
pub fn cosine_similarity_dvector(a: &DVector<f64>, b: &DVector<f64>) -> f64 {
    if a.len() != b.len() {
        return 0.0;
    }

    let dot = a.dot(b);
    let norm_a = a.norm();
    let norm_b = b.norm();

    if norm_a < 1e-10 || norm_b < 1e-10 {
        0.0
    } else {
        (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};
    use sprs::TriMat;

    fn local_test_graph() -> CsMat<f64> {
        let mut graph = TriMat::new((6, 6));
        for (left, right, weight) in [(0, 1, 4.0), (1, 2, 2.0), (2, 3, 1.0), (4, 5, 8.0)] {
            graph.add_triplet(left, right, weight);
            graph.add_triplet(right, left, weight);
        }
        graph.to_csr()
    }

    #[test]
    fn local_diffusion_follows_reachable_weighted_associations() {
        let graph = local_test_graph();
        let results = diffuse_tokens(
            &graph,
            &[0],
            &GraphDiffusionConfig {
                steps: 4,
                frontier_size: 6,
                top_k: 5,
                ..GraphDiffusionConfig::default()
            },
        );

        assert_eq!(results.first().map(|result| result.token_id), Some(1));
        assert!(results.iter().any(|result| result.token_id == 2));
        assert!(results.iter().all(|result| result.token_id != 0));
        assert!(results
            .iter()
            .all(|result| !matches!(result.token_id, 4 | 5)));
    }

    #[test]
    fn local_diffusion_is_deterministic_and_bounded() {
        let graph = local_test_graph();
        let config = GraphDiffusionConfig {
            steps: 3,
            frontier_size: 3,
            top_k: 2,
            ..GraphDiffusionConfig::default()
        };

        let first = diffuse_tokens(&graph, &[0], &config);
        let second = diffuse_tokens(&graph, &[0], &config);
        assert_eq!(first.len(), 2);
        assert_eq!(
            first
                .iter()
                .map(|result| (result.token_id, result.score.to_bits()))
                .collect::<Vec<_>>(),
            second
                .iter()
                .map(|result| (result.token_id, result.score.to_bits()))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_cosine_similarity_identical_vectors() {
        let a = DVector::from_vec(vec![1.0, 0.0, 0.0]);
        let b = DVector::from_vec(vec![1.0, 0.0, 0.0]);

        let sim = cosine_similarity_dvector(&a, &b);
        assert!(
            (sim - 1.0).abs() < 1e-6,
            "Identical vectors should have similarity 1.0"
        );
    }

    #[test]
    fn test_cosine_similarity_orthogonal_vectors() {
        let a = DVector::from_vec(vec![1.0, 0.0, 0.0]);
        let b = DVector::from_vec(vec![0.0, 1.0, 0.0]);

        let sim = cosine_similarity_dvector(&a, &b);
        assert!(
            sim.abs() < 1e-6,
            "Orthogonal vectors should have similarity 0.0"
        );
    }

    #[test]
    fn test_project_tokens_normalizes() {
        let mut eigenvectors = DMatrix::zeros(10, 3);
        eigenvectors[(0, 0)] = 1.0;
        eigenvectors[(1, 1)] = 1.0;

        let tokens = vec![0, 1];
        let projection = project_tokens_to_eigenspace(&tokens, &eigenvectors, 3);

        // Should be normalized
        let norm = projection.norm();
        assert!((norm - 1.0).abs() < 1e-6, "Projection should be normalized");
    }

    #[test]
    fn test_select_top_tokens_filters_and_limits() {
        let scores = vec![
            TokenScore {
                token_id: 0,
                score: 0.9,
            },
            TokenScore {
                token_id: 1,
                score: 0.5,
            },
            TokenScore {
                token_id: 2,
                score: 0.3,
            },
            TokenScore {
                token_id: 3,
                score: 0.1,
            },
        ];

        let top = select_top_tokens(&scores, 2, 0.4);

        assert_eq!(top.len(), 2, "Should select top 2");
        assert_eq!(top[0].token_id, 0, "Top token should have highest score");
        assert_eq!(top[1].token_id, 1, "Second token should be next highest");
    }

    #[test]
    fn test_rank_pairs_sorts_descending() {
        let pairs = vec![
            RetrievalResult {
                token_a: 0,
                token_b: 1,
                relevance_score: 0.5,
                semantic_score: 0.5,
                cooccurrence_score: 0.5,
            },
            RetrievalResult {
                token_a: 2,
                token_b: 3,
                relevance_score: 0.9,
                semantic_score: 0.9,
                cooccurrence_score: 0.9,
            },
            RetrievalResult {
                token_a: 4,
                token_b: 5,
                relevance_score: 0.3,
                semantic_score: 0.3,
                cooccurrence_score: 0.3,
            },
        ];

        let config = RetrievalConfig {
            top_k: 10,
            min_score: 0.0,
            projection_k: 100,
            recency_weight: 0.0,
        };

        let ranked = rank_pairs(pairs, &config);

        assert_eq!(ranked.len(), 3);
        assert!(
            ranked[0].relevance_score >= ranked[1].relevance_score,
            "Should be sorted descending"
        );
        assert!(
            ranked[1].relevance_score >= ranked[2].relevance_score,
            "Should be sorted descending"
        );
    }

    #[test]
    fn fast_vocabulary_scoring_matches_reference_implementation() {
        let mut eigenvectors = DMatrix::zeros(6, 3);
        eigenvectors[(0, 0)] = 0.8;
        eigenvectors[(0, 1)] = 0.6;
        eigenvectors[(1, 0)] = 0.7;
        eigenvectors[(1, 1)] = 0.2;
        eigenvectors[(1, 2)] = 0.5;
        eigenvectors[(2, 2)] = 1.0;
        // Row 3 intentionally zero-norm
        eigenvectors[(4, 0)] = -0.5;
        eigenvectors[(4, 1)] = 0.5;
        eigenvectors[(5, 0)] = 0.3;
        eigenvectors[(5, 1)] = 0.4;
        eigenvectors[(5, 2)] = -0.2;

        let eigenvalues = DVector::from_vec(vec![5.0, 2.0, 1.0]);
        let eigen = crate::matrix::eigen::EigenDecomposition::new(
            eigenvectors.clone(),
            eigenvalues.clone(),
        )
        .unwrap();
        let query_proj = project_tokens_to_eigenspace(&[0, 1], &eigenvectors, 3);

        let reference = score_vocabulary_tokens(&query_proj, &eigenvectors, &eigenvalues, 6);
        let fast = score_vocabulary_fast(&query_proj, &eigen, 6);

        assert_eq!(reference.len(), fast.len());
        for (ref_score, fast_score) in reference.iter().zip(fast.iter()) {
            assert!(
                (ref_score.score - fast_score).abs() < 1e-12,
                "token {}: ref={} fast={}",
                ref_score.token_id,
                ref_score.score,
                fast_score
            );
        }
    }
}
