use super::*;

fn semantic_token_boosts(
    matrix: &SemanticMatrix,
    query_tokens: &[usize],
    top_k: usize,
) -> HashMap<usize, f64> {
    let config = RetrievalConfig {
        top_k: top_k.max(10) * 8,
        min_score: 0.05,
        projection_k: top_k.max(32),
        recency_weight: 0.0,
    };

    let mut boosts = HashMap::new();
    let related = match matrix.retrieve_related_cached(query_tokens, &config) {
        Ok(results) => results,
        Err(_) => return boosts,
    };

    for pair in related {
        for token_id in [pair.token_a, pair.token_b] {
            if query_tokens.contains(&token_id) {
                continue;
            }

            boosts
                .entry(token_id)
                .and_modify(|score| *score = score.max(pair.relevance_score))
                .or_insert(pair.relevance_score);
        }
    }

    boosts
}

fn local_association_token_boosts(
    matrix: &SemanticMatrix,
    query_tokens: &[usize],
    top_k: usize,
) -> HashMap<usize, f64> {
    let Some(graph) = matrix.compressed_view() else {
        return HashMap::new();
    };
    let config = GraphDiffusionConfig {
        restart_probability: 0.35,
        steps: 4,
        frontier_size: top_k.max(10) * 64,
        top_k: top_k.max(10) * 8,
    };
    diffuse_tokens(graph, query_tokens, &config)
        .into_iter()
        .filter(|token| token.score >= 0.05)
        .map(|token| (token.token_id, token.score))
        .collect()
}

fn retain_signal_token_boosts(
    boosts: &mut HashMap<usize, f64>,
    vocabulary: &HashMap<String, usize>,
) {
    if boosts.is_empty() {
        return;
    }
    let boosted_ids = boosts.keys().copied().collect::<HashSet<_>>();
    let signal_ids = vocabulary
        .iter()
        .filter(|(term, token_id)| {
            boosted_ids.contains(token_id)
                && term.chars().count() >= 3
                && term.chars().any(char::is_alphabetic)
                && !is_low_signal_query_term(term)
        })
        .map(|(_, token_id)| *token_id)
        .collect::<HashSet<_>>();
    boosts.retain(|token_id, _| signal_ids.contains(token_id));
}

fn merge_max_scores(target: &mut HashMap<usize, f64>, source: HashMap<usize, f64>) {
    for (token_id, score) in source {
        target
            .entry(token_id)
            .and_modify(|current| *current = current.max(score))
            .or_insert(score);
    }
}

fn expanded_query_alternatives(
    term: &str,
    context: &HashSet<&str>,
    contextual_semantics: bool,
    expand_sparse_record_categories: bool,
) -> Vec<String> {
    let mut alternatives = lexical_query_alternatives(term);
    if contextual_semantics {
        for related in
            contextual_semantic_alternatives(term, context, expand_sparse_record_categories)
        {
            alternatives.push((*related).to_string());
        }
    }
    alternatives.sort_unstable();
    alternatives.dedup();
    alternatives
}

fn projection_embedding_score(
    primary: Option<&[f32]>,
    subject: Option<&[f32]>,
    embedding: &[f32],
) -> f64 {
    [primary, subject]
        .into_iter()
        .flatten()
        .map(|projection| cosine_similarity_f32(projection, embedding).max(0.0) as f64)
        .fold(0.0, f64::max)
}

fn subject_lexical_repetitions(full_terms: usize, subject_terms: usize) -> usize {
    if subject_terms > 0 && subject_terms <= full_terms / 2 {
        2
    } else {
        0
    }
}

fn protect_direct_prefix(
    rankings: &mut Vec<(String, DocId, f64, usize)>,
    semantic_only_doc_ids: &HashSet<DocId>,
    prefix_len: usize,
) {
    if prefix_len == 0 || semantic_only_doc_ids.is_empty() {
        return;
    }

    let protected_ids = rankings
        .iter()
        .filter(|(_, doc_id, _, _)| !semantic_only_doc_ids.contains(doc_id))
        .take(prefix_len)
        .map(|(_, doc_id, _, _)| *doc_id)
        .collect::<HashSet<_>>();
    if protected_ids.is_empty() {
        return;
    }

    let mut protected = Vec::with_capacity(protected_ids.len());
    let mut remaining = Vec::with_capacity(rankings.len() - protected_ids.len());
    for ranking in std::mem::take(rankings) {
        if protected_ids.contains(&ranking.1) {
            protected.push(ranking);
        } else {
            remaining.push(ranking);
        }
    }
    protected.extend(remaining);
    for index in 1..protected.len() {
        protected[index].2 = protected[index].2.min(protected[index - 1].2);
    }
    *rankings = protected;
}

impl MementoManager {
    /// Release lazily derived matrix lookup caches (rebuilt on demand) to reduce idle RAM.
    pub async fn clear_transient_caches(&self) -> usize {
        let state = self.state.read().await;
        state.matrix.clear_transient_caches()
    }

    /// Compute top eigenvector + sparse-diffusion semantic neighbor terms for a query.
    /// Runs in < 1ms via precomputed row-major eigenvectors and feeds directly into
    /// hybrid full-text vault search to rescue paraphrases and conceptual queries.
    pub async fn semantic_expansion_terms(
        &self,
        query: &str,
        max_terms: usize,
    ) -> Vec<(String, f64)> {
        if max_terms == 0 {
            return Vec::new();
        }
        let state = self.state.read().await;
        if state.matrix.non_zero_count() == 0 {
            return Vec::new();
        }
        let mut query_terms = tokenize_folded_text(query)
            .into_iter()
            .filter(|t| t.len() >= 2 && !is_low_signal_query_term(t))
            .collect::<Vec<_>>();
        query_terms.extend(
            tokenize_text(query)
                .into_iter()
                .filter(|t| t.len() >= 2 && !is_low_signal_query_term(t)),
        );
        query_terms.sort_unstable();
        query_terms.dedup();
        let mut query_tokens: Vec<usize> = query_terms
            .iter()
            .filter_map(|t| state.vocabulary.get(t).copied())
            .collect();
        query_tokens.sort_unstable();
        query_tokens.dedup();
        if query_tokens.is_empty() {
            return Vec::new();
        }

        let neighbors = state
            .matrix
            .expand_neighbors_cached(&query_tokens, max_terms.saturating_mul(2).max(16));
        if neighbors.is_empty() {
            return Vec::new();
        }
        let neighbor_scores: HashMap<usize, f64> = neighbors
            .into_iter()
            .map(|ts| (ts.token_id, ts.score))
            .collect();
        let query_set: HashSet<&str> = query_terms.iter().map(String::as_str).collect();
        let mut expanded = Vec::new();
        for (term, token_id) in &state.vocabulary {
            let Some(&score) = neighbor_scores.get(token_id) else {
                continue;
            };
            if term.chars().count() < 3
                || !term.chars().any(char::is_alphabetic)
                || is_low_signal_query_term(term)
                || query_set.contains(term.as_str())
            {
                continue;
            }
            expanded.push((term.clone(), score));
        }
        expanded.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        expanded.truncate(max_terms);
        expanded
    }

    pub async fn query(&self, req: &QueryRequest) -> Result<QueryResponse> {
        let state = self.state.read().await;
        let query_mode = detect_query_mode(&req.query);
        let recall_intent = has_recall_intent(&req.query);
        let recommendation_intent = has_recommendation_intent(&req.query);
        let aggregation_intent = has_aggregation_reasoning_intent(&req.query);
        let collection_intent = has_collection_retrieval_intent(&req.query);
        let structured_intent = has_structured_reasoning_intent(&req.query);
        let expand_sparse_record_categories = state.document_graph.has_sequence_edges();
        let contextual_semantics =
            recommendation_intent || aggregation_intent || !structured_intent;
        let reference_date = match req.reference_date.as_deref() {
            Some(value) => Some(parse_reference_date(value).ok_or_else(|| {
                anyhow::anyhow!("reference_date must be a valid YYYY-MM-DD calendar date")
            })?),
            None => None,
        }
        .unwrap_or_else(current_date_constraint);
        let query_date = parse_date_constraint_at(&req.query, reference_date);
        let has_explicit_date = query_date.is_some();
        let mut ranking_query_terms = tokenize_folded_text(&req.query)
            .into_iter()
            .filter(|term| term.len() >= 2 && !is_low_signal_query_term(term))
            .collect::<Vec<_>>();
        ranking_query_terms.sort_unstable();
        ranking_query_terms.dedup();
        // Semantic gates need the full utterance, including words such as
        // `suggest` that are intentionally excluded from ranking. Otherwise an
        // open-ended recommendation can be mistaken for a historical category
        // lookup and expand `activities` into every hobby in the corpus.
        let semantic_context_terms = tokenize_folded_text(&req.query);
        let ranking_term_context = semantic_context_terms
            .iter()
            .map(String::as_str)
            .collect::<HashSet<_>>();

        // Preserve the complete utterance as the primary corpus-local view.
        // A second subject-only view is activated for recommendation queries,
        // where conversational scaffolding can otherwise swamp the topic.
        let mut signal_token_terms = Vec::new();
        for term in &ranking_query_terms {
            if structured_intent {
                signal_token_terms.extend(lexical_query_alternatives(term));
            } else {
                signal_token_terms.extend(semantic_query_alternatives(term));
            }
            if contextual_semantics {
                signal_token_terms.extend(
                    contextual_semantic_alternatives(
                        term,
                        &ranking_term_context,
                        expand_sparse_record_categories,
                    )
                    .iter()
                    .map(|related| (*related).to_string()),
                );
            }
        }
        signal_token_terms.sort_unstable();
        signal_token_terms.dedup();

        let mut query_token_terms = tokenize_text(&req.query);
        query_token_terms.extend(tokenize_folded_text(&req.query));
        query_token_terms.extend(signal_token_terms.iter().cloned());
        query_token_terms.sort_unstable();
        query_token_terms.dedup();

        let mut subject_query_terms = if recommendation_intent {
            query_signal_terms(&req.query)
        } else {
            Vec::new()
        };
        subject_query_terms.sort_unstable();
        subject_query_terms.dedup();
        let subject_terms = subject_query_terms
            .iter()
            .map(String::as_str)
            .collect::<HashSet<_>>();
        let mut subject_token_terms = tokenize_text(&req.query)
            .into_iter()
            .filter(|term| subject_terms.contains(ascii_fold(term).as_str()))
            .collect::<Vec<_>>();
        for term in &subject_query_terms {
            subject_token_terms.extend(expanded_query_alternatives(
                term,
                &ranking_term_context,
                contextual_semantics,
                expand_sparse_record_categories,
            ));
        }
        subject_token_terms.sort_unstable();
        subject_token_terms.dedup();

        let mut query_tokens: Vec<usize> = query_token_terms
            .into_iter()
            .filter_map(|token| state.vocabulary.get(&token).copied())
            .collect();
        query_tokens.sort_unstable();
        query_tokens.dedup();
        let mut signal_query_tokens = signal_token_terms
            .into_iter()
            .filter_map(|token| state.vocabulary.get(&token).copied())
            .collect::<Vec<_>>();
        signal_query_tokens.sort_unstable();
        signal_query_tokens.dedup();
        let mut subject_query_tokens = if recommendation_intent {
            subject_token_terms
                .into_iter()
                .filter_map(|token| state.vocabulary.get(&token).copied())
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        subject_query_tokens.sort_unstable();
        subject_query_tokens.dedup();

        if query_tokens.is_empty() && ranking_query_terms.is_empty() {
            return Ok(QueryResponse {
                answer: "I could not match this query to any learned memory yet.".to_string(),
                results: Vec::new(),
                confidence: 0.0,
                query_tokens: 0,
                key_concepts: Vec::new(),
            });
        }

        let matrix_confidence = if query_tokens.is_empty() {
            0.0
        } else {
            compute_query_confidence_cached(&state.matrix, &query_tokens).unwrap_or(0.0)
        };
        let expansion_allowed =
            !query_tokens.is_empty() && !has_explicit_date && !structured_intent;
        let mut semantic_boosts = if !expansion_allowed {
            HashMap::new()
        } else {
            semantic_token_boosts(&state.matrix, &query_tokens, req.top_k)
        };
        if expansion_allowed && !subject_query_tokens.is_empty() {
            merge_max_scores(
                &mut semantic_boosts,
                semantic_token_boosts(&state.matrix, &subject_query_tokens, req.top_k),
            );
        }
        // Global spectral projection is intentionally disabled for structured
        // operators. A local restart diffusion is narrower: aggregation
        // queries may use it to bridge a category to concrete corpus terms,
        // while ranking still treats added documents as a recall-only lane
        // behind direct lexical evidence. Recommendation ablation showed no
        // ranking benefit, so it does not pay this extra query cost.
        if !has_explicit_date && (aggregation_intent || (collection_intent && !structured_intent)) {
            let mut local_boosts = local_association_token_boosts(
                &state.matrix,
                if !subject_query_tokens.is_empty() {
                    &subject_query_tokens
                } else if !signal_query_tokens.is_empty() {
                    &signal_query_tokens
                } else {
                    &query_tokens
                },
                req.top_k,
            );
            retain_signal_token_boosts(&mut local_boosts, &state.vocabulary);
            merge_max_scores(&mut semantic_boosts, local_boosts);
        }
        let documents = state
            .documents
            .iter()
            .map(|document| (document.doc_id, document))
            .collect::<HashMap<_, _>>();
        let query_projection = state.matrix.cached_eigen().map(|eigen| {
            let dims = eigen.eigenvectors.ncols();
            project_tokens_to_eigenspace(&query_tokens, &eigen.eigenvectors, dims)
                .iter()
                .map(|&v| v as f32)
                .collect::<Vec<_>>()
        });
        let subject_query_projection = if subject_query_tokens.is_empty() {
            None
        } else {
            state.matrix.cached_eigen().map(|eigen| {
                let dims = eigen.eigenvectors.ncols();
                project_tokens_to_eigenspace(&subject_query_tokens, &eigen.eigenvectors, dims)
                    .iter()
                    .map(|&v| v as f32)
                    .collect::<Vec<_>>()
            })
        };
        let metadata_term_weights = state
            .lexical_index
            .metadata_term_weights(&ranking_query_terms);
        let mut lexical_query_groups = ranking_query_terms
            .iter()
            .filter_map(|term| {
                let mut token_ids = expanded_query_alternatives(
                    term,
                    &ranking_term_context,
                    contextual_semantics,
                    expand_sparse_record_categories,
                )
                .into_iter()
                .filter_map(|alternative| state.vocabulary.get(&alternative).copied())
                .collect::<Vec<_>>();
                token_ids.sort_unstable();
                token_ids.dedup();
                (!token_ids.is_empty()).then_some(token_ids)
            })
            .collect::<Vec<_>>();
        if recommendation_intent {
            // When scaffolding outnumbers subject terms by at least 2:1, the
            // subject gets an explicit 3x lexical weight. Less noisy requests
            // keep their established ranking; this avoids over-amplifying
            // literal phone/battery terms in an otherwise focused question.
            for _ in
                0..subject_lexical_repetitions(ranking_query_terms.len(), subject_query_terms.len())
            {
                lexical_query_groups.extend(subject_query_terms.iter().filter_map(|term| {
                    let mut token_ids = expanded_query_alternatives(
                        term,
                        &ranking_term_context,
                        contextual_semantics,
                        expand_sparse_record_categories,
                    )
                    .into_iter()
                    .filter_map(|alternative| state.vocabulary.get(&alternative).copied())
                    .collect::<Vec<_>>();
                    token_ids.sort_unstable();
                    token_ids.dedup();
                    (!token_ids.is_empty()).then_some(token_ids)
                }));
            }
        }
        let max_document_ordinal = state.lexical_index.latest_recency_ordinal();
        // The postings stage already combines BM25, IDF coverage, metadata and
        // semantic expansion. A bounded rerank pool keeps expensive structural
        // features proportional to the request rather than the vault size.
        let candidate_limit = req.top_k.max(10) * 32;
        let literal_candidates = if state.document_graph.has_sequence_edges() {
            let mut literal_query_terms = tokenize_folded_text(&req.query)
                .into_iter()
                .filter(|term| term.len() >= 2)
                .collect::<Vec<_>>();
            literal_query_terms.sort_unstable();
            literal_query_terms.dedup();
            let literal_query_groups = literal_query_terms
                .iter()
                .filter_map(|term| {
                    state
                        .vocabulary
                        .get(term)
                        .copied()
                        .map(|token_id| vec![token_id])
                })
                .collect::<Vec<_>>();
            state.lexical_index.candidates(
                &literal_query_groups,
                &[],
                &HashMap::new(),
                candidate_limit,
            )
        } else {
            Vec::new()
        };
        let literal_document_ranking =
            lexical_document_order(&literal_candidates, &state.lexical_index);
        let passage_ranking = state.document_graph.passage_ranking(
            &req.query,
            &ranking_query_terms,
            req.top_k.max(10) * 2,
        );
        let passage_document_ranking = passage_ranking
            .iter()
            .map(|(doc_id, _)| *doc_id)
            .collect::<Vec<_>>();
        let passage_scores = passage_ranking.into_iter().collect::<HashMap<_, _>>();
        let mut candidate_chunks = state.lexical_index.candidates(
            &lexical_query_groups,
            &ranking_query_terms,
            &semantic_boosts,
            candidate_limit,
        );
        merge_literal_candidates(&mut candidate_chunks, &literal_candidates);
        state.lexical_index.apply_passage_scores(
            &mut candidate_chunks,
            &passage_scores,
            req.top_k.max(10) * 2,
        );
        if state.document_graph.edge_count() > 0 {
            let mut seed_scores = HashMap::<DocId, f64>::new();
            for candidate in candidate_chunks.iter().take(64) {
                // Semantic expansion adds recall candidates but must not change
                // the graph walk that reranks direct lexical evidence.
                if candidate.semantic_only {
                    continue;
                }
                let Some(doc_id) = state
                    .lexical_index
                    .document_id_for_chunk(candidate.chunk_idx)
                else {
                    continue;
                };
                let score = (candidate.lexical_score * 0.75)
                    + (candidate.semantic_score * 0.15)
                    + (candidate.query_coverage * 0.10);
                seed_scores
                    .entry(doc_id)
                    .and_modify(|current| *current = current.max(score))
                    .or_insert(score);
            }
            let seeds = seed_scores.into_iter().collect::<Vec<_>>();
            let graph_scores = state.document_graph.spread(&seeds, req.top_k.max(10) * 4);
            state.lexical_index.apply_graph_scores(
                &mut candidate_chunks,
                &graph_scores,
                req.top_k.max(10) * 2,
            );
        }
        let semantic_only_doc_ids = candidate_chunks
            .iter()
            .filter(|candidate| candidate.semantic_only)
            .filter_map(|candidate| {
                state
                    .lexical_index
                    .document_id_for_chunk(candidate.chunk_idx)
            })
            .collect::<HashSet<_>>();

        let mut chunk_rankings: Vec<ChunkRanking> = candidate_chunks
            .into_iter()
            .filter_map(|candidate| {
                let i = candidate.chunk_idx;
                let lexical_score = candidate.lexical_score;
                let semantic_score = candidate.semantic_score;
                let graph_score = candidate.graph_score;
                let passage_score = candidate.passage_score;
                let chunk = &state.chunks[i];
                let metadata_score = metadata_overlap_score(
                    &ranking_query_terms,
                    chunk,
                    &documents,
                    &metadata_term_weights,
                );
                let metadata_bonus =
                    metadata_exact_match_bonus(&ranking_query_terms, chunk, &documents);
                let exactness_score = metadata_exactness_score(&req.query, chunk, &documents);
                let entity_score = entity_lookup_score(&req.query, chunk, &documents);
                let query_coverage_score = candidate.query_coverage;
                let compactness_score = source_compactness_score(
                    state.lexical_index.source_chunk_count(&chunk.source_path),
                );
                let embedding_score = state
                    .chunk_embeddings
                    .get(&chunk.chunk_id)
                    .map(|embedding| {
                        projection_embedding_score(
                            query_projection.as_deref(),
                            subject_query_projection.as_deref(),
                            embedding,
                        )
                    })
                    .unwrap_or(0.0);
                let score = match query_mode {
                    QueryMode::DocumentLookup => {
                        (lexical_score * 0.22)
                            + (metadata_score * 0.16)
                            + (exactness_score * 0.18)
                            + (entity_score * 0.24)
                            + (query_coverage_score * 0.05)
                            + (semantic_score * 0.05)
                            + (embedding_score * 0.05)
                            + (compactness_score * 0.03)
                            + (graph_score * 0.06)
                            + metadata_bonus
                    }
                    QueryMode::EpisodicRecall => {
                        (lexical_score * 0.40)
                            + (semantic_score * 0.15)
                            + (metadata_score * 0.15)
                            + (exactness_score * 0.10)
                            + (embedding_score * 0.10)
                            + (query_coverage_score * 0.08)
                            + (compactness_score * 0.05)
                            + (graph_score * 0.06)
                            + metadata_bonus
                    }
                    QueryMode::ConceptSearch => {
                        (lexical_score * 0.34)
                            + (semantic_score * 0.18)
                            + (metadata_score * 0.15)
                            + (exactness_score * 0.08)
                            + (embedding_score * 0.14)
                            + (query_coverage_score * 0.08)
                            + (compactness_score * 0.07)
                            + (graph_score * 0.06)
                            + metadata_bonus
                    }
                };

                if score > 0.0 || metadata_score > 0.0 || passage_score > 0.0 {
                    Some(ChunkRanking {
                        idx: i,
                        doc_id: chunk.doc_id,
                        source_path: chunk.source_path.clone(),
                        score: score.min(1.0),
                        metadata_score,
                        metadata_bonus,
                        exactness_score,
                        entity_score,
                        query_coverage_score,
                        graph_score,
                    })
                } else {
                    None
                }
            })
            .collect();

        chunk_rankings.sort_by(|a, b| {
            b.score.total_cmp(&a.score).then_with(|| {
                a.source_path.cmp(&b.source_path).then_with(|| {
                    state.chunks[a.idx]
                        .chunk_index
                        .cmp(&state.chunks[b.idx].chunk_index)
                })
            })
        });

        let mut by_document = BTreeMap::<String, Vec<ChunkRanking>>::new();
        for ranking in chunk_rankings {
            by_document
                .entry(ranking.source_path.clone())
                .or_default()
                .push(ranking);
        }

        let mut document_rankings: Vec<(String, DocId, f64, usize)> = by_document
            .iter_mut()
            .map(|(source_path, rankings)| {
                rankings.sort_by(|a, b| {
                    b.score.total_cmp(&a.score).then_with(|| {
                        state.chunks[a.idx]
                            .chunk_index
                            .cmp(&state.chunks[b.idx].chunk_index)
                    })
                });
                let best = rankings.first().map(|ranking| ranking.score).unwrap_or(0.0);
                let second = rankings.get(1).map(|ranking| ranking.score).unwrap_or(0.0);
                let metadata = rankings
                    .iter()
                    .map(|ranking| ranking.metadata_score)
                    .fold(0.0, f64::max);
                let exact_bonus = rankings
                    .iter()
                    .map(|ranking| ranking.metadata_bonus)
                    .fold(0.0, f64::max);
                let exactness = rankings
                    .iter()
                    .map(|ranking| ranking.exactness_score)
                    .fold(0.0, f64::max);
                let entity = rankings
                    .iter()
                    .map(|ranking| ranking.entity_score)
                    .fold(0.0, f64::max);
                let query_coverage = rankings
                    .iter()
                    .map(|ranking| ranking.query_coverage_score)
                    .fold(0.0, f64::max);
                let graph = rankings
                    .iter()
                    .map(|ranking| ranking.graph_score)
                    .fold(0.0, f64::max);
                let doc_id = rankings.first().map(|ranking| ranking.doc_id).unwrap_or(0);
                let best_chunk = rankings.first().map(|ranking| &state.chunks[ranking.idx]);
                let temporal = best_chunk
                    .map(|chunk| temporal_match_score(query_date, chunk, &documents))
                    .unwrap_or(0.0);
                let temporal_identity = if has_explicit_date {
                    temporal_identity_score(temporal, metadata, exactness, entity)
                } else {
                    0.0
                };
                let episodic = best_chunk
                    .map(|chunk| episodic_memory_score(chunk, &documents))
                    .unwrap_or(0.0);
                let session_note = best_chunk
                    .map(|chunk| session_note_score(chunk, &documents))
                    .unwrap_or(0.0);
                let aggregate = best_chunk
                    .map(|chunk| aggregate_memory_score(chunk, &documents))
                    .unwrap_or(0.0);
                let memory_class = best_chunk
                    .map(|chunk| classify_memory(chunk, &documents, &state.classification_rules))
                    .unwrap_or(MemoryClass::Other);
                let evergreen = best_chunk
                    .map(|chunk| evergreen_memory_score(chunk, &documents))
                    .unwrap_or(0.0);
                let document_scores = state.lexical_index.document_scores(
                    doc_id,
                    &lexical_query_groups,
                    &ranking_query_terms,
                );
                let lexical_document = document_scores.lexical_score;
                let document_query_coverage = document_scores.coverage_score;
                let specificity_bonus = document_scores.specificity_bonus;
                let score = match query_mode {
                    QueryMode::DocumentLookup => {
                        (best * 0.35)
                            + (second * 0.05)
                            + (metadata * 0.10)
                            + (exact_bonus * 0.08)
                            + (exactness * 0.18)
                            + (entity * 0.24)
                            + (lexical_document * 0.12)
                            + (document_query_coverage * 0.08)
                            + (graph * 0.10)
                            + specificity_bonus
                    }
                    QueryMode::EpisodicRecall => {
                        (best * 0.50)
                            + (second * 0.1)
                            + (metadata * 0.1)
                            + (exact_bonus * 0.08)
                            + (exactness * 0.12)
                            + (query_coverage * 0.05)
                            + (lexical_document * 0.15)
                            + (document_query_coverage * 0.10)
                            + (graph * 0.10)
                            + specificity_bonus
                    }
                    QueryMode::ConceptSearch => {
                        (best * 0.45)
                            + (second * 0.1)
                            + (metadata * 0.1)
                            + (exact_bonus * 0.08)
                            + (exactness * 0.10)
                            + (entity * 0.07)
                            + (query_coverage * 0.05)
                            + (lexical_document * 0.15)
                            + (document_query_coverage * 0.06)
                            + (graph * 0.10)
                            + specificity_bonus
                    }
                };
                let embedding = state
                    .document_embeddings
                    .get(&doc_id)
                    .map(|doc_embedding| {
                        projection_embedding_score(
                            query_projection.as_deref(),
                            subject_query_projection.as_deref(),
                            doc_embedding,
                        )
                    })
                    .unwrap_or(0.0);
                let recall_bias = if recall_intent {
                    (episodic * 0.14) + (session_note * 0.12)
                        - (aggregate * 0.12)
                        - (evergreen * 0.10)
                } else {
                    0.0
                };
                let class_bias =
                    memory_class_score(&ranking_query_terms, recall_intent, memory_class);
                let freshness_bias = best_chunk
                    .map(|chunk| {
                        contextual_freshness_score(
                            query_mode,
                            lexical_document,
                            document_query_coverage,
                            chunk,
                            &documents,
                            max_document_ordinal,
                        )
                    })
                    .unwrap_or(0.0);
                let mode_bias = match query_mode {
                    QueryMode::DocumentLookup => {
                        (embedding * 0.06)
                            + (temporal * if has_explicit_date { 0.40 } else { 0.02 })
                            + temporal_identity
                            + class_bias.max(0.0)
                            + freshness_bias
                    }
                    QueryMode::EpisodicRecall => {
                        (embedding * 0.15)
                            + (temporal * if has_explicit_date { 0.40 } else { 0.12 })
                            + temporal_identity
                            + recall_bias
                            + class_bias
                            + freshness_bias
                    }
                    QueryMode::ConceptSearch => {
                        (embedding * 0.18)
                            + (temporal * if has_explicit_date { 0.40 } else { 0.05 })
                            + temporal_identity
                            + class_bias
                            + freshness_bias
                    }
                };
                let score = score + mode_bias;
                let best_idx = rankings.first().map(|ranking| ranking.idx).unwrap_or(0);
                (source_path.clone(), doc_id, score, best_idx)
            })
            .collect();
        document_rankings.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        if query_mode != QueryMode::DocumentLookup && state.document_graph.has_sequence_edges() {
            fuse_literal_ranking(&mut document_rankings, &literal_document_ranking);
        }
        // Hybrid recall gets a bounded lane after the high-precision lexical
        // prefix. This lets semantic-only documents enter the result page
        // without allowing an order-insensitive signal to rewrite the top
        // lexical evidence.
        protect_direct_prefix(&mut document_rankings, &semantic_only_doc_ids, 3);
        if query_mode != QueryMode::DocumentLookup && state.document_graph.has_sequence_edges() {
            const SEQUENCE_PRECISION_PREFIX: usize = 10;
            const SEQUENCE_CONTEXT_LIMIT: usize = 12;
            let sequence_seeds = document_rankings
                .iter()
                .take(SEQUENCE_PRECISION_PREFIX)
                .map(|(_, doc_id, _, _)| *doc_id)
                .collect::<Vec<_>>();
            let sequence_context = state
                .document_graph
                .sequence_context(&sequence_seeds, SEQUENCE_CONTEXT_LIMIT);
            promote_sequence_context(
                &mut document_rankings,
                &sequence_context,
                SEQUENCE_PRECISION_PREFIX,
            );
        }

        if state.document_graph.has_sequence_edges() {
            // A high-ranking question turn is often only the lexical half of
            // the evidence: its direct reply contains the answer. Keep the
            // first four precision results intact, then give replies to the
            // first five seeds a small deterministic lane. This bridge also
            // applies when a short factual question resembles a document
            // lookup: an atomic transcript reply is still the evidence rather
            // than a path-level navigation result.
            const RESPONSE_PRECISION_PREFIX: usize = 4;
            const RESPONSE_SEED_LIMIT: usize = 5;
            const RESPONSE_CONTEXT_LIMIT: usize = 5;
            let response_seeds = document_rankings
                .iter()
                .take(RESPONSE_SEED_LIMIT)
                .map(|(_, doc_id, _, _)| *doc_id)
                .collect::<Vec<_>>();
            let response_context = state
                .document_graph
                .question_responses(&response_seeds, RESPONSE_CONTEXT_LIMIT);
            promote_sequence_context(
                &mut document_rankings,
                &response_context,
                RESPONSE_PRECISION_PREFIX,
            );
            fuse_contextual_passage_ranking(&mut document_rankings, &passage_document_ranking);
        }

        if asks_for_current_decision(&req.query) && !has_explicit_date {
            prefer_current_decisions(&mut document_rankings, &documents);
        }

        let top_query_coverage = document_rankings
            .first()
            .map(|(_, doc_id, _, _)| {
                state
                    .lexical_index
                    .document_scores(*doc_id, &lexical_query_groups, &ranking_query_terms)
                    .coverage_score
            })
            .unwrap_or(0.0);
        let confidence = retrieval_confidence_score(
            document_rankings.first().map(|ranking| ranking.2),
            document_rankings.get(1).map(|ranking| ranking.2),
            top_query_coverage,
            matrix_confidence,
        );

        let result_bundles = build_result_bundles(
            &document_rankings,
            &by_document,
            &state.chunks,
            &state.lexical_index,
            req.top_k,
        );

        let results: Vec<QueryResult> = result_bundles
            .iter()
            .filter_map(|bundle| {
                let first_idx = *bundle.chunk_indices.first()?;
                let first_chunk = &state.chunks[first_idx];
                Some(QueryResult {
                    content: bundle_content(bundle, &state.chunks, &documents),
                    score: bundle.score.clamp(0.0, 1.0),
                    source_path: bundle.source_path.clone(),
                    chunk_index: first_chunk.chunk_index,
                })
            })
            .collect();

        let evidence = build_evidence(&results);
        let generator = Generator::new();
        let (answer, key_concepts) = if evidence.is_empty() {
            (
                "No relevant memories were found for this query.".to_string(),
                Vec::new(),
            )
        } else {
            match generator.generate_with_semantics(
                &req.query,
                &query_tokens,
                &evidence,
                &state.matrix,
                confidence,
            ) {
                Ok(generated) => (generated.text, generated.concepts),
                Err(_) => (generator.generate_answer(&evidence, confidence), Vec::new()),
            }
        };

        Ok(QueryResponse {
            answer,
            results,
            confidence,
            query_tokens: query_tokens.len(),
            key_concepts,
        })
    }
}

fn asks_for_current_decision(query: &str) -> bool {
    let query = query.to_lowercase();
    let words: HashSet<_> = query.split(|ch: char| !ch.is_alphanumeric()).collect();
    let current = ["current", "vigente", "atual", "valid", "válida", "válido"]
        .iter()
        .any(|word| words.contains(word))
        || query.contains("in force")
        || query.contains("em vigor");
    let historical = [
        "previous",
        "former",
        "historical",
        "anterior",
        "substituída",
        "revogada",
    ]
    .iter()
    .any(|word| words.contains(word));
    current && !historical
}

fn decision_revision(text: &str) -> Option<(&str, bool)> {
    let mut lines = text.lines();
    if lines.next()?.trim() != "---" {
        return None;
    }
    let mut id = None;
    let mut active = None;
    for line in lines.take(64) {
        if line.trim() == "---" {
            return Some((id?, active?));
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim().trim_matches(['"', '\'']);
        match key.trim() {
            "decision-id" | "decision_id" if !value.is_empty() => id = Some(value),
            "status" => {
                active = match value.to_lowercase().as_str() {
                    "current" | "active" | "vigente" => Some(true),
                    "superseded" | "replaced" | "substituída" | "substituído" | "revogada" => {
                        Some(false)
                    }
                    _ => None,
                }
            }
            _ => {}
        }
    }
    None
}

fn prefer_current_decisions(
    ranked: &mut Vec<(String, DocId, f64, usize)>,
    documents: &HashMap<DocId, &StoredDocument>,
) {
    let revision = |id| {
        documents
            .get(&id)
            .and_then(|document| decision_revision(&document.canonical_text))
    };
    let active: HashMap<_, _> = ranked
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(index, row)| {
            revision(row.1)
                .filter(|(_, current)| *current)
                .map(|(id, _)| (id, index))
        })
        .collect();
    let mut promoted = HashSet::new();
    let mut skipped = HashSet::new();
    let mut ordered = Vec::with_capacity(ranked.len());
    for (index, row) in ranked.iter().enumerate() {
        if skipped.contains(&index) {
            continue;
        }
        if let Some((id, false)) = revision(row.1) {
            if let Some(&replacement) = active.get(id) {
                if index < replacement && promoted.insert(id) {
                    ordered.push(ranked[replacement].clone());
                    skipped.insert(replacement);
                }
                continue;
            }
        }
        ordered.push(row.clone());
    }
    *ranked = ordered;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_decision_requires_requested_present_and_explicit_revision_metadata() {
        assert!(asks_for_current_decision("qual decisão vigente?"));
        assert!(!asks_for_current_decision(
            "what was the previous current decision?"
        ));
        assert_eq!(
            decision_revision("---\ndecision-id: alpha\nstatus: superseded\n---\nold"),
            Some(("alpha", false))
        );
        assert_eq!(decision_revision("status: active"), None);
        let old = StoredDocument {
            doc_id: 1,
            source_path: "old".into(),
            canonical_text: "---\ndecision-id: alpha\nstatus: superseded\n---\nold".into(),
            title: None,
        };
        let new = StoredDocument {
            doc_id: 2,
            source_path: "new".into(),
            canonical_text: "---\ndecision-id: alpha\nstatus: current\n---\nnew".into(),
            title: None,
        };
        let mut ranked = vec![("old".into(), 1, 0.9, 0), ("new".into(), 2, 0.8, 1)];
        prefer_current_decisions(&mut ranked, &HashMap::from([(1, &old), (2, &new)]));
        assert_eq!(ranked[0].0, "new");
        assert_eq!(ranked.len(), 1);
    }

    #[test]
    fn subject_projection_can_improve_without_lowering_primary_similarity() {
        let primary = vec![0.0_f32, 1.0];
        let subject = vec![1.0_f32, 0.0];
        let embedding = vec![1.0_f32, 0.0];

        assert_eq!(
            projection_embedding_score(Some(&primary), Some(&subject), &embedding),
            1.0
        );
        assert_eq!(
            projection_embedding_score(Some(&primary), None, &embedding),
            0.0
        );
    }

    #[test]
    fn semantic_views_merge_by_max_score() {
        let mut scores = HashMap::from([(1, 0.7), (2, 0.4)]);
        merge_max_scores(&mut scores, HashMap::from([(1, 0.5), (2, 0.8), (3, 0.6)]));

        assert_eq!(scores, HashMap::from([(1, 0.7), (2, 0.8), (3, 0.6)]));
    }

    #[test]
    fn lexical_subject_weight_requires_scaffolding_to_dominate() {
        assert_eq!(subject_lexical_repetitions(8, 1), 2);
        assert_eq!(subject_lexical_repetitions(5, 3), 0);
        assert_eq!(subject_lexical_repetitions(8, 0), 0);
    }

    #[test]
    fn contextual_alternatives_remain_one_disjunctive_query_group() {
        let context = HashSet::from(["accessories", "photography", "setup"]);
        let alternatives = expanded_query_alternatives("photography", &context, true, true);

        assert!(alternatives.contains(&"photography".to_string()));
        assert!(alternatives.contains(&"camera".to_string()));
        assert!(alternatives.contains(&"cameras".to_string()));
        assert_eq!(
            expanded_query_alternatives("photography", &context, false, true),
            lexical_query_alternatives("photography")
        );
    }

    #[test]
    fn semantic_documents_start_after_the_protected_direct_prefix() {
        let mut rankings = vec![
            ("semantic-a".to_string(), 10, 0.99, 0),
            ("direct-a".to_string(), 1, 0.90, 0),
            ("semantic-b".to_string(), 11, 0.89, 0),
            ("direct-b".to_string(), 2, 0.80, 0),
            ("direct-c".to_string(), 3, 0.70, 0),
            ("direct-d".to_string(), 4, 0.60, 0),
        ];
        let semantic = HashSet::from([10, 11]);

        protect_direct_prefix(&mut rankings, &semantic, 3);

        assert_eq!(
            rankings
                .iter()
                .map(|(_, doc_id, _, _)| *doc_id)
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 10, 11, 4]
        );
        assert!(rankings.windows(2).all(|pair| pair[0].2 >= pair[1].2));
    }
}
