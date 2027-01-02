use super::hybrid::{self, Hybrid};
use crate::manager::{MementoManager, QueryRequest, QueryResponse};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub(crate) async fn execute_hybrid_query(
    mgr: &Arc<MementoManager>,
    hybrid: Option<&Hybrid>,
    req: &QueryRequest,
) -> Result<QueryResponse, (StatusCode, String)> {
    let Some(layer) = hybrid.filter(|_| req.query.chars().count() <= 2_000) else {
        return mgr
            .query(req)
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
    };
    let limit = req.top_k;
    // Extract sub-millisecond eigenvector semantic neighbor terms first so they
    // boost the full-text FTS5 vault query for conceptual/paraphrase recall!
    let semantic_terms = mgr.semantic_expansion_terms(&req.query, 16).await;
    let (semantic, lexical) = tokio::join!(
        mgr.query(req),
        layer.search(req.query.clone(), semantic_terms, limit)
    );
    let mut response = semantic.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    match lexical {
        Ok(rows) if !rows.is_empty() => hybrid::blend(&mut response, rows, limit),
        Err(error) => {
            tracing::debug!(%error, "vault lexical retrieval unavailable; using semantic evidence")
        }
        _ => {}
    }
    Ok(response)
}

/// Original POST /query handler (internal / CLI / MCP tool use)
pub async fn query_post(
    State(mgr): State<Arc<MementoManager>>,
    hybrid: Option<Extension<Hybrid>>,
    Json(req): Json<QueryRequest>,
) -> Result<Json<QueryResponse>, (StatusCode, String)> {
    let layer = hybrid.as_ref().map(|Extension(h)| h);
    execute_hybrid_query(&mgr, layer, &req).await.map(Json)
}

/// GET /query?q=...&session_id=...&limit=N
/// Aginus-compatible shim using the full unified hybrid eigenvector + vault engine.
#[derive(Debug, Deserialize)]
pub struct QueryParams {
    pub q: String,
    #[serde(rename = "session_id")]
    pub _session_id: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct MemoryChunk {
    pub text: String,
    pub score: f32,
    pub source: String,
}

pub async fn query_get(
    State(mgr): State<Arc<MementoManager>>,
    hybrid: Option<Extension<Hybrid>>,
    Query(params): Query<QueryParams>,
) -> Result<Json<Vec<MemoryChunk>>, (StatusCode, String)> {
    let top_k = params.limit.unwrap_or(6);
    let req = QueryRequest {
        query: params.q,
        top_k,
        reference_date: None,
    };
    let layer = hybrid.as_ref().map(|Extension(h)| h);
    let response = execute_hybrid_query(&mgr, layer, &req).await?;

    let chunks: Vec<MemoryChunk> = response
        .results
        .into_iter()
        .map(|r| MemoryChunk {
            text: r.content,
            score: r.score as f32,
            source: r.source_path,
        })
        .collect();

    Ok(Json(chunks))
}

#[derive(Debug, Deserialize)]
pub struct ExpandRequest {
    pub query: String,
    #[serde(default = "default_expand_limit")]
    pub limit: usize,
}

fn default_expand_limit() -> usize {
    16
}

#[derive(Debug, Serialize)]
pub struct ExpandTerm {
    pub term: String,
    pub weight: f64,
}

#[derive(Debug, Serialize)]
pub struct ExpandResponse {
    pub terms: Vec<ExpandTerm>,
}

/// POST /expand — returns sub-millisecond eigenvector + co-occurrence expansion terms
/// so CLI `memento search --semantic` / `--hybrid` can fuse learned semantics into FTS5.
pub async fn expand_post(
    State(mgr): State<Arc<MementoManager>>,
    Json(req): Json<ExpandRequest>,
) -> Json<ExpandResponse> {
    let limit = req.limit.clamp(1, 32);
    let terms = mgr
        .semantic_expansion_terms(&req.query, limit)
        .await
        .into_iter()
        .map(|(term, weight)| ExpandTerm { term, weight })
        .collect();
    Json(ExpandResponse { terms })
}
