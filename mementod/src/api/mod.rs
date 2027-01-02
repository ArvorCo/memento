//! API routes for mementod (`/v1/*` canonical contract + legacy routes).

pub(crate) mod hybrid;
pub(crate) mod ops;
pub(crate) mod vault;

mod document;
mod health;
mod import;
mod ingest;
mod learn;
mod query;
mod status;
mod sync;

use crate::manager::MementoManager;
use axum::routing::{get, post};
use axum::Router;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Machine-readable warning object emitted by `/v1/*` responses (always neutral English).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StructuredWarning {
    pub code: String,
    pub severity: String,
    pub message: String,
    #[serde(default)]
    pub params: serde_json::Map<String, serde_json::Value>,
}

impl StructuredWarning {
    pub fn new(
        code: impl Into<String>,
        severity: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            severity: severity.into(),
            message: message.into(),
            params: serde_json::Map::new(),
        }
    }
}

/// Map a neutral-English warning string emitted by `libmemento` into a structured warning object.
pub fn classify_warning(raw: &str) -> StructuredWarning {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let (code, severity) = if lower.contains("bm25") {
        ("bm25_only", "info")
    } else if lower.contains("semantic vectors") || lower.contains("backfill") {
        ("vector_backfill_running", "info")
    } else if lower.contains("refreshing sessions") {
        ("sessions_refreshing", "info")
    } else if lower.contains("updating ") && lower.contains("background") {
        ("index_updating", "info")
    } else if lower.contains("stale") || lower.contains("outdated") {
        ("index_stale", "warn")
    } else if lower.contains("not indexed") || lower.contains("unindexed") {
        ("repo_not_indexed", "warn")
    } else if lower.contains("low confidence") {
        ("low_confidence", "warn")
    } else if lower.contains("vectors") && lower.contains("incomplete") {
        ("vectors_incomplete", "info")
    } else if lower.contains("models")
        && (lower.contains("not downloaded") || lower.contains("missing"))
    {
        ("models_missing", "info")
    } else {
        ("notice", "warn")
    };
    StructuredWarning::new(code, severity, trimmed)
}

pub fn to_structured_warnings(raws: &[String]) -> Vec<StructuredWarning> {
    let mut out: Vec<StructuredWarning> = Vec::with_capacity(raws.len());
    for raw in raws {
        let w = classify_warning(raw);
        if !out
            .iter()
            .any(|existing| existing.code == w.code && existing.message == w.message)
        {
            out.push(w);
        }
    }
    out
}

pub fn routes(state: Arc<MementoManager>) -> Router {
    Router::new()
        // -------------------------------------------------------------------
        // Canonical /v1/* API (v0.5.0, apiVersion: 1)
        // -------------------------------------------------------------------
        .route("/v1/health", get(health::health))
        .route("/v1/capabilities", get(health::capabilities))
        .route("/v1/status", get(status::status))
        .route("/v1/vault/search", post(vault::vault_search_post))
        .route("/v1/graph", post(vault::graph_post))
        .route("/v1/vault/orphans", post(vault::orphans_post))
        .route("/v1/vault/hygiene", post(vault::hygiene_post))
        .route("/v1/document", post(document::document))
        .route("/v1/code/index", post(ops::code_index_post))
        .route(
            "/v1/code/index-workspace",
            post(ops::code_index_workspace_post),
        )
        .route("/v1/code/search", post(ops::code_search_post))
        .route("/v1/code/graph", post(ops::code_graph_post))
        .route("/v1/code/repos", get(ops::code_repos_get))
        .route("/v1/code/backfill", post(ops::code_backfill_post))
        .route("/v1/preflight", post(ops::preflight_post))
        .route("/v1/sessions/index", post(ops::sessions_index_post))
        .route("/v1/sessions/search", post(ops::sessions_search_post))
        .route("/v1/sessions/list", post(ops::sessions_list_post))
        .route("/v1/sessions/show", post(ops::sessions_show_post))
        .route("/v1/sessions/stats", get(ops::sessions_stats_get))
        .route("/v1/ops/remember", post(ops::remember_post))
        .route("/v1/ops/handoff", post(ops::handoff_post))
        .route("/v1/ops/search", post(ops::search_post))
        .route("/v1/ops/list", post(ops::list_post))
        .route("/v1/ops/stats", get(ops::stats_get))
        .route("/v1/ops/diagnose", post(ops::diagnose_post))
        .route("/v1/ops/cache/get", post(ops::cache_get_post))
        .route("/v1/ops/cache/put", post(ops::cache_put_post))
        .route("/v1/ingest", post(ingest::ingest))
        .route("/v1/import", post(import::import))
        .route("/v1/sync", post(sync::sync))
        .route("/v1/learn", post(learn::learn))
        .route(
            "/v1/runtime/unload-models",
            post(ops::runtime_unload_models_post),
        )
        // -------------------------------------------------------------------
        // Legacy unversioned routes (backward compatibility)
        // -------------------------------------------------------------------
        .route("/health", get(health::health))
        .route("/status", get(status::status))
        .route("/document", post(document::document))
        .route("/query", post(query::query_post))
        .route("/query", get(query::query_get))
        .route("/expand", post(query::expand_post))
        .route("/ingest", post(ingest::ingest))
        .route("/import", post(import::import))
        .route("/sync", post(sync::sync))
        .route("/learn", post(learn::learn))
        .route("/ops/remember", post(ops::remember_post))
        .route("/ops/handoff", post(ops::handoff_post))
        .route("/ops/search", post(ops::search_post))
        .route("/ops/list", post(ops::list_post))
        .route("/ops/stats", get(ops::stats_get))
        .route("/ops/diagnose", post(ops::diagnose_post))
        .route("/ops/preflight", post(ops::preflight_post))
        .route("/ops/cache/get", post(ops::cache_get_post))
        .route("/ops/cache/put", post(ops::cache_put_post))
        .route("/code/index", post(ops::code_index_post))
        .route(
            "/code/index-workspace",
            post(ops::code_index_workspace_post),
        )
        .route("/code/search", post(ops::code_search_post))
        .route("/code/graph", post(ops::code_graph_post))
        .route("/code/repos", get(ops::code_repos_get))
        .route("/code/backfill", post(ops::code_backfill_post))
        .route("/sessions/index", post(ops::sessions_index_post))
        .route("/sessions/search", post(ops::sessions_search_post))
        .route("/sessions/list", post(ops::sessions_list_post))
        .route("/sessions/show", post(ops::sessions_show_post))
        .route("/sessions/stats", get(ops::sessions_stats_get))
        .with_state(state)
}
