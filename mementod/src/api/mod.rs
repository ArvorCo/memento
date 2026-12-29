//! API routes for mementod

pub(crate) mod hybrid;
pub(crate) mod ops;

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
use std::sync::Arc;

pub fn routes(state: Arc<MementoManager>) -> Router {
    Router::new()
        .route("/health", get(health::health))
        .route("/status", get(status::status))
        .route("/document", post(document::document))
        // Original POST /query (internal / tool use)
        .route("/query", post(query::query_post))
        // GET /query?q=...&session_id=...&limit=N  (Aginus-compatible shim)
        .route("/query", get(query::query_get))
        // POST /expand — eigenvector semantic neighbor terms for hybrid search
        .route("/expand", post(query::expand_post))
        // POST /ingest — Aginus writes conversation turns into memory
        .route("/ingest", post(ingest::ingest))
        .route("/import", post(import::import))
        .route("/sync", post(sync::sync))
        .route("/learn", post(learn::learn))
        // Universal Operational Memory & Tool Cache
        .route("/ops/remember", post(ops::remember_post))
        .route("/ops/search", post(ops::search_post))
        .route("/ops/list", post(ops::list_post))
        .route("/ops/stats", get(ops::stats_get))
        .route("/ops/diagnose", post(ops::diagnose_post))
        .route("/ops/preflight", post(ops::preflight_post))
        .route("/ops/cache/get", post(ops::cache_get_post))
        .route("/ops/cache/put", post(ops::cache_put_post))
        // Structural Code Memory (Tree-sitter + Tantivy + Call/Test Graph)
        .route("/code/index", post(ops::code_index_post))
        .route(
            "/code/index-workspace",
            post(ops::code_index_workspace_post),
        )
        .route("/code/search", post(ops::code_search_post))
        .route("/code/graph", post(ops::code_graph_post))
        .route("/code/repos", get(ops::code_repos_get))
        .route("/code/backfill", post(ops::code_backfill_post))
        // Agent & Bot Session Traces (Hermes + profiles, T3, Aginus, Entire, Claude, Codex, Droid, Pi, OpenClaw, Antigravity)
        .route("/sessions/index", post(ops::sessions_index_post))
        .route("/sessions/search", post(ops::sessions_search_post))
        .route("/sessions/list", post(ops::sessions_list_post))
        .route("/sessions/show", post(ops::sessions_show_post))
        .route("/sessions/stats", get(ops::sessions_stats_get))
        .with_state(state)
}
