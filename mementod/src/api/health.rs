use crate::manager::MementoManager;
use axum::extract::State;
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

pub const API_VERSION: u32 = 1;
pub const MIN_CLIENT_COMPAT: &str = "0.5.0";

/// Health endpoint (`GET /v1/health` and legacy `GET /health`).
pub async fn health(State(mgr): State<Arc<MementoManager>>) -> Json<Value> {
    let socket_path = memento_ipc::endpoint_description(mgr.data_dir());
    Json(json!({
        "ok": true,
        "status": "ok",
        "service": "mementod",
        "version": env!("CARGO_PKG_VERSION"),
        "apiVersion": API_VERSION,
        "minClientCompat": MIN_CLIENT_COMPAT,
        "socket_path": socket_path,
        "commit": env!("MEMENTO_GIT_COMMIT"),
        "build_version": env!("MEMENTO_BUILD_VERSION"),
    }))
}

/// Capabilities endpoint (`GET /v1/capabilities`).
/// Matches `memento capabilities --json` so CLI and IPC clients share one contract.
pub async fn capabilities(State(mgr): State<Arc<MementoManager>>) -> Json<Value> {
    let socket_path = memento_ipc::endpoint_description(mgr.data_dir());
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "buildVersion": env!("MEMENTO_BUILD_VERSION"),
        "gitCommit": env!("MEMENTO_GIT_COMMIT"),
        "apiVersion": API_VERSION,
        "minClientCompat": MIN_CLIENT_COMPAT,
        "socket_path": socket_path,
        "schemaVersion": libmemento::vault_graph::SCHEMA_VERSION,
        "schemaId": libmemento::vault_graph::SCHEMA_ID,
        "endpoints": [
            "GET /v1/health",
            "GET /v1/capabilities",
            "GET /v1/status",
            "POST /v1/vault/search",
            "POST /v1/graph",
            "POST /v1/vault/orphans",
            "POST /v1/vault/hygiene",
            "POST /v1/document",
            "POST /v1/code/search",
            "POST /v1/code/graph",
            "GET /v1/code/repos",
            "POST /v1/code/index",
            "POST /v1/code/index-workspace",
            "POST /v1/code/backfill",
            "POST /v1/preflight",
            "POST /v1/sessions/index",
            "POST /v1/sessions/list",
            "POST /v1/sessions/search",
            "POST /v1/sessions/show",
            "GET /v1/sessions/stats",
            "POST /v1/ops/list",
            "POST /v1/ops/search",
            "POST /v1/ops/diagnose",
            "POST /v1/ops/remember",
            "POST /v1/ops/handoff",
            "GET /v1/ops/stats",
            "POST /v1/ingest",
            "POST /v1/import",
            "POST /v1/sync",
            "POST /v1/learn",
            "POST /v1/runtime/unload-models"
        ],
        "commands": {
            "graph": {
                "options": [
                    "--vault", "--code", "--projects", "--view",
                    "--max-nodes", "--no-hygiene", "--no-cache", "--json"
                ],
                "views": ["vault", "code", "all"]
            },
            "orphans": {
                "options": ["--vault", "--no-cache", "--json"]
            },
            "hygiene": {
                "options": ["--vault", "--no-cache", "--json"]
            },
            "search": {
                "options": ["--vault", "--path", "--query", "--mode", "--semantic", "--limit", "--offset", "--json"]
            },
            "query": {
                "options": ["--limit", "--output", "--max-content-chars", "--json"]
            },
            "preflight": {
                "options": [
                    "--repo", "--budget", "--format", "--no-code", "--no-vault",
                    "--top-level-only", "--exclude-session", "--verbose", "--json"
                ]
            },
            "diagnose": {
                "options": ["--repo", "--limit", "--json"]
            },
            "remember": {
                "options": ["--title", "--content", "--repo", "--command", "--error-sig", "--file", "--symbol", "--decision-id", "--tags", "--fingerprint", "--json"]
            },
            "handoff": {
                "options": ["--title", "--content", "--repo", "--tags", "--json"]
            },
            "ops": {
                "subcommands": ["list", "search", "stats"],
                "options": ["--kind", "--repo", "--offset", "--limit", "--json"]
            },
            "status": {
                "options": ["--no-start", "--json"]
            },
            "onboard": {
                "options": [
                    "--preset", "--vault-root", "--projects-root",
                    "--discover", "--configure-only", "--force", "--json"
                ]
            },
            "sessions": {
                "subcommands": ["index", "search", "list", "show", "stats"],
                "options": [
                    "--recent", "--since", "--working", "--parent", "--hide-archived",
                    "--top-level-only", "--exclude-subagents", "--exclude-session",
                    "--author-kind", "--tail", "--last",
                    "--offset", "--after-turn", "--limit", "--max-chars", "--repo",
                    "--agent", "--json"
                ]
            },
            "code": {
                "subcommands": ["index", "search", "graph", "repos"],
                "options": ["--repo", "--kind", "--include-tests", "--limit", "--verbose", "--json"]
            },
            "models": {
                "subcommands": ["status", "download", "prune"],
                "options": ["--model", "--dry-run", "--yes", "--json"]
            },
            "capabilities": {
                "options": ["--json"]
            }
        },
        "features": {
            "v1Api": true,
            "unboundedVaultGraph": true,
            "truncationMetadata": true,
            "stableUniqueNodeIds": true,
            "incrementalCache": true,
            "parallelVaultScan": true,
            "invertedIndexHygiene": true,
            "lossyUtf8WithWarnings": true,
            "obsidianCodeBlockExclusion": true,
            "obsidianFrontmatterAliases": true,
            "obsidianFrontmatterTitleAndMultilineTags": true,
            "markdownRelativeLinks": true,
            "consentModelDownloads": true,
            "bm25OnlyNoDownloadMode": true,
            "autoVectorBackfill": true,
            "nonBlockingSessionRefresh": true,
            "freshnessBoost": true,
            "serverSideSessionExclusions": true,
            "readonlyHttpToken": true,
            "modelIdleUnload": true,
            "runtimeUnloadModels": true,
            "structuredWarnings": true,
            "neutralEnglishI18n": true,
            "sessionsTail": true,
            "sessionsAuthorKindFilter": true,
            "compactCodeRepos": true
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn tdd_0433_item13_health_exposes_version_and_commit() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = Arc::new(MementoManager::new(dir.path()).unwrap());
        let Json(body) = health(State(Arc::clone(&mgr))).await;
        assert_eq!(
            body.get("version").and_then(Value::as_str),
            Some(env!("CARGO_PKG_VERSION")),
            "Item 13: /health must include daemon version: {body}"
        );
        assert_eq!(
            body.get("commit").and_then(Value::as_str),
            Some(env!("MEMENTO_GIT_COMMIT")),
            "Item 13: /health must include daemon git commit: {body}"
        );
        assert_eq!(body.get("apiVersion").and_then(Value::as_u64), Some(1));
        assert_eq!(
            body.get("minClientCompat").and_then(Value::as_str),
            Some("0.5.0")
        );
        assert!(body
            .get("socket_path")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()));

        let Json(caps) = capabilities(State(mgr)).await;
        assert_eq!(caps.get("apiVersion").and_then(Value::as_u64), Some(1));
        assert!(caps["commands"].get("query").is_some());
        assert!(caps["features"]["v1Api"].as_bool() == Some(true));
    }
}
