//! Unified `/v1/vault/*` and `/v1/graph` endpoints for `mementod`.
//!
//! Unifies `query` and `search` over the same `vault.tantivy` + semantic matrix backend so
//! CLI `--json` and IPC/HTTP `/v1/` always emit the same versioned DTO and agree on hits.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::StatusCode;
use axum::{Extension, Json};
use libmemento::ops_memory::{redact_secrets, sanitize_untrusted_text};
use libmemento::vault_graph::{
    build_code_graph, build_unified_graph_with_options, build_vault_graph_with_options,
    list_vault_orphans, search_vault_root, VaultGraphOptions, VaultGraphSnapshot,
    VaultHygieneSuggestion,
};
use serde::{Deserialize, Serialize};

use super::health::API_VERSION;
use super::hybrid::{Hybrid, PREFIX as VAULT_PREFIX};
use super::query::execute_hybrid_query;
use super::StructuredWarning;
use crate::manager::{MementoManager, QueryRequest};
use crate::scheduler::{expand_config_path, load_daemon_config};

#[derive(Debug, Deserialize)]
pub struct VaultSearchRequest {
    pub query: String,
    /// Search mode: `"hybrid"` (default), `"lexical"`, or `"strict"`.
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default)]
    pub offset: usize,
    /// Optional explicit vault directory override (must satisfy configured allowed_roots).
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub dir: Option<String>,
    #[serde(default)]
    pub subdir: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
}

fn default_mode() -> String {
    "hybrid".to_owned()
}

fn default_limit() -> usize {
    10
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultSearchHitDto {
    pub path: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subdir: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    pub snippet: String,
    pub score: f64,
    pub trust_level: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct VaultSearchResponse {
    pub api_version: u32,
    pub mode: String,
    pub query: String,
    pub total: usize,
    pub matches: usize,
    pub offset: usize,
    pub limit: usize,
    pub confidence_tier: String,
    pub trust_level: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
    pub hits: Vec<VaultSearchHitDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<StructuredWarning>,
    pub took_ms: f64,
}

fn confidence_tier_from_top_score(hits: &[VaultSearchHitDto]) -> String {
    let Some(top) = hits.first() else {
        return "none".to_owned();
    };
    if top.score >= 0.72 {
        "high".to_owned()
    } else if top.score >= 0.45 {
        "medium".to_owned()
    } else {
        "low".to_owned()
    }
}

fn clean_vault_snippet(raw: &str) -> String {
    let stripped: String = raw
        .chars()
        .filter(|ch| *ch != '\u{e}' && *ch != '\u{f}')
        .take(600)
        .collect();
    let redacted = redact_secrets(&stripped).0;
    sanitize_untrusted_text(&redacted)
}

fn title_from_source_path(source_path: &str) -> String {
    let clean = source_path
        .strip_prefix(VAULT_PREFIX)
        .unwrap_or(source_path);
    Path::new(clean)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(clean)
        .to_owned()
}

fn discover_lazy_hybrid(data_dir: &Path) -> Option<Hybrid> {
    let explicit = load_daemon_config(data_dir)
        .ok()
        .flatten()
        .and_then(|cfg| cfg.vault)
        .and_then(|v| v.index_db)
        .map(|raw| expand_config_path(&raw))
        .filter(|p| p.join("meta.json").is_file());
    let candidate = explicit.or_else(|| {
        let default_dir = data_dir.join("vault.tantivy");
        default_dir
            .join("meta.json")
            .is_file()
            .then_some(default_dir)
    })?;
    Hybrid::new(candidate).ok()
}

fn map_dir_err(err: anyhow::Error) -> (StatusCode, String) {
    let msg = err.to_string();
    if msg.starts_with("access denied:") {
        (StatusCode::FORBIDDEN, msg)
    } else {
        (StatusCode::BAD_REQUEST, msg)
    }
}

/// `POST /v1/vault/search` — unified vault search supporting `mode: hybrid | lexical | strict`.
pub async fn vault_search_post(
    State(mgr): State<Arc<MementoManager>>,
    hybrid: Option<Extension<Hybrid>>,
    Json(req): Json<VaultSearchRequest>,
) -> Result<Json<VaultSearchResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let query = req.query.trim().to_owned();
    let limit = req.limit.clamp(1, 100);
    let offset = req.offset;
    let mode = match req.mode.trim().to_ascii_lowercase().as_str() {
        "lexical" => "lexical",
        "strict" => "strict",
        _ => "hybrid",
    };

    // Explicit vault directory override: validate against allowed_roots (fail-closed)
    if let Some(raw_vault) = req
        .vault
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (canon, _, _) = mgr
            .validate_import_dir_path(raw_vault)
            .map_err(map_dir_err)?;
        let q = query.clone();
        let fetch = (offset + limit).clamp(1, 100);
        let raw_hits = tokio::task::spawn_blocking(move || search_vault_root(&canon, &q, fetch))
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let total = raw_hits.len();
        let hits: Vec<VaultSearchHitDto> = raw_hits
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|h| VaultSearchHitDto {
                path: h.relative_path,
                title: sanitize_untrusted_text(&h.title),
                node_id: Some(h.node_id),
                dir: None,
                subdir: None,
                tags: Vec::new(),
                snippet: clean_vault_snippet(&h.snippet),
                score: h.score,
                trust_level: "user_vault".to_owned(),
            })
            .collect();
        let matches = hits.len();
        let confidence_tier = confidence_tier_from_top_score(&hits);
        return Ok(Json(VaultSearchResponse {
            api_version: API_VERSION,
            mode: mode.to_owned(),
            query,
            total,
            matches,
            offset,
            limit,
            confidence_tier,
            trust_level: "user_vault".to_owned(),
            answer: None,
            hits,
            warnings: Vec::new(),
            took_ms: started.elapsed().as_secs_f64() * 1000.0,
        }));
    }

    let resolved_hybrid = hybrid
        .map(|Extension(h)| h)
        .or_else(|| discover_lazy_hybrid(mgr.data_dir()));

    if matches!(mode, "lexical" | "strict") {
        if let Some(h) = resolved_hybrid {
            let (total, notes) = h
                .search_lexical_paged(
                    query.clone(),
                    req.dir.clone(),
                    req.subdir.clone(),
                    req.tag.clone(),
                    offset,
                    limit,
                )
                .await
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let hits: Vec<VaultSearchHitDto> = notes
                .into_iter()
                .map(|note| {
                    let raw = note.body_match.as_deref().unwrap_or(&note.excerpt);
                    VaultSearchHitDto {
                        path: note.path,
                        title: sanitize_untrusted_text(&note.title),
                        node_id: None,
                        dir: (!note.dir.is_empty()).then_some(note.dir),
                        subdir: (!note.subdir.is_empty()).then_some(note.subdir),
                        tags: note.tags,
                        snippet: clean_vault_snippet(raw),
                        score: note.score.unwrap_or(0.0),
                        trust_level: "user_vault".to_owned(),
                    }
                })
                .collect();
            let matches = hits.len();
            let confidence_tier = confidence_tier_from_top_score(&hits);
            return Ok(Json(VaultSearchResponse {
                api_version: API_VERSION,
                mode: mode.to_owned(),
                query,
                total,
                matches,
                offset,
                limit,
                confidence_tier,
                trust_level: "user_vault".to_owned(),
                answer: None,
                hits,
                warnings: Vec::new(),
                took_ms: started.elapsed().as_secs_f64() * 1000.0,
            }));
        }
    }

    if query.is_empty() {
        return Ok(Json(VaultSearchResponse {
            api_version: API_VERSION,
            mode: mode.to_owned(),
            query,
            total: 0,
            matches: 0,
            offset,
            limit,
            confidence_tier: "none".to_owned(),
            trust_level: "user_vault".to_owned(),
            answer: None,
            hits: Vec::new(),
            warnings: Vec::new(),
            took_ms: started.elapsed().as_secs_f64() * 1000.0,
        }));
    }

    // Hybrid mode: unify semantic matrix + vault.tantivy RRF retrieval
    let qreq = QueryRequest {
        query: query.clone(),
        top_k: (offset + limit).clamp(1, 50),
        reference_date: None,
    };
    let response = execute_hybrid_query(&mgr, resolved_hybrid.as_ref(), &qreq).await?;
    let total = response.results.len();
    let hits: Vec<VaultSearchHitDto> = response
        .results
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|r| {
            let title = title_from_source_path(&r.source_path);
            let clean_path = r
                .source_path
                .strip_prefix(VAULT_PREFIX)
                .unwrap_or(&r.source_path)
                .to_owned();
            VaultSearchHitDto {
                path: clean_path,
                title: sanitize_untrusted_text(&title),
                node_id: None,
                dir: None,
                subdir: None,
                tags: Vec::new(),
                snippet: clean_vault_snippet(&r.content),
                score: r.score,
                trust_level: "user_vault".to_owned(),
            }
        })
        .collect();
    let matches = hits.len();
    let confidence_tier = confidence_tier_from_top_score(&hits);
    let answer = if matches == 0
        || response.answer.trim().is_empty()
        || response
            .answer
            .starts_with("No relevant memories were found")
    {
        None
    } else {
        Some(sanitize_untrusted_text(&redact_secrets(&response.answer).0))
    };

    Ok(Json(VaultSearchResponse {
        api_version: API_VERSION,
        mode: mode.to_owned(),
        query,
        total,
        matches,
        offset,
        limit,
        confidence_tier,
        trust_level: "user_vault".to_owned(),
        answer,
        hits,
        warnings: Vec::new(),
        took_ms: started.elapsed().as_secs_f64() * 1000.0,
    }))
}

// ---------------------------------------------------------------------------
// POST /v1/graph, POST /v1/vault/orphans, POST /v1/vault/hygiene
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
pub struct GraphRequest {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub code: Option<String>,
    #[serde(default)]
    pub projects: Option<String>,
    #[serde(default)]
    pub view: Option<String>,
    #[serde(default)]
    pub max_nodes: Option<usize>,
    #[serde(default)]
    pub no_hygiene: bool,
    #[serde(default)]
    pub no_cache: bool,
}

#[derive(Debug, Default, Deserialize)]
pub struct VaultRootRequest {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub no_cache: bool,
}

fn resolve_vault_root(
    mgr: &MementoManager,
    explicit: Option<&str>,
) -> Result<PathBuf, (StatusCode, String)> {
    let raw = match explicit.map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) => p.to_owned(),
        None => load_daemon_config(mgr.data_dir())
            .ok()
            .flatten()
            .and_then(|c| c.vault)
            .map(|v| v.root)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    "vault path is required (or configure [vault].root in daemon.toml)".to_owned(),
                )
            })?,
    };
    let (canon, _, _) = mgr.validate_import_dir_path(&raw).map_err(map_dir_err)?;
    Ok(canon)
}

fn resolve_projects_root(
    mgr: &MementoManager,
    explicit: Option<&str>,
) -> Result<PathBuf, (StatusCode, String)> {
    let raw = match explicit.map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) => p.to_owned(),
        None => load_daemon_config(mgr.data_dir())
            .ok()
            .flatten()
            .and_then(|c| c.code)
            .and_then(|c| c.workspace_root)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    "projects path is required for view=all (or configure [code].workspace_root in daemon.toml)".to_owned(),
                )
            })?,
    };
    let (canon, _, _) = mgr.validate_import_dir_path(&raw).map_err(map_dir_err)?;
    Ok(canon)
}

pub async fn graph_post(
    State(mgr): State<Arc<MementoManager>>,
    Json(req): Json<GraphRequest>,
) -> Result<Json<VaultGraphSnapshot>, (StatusCode, String)> {
    let view = req
        .view
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| {
            if req.code.is_some() && req.vault.is_none() {
                "code".to_owned()
            } else if req.projects.is_some() {
                "all".to_owned()
            } else {
                "vault".to_owned()
            }
        });

    let opts = VaultGraphOptions {
        max_nodes: req.max_nodes,
        include_hygiene: !req.no_hygiene,
        use_cache: !req.no_cache,
        cache_dir: None,
    };

    let snap = match view.as_str() {
        "vault" => {
            let root = resolve_vault_root(&mgr, req.vault.as_deref())?;
            tokio::task::spawn_blocking(move || build_vault_graph_with_options(&root, &opts))
                .await
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        }
        "code" => {
            let target_raw = req
                .code
                .as_deref()
                .or(req.vault.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    (
                        StatusCode::BAD_REQUEST,
                        "code repository path is required for view=code".to_owned(),
                    )
                })?;
            let (canon, _, _) = mgr
                .validate_import_dir_path(target_raw)
                .map_err(map_dir_err)?;
            let max_nodes = req.max_nodes.unwrap_or(120);
            tokio::task::spawn_blocking(move || build_code_graph(&canon, max_nodes))
                .await
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        }
        "all" => {
            let v_root = resolve_vault_root(&mgr, req.vault.as_deref())?;
            let p_root = resolve_projects_root(&mgr, req.projects.as_deref())?;
            tokio::task::spawn_blocking(move || {
                build_unified_graph_with_options(&v_root, &p_root, &opts)
            })
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        }
        other => {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("invalid graph view `{other}`; expected vault, code, or all"),
            ));
        }
    };

    Ok(Json(snap))
}

pub async fn orphans_post(
    State(mgr): State<Arc<MementoManager>>,
    Json(req): Json<VaultRootRequest>,
) -> Result<Json<Vec<String>>, (StatusCode, String)> {
    let root = resolve_vault_root(&mgr, req.vault.as_deref())?;
    let use_cache = !req.no_cache;
    let orphans = tokio::task::spawn_blocking(move || list_vault_orphans(&root, use_cache))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(orphans))
}

pub async fn hygiene_post(
    State(mgr): State<Arc<MementoManager>>,
    Json(req): Json<VaultRootRequest>,
) -> Result<Json<Vec<VaultHygieneSuggestion>>, (StatusCode, String)> {
    let root = resolve_vault_root(&mgr, req.vault.as_deref())?;
    let opts = VaultGraphOptions {
        max_nodes: None,
        include_hygiene: true,
        use_cache: !req.no_cache,
        cache_dir: None,
    };
    let snap = tokio::task::spawn_blocking(move || build_vault_graph_with_options(&root, &opts))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(snap.hygiene_suggestions))
}

#[cfg(test)]
mod tests {
    use super::*;
    use libmemento::vault_search::VaultIndex;

    #[tokio::test]
    async fn tdd_0500_v1_vault_search_and_hygiene_use_daemon_config_and_emit_unified_dto() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let vault_dir = dir.path().join("vault");
        std::fs::create_dir_all(data_dir.join("config")).unwrap();
        std::fs::create_dir_all(&vault_dir).unwrap();
        std::fs::write(
            vault_dir.join("architecture.md"),
            "# Architecture\n\nUnified local-first retrieval engine for v0.5.0.\n",
        )
        .unwrap();
        std::fs::write(
            vault_dir.join("SOUL.md"),
            "# Soul\n\nStructural system note.\n",
        )
        .unwrap();
        std::fs::write(
            data_dir.join("config").join("daemon.toml"),
            format!(
                "[vault]\nroot = \"{}\"\n",
                vault_dir.display().to_string().replace('\\', "\\\\")
            ),
        )
        .unwrap();

        let tantivy_dir = data_dir.join("vault.tantivy");
        VaultIndex::refresh(&tantivy_dir, &vault_dir).unwrap();

        let mgr = Arc::new(MementoManager::new(&data_dir).unwrap());
        let hybrid = Hybrid::new(tantivy_dir).unwrap();

        // 1) POST /v1/vault/search hybrid mode finds the indexed note with unified DTO
        let Json(resp) = vault_search_post(
            State(Arc::clone(&mgr)),
            Some(Extension(hybrid.clone())),
            Json(VaultSearchRequest {
                query: "Unified local-first retrieval".to_owned(),
                mode: "hybrid".to_owned(),
                limit: 5,
                offset: 0,
                vault: None,
                dir: None,
                subdir: None,
                tag: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(resp.api_version, 1);
        assert_eq!(resp.trust_level, "user_vault");
        assert!(resp.matches >= 1);
        assert_ne!(resp.confidence_tier, "none");
        assert!(resp.hits.iter().any(|h| h.path.contains("architecture.md")));

        // 2) Empty / unmatched query returns explicit matches: 0, confidence_tier: "none"
        let Json(empty) = vault_search_post(
            State(Arc::clone(&mgr)),
            Some(Extension(hybrid)),
            Json(VaultSearchRequest {
                query: "xyzzy_nonexistent_token_999".to_owned(),
                mode: "lexical".to_owned(),
                limit: 5,
                offset: 0,
                vault: None,
                dir: None,
                subdir: None,
                tag: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(empty.matches, 0);
        assert_eq!(empty.confidence_tier, "none");

        // 3) POST /v1/vault/hygiene falls back to [vault].root in daemon.toml, emits neutral English,
        //    and skips structural system notes (SOUL.md) from orphan nags
        let Json(hyg) = hygiene_post(State(Arc::clone(&mgr)), Json(VaultRootRequest::default()))
            .await
            .unwrap();
        assert!(
            !hyg.iter()
                .any(|s| s.node_id.to_ascii_lowercase().contains("soul")),
            "SOUL.md must not be flagged as an orphan hygiene suggestion: {hyg:?}"
        );
        assert!(
            hyg.iter()
                .all(|s| !s.summary.contains("órfã") && !s.summary.contains("Considere")),
            "hygiene summaries must be neutral English: {hyg:?}"
        );
    }
}
