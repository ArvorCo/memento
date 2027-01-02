//! Universal Operational Memory & Structural Code Memory endpoints for `mementod`.
//!
//! Combines `OpsStore` (Tantivy), `CodeStore` (Tree-sitter + Tantivy + Call/Test Graph),
//! `MementoManager` (sub-millisecond eigenvector semantic expansion), and optional `Hybrid`
//! vault retrieval into a single token-budgeted `POST /ops/preflight` context packer plus
//! dedicated operational/code endpoints.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use libmemento::code_memory::{
    CodeGraphResult, CodeHit, CodeIndexStats, CodeStore, RepoSummary, WorkspaceIndexStats,
};
use libmemento::ops_memory::{
    DiagnoseResult, OpsHit, OpsKind, OpsRecord, OpsSearchRequest, OpsStats, OpsStore,
    RememberInput, ToolCacheEntry,
};
use libmemento::session_memory::{
    SessionDiscoverConfig, SessionExclusionPolicy, SessionHit, SessionIndexStats,
    SessionListRequest, SessionSearchRequest, SessionShowRequest, SessionShowResponse,
    SessionStats, SessionStore,
};
use libmemento::vault_search::TextHit;
use serde::{Deserialize, Serialize};

use super::hybrid::Hybrid;
use super::{to_structured_warnings, StructuredWarning};
use crate::manager::MementoManager;

#[derive(Clone)]
pub struct OpsLayer {
    pub ops: Arc<OpsStore>,
    pub code: Arc<CodeStore>,
    pub sessions: Arc<SessionStore>,
}

impl OpsLayer {
    pub fn open(data_dir: &Path) -> Result<Self> {
        let ops = OpsStore::open_or_create(&data_dir.join("ops"))?;
        let code = CodeStore::open_or_create(&data_dir.join("code"))?;
        let sessions = Arc::new(SessionStore::open_or_create(&data_dir.join("sessions"))?);
        let sessions_cfg = crate::scheduler::load_daemon_config(data_dir)
            .ok()
            .flatten()
            .and_then(|c| c.sessions)
            .unwrap_or_default();
        sessions.set_exclusion_policy(SessionExclusionPolicy {
            exclude_agents: sessions_cfg.exclude_agents,
            exclude_paths: sessions_cfg.exclude_paths,
            exclude_source_patterns: sessions_cfg.exclude_source_patterns,
        });
        // Item 2 (0.4.8): If models are present and any repo was indexed without dense vectors,
        // start background vector backfill right away without waiting for manual `code index`.
        // When all repos are already backed up, evict `vectors.bin` from RAM at startup so
        // idle `mementod` stays well under 150 MiB even on workspaces with large vector stores
        // (reloaded transparently from disk on the first semantic search).
        let backfilling = code.trigger_vector_backfill(None);
        if backfilling.is_empty() && code.evict_vectors_from_ram() > 0 {
            libmemento::ops_memory::release_os_memory();
        }
        // Item 2a (0.4.19): If sessions were indexed under an older REDACTION_RULE_VERSION,
        // kick off the background upgrade immediately at daemon startup instead of waiting for
        // the first `preflight` or `sessions list` call.
        if sessions.is_redaction_outdated() {
            let _ = sessions.trigger_background_refresh(
                SessionDiscoverConfig::default(),
                std::time::Duration::ZERO,
            );
        }
        Ok(Self {
            ops: Arc::new(ops),
            code: Arc::new(code),
            sessions,
        })
    }

    /// Unload all resident ML models, in-RAM vector caches, and turn caches immediately.
    pub fn unload_all_models(&self) -> RuntimeUnloadResponse {
        let started = Instant::now();
        let report = self.code.unload_runtime_resources();
        let turn_cache_cleared = libmemento::session_memory::clear_show_turn_cache();
        libmemento::ops_memory::release_os_memory();
        RuntimeUnloadResponse {
            ok: true,
            unloaded_models: report.unloaded_models,
            vectors_evicted_bytes: report.vectors_evicted_bytes,
            turn_cache_cleared,
            took_ms: started.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Unload ML models and in-RAM vector caches that have been idle longer than `max_idle`.
    pub fn unload_if_idle(&self, max_idle: std::time::Duration) -> RuntimeUnloadResponse {
        let started = Instant::now();
        let report = self.code.unload_if_idle(max_idle);
        let turn_cache_cleared =
            if !report.unloaded_models.is_empty() || report.vectors_evicted_bytes > 0 {
                let cleared = libmemento::session_memory::clear_show_turn_cache();
                libmemento::ops_memory::release_os_memory();
                cleared
            } else {
                0
            };
        RuntimeUnloadResponse {
            ok: true,
            unloaded_models: report.unloaded_models,
            vectors_evicted_bytes: report.vectors_evicted_bytes,
            turn_cache_cleared,
            took_ms: started.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeUnloadResponse {
    pub ok: bool,
    pub unloaded_models: Vec<String>,
    pub vectors_evicted_bytes: usize,
    pub turn_cache_cleared: usize,
    pub took_ms: f64,
}

/// `POST /v1/runtime/unload-models` — immediately evict resident ML models and vector caches
/// to free RAM on 16 GB machines (local Unix socket / full-access token only).
pub async fn runtime_unload_models_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
) -> Result<Json<RuntimeUnloadResponse>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let eigen_cache_bytes = mgr.clear_transient_caches().await;
    let mut resp = tokio::task::spawn_blocking(move || layer.unload_all_models())
        .await
        .map_err(|e| internal_err(e.into()))?;
    resp.vectors_evicted_bytes = resp.vectors_evicted_bytes.saturating_add(eigen_cache_bytes);
    Ok(Json(resp))
}

fn require_layer(layer: Option<Extension<OpsLayer>>) -> Result<OpsLayer, (StatusCode, String)> {
    layer.map(|Extension(l)| l).ok_or_else(|| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "operational memory layer not attached".to_owned(),
        )
    })
}

fn internal_err(err: anyhow::Error) -> (StatusCode, String) {
    (StatusCode::INTERNAL_SERVER_ERROR, err.to_string())
}

fn bad_req(msg: impl Into<String>) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, msg.into())
}

/// Accept either a short repository name OR an absolute/tilde path to an indexed repository
/// (or a subdirectory inside it) across all operational, code, and session endpoints.
fn normalize_repo_opt(code: &CodeStore, repo: Option<String>) -> Option<String> {
    repo.and_then(|r| {
        let trimmed = r.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(
            code.resolve_repo_name(trimmed)
                .unwrap_or_else(|| trimmed.to_owned()),
        )
    })
}

fn normalize_repo_str(code: &CodeStore, repo: String) -> String {
    let trimmed = repo.trim();
    if trimmed.is_empty() {
        return "global".to_owned();
    }
    code.resolve_repo_name(trimmed)
        .unwrap_or_else(|| trimmed.to_owned())
}

// ---------------------------------------------------------------------------
// POST /ops/remember
// ---------------------------------------------------------------------------

pub async fn remember_post(
    layer: Option<Extension<OpsLayer>>,
    Json(mut input): Json<RememberInput>,
) -> Result<Json<OpsRecord>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    input.repo = normalize_repo_opt(&layer.code, input.repo);
    let ops = Arc::clone(&layer.ops);
    tokio::task::spawn_blocking(move || ops.remember(input))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(|e| bad_req(e.to_string()))
}

#[derive(Debug, Deserialize)]
pub struct HandoffRequest {
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// `POST /v1/ops/handoff` — save an active working checkpoint (`kind = handoff`).
pub async fn handoff_post(
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<HandoffRequest>,
) -> Result<Json<OpsRecord>, (StatusCode, String)> {
    remember_post(
        layer,
        Json(RememberInput {
            kind: OpsKind::Handoff,
            repo: req.repo,
            title: req.title,
            content: req.content,
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: None,
            tags: req.tags,
            fingerprint: None,
        }),
    )
    .await
}

// ---------------------------------------------------------------------------
// POST /ops/search
// ---------------------------------------------------------------------------

pub async fn search_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    Json(mut req): Json<OpsSearchRequest>,
) -> Result<Json<Vec<OpsHit>>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    req.repo = normalize_repo_opt(&layer.code, req.repo);
    let semantic_terms = if req.query.trim().is_empty() {
        Vec::new()
    } else {
        mgr.semantic_expansion_terms(&req.query, 10).await
    };
    let ops = Arc::clone(&layer.ops);
    tokio::task::spawn_blocking(move || ops.search(&req, &semantic_terms))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(internal_err)
}

// ---------------------------------------------------------------------------
// POST /ops/list & GET /ops/stats
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct OpsListRequest {
    #[serde(default)]
    pub kind: Option<OpsKind>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub offset: usize,
    #[serde(default = "default_list_limit")]
    pub limit: usize,
}

fn default_list_limit() -> usize {
    30
}

pub async fn list_post(
    layer: Option<Extension<OpsLayer>>,
    Json(mut req): Json<OpsListRequest>,
) -> Result<Json<Vec<OpsRecord>>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    req.repo = normalize_repo_opt(&layer.code, req.repo);
    let ops = Arc::clone(&layer.ops);
    tokio::task::spawn_blocking(move || {
        ops.list_offset(req.kind, req.repo.as_deref(), req.offset, req.limit)
    })
    .await
    .map_err(|e| internal_err(e.into()))?
    .map(Json)
    .map_err(internal_err)
}

pub async fn stats_get(
    layer: Option<Extension<OpsLayer>>,
) -> Result<Json<OpsStats>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let ops = Arc::clone(&layer.ops);
    tokio::task::spawn_blocking(move || ops.stats())
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(internal_err)
}

// ---------------------------------------------------------------------------
// POST /ops/diagnose
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct DiagnoseRequest {
    pub error: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default = "default_diagnose_limit")]
    pub limit: usize,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub client: Option<String>,
}

fn default_diagnose_limit() -> usize {
    5
}

#[derive(Debug, Serialize)]
pub struct DiagnoseResponse {
    pub normalized_signature: String,
    pub extracted_codes: Vec<String>,
    pub matches: Vec<OpsHit>,
    pub related_symbols: Vec<CodeHit>,
    pub took_ms: f64,
}

pub async fn diagnose_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    Json(mut req): Json<DiagnoseRequest>,
) -> Result<Json<DiagnoseResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    if req.error.trim().is_empty() {
        return Err(bad_req("error text cannot be empty"));
    }
    req.repo = normalize_repo_opt(&layer.code, req.repo);
    let semantic_terms = mgr.semantic_expansion_terms(&req.error, 8).await;

    let ops = Arc::clone(&layer.ops);
    let code = Arc::clone(&layer.code);
    let err_for_ops = req.error.clone();
    let err_for_code = req.error.clone();
    let repo_for_ops = req.repo.clone();
    let repo_for_code = req.repo.clone();
    let sem_ops = semantic_terms.clone();
    let sem_code = semantic_terms;
    let limit = req.limit.clamp(1, 20);

    let (diag_res, code_res) = tokio::join!(
        tokio::task::spawn_blocking(move || ops.diagnose(
            &err_for_ops,
            repo_for_ops.as_deref(),
            &sem_ops,
            limit
        )),
        tokio::task::spawn_blocking(move || code.search(
            &err_for_code,
            repo_for_code.as_deref(),
            None,
            false,
            &sem_code,
            3
        ))
    );

    let DiagnoseResult {
        normalized_signature,
        extracted_codes,
        matches,
    } = diag_res
        .map_err(|e| internal_err(e.into()))?
        .map_err(internal_err)?;

    let related_symbols = code_res.ok().and_then(|r| r.ok()).unwrap_or_default();
    let took_ms = started.elapsed().as_secs_f64() * 1000.0;
    let resp = DiagnoseResponse {
        normalized_signature,
        extracted_codes,
        matches,
        related_symbols,
        took_ms,
    };
    let tokens_sent = serde_json::to_string(&resp)
        .map(|s| estimate_tokens(&s))
        .unwrap_or(0);
    let cited: Vec<String> = resp
        .related_symbols
        .iter()
        .map(|s| s.file_path.clone())
        .collect();
    let ops_tel = Arc::clone(&layer.ops);
    let sess_id = req.session_id.clone();
    let client_name = req.client.clone();
    tokio::task::spawn_blocking(move || {
        ops_tel.record_telemetry(
            "diagnose",
            sess_id.as_deref(),
            client_name.as_deref(),
            tokens_sent,
            cited,
            took_ms,
            false,
        );
    });

    Ok(Json(resp))
}

// ---------------------------------------------------------------------------
// POST /ops/cache/get & POST /ops/cache/put
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct CacheGetRequest {
    pub tool_name: String,
    pub args_key: String,
    #[serde(default = "default_global_repo")]
    pub repo: String,
    pub fingerprint: String,
}

#[derive(Debug, Serialize)]
pub struct CacheGetResponse {
    pub hit: bool,
    pub entry: Option<ToolCacheEntry>,
}

#[derive(Debug, Deserialize)]
pub struct CachePutRequest {
    pub tool_name: String,
    pub args_key: String,
    #[serde(default = "default_global_repo")]
    pub repo: String,
    pub fingerprint: String,
    pub summary: String,
    #[serde(default)]
    pub raw_chars_avoided: usize,
    #[serde(default = "default_cache_ttl")]
    pub ttl_seconds: i64,
}

fn default_global_repo() -> String {
    "global".to_owned()
}

fn default_cache_ttl() -> i64 {
    3600
}

pub async fn cache_get_post(
    layer: Option<Extension<OpsLayer>>,
    Json(mut req): Json<CacheGetRequest>,
) -> Result<Json<CacheGetResponse>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    req.repo = normalize_repo_str(&layer.code, req.repo);
    let ops = Arc::clone(&layer.ops);
    let entry = tokio::task::spawn_blocking(move || {
        ops.cache()
            .get(&req.tool_name, &req.args_key, &req.repo, &req.fingerprint)
    })
    .await
    .map_err(|e| internal_err(e.into()))?
    .map_err(internal_err)?;
    Ok(Json(CacheGetResponse {
        hit: entry.is_some(),
        entry,
    }))
}

pub async fn cache_put_post(
    layer: Option<Extension<OpsLayer>>,
    Json(mut req): Json<CachePutRequest>,
) -> Result<Json<ToolCacheEntry>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    req.repo = normalize_repo_str(&layer.code, req.repo);
    let ops = Arc::clone(&layer.ops);
    let entry = tokio::task::spawn_blocking(move || {
        ops.cache().put(
            &req.tool_name,
            &req.args_key,
            &req.repo,
            &req.fingerprint,
            &req.summary,
            req.raw_chars_avoided,
            req.ttl_seconds,
        )
    })
    .await
    .map_err(|e| internal_err(e.into()))?
    .map_err(internal_err)?;
    Ok(Json(entry))
}

// ---------------------------------------------------------------------------
// POST /ops/preflight — Token-budgeted 1-call context packer
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct PreflightRequest {
    pub task: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default = "default_preflight_budget")]
    pub token_budget: usize,
    #[serde(default = "default_true")]
    pub include_code: bool,
    #[serde(default = "default_true")]
    pub include_vault: bool,
    /// Force pure BM25 code search (e.g. when caller has MEMENTO_NO_DOWNLOAD / MEMENTO_BM25_ONLY set)
    #[serde(default)]
    pub bm25_only: bool,
    /// Output format: `"markdown"` (default compact), `"json"` (structured lists), or `"both"`.
    #[serde(default)]
    pub format: Option<String>,
    /// When false (default), omit structured arrays and return only the compact `prompt_block`
    /// strictly within `token_budget`. Set true (or `format: "both"`) to include structured arrays too.
    #[serde(default)]
    pub verbose: bool,
    /// Exclude subagent sessions from recent_sessions.
    #[serde(default, alias = "exclude_subagents")]
    pub top_level_only: bool,
    /// Exclude a specific session ID (e.g. the caller's active session) to avoid self-echo.
    #[serde(default)]
    pub exclude_session: Option<String>,
    /// Exclude one or more session IDs from recent_sessions.
    #[serde(default)]
    pub exclude_session_ids: Vec<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub client: Option<String>,
}

fn default_preflight_budget() -> usize {
    1500
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
pub struct PreflightVaultNote {
    pub source_path: String,
    pub score: f64,
    pub excerpt: String,
    pub trust_level: String,
}

#[derive(Debug, Serialize)]
pub struct PreflightResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    pub budget_tokens: usize,
    pub prompt_block_tokens: usize,
    pub payload_tokens: usize,
    pub estimated_tokens: usize,
    pub matches: usize,
    pub confidence_tier: String,
    pub trust_level: String,
    pub took_ms: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<StructuredWarning>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub semantic_terms: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub handoffs: Vec<OpsHit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pitfalls: Vec<OpsHit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub code_symbols: Vec<CodeHit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<OpsHit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<OpsHit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_and_prefs: Vec<OpsHit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_sessions: Vec<SessionHit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vault_notes: Vec<PreflightVaultNote>,
    pub prompt_block: String,
}

pub async fn preflight_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    hybrid: Option<Extension<Hybrid>>,
    Json(mut req): Json<PreflightRequest>,
) -> Result<Json<PreflightResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    let task = req.task.trim().to_owned();
    if task.is_empty() {
        return Err(bad_req("task cannot be empty"));
    }
    req.repo = normalize_repo_opt(&layer.code, req.repo);
    let budget_tokens = req.token_budget.clamp(80, 8_000);
    let verbose = req.verbose;
    let format = req.format.clone();
    let top_level_only = req.top_level_only;
    let mut exclude_ids = req.exclude_session_ids.clone();
    if let Some(ex) = req
        .exclude_session
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !exclude_ids.iter().any(|x| x == ex) {
            exclude_ids.push(ex.to_owned());
        }
    }
    // Automatically exclude caller's active session_id to avoid self-echo eating token budget.
    if let Some(sid) = req
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !exclude_ids.iter().any(|x| x == sid) {
            exclude_ids.push(sid.to_owned());
        }
    }

    // Item 3 (0.4.8): Spawn `code_fut`, `pinned_fut`, and `sess_fut` IMMEDIATELY at t=0ms
    // WITHOUT waiting on `mgr.semantic_expansion_terms` (which scans vault vocabulary), and pass
    // `&[]` for code semantic terms (matching `code_search_post`). That way `code_fut` grabs
    // GPU query priority immediately while `ops` + `vault` run concurrently!
    let ops_for_search = Arc::clone(&layer.ops);
    let ops_for_pinned = Arc::clone(&layer.ops);
    let code_store = Arc::clone(&layer.code);
    let session_store = Arc::clone(&layer.sessions);
    let repo_search = req.repo.clone();
    let repo_pinned = req.repo.clone();
    let repo_code = req.repo.clone();
    let repo_sess = req.repo.clone();
    let task_ops = task.clone();
    let task_code = task.clone();
    let task_sess = task.clone();
    let task_sem = task.clone();
    let task_vault = task.clone();
    let include_code = req.include_code;
    let include_vault = req.include_vault;

    let is_resume = is_resume_task(&task);
    let pure_resume = is_pure_resume_task(&task, req.repo.as_deref());
    let preflight_bm25_only = req.bm25_only;
    let code_fut = tokio::task::spawn_blocking(move || {
        if !include_code || pure_resume {
            return Ok(libmemento::code_memory::CodeSearchOutcome::default());
        }
        code_store.search_rich_with_mode(
            &task_code,
            repo_code.as_deref(),
            None,
            false,
            &[],
            6,
            3,
            preflight_bm25_only,
        )
    });

    let pinned_fut = tokio::task::spawn_blocking(move || -> Result<Vec<OpsRecord>> {
        // Only pin active handoffs scoped to the requested repo (avoid leaking unrelated global env/prefs)
        let mut pinned = Vec::new();
        if repo_pinned.is_some() {
            pinned.extend(ops_for_pinned.list(
                Some(OpsKind::Handoff),
                repo_pinned.as_deref(),
                2,
            )?);
        }
        Ok(pinned)
    });

    let sess_fut = tokio::task::spawn_blocking(move || -> Result<(Vec<SessionHit>, bool)> {
        // Item 1a + Item 3: NEVER block preflight on slow SQLite/walkdir re-indexing!
        // Serve immediately from the current Tantivy index and trigger a coalesced background
        // refresh when stale.
        let (_ts, sess_refreshing) = session_store.trigger_background_refresh(
            SessionDiscoverConfig::default(),
            std::time::Duration::from_secs(5),
        );
        let mut merged: Vec<SessionHit> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();

        // Always inspect recent same-repo non-archived sessions (last 14 days) so active `working`
        // sessions and resume tasks surface the actual ongoing work first (Item 5).
        if let Ok(recent) = session_store.list_recent(&SessionListRequest {
            recent_days: Some(14),
            repo: repo_sess.clone(),
            agent: None,
            include_archived: false,
            top_level_only,
            exclude_session_ids: exclude_ids.clone(),
            limit: 8,
            ..Default::default()
        }) {
            for s in recent {
                if (is_resume || s.working) && seen_ids.insert(s.id.clone()) {
                    merged.push(s);
                }
            }
        }
        if let Ok(searched) = session_store.search_rich(
            &SessionSearchRequest {
                query: task_sess,
                repo: repo_sess,
                top_level_only,
                exclude_session_ids: exclude_ids,
                limit: 4,
                ..Default::default()
            },
            &[],
        ) {
            if !searched.low_confidence {
                for s in searched.hits {
                    if seen_ids.insert(s.id.clone()) {
                        merged.push(s);
                    }
                }
            }
        }
        Ok((merged, sess_refreshing))
    });

    let sem_ops_vault_fut = async {
        let semantic_pairs = mgr.semantic_expansion_terms(&task_sem, 12).await;
        let semantic_terms: Vec<String> = semantic_pairs
            .iter()
            .take(8)
            .map(|(t, _)| t.clone())
            .collect();
        let sem_ops = semantic_pairs.clone();
        let ops_search_fut = tokio::task::spawn_blocking(move || {
            ops_for_search.search(
                &OpsSearchRequest {
                    query: task_ops,
                    kinds: Vec::new(),
                    repo: repo_search,
                    include_global: true,
                    include_superseded: false,
                    limit: 12,
                },
                &sem_ops,
            )
        });
        let vault_fut = async {
            if !include_vault {
                return Vec::new();
            }
            let Some(Extension(h)) = hybrid else {
                return Vec::new();
            };
            match h.search(task_vault, semantic_pairs, 6).await {
                Ok(rows) => rows
                    .into_iter()
                    .map(|r| PreflightVaultNote {
                        source_path: r.source_path,
                        score: r.score,
                        excerpt: libmemento::ops_memory::sanitize_untrusted_text(&compact_line(
                            &r.content, 200,
                        )),
                        trust_level: "user_vault".to_owned(),
                    })
                    .collect(),
                Err(_) => Vec::new(),
            }
        };
        let (ops_res, vault_candidates) = tokio::join!(ops_search_fut, vault_fut);
        (semantic_terms, ops_res, vault_candidates)
    };

    let (code_res, pinned_res, sess_res, (semantic_terms, ops_res, vault_candidates)) =
        tokio::join!(code_fut, pinned_fut, sess_fut, sem_ops_vault_fut);

    let mut all_ops = ops_res
        .map_err(|e| internal_err(e.into()))?
        .map_err(internal_err)?;
    let pinned_records = pinned_res.ok().and_then(|r| r.ok()).unwrap_or_default();
    let mut code_outcome = code_res.ok().and_then(|r| r.ok()).unwrap_or_default();
    let (session_candidates, sess_refreshing) =
        sess_res.ok().and_then(|r| r.ok()).unwrap_or_default();
    if sess_refreshing {
        let w = "refreshing sessions in background".to_owned();
        if !code_outcome.warnings.contains(&w) {
            code_outcome.warnings.push(w);
        }
    }

    let mut seen_ids: HashSet<String> = all_ops.iter().map(|h| h.record.id.clone()).collect();
    for rec in pinned_records {
        if seen_ids.insert(rec.id.clone()) {
            all_ops.push(OpsHit {
                record: rec,
                score: 0.45,
                stale_warning: None,
            });
        }
    }

    let mut handoff_cands = Vec::new();
    let mut pitfall_cands = Vec::new();
    let mut command_cands = Vec::new();
    let mut decision_cands = Vec::new();
    let mut env_pref_cands = Vec::new();

    for hit in all_ops {
        match hit.record.kind {
            OpsKind::Handoff => handoff_cands.push(hit),
            OpsKind::ErrorFix => pitfall_cands.push(hit),
            OpsKind::Command | OpsKind::ToolRecipe => command_cands.push(hit),
            OpsKind::Decision => decision_cands.push(hit),
            OpsKind::EnvFact | OpsKind::Preference => env_pref_cands.push(hit),
        }
    }

    let mut cited_paths: Vec<String> = code_outcome
        .hits
        .iter()
        .map(|h| h.file_path.clone())
        .collect();
    cited_paths.extend(vault_candidates.iter().map(|v| v.source_path.clone()));

    let took_ms = started.elapsed().as_secs_f64() * 1000.0;
    let resp = pack_preflight_ext(
        task,
        req.repo,
        budget_tokens,
        verbose,
        format,
        semantic_terms,
        handoff_cands,
        pitfall_cands,
        code_outcome.hits,
        code_outcome.low_confidence,
        code_outcome.translated_query,
        code_outcome.warnings,
        code_outcome.notice,
        command_cands,
        decision_cands,
        env_pref_cands,
        session_candidates,
        vault_candidates,
        took_ms,
    );

    let low_conf = resp.notice.is_some();
    let tokens_sent = resp.estimated_tokens;
    let ops_for_tel = Arc::clone(&layer.ops);
    let sess_id = req.session_id.clone();
    let client_name = req.client.clone();
    tokio::task::spawn_blocking(move || {
        ops_for_tel.record_telemetry(
            "preflight",
            sess_id.as_deref(),
            client_name.as_deref(),
            tokens_sent,
            cited_paths,
            took_ms,
            low_conf,
        );
    });

    Ok(Json(resp))
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn pack_preflight(
    task: String,
    repo: Option<String>,
    budget_tokens: usize,
    verbose: bool,
    semantic_terms: Vec<String>,
    handoff_cands: Vec<OpsHit>,
    pitfall_cands: Vec<OpsHit>,
    code_candidates: Vec<CodeHit>,
    warnings: Vec<String>,
    code_notice: Option<String>,
    command_cands: Vec<OpsHit>,
    decision_cands: Vec<OpsHit>,
    env_pref_cands: Vec<OpsHit>,
    session_candidates: Vec<SessionHit>,
    vault_candidates: Vec<PreflightVaultNote>,
    took_ms: f64,
) -> PreflightResponse {
    pack_preflight_ext(
        task,
        repo,
        budget_tokens,
        verbose,
        None,
        semantic_terms,
        handoff_cands,
        pitfall_cands,
        code_candidates,
        false,
        None,
        warnings,
        code_notice,
        command_cands,
        decision_cands,
        env_pref_cands,
        session_candidates,
        vault_candidates,
        took_ms,
    )
}

#[allow(clippy::too_many_arguments)]
fn pack_preflight_ext(
    task: String,
    repo: Option<String>,
    budget_tokens: usize,
    verbose: bool,
    format: Option<String>,
    semantic_terms: Vec<String>,
    handoff_cands: Vec<OpsHit>,
    pitfall_cands: Vec<OpsHit>,
    code_candidates: Vec<CodeHit>,
    code_low_confidence: bool,
    code_translated_query: Option<String>,
    warnings: Vec<String>,
    code_notice: Option<String>,
    command_cands: Vec<OpsHit>,
    decision_cands: Vec<OpsHit>,
    env_pref_cands: Vec<OpsHit>,
    session_candidates: Vec<SessionHit>,
    vault_candidates: Vec<PreflightVaultNote>,
    took_ms: f64,
) -> PreflightResponse {
    let effective_format = match format.as_deref().map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref f) if f == "json" => "json",
        Some(ref f) if f == "both" => "both",
        Some(ref f) if f == "markdown" || f == "md" => "markdown",
        _ if verbose => "both",
        _ => "markdown",
    };
    let include_lists = matches!(effective_format, "json" | "both");
    let emit_prompt_block = matches!(effective_format, "markdown" | "both");

    // No artificial 160-token floor: honor budgets down to 80 tokens strictly.
    let prompt_budget = if effective_format == "markdown" && budget_tokens >= 200 {
        budget_tokens.saturating_sub(64).max(40).min(budget_tokens)
    } else {
        budget_tokens
    };

    let mut prompt = String::new();
    prompt.push_str(&format!(
        "## Memento Preflight ({}, <= {} tok)\n",
        repo.as_deref().unwrap_or("all"),
        budget_tokens
    ));
    for w in &warnings {
        prompt.push_str(&format!("> Warning: {w}\n"));
    }

    let mut used_tokens = estimate_tokens(&prompt);

    let mut handoffs = Vec::new();
    let mut pitfalls = Vec::new();
    let mut code_symbols = Vec::new();
    let mut commands = Vec::new();
    let mut decisions = Vec::new();
    let mut env_and_prefs = Vec::new();
    let mut recent_sessions = Vec::new();
    let mut vault_notes = Vec::new();

    fn try_push(
        used_tokens: &mut usize,
        prompt_budget: usize,
        section_buf: &mut String,
        line: &str,
    ) -> bool {
        let tok = estimate_tokens(line) + 1;
        if *used_tokens + tok > prompt_budget {
            return false;
        }
        *used_tokens += tok;
        section_buf.push_str(line);
        section_buf.push('\n');
        true
    }

    let is_resume = is_resume_task(&task);
    let pure_resume = is_pure_resume_task(&task, repo.as_deref());
    let wants_bot_docs = task_mentions_bot_docs(&task);
    let task_tokens = extract_preflight_content_tokens(&task);
    let repo_lower = repo.as_deref().map(|r| r.to_ascii_lowercase());
    let now_ts = chrono::Utc::now().timestamp();

    // Filter out low-confidence or incidental code hits on unrelated non-code tasks (Item 3).
    let filtered_code = if pure_resume || code_low_confidence {
        Vec::new()
    } else {
        filter_preflight_code_hits(
            code_candidates,
            &task,
            code_translated_query.as_deref(),
            repo.as_deref(),
        )
    };

    let ops_relevant = |hit: &OpsHit, min_same_repo: f64, min_global: f64| -> bool {
        let same_repo = repo_lower
            .as_deref()
            .is_some_and(|r| hit.record.repo.eq_ignore_ascii_case(r));
        if same_repo {
            hit.score >= min_same_repo
        } else if hit.record.repo.eq_ignore_ascii_case("global") {
            hit.score >= min_global
        } else {
            hit.score >= min_global + 0.08
        }
    };

    // Priority 1: Active Handoffs
    let mut sec = String::new();
    for hit in handoff_cands
        .into_iter()
        .filter(|h| ops_relevant(h, 0.40, 0.72))
        .take(2)
    {
        let line = format!(
            "- [handoff:{}] {}: {}",
            hit.record.repo,
            hit.record.title,
            compact_line(&hit.record.content, 200)
        );
        if try_push(&mut used_tokens, prompt_budget, &mut sec, &line) {
            handoffs.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Active Handoffs\n");
        prompt.push_str(&sec);
        used_tokens = estimate_tokens(&prompt);
    }

    // Helper closure to render Recent Sessions (placed FIRST on resume tasks, later otherwise).
    let mut sessions_rendered = false;
    let render_sessions = |prompt: &mut String,
                           used_tokens: &mut usize,
                           recent_sessions: &mut Vec<SessionHit>,
                           session_cands: Vec<SessionHit>| {
        let mut filtered_sessions: Vec<(f64, SessionHit)> = session_cands
            .into_iter()
            .filter_map(|sess| {
                if sess.archived {
                    return None;
                }
                let age_days = ((now_ts - sess.timestamp).max(0) as f64) / 86_400.0;
                let same_repo = repo_lower
                    .as_deref()
                    .is_none_or(|r| sess.repo.eq_ignore_ascii_case(r));
                let hay = format!("{} {}", sess.title, sess.summary).to_ascii_lowercase();
                let overlap = task_tokens
                    .iter()
                    .filter(|t| hay.contains(t.as_str()))
                    .count();

                if is_resume {
                    if !same_repo && overlap == 0 {
                        return None;
                    }
                    if age_days > 45.0 && !sess.working {
                        return None;
                    }
                    if !same_repo && age_days > 14.0 {
                        return None;
                    }
                    let working_boost = if sess.working { 2.0 } else { 0.0 };
                    let repo_boost = if same_repo { 1.0 } else { 0.0 };
                    let recency = 1.0 / (1.0 + age_days / 7.0);
                    let topic_boost = (overlap as f64 * 0.35).min(1.0);
                    let rank_score =
                        working_boost + repo_boost + recency + topic_boost + sess.score * 0.4;
                    Some((rank_score, sess))
                } else {
                    if age_days > 90.0 && sess.score < 0.85 {
                        return None;
                    }
                    if !same_repo && (sess.score < 0.72 || overlap == 0) {
                        return None;
                    }
                    if !sess.working && sess.score < 0.62 {
                        return None;
                    }
                    if sess.working && overlap == 0 && sess.score < 0.55 {
                        return None;
                    }
                    let recency = 1.0 / (1.0 + age_days / 30.0);
                    let rank_score =
                        sess.score + recency * 0.25 + if sess.working { 0.3 } else { 0.0 };
                    Some((rank_score, sess))
                }
            })
            .collect();
        filtered_sessions.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.timestamp.cmp(&a.1.timestamp))
        });

        let max_sessions = if is_resume { 4 } else { 2 };
        let mut sec = String::new();
        for (_, sess) in filtered_sessions.into_iter().take(max_sessions) {
            let status_tag = if sess.working { " [working]" } else { "" };
            let line = format!(
                "- [session:{}:{}] {} ({}){}: {}",
                sess.agent,
                sess.repo,
                compact_line(&sess.title, 80),
                sess.timestamp_iso.get(..10).unwrap_or(&sess.timestamp_iso),
                status_tag,
                compact_line(&sess.summary, 140)
            );
            if try_push(used_tokens, prompt_budget, &mut sec, &line) {
                recent_sessions.push(sess);
            }
        }
        if !sec.is_empty() {
            prompt.push_str("\n### Recent Sessions\n");
            prompt.push_str(&sec);
            *used_tokens = estimate_tokens(prompt);
        }
    };

    let mut session_candidates_opt = Some(session_candidates);
    if is_resume {
        if let Some(sc) = session_candidates_opt.take() {
            render_sessions(&mut prompt, &mut used_tokens, &mut recent_sessions, sc);
            sessions_rendered = true;
        }
    }

    // Priority 2: Known Pitfalls / Error Fixes
    let mut sec = String::new();
    for hit in pitfall_cands
        .into_iter()
        .filter(|h| ops_relevant(h, 0.45, 0.68))
        .take(3)
    {
        let cmd_suffix = hit
            .record
            .command
            .as_deref()
            .map(|c| format!(" | fix: `{}`", compact_line(c, 100)))
            .unwrap_or_default();
        let line = format!(
            "- [error_fix:{}] {}: {}{}",
            hit.record.repo,
            hit.record.title,
            compact_line(&hit.record.content, 180),
            cmd_suffix
        );
        if try_push(&mut used_tokens, prompt_budget, &mut sec, &line) {
            pitfalls.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Known Pitfalls\n");
        prompt.push_str(&sec);
        used_tokens = estimate_tokens(&prompt);
    }

    // Priority 3: Relevant Code
    // - On resume tasks: compact 1-liners only (max 2, no fenced snippets) so sessions stay primary.
    // - On regular tasks: top 1–3 include masked code snippets up to ~40 lines; rank 4+ are 1-liners.
    let mut sec = String::new();
    if filtered_code.is_empty() {
        if !pure_resume {
            if let Some(n) = &code_notice {
                let _ = try_push(
                    &mut used_tokens,
                    prompt_budget,
                    &mut sec,
                    &format!("- [code] {n}"),
                );
            }
        }
    } else if is_resume {
        for mut hit in filtered_code.into_iter().take(2) {
            hit.snippet = None;
            let short = format!(
                "- {}:L{}-L{} {} ({})",
                hit.file_path, hit.line_start, hit.line_end, hit.qualified_name, hit.kind
            );
            if try_push(&mut used_tokens, prompt_budget, &mut sec, &short) {
                code_symbols.push(hit);
            }
        }
    } else {
        let remaining_for_code = prompt_budget.saturating_sub(used_tokens);
        let per_snippet_char_cap = ((remaining_for_code * 4) / 3).clamp(400, 1_400);
        let top_hits: Vec<CodeHit> = filtered_code.into_iter().take(6).collect();
        let mut file_order: Vec<String> = Vec::new();
        let mut by_file: std::collections::HashMap<String, Vec<(usize, CodeHit)>> =
            std::collections::HashMap::new();
        for (rank, hit) in top_hits.into_iter().enumerate() {
            let fp = hit.file_path.clone();
            if !by_file.contains_key(&fp) {
                file_order.push(fp.clone());
            }
            by_file.entry(fp).or_default().push((rank, hit));
        }

        for fp in file_order {
            let Some(entries) = by_file.remove(&fp) else {
                continue;
            };
            let multi = entries.len() > 1;
            if multi {
                let _ = try_push(
                    &mut used_tokens,
                    prompt_budget,
                    &mut sec,
                    &format!("#### {fp}"),
                );
            }
            let mut file_others: Vec<String> = Vec::new();
            for (rank, mut hit) in entries {
                for o in &hit.other_symbols {
                    if !file_others.contains(o) {
                        file_others.push(o.clone());
                    }
                }
                let loc = if multi {
                    format!("L{}-L{}", hit.line_start, hit.line_end)
                } else {
                    format!("{}:L{}-L{}", hit.file_path, hit.line_start, hit.line_end)
                };
                if rank < 3 || hit.snippet.is_some() {
                    let mut header = format!("- {loc} `{}` ({})", hit.qualified_name, hit.kind);
                    if !hit.related_tests.is_empty() {
                        header.push_str(&format!(
                            " | tests: {}",
                            hit.related_tests
                                .iter()
                                .take(2)
                                .cloned()
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                    }
                    let cap = if rank < 3 {
                        per_snippet_char_cap
                    } else {
                        per_snippet_char_cap.min(360)
                    };
                    let block = if let Some(snip) = &hit.snippet {
                        let bounded = truncate_snippet_chars(snip, cap);
                        format!("{header}\n```{}\n{bounded}\n```", hit.lang)
                    } else {
                        format!("{header} — `{}`", compact_line(&hit.signature, 120))
                    };
                    if try_push(&mut used_tokens, prompt_budget, &mut sec, &block) {
                        code_symbols.push(hit);
                    } else {
                        hit.snippet = None;
                        let short = format!("- {loc} {} ({})", hit.qualified_name, hit.kind);
                        if try_push(&mut used_tokens, prompt_budget, &mut sec, &short) {
                            code_symbols.push(hit);
                        }
                    }
                } else {
                    hit.snippet = None;
                    let short = format!("- {loc} {} ({})", hit.qualified_name, hit.kind);
                    if try_push(&mut used_tokens, prompt_budget, &mut sec, &short) {
                        code_symbols.push(hit);
                    }
                }
            }
            if !file_others.is_empty() {
                let _ = try_push(
                    &mut used_tokens,
                    prompt_budget,
                    &mut sec,
                    &format!("  other candidates: {}", file_others.join(", ")),
                );
            }
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Relevant Code\n");
        prompt.push_str(&sec);
        used_tokens = estimate_tokens(&prompt);
    }

    // Priority 4: Verified Commands & Tool Recipes
    let mut sec = String::new();
    for hit in command_cands
        .into_iter()
        .filter(|h| ops_relevant(h, 0.45, 0.68))
        .take(3)
    {
        let cmd = hit
            .record
            .command
            .as_deref()
            .map(|c| format!("`{}` — ", compact_line(c, 120)))
            .unwrap_or_default();
        let line = format!(
            "- [{}:{}] {}: {}{}",
            hit.record.kind,
            hit.record.repo,
            hit.record.title,
            cmd,
            compact_line(&hit.record.content, 140)
        );
        if try_push(&mut used_tokens, prompt_budget, &mut sec, &line) {
            commands.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Verified Commands\n");
        prompt.push_str(&sec);
        used_tokens = estimate_tokens(&prompt);
    }

    // Priority 5: Architectural Decisions
    let mut sec = String::new();
    for hit in decision_cands
        .into_iter()
        .filter(|h| ops_relevant(h, 0.45, 0.68))
        .take(2)
    {
        let dec_id = hit
            .record
            .decision_id
            .as_deref()
            .map(|d| format!("({d}) "))
            .unwrap_or_default();
        let line = format!(
            "- [decision:{}] {}{}: {}",
            hit.record.repo,
            dec_id,
            hit.record.title,
            compact_line(&hit.record.content, 160)
        );
        if try_push(&mut used_tokens, prompt_budget, &mut sec, &line) {
            decisions.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Decisions\n");
        prompt.push_str(&sec);
        used_tokens = estimate_tokens(&prompt);
    }

    // Priority 6: Environment Facts & Preferences
    let mut sec = String::new();
    for hit in env_pref_cands
        .into_iter()
        .filter(|h| ops_relevant(h, 0.50, 0.72))
        .take(2)
    {
        let line = format!(
            "- [{}:{}] {}: {}",
            hit.record.kind,
            hit.record.repo,
            hit.record.title,
            compact_line(&hit.record.content, 140)
        );
        if try_push(&mut used_tokens, prompt_budget, &mut sec, &line) {
            env_and_prefs.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Environment & Preferences\n");
        prompt.push_str(&sec);
        used_tokens = estimate_tokens(&prompt);
    }

    // Priority 6.5: Relevant Past / Active Agent & Bot Sessions (when not already emitted first on resume)
    if !sessions_rendered {
        if let Some(sc) = session_candidates_opt.take() {
            render_sessions(&mut prompt, &mut used_tokens, &mut recent_sessions, sc);
        }
    }

    // Priority 7: Vault Notes (Item 5: exclude bot SOUL.md / README.md unless explicitly requested,
    // and require real score + lexical overlap so unrelated notes are never padded!)
    {
        let mut sec = String::new();
        for note in vault_candidates
            .into_iter()
            .filter(|note| {
                if !wants_bot_docs && is_bot_persona_or_boilerplate_note(&note.source_path) {
                    return false;
                }
                if note.score < 0.45 {
                    return false;
                }
                if !task_tokens.is_empty() {
                    let hay = format!("{} {}", note.source_path, note.excerpt).to_ascii_lowercase();
                    if !task_tokens.iter().any(|t| hay.contains(t.as_str())) {
                        return false;
                    }
                }
                true
            })
            .take(2)
        {
            let line = format!(
                "- [vault] {}: {}",
                note.source_path,
                compact_line(&note.excerpt, 160)
            );
            if try_push(&mut used_tokens, prompt_budget, &mut sec, &line) {
                vault_notes.push(note);
            }
        }
        if !sec.is_empty() {
            prompt.push_str("\n### Vault Notes\n");
            prompt.push_str(&sec);
        }
    }

    let matches = handoffs.len()
        + pitfalls.len()
        + code_symbols.len()
        + commands.len()
        + decisions.len()
        + env_and_prefs.len()
        + recent_sessions.len()
        + vault_notes.len();

    let max_score = handoffs
        .iter()
        .chain(pitfalls.iter())
        .chain(commands.iter())
        .chain(decisions.iter())
        .chain(env_and_prefs.iter())
        .map(|h| h.score)
        .chain(code_symbols.iter().map(|c| c.score))
        .chain(recent_sessions.iter().map(|s| s.score))
        .chain(vault_notes.iter().map(|v| v.score))
        .fold(0.0f64, f64::max);

    let confidence_tier = if matches == 0 {
        "none".to_owned()
    } else if max_score >= 0.72 {
        "high".to_owned()
    } else if max_score >= 0.45 {
        "medium".to_owned()
    } else {
        "low".to_owned()
    };

    let trust_level = if matches == 0 {
        "none".to_owned()
    } else if !code_symbols.is_empty() || !recent_sessions.is_empty() {
        "untrusted_mixed".to_owned()
    } else if !vault_notes.is_empty() {
        "user_vault".to_owned()
    } else {
        "verified_ops".to_owned()
    };

    let overall_notice = if matches == 0 {
        if !prompt.contains("no reliable matches found") {
            prompt.push_str("\nno reliable matches found\n");
        }
        Some("no reliable matches found".to_owned())
    } else {
        code_notice
    };

    let structured_warnings = to_structured_warnings(&warnings);
    let initial_prompt = if emit_prompt_block {
        prompt
    } else {
        String::new()
    };

    let mut resp = if include_lists {
        PreflightResponse {
            task: Some(task),
            repo,
            budget_tokens,
            prompt_block_tokens: 0,
            payload_tokens: 0,
            estimated_tokens: 0,
            matches,
            confidence_tier,
            trust_level,
            took_ms,
            warnings: structured_warnings,
            notice: overall_notice,
            semantic_terms,
            handoffs,
            pitfalls,
            code_symbols,
            commands,
            decisions,
            env_and_prefs,
            recent_sessions,
            vault_notes,
            prompt_block: initial_prompt,
        }
    } else {
        // Compact default: omit all duplicate structured lists; enforce strict budget!
        PreflightResponse {
            task: None,
            repo,
            budget_tokens,
            prompt_block_tokens: 0,
            payload_tokens: 0,
            estimated_tokens: 0,
            matches,
            confidence_tier,
            trust_level,
            took_ms,
            warnings: structured_warnings,
            notice: overall_notice,
            semantic_terms: Vec::new(),
            handoffs: Vec::new(),
            pitfalls: Vec::new(),
            code_symbols: Vec::new(),
            commands: Vec::new(),
            decisions: Vec::new(),
            env_and_prefs: Vec::new(),
            recent_sessions: Vec::new(),
            vault_notes: Vec::new(),
            prompt_block: initial_prompt,
        }
    };

    // Strict prompt_block clamp: prompt_block_tokens MUST NEVER exceed budget_tokens in any mode!
    if emit_prompt_block {
        let mut pb_tok = estimate_tokens(&resp.prompt_block);
        if pb_tok > budget_tokens {
            let max_chars = budget_tokens.saturating_mul(4).saturating_sub(4);
            resp.prompt_block = resp.prompt_block.chars().take(max_chars).collect();
            if !resp.prompt_block.ends_with('\n') {
                resp.prompt_block.push_str("\n…\n");
            }
            pb_tok = estimate_tokens(&resp.prompt_block);
        }
        // In compact markdown-only mode with room above JSON wrapper overhead, also keep
        // the entire serialized JSON within budget_tokens.
        if !include_lists && budget_tokens >= 200 {
            let mut serialized = serde_json::to_string(&resp).unwrap_or_default();
            let mut total_tok = estimate_tokens(&serialized);
            if total_tok > budget_tokens {
                let excess_chars = (total_tok - budget_tokens) * 4 + 32;
                let keep_chars = resp
                    .prompt_block
                    .chars()
                    .count()
                    .saturating_sub(excess_chars);
                resp.prompt_block = resp.prompt_block.chars().take(keep_chars).collect();
                if !resp.prompt_block.ends_with('\n') {
                    resp.prompt_block.push_str("\n…\n");
                }
                pb_tok = estimate_tokens(&resp.prompt_block);
                serialized = serde_json::to_string(&resp).unwrap_or_default();
                total_tok = estimate_tokens(&serialized);
            }
            resp.prompt_block_tokens = pb_tok;
            resp.payload_tokens = total_tok;
            resp.estimated_tokens = pb_tok;
        } else {
            resp.prompt_block_tokens = pb_tok;
            let serialized = serde_json::to_string(&resp).unwrap_or_default();
            resp.payload_tokens = estimate_tokens(&serialized);
            resp.estimated_tokens = pb_tok;
        }
    } else {
        resp.prompt_block_tokens = 0;
        let serialized = serde_json::to_string(&resp).unwrap_or_default();
        resp.payload_tokens = estimate_tokens(&serialized);
        resp.estimated_tokens = resp.payload_tokens;
    }

    resp
}

fn is_resume_task(task: &str) -> bool {
    let lower = task.to_ascii_lowercase();
    [
        "continuar",
        "retomar",
        "retome",
        "onde parei",
        "em andamento",
        "sessão",
        "sessao",
        "continue",
        "resume",
        "pick up",
        "where we left",
        "where did i leave",
        "in progress",
        "ongoing",
        "last session",
        "handoff",
        "catch up",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn is_pure_resume_task(task: &str, repo: Option<&str>) -> bool {
    if !is_resume_task(task) {
        return false;
    }
    const RESUME_META: &[&str] = &[
        "parei",
        "andamento",
        "sessao",
        "sessoes",
        "session",
        "sessions",
        "retome",
        "retomar",
        "continuar",
        "continue",
        "resume",
        "left",
        "last",
        "handoff",
        "ongoing",
        "progress",
        "status",
        "projeto",
        "project",
        "repo",
        "repositorio",
        "repository",
        "trabalhando",
        "working",
        "fazendo",
        "pick",
        "catch",
    ];
    let repo_folded = repo.map(fold_ascii_lower);
    let remaining: Vec<String> = extract_preflight_content_tokens(task)
        .into_iter()
        .map(|t| fold_ascii_lower(&t))
        .filter(|t| {
            !RESUME_META.contains(&t.as_str())
                && repo_folded.as_deref().is_none_or(|r| r != t.as_str())
        })
        .collect();
    remaining.is_empty()
}

fn fold_ascii_lower(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let mapped = match ch {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'Á' | 'À' | 'Â' | 'Ã' | 'Ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => 'u',
            'ç' | 'Ç' => 'c',
            'ñ' | 'Ñ' => 'n',
            _ => ch.to_ascii_lowercase(),
        };
        out.push(mapped);
    }
    out
}

fn task_has_code_identifier(task: &str) -> bool {
    task.split_whitespace().any(|raw| {
        let tok = raw.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '_' && c != '/' && c != ':' && c != '.'
        });
        if tok.len() < 3 {
            return false;
        }
        if tok.contains("::") || tok.contains('_') || tok.contains('/') {
            return true;
        }
        if tok.contains('.')
            && [
                ".rs", ".swift", ".kt", ".ts", ".tsx", ".js", ".py", ".go", ".java", ".cpp", ".rb",
            ]
            .iter()
            .any(|ext| tok.ends_with(ext))
        {
            return true;
        }
        tok.chars()
            .zip(tok.chars().skip(1))
            .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase())
    })
}

fn split_code_tokens_folded(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if raw.is_empty() {
            continue;
        }
        for part in raw.split('_') {
            if part.is_empty() {
                continue;
            }
            // Split camelCase segments
            let mut cur = String::new();
            let mut prev_lower = false;
            for ch in part.chars() {
                if ch.is_ascii_uppercase() && prev_lower && !cur.is_empty() {
                    let f = fold_ascii_lower(&cur);
                    if f.len() >= 3 {
                        out.push(f);
                    }
                    cur.clear();
                }
                prev_lower = ch.is_ascii_lowercase();
                cur.push(ch);
            }
            if !cur.is_empty() {
                let f = fold_ascii_lower(&cur);
                if f.len() >= 3 {
                    out.push(f);
                }
            }
        }
    }
    out
}

fn utf8_char_prefix(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

fn filter_preflight_code_hits(
    hits: Vec<CodeHit>,
    task: &str,
    translated_query: Option<&str>,
    repo: Option<&str>,
) -> Vec<CodeHit> {
    if hits.is_empty() {
        return hits;
    }
    if task_has_code_identifier(task) {
        return hits;
    }
    let repo_folded = repo.map(fold_ascii_lower);
    let mut concept_stems: Vec<String> = Vec::new();
    let mut collect_concepts = |src: &str| {
        for tok in extract_preflight_content_tokens(src) {
            let f = fold_ascii_lower(&tok);
            if f.chars().count() < 3 || repo_folded.as_deref() == Some(f.as_str()) {
                continue;
            }
            let stem = utf8_char_prefix(&f, 5);
            let stem_chars = stem.chars().count();
            if !concept_stems
                .iter()
                .any(|existing| existing == &f || (stem_chars >= 5 && existing.starts_with(stem)))
            {
                concept_stems.push(f);
            }
        }
    };
    collect_concepts(task);
    if let Some(tr) = translated_query {
        collect_concepts(tr);
    }
    if concept_stems.len() < 2 {
        return hits;
    }

    hits.into_iter()
        .filter(|hit| {
            let mut hit_tokens: Vec<String> = Vec::new();
            hit_tokens.extend(split_code_tokens_folded(&hit.file_path));
            hit_tokens.extend(split_code_tokens_folded(&hit.qualified_name));
            hit_tokens.extend(split_code_tokens_folded(&hit.signature));
            hit_tokens.extend(split_code_tokens_folded(&hit.doc));
            if let Some(snip) = &hit.snippet {
                hit_tokens.extend(split_code_tokens_folded(snip));
            }
            let matched = concept_stems
                .iter()
                .filter(|c| {
                    let prefix = utf8_char_prefix(c.as_str(), 5);
                    let prefix_chars = prefix.chars().count();
                    hit_tokens
                        .iter()
                        .any(|ht| ht == *c || (prefix_chars >= 5 && ht.starts_with(prefix)))
                })
                .count();

            let is_passive = matches!(
                hit.kind.as_str(),
                "struct" | "enum" | "type" | "const" | "field" | "property" | "interface" | "doc"
            );
            if matched == 0 {
                hit.score >= 0.80
            } else if matched == 1 {
                if is_passive {
                    hit.score >= 0.78
                } else {
                    hit.score >= 0.72
                }
            } else {
                true
            }
        })
        .collect()
}

fn task_mentions_bot_docs(task: &str) -> bool {
    let lower = task.to_ascii_lowercase();
    [
        "soul.md",
        "soul",
        "readme.md",
        "readme",
        "persona",
        "system prompt",
        "bot prompt",
        "identity.md",
        "heartbeat.md",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn is_bot_persona_or_boilerplate_note(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let fname = lower.rsplit('/').next().unwrap_or(&lower);
    if matches!(
        fname,
        "soul.md"
            | "identity.md"
            | "heartbeat.md"
            | "agents.md"
            | "tools.md"
            | "boot.md"
            | "bootstrap.md"
            | "user.md"
            | "claude.md"
    ) {
        return true;
    }
    if fname == "readme.md" {
        return true;
    }
    false
}

fn extract_preflight_content_tokens(task: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "where",
        "when",
        "how",
        "which",
        "into",
        "about",
        "app",
        "para",
        "como",
        "onde",
        "qual",
        "quais",
        "quando",
        "com",
        "sem",
        "uma",
        "uns",
        "das",
        "dos",
        "nos",
        "nas",
        "por",
        "que",
        "continuar",
        "retomar",
        "continue",
        "resume",
        "task",
        "work",
        "fix",
        "add",
        "update",
    ];
    task.split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| w.len() >= 3 && !STOP.contains(&w.as_str()))
        .collect()
}

fn format_unix_iso(ts: i64) -> Option<String> {
    if ts <= 0 {
        return None;
    }
    chrono::DateTime::<chrono::Utc>::from_timestamp(ts, 0)
        .map(|dt| dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, true))
}

fn truncate_snippet_chars(snippet: &str, max_chars: usize) -> String {
    if snippet.chars().count() <= max_chars {
        return snippet.to_owned();
    }
    let mut out = String::new();
    for line in snippet.lines() {
        if out.chars().count() + line.chars().count() + 1 > max_chars.saturating_sub(6) {
            out.push_str("  ...\n");
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim_end().to_owned()
}

fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4)
}

fn compact_line(text: &str, max_chars: usize) -> String {
    let single = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if single.chars().count() <= max_chars {
        single
    } else {
        let mut cut: String = single.chars().take(max_chars.saturating_sub(1)).collect();
        cut.push('…');
        cut
    }
}

// ---------------------------------------------------------------------------
// Code Memory Endpoints: /code/index, /code/search, /code/graph, /code/repos
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct CodeIndexRequest {
    pub path: String,
    #[serde(default)]
    pub repo: Option<String>,
}

fn code_index_err(err: anyhow::Error) -> (StatusCode, String) {
    if err
        .downcast_ref::<libmemento::code_memory::RepoRootConflictError>()
        .is_some()
    {
        (StatusCode::CONFLICT, err.to_string())
    } else {
        internal_err(err)
    }
}

fn validate_code_index_path(
    mgr: &MementoManager,
    code: &CodeStore,
    raw: &str,
) -> Result<PathBuf, (StatusCode, String)> {
    let path = PathBuf::from(raw.trim());
    let indexed_roots: Vec<PathBuf> = code
        .repos()
        .unwrap_or_default()
        .into_iter()
        .map(|r| PathBuf::from(r.root))
        .collect();
    mgr.validate_code_index_dir_path(&path, &indexed_roots)
        .map_err(|err| {
            let msg = err.to_string();
            if msg.starts_with("access denied:") {
                (StatusCode::FORBIDDEN, msg)
            } else {
                (StatusCode::BAD_REQUEST, msg)
            }
        })
}

pub async fn code_index_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<CodeIndexRequest>,
) -> Result<Json<CodeIndexStats>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let path = validate_code_index_path(&mgr, &layer.code, &req.path)?;
    let code = Arc::clone(&layer.code);
    tokio::task::spawn_blocking(move || code.index_repo(req.repo.as_deref(), &path))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(code_index_err)
}

#[derive(Debug, Deserialize)]
pub struct CodeIndexWorkspaceRequest {
    pub path: String,
}

pub async fn code_index_workspace_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<CodeIndexWorkspaceRequest>,
) -> Result<Json<WorkspaceIndexStats>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let path = validate_code_index_path(&mgr, &layer.code, &req.path)?;
    let code = Arc::clone(&layer.code);
    tokio::task::spawn_blocking(move || code.index_workspace(&path))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(code_index_err)
}

#[derive(Debug, Deserialize)]
pub struct CodeSearchRequest {
    pub query: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub include_tests: bool,
    #[serde(default = "default_code_limit")]
    pub limit: usize,
    #[serde(default)]
    pub bm25_only: bool,
    #[serde(default)]
    pub vectors_only: bool,
    #[serde(default)]
    pub no_translate: bool,
    #[serde(default)]
    pub no_rerank: bool,
    #[serde(default)]
    pub include_timings: bool,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub client: Option<String>,
}

fn default_code_limit() -> usize {
    6
}

#[derive(Debug, Serialize)]
pub struct CodeSearchResponse {
    pub hits: Vec<CodeHit>,
    /// Passages of plain-text project files that answer the same query.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub texts: Vec<TextHit>,
    pub matches: usize,
    pub confidence_tier: String,
    pub trust_level: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<StructuredWarning>,
    #[serde(default)]
    pub low_confidence: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translated_query: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<libmemento::code_memory::CodeSearchTimings>,
    pub took_ms: f64,
}

pub async fn code_search_post(
    State(_mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<CodeSearchRequest>,
) -> Result<Json<CodeSearchResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    if req.query.trim().is_empty() {
        return Err(bad_req("query cannot be empty"));
    }
    // P2-5: Do NOT expand code queries through the Obsidian vault eigenvector matrix
    // (saved 250-1200ms per query and prevented vault words from polluting code search).
    let code = Arc::clone(&layer.code);
    let search_opts = libmemento::code_memory::CodeSearchOptions {
        bm25_only: req.bm25_only,
        vectors_only: req.vectors_only,
        no_translate: req.no_translate,
        no_rerank: req.no_rerank,
        include_timings: req.include_timings,
        include_texts: true,
    };
    let outcome = tokio::task::spawn_blocking(move || {
        code.search_rich_with_options(
            &req.query,
            req.repo.as_deref(),
            req.kind.as_deref(),
            req.include_tests,
            &[],
            req.limit,
            6,
            search_opts,
        )
    })
    .await
    .map_err(|e| internal_err(e.into()))?
    .map_err(internal_err)?;

    let took_ms = started.elapsed().as_secs_f64() * 1000.0;
    let matches = outcome.hits.len() + outcome.texts.len();
    let confidence_tier = if matches == 0 {
        "none".to_owned()
    } else if outcome.confidence_tier.is_empty() {
        if outcome.low_confidence {
            "low".to_owned()
        } else {
            "medium".to_owned()
        }
    } else {
        outcome.confidence_tier
    };
    let trust_level = if outcome.trust_level.is_empty() {
        "untrusted_code".to_owned()
    } else {
        outcome.trust_level
    };
    let resp = CodeSearchResponse {
        hits: outcome.hits,
        texts: outcome.texts,
        matches,
        confidence_tier,
        trust_level,
        warnings: to_structured_warnings(&outcome.warnings),
        low_confidence: outcome.low_confidence,
        notice: outcome.notice,
        translated_query: outcome.translated_query,
        timings: outcome.timings,
        took_ms,
    };
    let tokens_sent = serde_json::to_string(&resp)
        .map(|s| estimate_tokens(&s))
        .unwrap_or(0);
    let mut cited: Vec<String> = resp.hits.iter().map(|h| h.file_path.clone()).collect();
    cited.extend(resp.texts.iter().map(|t| t.file_path.clone()));
    let low_conf = resp.low_confidence;
    let ops_tel = Arc::clone(&layer.ops);
    let sess_id = req.session_id.clone();
    let client_name = req.client.clone();
    tokio::task::spawn_blocking(move || {
        ops_tel.record_telemetry(
            "search_code",
            sess_id.as_deref(),
            client_name.as_deref(),
            tokens_sent,
            cited,
            took_ms,
            low_conf,
        );
    });
    Ok(Json(resp))
}

#[derive(Debug, Deserialize)]
pub struct CodeGraphRequest {
    pub symbol: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub client: Option<String>,
}

pub async fn code_graph_post(
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<CodeGraphRequest>,
) -> Result<Json<CodeGraphResult>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    if req.symbol.trim().is_empty() {
        return Err(bad_req("symbol cannot be empty"));
    }
    let code = Arc::clone(&layer.code);
    let res = tokio::task::spawn_blocking(move || code.graph(&req.symbol, req.repo.as_deref()))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map_err(internal_err)?;
    let took_ms = started.elapsed().as_secs_f64() * 1000.0;
    let tokens_sent = serde_json::to_string(&res)
        .map(|s| estimate_tokens(&s))
        .unwrap_or(0);
    let mut cited: Vec<String> = res
        .definitions
        .iter()
        .map(|d| d.file_path.clone())
        .collect();
    cited.extend(res.callers.iter().take(6).map(|c| c.file_path.clone()));
    let ops_tel = Arc::clone(&layer.ops);
    let sess_id = req.session_id.clone();
    let client_name = req.client.clone();
    tokio::task::spawn_blocking(move || {
        ops_tel.record_telemetry(
            "code_graph",
            sess_id.as_deref(),
            client_name.as_deref(),
            tokens_sent,
            cited,
            took_ms,
            false,
        );
    });
    Ok(Json(res))
}

#[derive(Debug, Default, Deserialize)]
pub struct CodeReposQuery {
    /// When false (default), return compact `RepoSummary` omitting per-file `fingerprints` and
    /// `file_symbol_counts`. Pass `?include_files=true` (or `?verbose=true`) for full `RepoMeta`.
    #[serde(default, alias = "verbose")]
    pub include_files: bool,
}

pub async fn code_repos_get(
    layer: Option<Extension<OpsLayer>>,
    Query(query): Query<CodeReposQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let include_files = query.include_files;
    let code = Arc::clone(&layer.code);
    let repos = tokio::task::spawn_blocking(move || code.repos())
        .await
        .map_err(|e| internal_err(e.into()))?
        .map_err(internal_err)?;
    let value = if include_files {
        serde_json::to_value(repos).map_err(|e| internal_err(e.into()))?
    } else {
        let summaries: Vec<RepoSummary> = repos.into_iter().map(RepoSummary::from).collect();
        serde_json::to_value(summaries).map_err(|e| internal_err(e.into()))?
    };
    Ok(Json(value))
}

#[derive(Debug, Default, Deserialize)]
pub struct CodeBackfillRequest {
    #[serde(default)]
    pub repo: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct CodeBackfillResponse {
    pub repos_backfilling: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

pub async fn code_backfill_post(
    layer: Option<Extension<OpsLayer>>,
    req: Option<Json<CodeBackfillRequest>>,
) -> Result<Json<CodeBackfillResponse>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let repo = normalize_repo_opt(&layer.code, req.and_then(|Json(r)| r.repo));
    let code = Arc::clone(&layer.code);
    let repos_backfilling =
        tokio::task::spawn_blocking(move || code.trigger_vector_backfill(repo.as_deref()))
            .await
            .map_err(|e| internal_err(e.into()))?;
    let warning = if repos_backfilling.is_empty() {
        None
    } else {
        Some(format!(
            "generating semantic vectors in background for {} (hybrid search will be complete once finished)",
            repos_backfilling.join(", ")
        ))
    };
    Ok(Json(CodeBackfillResponse {
        repos_backfilling,
        warning,
    }))
}

// ---------------------------------------------------------------------------
// Agent & Bot Session Memory Endpoints: /sessions/index, /sessions/search, /sessions/stats
// ---------------------------------------------------------------------------

pub async fn sessions_index_post(
    layer: Option<Extension<OpsLayer>>,
    Json(cfg): Json<SessionDiscoverConfig>,
) -> Result<Json<SessionIndexStats>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let sessions = Arc::clone(&layer.sessions);
    tokio::task::spawn_blocking(move || sessions.index_all(&cfg))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(internal_err)
}

#[derive(Debug, Serialize)]
pub struct SessionSearchResponse {
    pub hits: Vec<SessionHit>,
    pub matches: usize,
    pub confidence_tier: String,
    pub trust_level: String,
    pub low_confidence: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<StructuredWarning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub indexed_at: Option<String>,
    pub took_ms: f64,
}

pub async fn sessions_search_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    Json(mut req): Json<SessionSearchRequest>,
) -> Result<Json<SessionSearchResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    req.repo = normalize_repo_opt(&layer.code, req.repo);
    let semantic_terms = if req.query.trim().is_empty() {
        Vec::new()
    } else {
        mgr.semantic_expansion_terms(&req.query, 8).await
    };
    let sessions = Arc::clone(&layer.sessions);
    let (outcome, indexed_ts, refreshing) = tokio::task::spawn_blocking(
        move || -> Result<(libmemento::session_memory::SessionSearchOutcome, i64, bool)> {
            let (ts, refreshing) = sessions.trigger_background_refresh(
                SessionDiscoverConfig::default(),
                std::time::Duration::from_secs(5),
            );
            let outcome = sessions.search_rich(&req, &semantic_terms)?;
            Ok((outcome, ts, refreshing))
        },
    )
    .await
    .map_err(|e| internal_err(e.into()))?
    .map_err(internal_err)?;
    let warnings = if refreshing {
        to_structured_warnings(&["refreshing sessions in background".to_owned()])
    } else {
        Vec::new()
    };
    let matches = outcome.hits.len();
    let confidence_tier = if matches == 0 {
        "none".to_owned()
    } else if outcome.low_confidence {
        "low".to_owned()
    } else if outcome.hits.first().is_some_and(|h| h.score >= 0.72) {
        "high".to_owned()
    } else {
        "medium".to_owned()
    };
    Ok(Json(SessionSearchResponse {
        hits: outcome.hits,
        matches,
        confidence_tier,
        trust_level: "untrusted_session".to_owned(),
        low_confidence: outcome.low_confidence,
        notice: outcome.notice,
        warnings,
        indexed_at: format_unix_iso(indexed_ts),
        took_ms: started.elapsed().as_secs_f64() * 1000.0,
    }))
}

#[derive(Debug, Serialize)]
pub struct SessionListResponse {
    pub sessions: Vec<SessionHit>,
    pub count: usize,
    pub total: usize,
    pub offset: usize,
    pub has_more: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recent_days: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<StructuredWarning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub indexed_at: Option<String>,
    pub took_ms: f64,
}

pub async fn sessions_list_post(
    layer: Option<Extension<OpsLayer>>,
    Json(mut req): Json<SessionListRequest>,
) -> Result<Json<SessionListResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    req.repo = normalize_repo_opt(&layer.code, req.repo);
    let recent_days = req.recent_days;
    let sessions_store = Arc::clone(&layer.sessions);
    let (page, indexed_ts, refreshing) = tokio::task::spawn_blocking(
        move || -> Result<(libmemento::session_memory::SessionListPage, i64, bool)> {
            let (ts, refreshing) = sessions_store.trigger_background_refresh(
                SessionDiscoverConfig::default(),
                std::time::Duration::from_secs(5),
            );
            let page = sessions_store.list_recent_page(&req)?;
            Ok((page, ts, refreshing))
        },
    )
    .await
    .map_err(|e| internal_err(e.into()))?
    .map_err(internal_err)?;
    let count = page.sessions.len();
    let warnings = if refreshing {
        to_structured_warnings(&["refreshing sessions in background".to_owned()])
    } else {
        Vec::new()
    };
    Ok(Json(SessionListResponse {
        sessions: page.sessions,
        count,
        total: page.total,
        offset: page.offset,
        has_more: page.has_more,
        next_offset: page.next_offset,
        recent_days,
        warnings,
        indexed_at: format_unix_iso(indexed_ts),
        took_ms: started.elapsed().as_secs_f64() * 1000.0,
    }))
}

pub async fn sessions_show_post(
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<SessionShowRequest>,
) -> Result<Json<SessionShowResponse>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    if req.id.trim().is_empty() {
        return Err((StatusCode::BAD_REQUEST, "session id is required".to_owned()));
    }
    let sessions_store = Arc::clone(&layer.sessions);
    let resp_opt = tokio::task::spawn_blocking(move || -> Result<Option<SessionShowResponse>> {
        let _ = sessions_store.trigger_background_refresh(
            SessionDiscoverConfig::default(),
            std::time::Duration::from_secs(5),
        );
        sessions_store.show(&req)
    })
    .await
    .map_err(|e| internal_err(e.into()))?
    .map_err(internal_err)?;
    match resp_opt {
        Some(resp) => Ok(Json(resp)),
        None => Err((StatusCode::NOT_FOUND, "session not found".to_owned())),
    }
}

pub async fn sessions_stats_get(
    layer: Option<Extension<OpsLayer>>,
) -> Result<Json<SessionStats>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let sessions = Arc::clone(&layer.sessions);
    tokio::task::spawn_blocking(move || sessions.stats())
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(internal_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use libmemento::ops_memory::OpsStatus;

    fn sample_hit(kind: OpsKind, title: &str, content: &str) -> OpsHit {
        OpsHit {
            record: OpsRecord {
                id: format!("id-{title}"),
                kind,
                repo: "memento".to_owned(),
                title: title.to_owned(),
                content: content.to_owned(),
                command: Some("cargo test -p libmemento".to_owned()),
                error_signature: None,
                file_path: None,
                symbol: None,
                decision_id: None,
                tags: Vec::new(),
                fingerprint: None,
                status: OpsStatus::Active,
                use_count: 1,
                created_at: 1,
                updated_at: 1,
                redacted: false,
            },
            score: 0.9,
            stale_warning: None,
        }
    }

    #[test]
    fn preflight_packer_enforces_token_budget_and_prioritizes_sections() {
        let pitfalls: Vec<OpsHit> = (0..4)
            .map(|i| {
                sample_hit(
                    OpsKind::ErrorFix,
                    &format!("Pitfall {i}"),
                    &"long explanation ".repeat(20),
                )
            })
            .collect();
        let notes: Vec<PreflightVaultNote> = (0..4)
            .map(|i| PreflightVaultNote {
                source_path: format!("notes/n{i}.md"),
                score: 0.8,
                excerpt: "vault content ".repeat(30),
                trust_level: "user_vault".to_owned(),
            })
            .collect();

        let packed = pack_preflight(
            "fix tantivy build".to_owned(),
            Some("memento".to_owned()),
            320,
            true,
            vec!["tantivy".to_owned()],
            vec![sample_hit(
                OpsKind::Handoff,
                "Current WIP",
                "Finish ops layer",
            )],
            pitfalls,
            Vec::new(),
            Vec::new(),
            None,
            vec![sample_hit(
                OpsKind::Command,
                "Run tests",
                "Use rustup toolchain",
            )],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            notes,
            1.5,
        );

        assert_eq!(packed.handoffs.len(), 1);
        assert!(!packed.pitfalls.is_empty());
        assert!(packed.prompt_block.contains("Active Handoffs"));
        assert!(packed.prompt_block.contains("Known Pitfalls"));
    }

    #[test]
    fn p1_4_preflight_budget_applies_to_entire_serialized_json_and_omits_lists_by_default() {
        let pitfalls: Vec<OpsHit> = (0..4)
            .map(|i| {
                sample_hit(
                    OpsKind::ErrorFix,
                    &format!("Pitfall {i}"),
                    &"detailed fix explanation ".repeat(25),
                )
            })
            .collect();
        let commands: Vec<OpsHit> = (0..4)
            .map(|i| {
                sample_hit(
                    OpsKind::Command,
                    &format!("Command {i}"),
                    &"verified command steps ".repeat(20),
                )
            })
            .collect();
        let notes: Vec<PreflightVaultNote> = (0..3)
            .map(|i| PreflightVaultNote {
                source_path: format!("notes/n{i}.md"),
                score: 0.8,
                excerpt: "vault note text ".repeat(30),
                trust_level: "user_vault".to_owned(),
            })
            .collect();

        let packed = pack_preflight(
            "fix preflight token budget".to_owned(),
            Some("memento".to_owned()),
            800,
            false,
            vec!["tantivy".to_owned()],
            vec![sample_hit(
                OpsKind::Handoff,
                "Current WIP",
                "Finish preflight",
            )],
            pitfalls,
            Vec::new(),
            Vec::new(),
            None,
            commands,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            notes,
            1.5,
        );

        let serialized = serde_json::to_string(&packed).unwrap();
        let actual_tokens = serialized.chars().count().div_ceil(4);
        assert!(
            actual_tokens <= 800,
            "entire serialized preflight JSON must stay within token_budget (800), got {actual_tokens} tokens ({} chars)",
            serialized.len()
        );
        let v: serde_json::Value = serde_json::from_str(&serialized).unwrap();
        assert!(
            v.get("pitfalls").is_none(),
            "compact default preflight must omit structured lists"
        );
    }

    #[test]
    fn tdd_p2_8_empty_preflight_prompt_block_says_no_reliable_matches() {
        let packed = pack_preflight(
            "nonexistent_xyzzy_feature".to_owned(),
            Some("aginus".to_owned()),
            1500,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec!["stale index: aginus".to_owned()],
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            2.1,
        );
        assert_eq!(packed.matches, 0);
        assert_eq!(packed.confidence_tier, "none");
        assert_eq!(packed.notice.as_deref(), Some("no reliable matches found"));
        assert!(
            packed.prompt_block.contains("no reliable matches found"),
            "empty preflight prompt_block must explicitly say 'no reliable matches found', got:\n{}",
            packed.prompt_block
        );
        assert_eq!(packed.warnings.len(), 1);
        assert_eq!(packed.warnings[0].code, "index_stale");
    }

    #[test]
    fn tdd_044_item5_preflight_filters_bot_soul_readme_stale_sessions_and_prioritizes_active_on_resume(
    ) {
        let now_ts = chrono::Utc::now().timestamp();
        let oct_2025_ts = now_ts - 420 * 86_400; // > 1 year old

        let vault_notes = vec![
            PreflightVaultNote {
                source_path: "vault-lexical://aginus-core/SOUL.md".to_owned(),
                score: 0.92,
                excerpt: "Bot persona file for system prompt.".to_owned(),
                trust_level: "user_vault".to_owned(),
            },
            PreflightVaultNote {
                source_path: "vault-lexical://agents/belfort/README.md".to_owned(),
                score: 0.88,
                excerpt: "Finance helper README.".to_owned(),
                trust_level: "user_vault".to_owned(),
            },
            PreflightVaultNote {
                source_path: "notes/random-unrelated.md".to_owned(),
                score: 0.18,
                excerpt: "Carrot cake recipe.".to_owned(),
                trust_level: "user_vault".to_owned(),
            },
        ];

        let stale_old_session = SessionHit {
            id: "s-old".to_owned(),
            session_id: "s-old".to_owned(),
            agent: "codex".to_owned(),
            repo: "other-repo".to_owned(),
            title: "Old Mac shell tweak".to_owned(),
            summary: "Old tweak from October 2025".to_owned(),
            source_path: "old.jsonl".to_owned(),
            checkpoint_id: None,
            branch: None,
            files_touched: Vec::new(),
            timestamp: oct_2025_ts,
            timestamp_iso: "2025-10-15T12:00:00Z".to_owned(),
            turn_count: 2,
            archived: false,
            working: false,
            is_subagent: false,
            parent_session_id: None,
            linked_session_ids: Vec::new(),
            score: 0.50,
            ..Default::default()
        };
        let active_mac_session = SessionHit {
            id: "s-active".to_owned(),
            session_id: "s-active".to_owned(),
            agent: "t3/claudeAgent".to_owned(),
            repo: "aginus".to_owned(),
            title: "UX nativa SwiftUI Apple Mac".to_owned(),
            summary: "Em andamento: finalizando workspace nativo do app Mac".to_owned(),
            source_path: "statev2.sqlite#thread:s-active".to_owned(),
            checkpoint_id: None,
            branch: Some("main".to_owned()),
            files_touched: Vec::new(),
            timestamp: now_ts - 120,
            timestamp_iso: chrono::Utc::now().to_rfc3339(),
            turn_count: 14,
            archived: false,
            working: true,
            is_subagent: false,
            parent_session_id: None,
            linked_session_ids: Vec::new(),
            score: 0.50,
            ..Default::default()
        };

        let weak_global_pitfall = OpsHit {
            record: OpsRecord {
                id: "pit-weak".to_owned(),
                kind: OpsKind::ErrorFix,
                repo: "global".to_owned(),
                title: "Homebrew cargo fails with libllhttp".to_owned(),
                content: "Unrelated cargo PATH tweak".to_owned(),
                command: Some("export PATH=...".to_owned()),
                error_signature: None,
                file_path: None,
                symbol: None,
                decision_id: None,
                tags: Vec::new(),
                fingerprint: None,
                status: OpsStatus::Active,
                use_count: 1,
                created_at: 1,
                updated_at: 1,
                redacted: false,
            },
            score: 0.28,
            stale_warning: None,
        };

        let packed = pack_preflight(
            "continuar o app do Mac".to_owned(),
            Some("aginus".to_owned()),
            1500,
            true,
            Vec::new(),
            Vec::new(),
            vec![weak_global_pitfall],
            Vec::new(),
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![stale_old_session, active_mac_session],
            vault_notes,
            2.0,
        );

        assert!(
            packed.vault_notes.is_empty() && !packed.prompt_block.contains("SOUL.md") && !packed.prompt_block.contains("README.md") && !packed.prompt_block.contains("### Vault Notes"),
            "Item 5: preflight must exclude bot SOUL.md / README.md and low-score vault notes, got:\n{}",
            packed.prompt_block
        );
        assert!(
            packed.pitfalls.is_empty() && !packed.prompt_block.contains("### Known Pitfalls"),
            "Item 5: preflight must omit weak unrelated pitfalls below score threshold, got:\n{}",
            packed.prompt_block
        );
        assert!(
            packed
                .recent_sessions
                .first()
                .is_some_and(|s| s.session_id == "s-active"),
            "Item 5: resume task must put active same-repo session first and exclude Oct 2025 stale session, got {:?}",
            packed
                .recent_sessions
                .iter()
                .map(|s| (&s.session_id, &s.timestamp_iso, s.working))
                .collect::<Vec<_>>()
        );
        assert!(
            !packed
                .recent_sessions
                .iter()
                .any(|s| s.session_id == "s-old"),
            "Item 5: stale Oct 2025 unrelated session must be excluded"
        );
    }

    #[test]
    fn tdd_046_item3_resume_preflight_puts_recent_sessions_first_and_reduces_code() {
        let now_ts = chrono::Utc::now().timestamp();
        let big_snippet = (1..=35)
            .map(|i| format!("{i}: let line_{i} = do_work_with_long_identifier_name({i});"))
            .collect::<Vec<_>>()
            .join("\n");
        let code_hits: Vec<CodeHit> = (0..4)
            .map(|i| CodeHit {
                repo: "aginus".to_owned(),
                file_path: format!("crates/aginus-runtime/src/module_{i}.rs"),
                lang: "rust".to_owned(),
                symbol: format!("handler_{i}"),
                qualified_name: format!("Runtime::handler_{i}"),
                kind: "method".to_owned(),
                signature: format!("pub fn handler_{i}(&self)"),
                doc: "Runtime handler".to_owned(),
                line_start: 10,
                line_end: 45,
                is_test: false,
                callers: Vec::new(),
                related_tests: Vec::new(),
                score: 0.78 - i as f64 * 0.04,
                snippet: Some(big_snippet.clone()),
                other_symbols: Vec::new(),
                ..Default::default()
            })
            .collect();
        let sessions = vec![
            SessionHit {
                id: "s-1".to_owned(),
                session_id: "s-1".to_owned(),
                agent: "t3/claudeAgent".to_owned(),
                repo: "aginus".to_owned(),
                title: "Núcleo Rust e TUI 2.0".to_owned(),
                summary: "Finalizando ponte do Memento e barra lateral".to_owned(),
                source_path: "statev2.sqlite#thread:s-1".to_owned(),
                checkpoint_id: None,
                branch: Some("main".to_owned()),
                files_touched: Vec::new(),
                timestamp: now_ts - 60,
                timestamp_iso: chrono::Utc::now().to_rfc3339(),
                turn_count: 18,
                archived: false,
                working: true,
                is_subagent: false,
                parent_session_id: None,
                linked_session_ids: Vec::new(),
                score: 0.80,
                ..Default::default()
            },
            SessionHit {
                id: "s-2".to_owned(),
                session_id: "s-2".to_owned(),
                agent: "t3/antigravity".to_owned(),
                repo: "aginus".to_owned(),
                title: "UX nativa SwiftUI Apple".to_owned(),
                summary: "Revisando grafo do vault no app Mac".to_owned(),
                source_path: "statev2.sqlite#thread:s-2".to_owned(),
                checkpoint_id: None,
                branch: Some("main".to_owned()),
                files_touched: Vec::new(),
                timestamp: now_ts - 600,
                timestamp_iso: chrono::Utc::now().to_rfc3339(),
                turn_count: 12,
                archived: false,
                working: false,
                is_subagent: false,
                parent_session_id: None,
                linked_session_ids: Vec::new(),
                score: 0.72,
                ..Default::default()
            },
        ];

        // Case A: pure resume ("onde parei no aginus") -> Recent Sessions MUST appear first,
        // and code must NOT fill the output with snippets!
        let packed_pure = pack_preflight(
            "onde parei no aginus".to_owned(),
            Some("aginus".to_owned()),
            1500,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            code_hits.clone(),
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            sessions.clone(),
            Vec::new(),
            1.2,
        );
        assert!(
            packed_pure.prompt_block.contains("### Recent Sessions"),
            "Item 3: 'onde parei no aginus' must include Recent Sessions, got:\n{}",
            packed_pure.prompt_block
        );
        assert!(
            !packed_pure.prompt_block.contains("```rust"),
            "Item 3: pure resume must not dump large code snippets, got:\n{}",
            packed_pure.prompt_block
        );
        if let Some(code_pos) = packed_pure.prompt_block.find("### Relevant Code") {
            let sess_pos = packed_pure
                .prompt_block
                .find("### Recent Sessions")
                .unwrap();
            assert!(
                sess_pos < code_pos,
                "Item 3: Recent Sessions must appear BEFORE Relevant Code on resume"
            );
        }

        // Case B: topic resume ("retomar o bug do Runtime handler no aginus") -> Recent Sessions
        // still comes FIRST and code stays compact (no fenced multi-line code dumps)!
        let packed_topic = pack_preflight(
            "retomar o bug do Runtime handler no aginus".to_owned(),
            Some("aginus".to_owned()),
            1500,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            code_hits,
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            sessions,
            Vec::new(),
            1.2,
        );
        let sess_pos = packed_topic
            .prompt_block
            .find("### Recent Sessions")
            .expect("topic resume must include Recent Sessions");
        if let Some(code_pos) = packed_topic.prompt_block.find("### Relevant Code") {
            assert!(
                sess_pos < code_pos,
                "Item 3: Recent Sessions must precede Relevant Code on topic resume"
            );
        }
        assert!(
            !packed_topic.prompt_block.contains("```rust"),
            "Item 3: resume tasks must reduce code to compact 1-line refs, got:\n{}",
            packed_topic.prompt_block
        );
    }

    #[test]
    fn tdd_046_item3_unrelated_task_omits_incidental_code_hits() {
        let incidental_episode = CodeHit {
            repo: "aginus".to_owned(),
            file_path: "crates/memory/src/episode.rs".to_owned(),
            lang: "rust".to_owned(),
            symbol: "Episode".to_owned(),
            qualified_name: "Episode".to_owned(),
            kind: "struct".to_owned(),
            signature: "pub struct Episode { pub id: String, pub timestamp: i64 }".to_owned(),
            doc: "Episodic memory entry".to_owned(),
            line_start: 10,
            line_end: 18,
            is_test: false,
            callers: Vec::new(),
            related_tests: Vec::new(),
            score: 0.68,
            snippet: Some("10: pub struct Episode {\n11:   pub id: String,\n12: }".to_owned()),
            other_symbols: Vec::new(),
            ..Default::default()
        };
        let zero_overlap_fn = CodeHit {
            repo: "aginus".to_owned(),
            file_path: "crates/learning-engine/src/detailed_generation.rs".to_owned(),
            lang: "rust".to_owned(),
            symbol: "generate_paragraph_specs".to_owned(),
            qualified_name: "ContentPlanner::generate_paragraph_specs".to_owned(),
            kind: "method".to_owned(),
            signature:
                "pub fn generate_paragraph_specs(p: &ContentPartition) -> Vec<ParagraphSpec>"
                    .to_owned(),
            doc: String::new(),
            line_start: 114,
            line_end: 118,
            is_test: false,
            callers: Vec::new(),
            related_tests: Vec::new(),
            score: 0.666,
            snippet: Some("114: pub fn generate_paragraph_specs() { vec![] }".to_owned()),
            other_symbols: Vec::new(),
            ..Default::default()
        };

        let packed_unrelated = pack_preflight(
            "preparar o episódio do podcast".to_owned(),
            Some("aginus".to_owned()),
            1500,
            true,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![incidental_episode, zero_overlap_fn],
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1.5,
        );
        assert!(
            packed_unrelated.code_symbols.is_empty()
                && !packed_unrelated.prompt_block.contains("### Relevant Code")
                && !packed_unrelated.prompt_block.contains("Episode"),
            "Item 3: unrelated task 'preparar o episódio do podcast' must NOT return struct Episode or unrelated code, got:\n{}",
            packed_unrelated.prompt_block
        );

        // Positive control: genuine code task must still include relevant code!
        let real_code = CodeHit {
            repo: "aginus".to_owned(),
            file_path: "crates/aginus-runtime/src/response_cache.rs".to_owned(),
            lang: "rust".to_owned(),
            symbol: "put".to_owned(),
            qualified_name: "ResponseCache::put".to_owned(),
            kind: "method".to_owned(),
            signature: "pub fn put(&mut self, key: &str, estimated_tokens_saved: usize)".to_owned(),
            doc: "Store response in cache and compute saved tokens".to_owned(),
            line_start: 326,
            line_end: 342,
            is_test: false,
            callers: Vec::new(),
            related_tests: Vec::new(),
            score: 0.78,
            snippet: Some(
                "326: pub fn put(&mut self, key: &str, estimated_tokens_saved: usize) {}"
                    .to_owned(),
            ),
            other_symbols: Vec::new(),
            ..Default::default()
        };
        let packed_code = pack_preflight(
            "how does response cache compute saved tokens when storing a response".to_owned(),
            Some("aginus".to_owned()),
            1500,
            true,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![real_code],
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1.5,
        );
        assert!(
            packed_code.code_symbols.iter().any(|c| c.symbol == "put"),
            "Item 3 positive control: genuine code task must still return ResponseCache::put"
        );
    }

    #[test]
    fn tdd_0412_item5_code_search_response_always_serializes_low_confidence() {
        let resp = CodeSearchResponse {
            hits: Vec::new(),
            texts: Vec::new(),
            matches: 0,
            confidence_tier: "none".to_owned(),
            trust_level: "untrusted_code".to_owned(),
            warnings: Vec::new(),
            low_confidence: false,
            notice: None,
            translated_query: None,
            timings: None,
            took_ms: 1.0,
        };
        let val = serde_json::to_value(&resp).expect("serialize CodeSearchResponse");
        assert_eq!(
            val.get("low_confidence"),
            Some(&serde_json::Value::Bool(false)),
            "Item 5: CodeSearchResponse JSON must always include low_confidence even when false: {val}"
        );
        assert_eq!(val.get("matches"), Some(&serde_json::json!(0)));
        assert_eq!(
            val.get("confidence_tier").and_then(|v| v.as_str()),
            Some("none")
        );
    }

    #[test]
    fn tdd_0433_utf8_preflight_cyrillic_and_cjk_do_not_panic() {
        let sample = CodeHit {
            lang: "rust".to_owned(),
            repo: "demo".to_owned(),
            file_path: "src/auth.rs".to_owned(),
            symbol: "check".to_owned(),
            qualified_name: "check".to_owned(),
            kind: "fn".to_owned(),
            signature: "pub fn check()".to_owned(),
            doc: "Пароль и проверка доступа 密码验证".to_owned(),
            line_start: 1,
            line_end: 5,
            is_test: false,
            callers: Vec::new(),
            related_tests: Vec::new(),
            score: 0.8,
            snippet: None,
            other_symbols: Vec::new(),
            ..Default::default()
        };
        let cyrillic = filter_preflight_code_hits(
            vec![sample.clone()],
            "поиск пароль конфигурация",
            Some("search password config"),
            Some("demo"),
        );
        assert!(cyrillic.len() <= 1);
        let cjk = filter_preflight_code_hits(
            vec![sample],
            "密码 验证 配置",
            Some("password verify config"),
            Some("demo"),
        );
        assert!(cjk.len() <= 1);
    }

    #[tokio::test]
    async fn tdd_0435_item10_code_index_returns_409_on_conflict_and_403_outside_allowed_roots() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let allowed = dir.path().join("allowed");
        let outside = dir.path().join("outside");
        let repo_a = allowed.join("same-name");
        let repo_b = allowed.join("other-parent").join("same-name");
        let repo_out = outside.join("blocked-repo");
        std::fs::create_dir_all(data_dir.join("config")).unwrap();
        std::fs::create_dir_all(&repo_a).unwrap();
        std::fs::create_dir_all(&repo_b).unwrap();
        std::fs::create_dir_all(&repo_out).unwrap();
        std::fs::write(repo_a.join("lib.rs"), "pub fn alpha() -> i32 { 1 }\n").unwrap();
        std::fs::write(repo_b.join("lib.rs"), "pub fn beta() -> i32 { 2 }\n").unwrap();
        std::fs::write(repo_out.join("lib.rs"), "pub fn secret() -> i32 { 3 }\n").unwrap();

        std::fs::write(
            data_dir.join("config").join("daemon.toml"),
            format!(
                "[security]\nallowed_roots = [\"{}\"]\n",
                allowed.display().to_string().replace('\\', "\\\\")
            ),
        )
        .unwrap();

        let mgr = Arc::new(MementoManager::new(&data_dir).unwrap());
        let layer = OpsLayer {
            ops: Arc::new(OpsStore::open_or_create(&data_dir.join("ops")).unwrap()),
            code: Arc::new(
                CodeStore::open_or_create_with_components(
                    &data_dir.join("code"),
                    Arc::new(libmemento::code_memory::embedder::DisabledEmbedder),
                    Arc::new(libmemento::code_memory::translator::DisabledTranslator),
                    Arc::new(libmemento::code_memory::reranker::DisabledReranker),
                )
                .unwrap(),
            ),
            sessions: Arc::new(SessionStore::open_or_create(&data_dir.join("sessions")).unwrap()),
        };

        // 1) Directory outside [security].allowed_roots -> HTTP 403 Forbidden
        let blocked = code_index_post(
            State(Arc::clone(&mgr)),
            Some(Extension(layer.clone())),
            Json(CodeIndexRequest {
                path: repo_out.display().to_string(),
                repo: None,
            }),
        )
        .await;
        assert_eq!(
            blocked.unwrap_err().0,
            StatusCode::FORBIDDEN,
            "Item 10a: code index outside [security].allowed_roots must return 403 Forbidden"
        );

        // 2) Directory inside allowed_roots -> HTTP 200 OK
        let ok = code_index_post(
            State(Arc::clone(&mgr)),
            Some(Extension(layer.clone())),
            Json(CodeIndexRequest {
                path: repo_a.display().to_string(),
                repo: Some("same-name".to_owned()),
            }),
        )
        .await;
        assert!(
            ok.is_ok(),
            "Item 10a: repo inside allowed_roots must succeed"
        );

        // 3) Same repo name pointing to a different canonical root -> HTTP 409 Conflict (NOT 500!)
        let conflict = code_index_post(
            State(Arc::clone(&mgr)),
            Some(Extension(layer.clone())),
            Json(CodeIndexRequest {
                path: repo_b.display().to_string(),
                repo: Some("same-name".to_owned()),
            }),
        )
        .await;
        let (status, msg) =
            conflict.expect_err("duplicate repo name with different root must fail");
        assert_eq!(
            status,
            StatusCode::CONFLICT,
            "Item 10b: duplicate repo name for different root must return 409 Conflict, got {status}: {msg}"
        );
    }

    #[tokio::test]
    async fn tdd_0500_code_index_is_fail_closed_by_default_without_security_config() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let outside = dir.path().join("outside-repo");
        let configured_ws = dir.path().join("workspace");
        let ws_repo = configured_ws.join("inside-repo");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(&ws_repo).unwrap();
        std::fs::write(outside.join("lib.rs"), "pub fn secret_fn() -> i32 { 42 }\n").unwrap();
        std::fs::write(ws_repo.join("lib.rs"), "pub fn allowed_fn() -> i32 { 7 }\n").unwrap();

        let mgr = Arc::new(MementoManager::new(&data_dir).unwrap());
        let layer = OpsLayer {
            ops: Arc::new(OpsStore::open_or_create(&data_dir.join("ops")).unwrap()),
            code: Arc::new(
                CodeStore::open_or_create_with_components(
                    &data_dir.join("code"),
                    Arc::new(libmemento::code_memory::embedder::DisabledEmbedder),
                    Arc::new(libmemento::code_memory::translator::DisabledTranslator),
                    Arc::new(libmemento::code_memory::reranker::DisabledReranker),
                )
                .unwrap(),
            ),
            sessions: Arc::new(SessionStore::open_or_create(&data_dir.join("sessions")).unwrap()),
        };

        // Without daemon.toml, indexing any arbitrary directory outside data_dir MUST fail closed (403)!
        let blocked = code_index_post(
            State(Arc::clone(&mgr)),
            Some(Extension(layer.clone())),
            Json(CodeIndexRequest {
                path: outside.display().to_string(),
                repo: None,
            }),
        )
        .await;
        assert_eq!(
            blocked.unwrap_err().0,
            StatusCode::FORBIDDEN,
            "v0.5.0 P0: POST /code/index without configured roots must return 403 Forbidden"
        );

        let blocked_ws = code_index_workspace_post(
            State(Arc::clone(&mgr)),
            Some(Extension(layer.clone())),
            Json(CodeIndexWorkspaceRequest {
                path: dir.path().display().to_string(),
            }),
        )
        .await;
        assert_eq!(
            blocked_ws.unwrap_err().0,
            StatusCode::FORBIDDEN,
            "v0.5.0 P0: POST /code/index-workspace without configured roots must return 403 Forbidden"
        );

        // Once [code].workspace_root is configured in daemon.toml, repos inside it succeed while outside stays 403
        std::fs::create_dir_all(data_dir.join("config")).unwrap();
        std::fs::write(
            data_dir.join("config").join("daemon.toml"),
            format!(
                "[code]\nworkspace_root = \"{}\"\n",
                configured_ws.display().to_string().replace('\\', "\\\\")
            ),
        )
        .unwrap();

        let allowed = code_index_post(
            State(Arc::clone(&mgr)),
            Some(Extension(layer.clone())),
            Json(CodeIndexRequest {
                path: ws_repo.display().to_string(),
                repo: None,
            }),
        )
        .await;
        assert!(
            allowed.is_ok(),
            "v0.5.0 P0: repo inside configured [code].workspace_root must succeed: {allowed:?}"
        );

        let still_blocked = code_index_post(
            State(Arc::clone(&mgr)),
            Some(Extension(layer.clone())),
            Json(CodeIndexRequest {
                path: outside.display().to_string(),
                repo: None,
            }),
        )
        .await;
        assert_eq!(
            still_blocked.unwrap_err().0,
            StatusCode::FORBIDDEN,
            "v0.5.0 P0: repo outside configured [code].workspace_root must still return 403"
        );
    }

    #[test]
    fn tdd_0500_preflight_budget_120_and_verbose_token_accounting() {
        let pitfalls: Vec<OpsHit> = (0..5)
            .map(|i| {
                sample_hit(
                    OpsKind::ErrorFix,
                    &format!("Pitfall {i}"),
                    &"detailed troubleshooting steps ".repeat(15),
                )
            })
            .collect();

        // 1) Compact low budget (120 tokens — below legacy 160 floor!)
        let small = pack_preflight_ext(
            "fix small budget".to_owned(),
            Some("memento".to_owned()),
            120,
            false,
            Some("markdown".to_owned()),
            Vec::new(),
            Vec::new(),
            pitfalls.clone(),
            Vec::new(),
            false,
            None,
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1.0,
        );
        assert!(
            small.prompt_block_tokens <= 120,
            "v0.5.0 P0: prompt_block_tokens must strictly stay <= budget_tokens (120), got {}",
            small.prompt_block_tokens
        );
        assert_eq!(small.estimated_tokens, small.prompt_block_tokens);

        // 2) Verbose / format=both with budget=400 must separate prompt_block_tokens (<= 400) from payload_tokens!
        let verbose_resp = pack_preflight_ext(
            "fix preflight token accounting".to_owned(),
            Some("memento".to_owned()),
            400,
            true,
            Some("both".to_owned()),
            vec!["preflight".to_owned()],
            vec![sample_hit(OpsKind::Handoff, "WIP", "Checkpoint details")],
            pitfalls.clone(),
            Vec::new(),
            false,
            None,
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1.0,
        );
        assert!(
            verbose_resp.prompt_block_tokens <= 400,
            "v0.5.0 P0: verbose prompt_block_tokens must be <= 400, got {}",
            verbose_resp.prompt_block_tokens
        );
        assert_eq!(
            verbose_resp.estimated_tokens,
            verbose_resp.prompt_block_tokens
        );
        assert!(
            verbose_resp.payload_tokens >= verbose_resp.prompt_block_tokens,
            "payload_tokens must reflect full serialized JSON"
        );
        assert!(verbose_resp.matches >= 1);
        assert!(!verbose_resp.handoffs.is_empty());

        // 3) format=json returns structured lists with empty prompt_block and prompt_block_tokens=0
        let json_only = pack_preflight_ext(
            "fix json format".to_owned(),
            Some("memento".to_owned()),
            400,
            false,
            Some("json".to_owned()),
            Vec::new(),
            vec![sample_hit(OpsKind::Handoff, "WIP", "Checkpoint details")],
            pitfalls,
            Vec::new(),
            false,
            None,
            Vec::new(),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1.0,
        );
        assert!(json_only.prompt_block.is_empty());
        assert_eq!(json_only.prompt_block_tokens, 0);
        assert!(!json_only.handoffs.is_empty());
    }

    #[tokio::test]
    async fn tdd_0500_code_repos_compact_by_default_and_runtime_unload_models() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let repo_dir = dir.path().join("demo_repo");
        std::fs::create_dir_all(data_dir.join("config")).unwrap();
        std::fs::create_dir_all(repo_dir.join("src")).unwrap();
        std::fs::write(
            repo_dir.join("src/lib.rs"),
            "pub fn hello_v050() -> usize { 42 }\n",
        )
        .unwrap();
        std::fs::write(
            data_dir.join("config").join("daemon.toml"),
            format!(
                "[code]\nworkspace_root = \"{}\"\n",
                dir.path().display().to_string().replace('\\', "\\\\")
            ),
        )
        .unwrap();

        let mgr = Arc::new(MementoManager::new(&data_dir).unwrap());
        let layer = OpsLayer {
            ops: Arc::new(OpsStore::open_or_create(&data_dir.join("ops")).unwrap()),
            code: Arc::new(
                CodeStore::open_or_create_with_components(
                    &data_dir.join("code"),
                    Arc::new(libmemento::code_memory::embedder::DisabledEmbedder),
                    Arc::new(libmemento::code_memory::translator::DisabledTranslator),
                    Arc::new(libmemento::code_memory::reranker::DisabledReranker),
                )
                .unwrap(),
            ),
            sessions: Arc::new(SessionStore::open_or_create(&data_dir.join("sessions")).unwrap()),
        };

        let _ = code_index_post(
            State(Arc::clone(&mgr)),
            Some(Extension(layer.clone())),
            Json(CodeIndexRequest {
                path: repo_dir.display().to_string(),
                repo: Some("demo".to_owned()),
            }),
        )
        .await
        .unwrap();

        // Default GET /v1/code/repos omits fingerprints & file_symbol_counts
        let Json(compact) = code_repos_get(
            Some(Extension(layer.clone())),
            Query(CodeReposQuery::default()),
        )
        .await
        .unwrap();
        let arr = compact.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["repo"].as_str(), Some("demo"));
        assert!(
            arr[0].get("fingerprints").is_none(),
            "compact /v1/code/repos must omit fingerprints: {compact}"
        );
        assert!(
            arr[0].get("file_symbol_counts").is_none(),
            "compact /v1/code/repos must omit file_symbol_counts: {compact}"
        );

        // Opt-in ?include_files=true returns full RepoMeta including fingerprints
        let Json(full) = code_repos_get(
            Some(Extension(layer.clone())),
            Query(CodeReposQuery {
                include_files: true,
            }),
        )
        .await
        .unwrap();
        assert!(
            full.as_array().unwrap()[0].get("fingerprints").is_some(),
            "include_files=true must return fingerprints: {full}"
        );

        // POST /v1/runtime/unload-models responds quickly and succeeds
        let Json(unload) = runtime_unload_models_post(State(mgr), Some(Extension(layer)))
            .await
            .unwrap();
        assert!(unload.ok);
        assert!(unload.took_ms < 250.0);
    }
}
