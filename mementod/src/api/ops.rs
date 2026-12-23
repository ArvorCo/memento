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
use axum::extract::State;
use axum::http::StatusCode;
use axum::{Extension, Json};
use libmemento::code_memory::{
    CodeGraphResult, CodeHit, CodeIndexStats, CodeStore, RepoMeta, WorkspaceIndexStats,
};
use libmemento::ops_memory::{
    DiagnoseResult, OpsHit, OpsKind, OpsRecord, OpsSearchRequest, OpsStats, OpsStore,
    RememberInput, ToolCacheEntry,
};
use libmemento::session_memory::{
    SessionDiscoverConfig, SessionHit, SessionIndexStats, SessionSearchRequest, SessionStats,
    SessionStore,
};
use serde::{Deserialize, Serialize};

use super::hybrid::Hybrid;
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
        let sessions = SessionStore::open_or_create(&data_dir.join("sessions"))?;
        Ok(Self {
            ops: Arc::new(ops),
            code: Arc::new(code),
            sessions: Arc::new(sessions),
        })
    }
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

// ---------------------------------------------------------------------------
// POST /ops/remember
// ---------------------------------------------------------------------------

pub async fn remember_post(
    layer: Option<Extension<OpsLayer>>,
    Json(input): Json<RememberInput>,
) -> Result<Json<OpsRecord>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let ops = Arc::clone(&layer.ops);
    tokio::task::spawn_blocking(move || ops.remember(input))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(|e| bad_req(e.to_string()))
}

// ---------------------------------------------------------------------------
// POST /ops/search
// ---------------------------------------------------------------------------

pub async fn search_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<OpsSearchRequest>,
) -> Result<Json<Vec<OpsHit>>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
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
    #[serde(default = "default_list_limit")]
    pub limit: usize,
}

fn default_list_limit() -> usize {
    30
}

pub async fn list_post(
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<OpsListRequest>,
) -> Result<Json<Vec<OpsRecord>>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let ops = Arc::clone(&layer.ops);
    tokio::task::spawn_blocking(move || ops.list(req.kind, req.repo.as_deref(), req.limit))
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
    Json(req): Json<DiagnoseRequest>,
) -> Result<Json<DiagnoseResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    if req.error.trim().is_empty() {
        return Err(bad_req("error text cannot be empty"));
    }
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

    Ok(Json(DiagnoseResponse {
        normalized_signature,
        extracted_codes,
        matches,
        related_symbols,
        took_ms: started.elapsed().as_secs_f64() * 1000.0,
    }))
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
    Json(req): Json<CacheGetRequest>,
) -> Result<Json<CacheGetResponse>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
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
    Json(req): Json<CachePutRequest>,
) -> Result<Json<ToolCacheEntry>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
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
}

#[derive(Debug, Serialize)]
pub struct PreflightResponse {
    pub task: String,
    pub repo: Option<String>,
    pub budget_tokens: usize,
    pub estimated_tokens: usize,
    pub took_ms: f64,
    pub semantic_terms: Vec<String>,
    pub handoffs: Vec<OpsHit>,
    pub pitfalls: Vec<OpsHit>,
    pub code_symbols: Vec<CodeHit>,
    pub commands: Vec<OpsHit>,
    pub decisions: Vec<OpsHit>,
    pub env_and_prefs: Vec<OpsHit>,
    #[serde(default)]
    pub recent_sessions: Vec<SessionHit>,
    pub vault_notes: Vec<PreflightVaultNote>,
    pub prompt_block: String,
}

pub async fn preflight_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    hybrid: Option<Extension<Hybrid>>,
    Json(req): Json<PreflightRequest>,
) -> Result<Json<PreflightResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    let task = req.task.trim().to_owned();
    if task.is_empty() {
        return Err(bad_req("task cannot be empty"));
    }
    let budget_tokens = req.token_budget.clamp(300, 8_000);

    // 1. Sub-millisecond eigenvector neighbor expansion
    let semantic_pairs = mgr.semantic_expansion_terms(&task, 12).await;
    let semantic_terms: Vec<String> = semantic_pairs
        .iter()
        .take(8)
        .map(|(t, _)| t.clone())
        .collect();

    // 2. Parallel retrieval across OpsStore, CodeStore, and optional Vault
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
    let sem_ops = semantic_pairs.clone();
    let sem_code = semantic_pairs.clone();
    let sem_sess = semantic_pairs.clone();
    let include_code = req.include_code;
    let include_vault = req.include_vault;

    let ops_search_fut = tokio::task::spawn_blocking(move || {
        ops_for_search.search(
            &OpsSearchRequest {
                query: task_ops,
                kinds: Vec::new(),
                repo: repo_search,
                include_global: true,
                include_superseded: false,
                limit: 18,
            },
            &sem_ops,
        )
    });

    let pinned_fut = tokio::task::spawn_blocking(move || -> Result<Vec<OpsRecord>> {
        let mut pinned = Vec::new();
        // Always surface the most recent active handoff and repo/global prefs & env facts
        pinned.extend(ops_for_pinned.list(Some(OpsKind::Handoff), repo_pinned.as_deref(), 2)?);
        pinned.extend(ops_for_pinned.list(Some(OpsKind::Preference), repo_pinned.as_deref(), 2)?);
        pinned.extend(ops_for_pinned.list(Some(OpsKind::EnvFact), repo_pinned.as_deref(), 2)?);
        Ok(pinned)
    });

    let code_fut = tokio::task::spawn_blocking(move || {
        if !include_code {
            return Ok(Vec::new());
        }
        code_store.search(&task_code, repo_code.as_deref(), None, false, &sem_code, 8)
    });

    let sess_fut = tokio::task::spawn_blocking(move || {
        session_store.search(
            &SessionSearchRequest {
                query: task_sess,
                repo: repo_sess,
                limit: 3,
                ..Default::default()
            },
            &sem_sess,
        )
    });

    let vault_fut = async {
        if !include_vault {
            return Vec::new();
        }
        let Some(Extension(h)) = hybrid else {
            return Vec::new();
        };
        match h.search(task.clone(), semantic_pairs, 4).await {
            Ok(rows) => rows
                .into_iter()
                .map(|r| PreflightVaultNote {
                    source_path: r.source_path,
                    score: r.score,
                    excerpt: compact_line(&r.content, 260),
                })
                .collect(),
            Err(_) => Vec::new(),
        }
    };

    let (ops_res, pinned_res, code_res, sess_res, vault_candidates) =
        tokio::join!(ops_search_fut, pinned_fut, code_fut, sess_fut, vault_fut);

    let mut all_ops = ops_res
        .map_err(|e| internal_err(e.into()))?
        .map_err(internal_err)?;
    let pinned_records = pinned_res.ok().and_then(|r| r.ok()).unwrap_or_default();
    let code_candidates = code_res.ok().and_then(|r| r.ok()).unwrap_or_default();
    let session_candidates = sess_res.ok().and_then(|r| r.ok()).unwrap_or_default();

    // Merge pinned records without duplicating already-retrieved ops hits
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

    let resp = pack_preflight(
        task,
        req.repo,
        budget_tokens,
        semantic_terms,
        handoff_cands,
        pitfall_cands,
        code_candidates,
        command_cands,
        decision_cands,
        env_pref_cands,
        session_candidates,
        vault_candidates,
        started.elapsed().as_secs_f64() * 1000.0,
    );

    Ok(Json(resp))
}

#[allow(clippy::too_many_arguments)]
fn pack_preflight(
    task: String,
    repo: Option<String>,
    budget_tokens: usize,
    semantic_terms: Vec<String>,
    handoff_cands: Vec<OpsHit>,
    pitfall_cands: Vec<OpsHit>,
    code_candidates: Vec<CodeHit>,
    command_cands: Vec<OpsHit>,
    decision_cands: Vec<OpsHit>,
    env_pref_cands: Vec<OpsHit>,
    session_candidates: Vec<SessionHit>,
    vault_candidates: Vec<PreflightVaultNote>,
    took_ms: f64,
) -> PreflightResponse {
    let mut used_tokens = 24usize; // header overhead
    let mut prompt = String::new();
    prompt.push_str(&format!(
        "## Memento Preflight (repo: {}, budget: {} tok)\n",
        repo.as_deref().unwrap_or("all"),
        budget_tokens
    ));

    let mut handoffs = Vec::new();
    let mut pitfalls = Vec::new();
    let mut code_symbols = Vec::new();
    let mut commands = Vec::new();
    let mut decisions = Vec::new();
    let mut env_and_prefs = Vec::new();
    let mut recent_sessions = Vec::new();
    let mut vault_notes = Vec::new();

    // Helper: try adding a formatted line while respecting strict token_budget
    let mut try_push = |section_buf: &mut String, line: &str| -> bool {
        let tok = estimate_tokens(line);
        if used_tokens + tok > budget_tokens {
            return false;
        }
        used_tokens += tok;
        section_buf.push_str(line);
        section_buf.push('\n');
        true
    };

    // Priority 1: Active Handoffs
    let mut sec = String::new();
    for hit in handoff_cands.into_iter().take(2) {
        let line = format!(
            "- [handoff:{}] {}: {}",
            hit.record.repo,
            hit.record.title,
            compact_line(&hit.record.content, 240)
        );
        if try_push(&mut sec, &line) {
            handoffs.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Active Handoffs\n");
        prompt.push_str(&sec);
    }

    // Priority 2: Known Pitfalls / Error Fixes
    let mut sec = String::new();
    for hit in pitfall_cands.into_iter().take(4) {
        let cmd_suffix = hit
            .record
            .command
            .as_deref()
            .map(|c| format!(" | fix_cmd: `{}`", compact_line(c, 120)))
            .unwrap_or_default();
        let line = format!(
            "- [error_fix:{}] {}: {}{}",
            hit.record.repo,
            hit.record.title,
            compact_line(&hit.record.content, 220),
            cmd_suffix
        );
        if try_push(&mut sec, &line) {
            pitfalls.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Known Pitfalls & Fixes\n");
        prompt.push_str(&sec);
    }

    // Priority 3: Structural Code Symbols (exact line spans + signatures + tests)
    let mut sec = String::new();
    for hit in code_candidates.into_iter().take(6) {
        let tests_suffix = if hit.related_tests.is_empty() {
            String::new()
        } else {
            format!(" | tests: {}", hit.related_tests.join(", "))
        };
        let callers_suffix = if hit.callers.is_empty() {
            String::new()
        } else {
            format!(
                " | callers: {}",
                hit.callers
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let line = format!(
            "- [code:{}:{}] {} ({}:L{}-L{}) `{}`{}{}",
            hit.repo,
            hit.kind,
            hit.qualified_name,
            hit.file_path,
            hit.line_start,
            hit.line_end,
            compact_line(&hit.signature, 160),
            callers_suffix,
            tests_suffix
        );
        if try_push(&mut sec, &line) {
            code_symbols.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Relevant Code Symbols\n");
        prompt.push_str(&sec);
    }

    // Priority 4: Verified Commands & Tool Recipes
    let mut sec = String::new();
    for hit in command_cands.into_iter().take(4) {
        let cmd = hit
            .record
            .command
            .as_deref()
            .map(|c| format!("`{}` — ", compact_line(c, 160)))
            .unwrap_or_default();
        let line = format!(
            "- [{}:{}] {}: {}{}",
            hit.record.kind,
            hit.record.repo,
            hit.record.title,
            cmd,
            compact_line(&hit.record.content, 180)
        );
        if try_push(&mut sec, &line) {
            commands.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Verified Commands & Recipes\n");
        prompt.push_str(&sec);
    }

    // Priority 5: Architectural Decisions
    let mut sec = String::new();
    for hit in decision_cands.into_iter().take(3) {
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
            compact_line(&hit.record.content, 200)
        );
        if try_push(&mut sec, &line) {
            decisions.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Decisions\n");
        prompt.push_str(&sec);
    }

    // Priority 6: Environment Facts & Preferences
    let mut sec = String::new();
    for hit in env_pref_cands.into_iter().take(4) {
        let line = format!(
            "- [{}:{}] {}: {}",
            hit.record.kind,
            hit.record.repo,
            hit.record.title,
            compact_line(&hit.record.content, 180)
        );
        if try_push(&mut sec, &line) {
            env_and_prefs.push(hit);
        }
    }
    if !sec.is_empty() {
        prompt.push_str("\n### Environment & Preferences\n");
        prompt.push_str(&sec);
    }

    // Priority 6.5: Relevant Past Agent & Bot Sessions
    {
        let mut sec = String::new();
        for sess in session_candidates.into_iter().take(2) {
            let line = format!(
                "- [session:{}:{}] {} ({}): {}",
                sess.agent,
                sess.repo,
                compact_line(&sess.title, 100),
                sess.timestamp_iso.get(..10).unwrap_or(&sess.timestamp_iso),
                compact_line(&sess.summary, 180)
            );
            if try_push(&mut sec, &line) {
                recent_sessions.push(sess);
            }
        }
        if !sec.is_empty() {
            prompt.push_str("\n### Relevant Agent Sessions\n");
            prompt.push_str(&sec);
        }
    }

    // Priority 7: Vault Notes (only if remaining budget allows)
    {
        let mut sec = String::new();
        for note in vault_candidates.into_iter().take(3) {
            let line = format!(
                "- [vault] {}: {}",
                note.source_path,
                compact_line(&note.excerpt, 200)
            );
            if try_push(&mut sec, &line) {
                vault_notes.push(note);
            }
        }
        if !sec.is_empty() {
            prompt.push_str("\n### Related Vault Notes\n");
            prompt.push_str(&sec);
        }
    }

    let estimated_tokens = estimate_tokens(&prompt);

    PreflightResponse {
        task,
        repo,
        budget_tokens,
        estimated_tokens,
        took_ms,
        semantic_terms,
        handoffs,
        pitfalls,
        code_symbols,
        commands,
        decisions,
        env_and_prefs,
        recent_sessions,
        vault_notes,
        prompt_block: prompt,
    }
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

pub async fn code_index_post(
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<CodeIndexRequest>,
) -> Result<Json<CodeIndexStats>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let path = PathBuf::from(req.path.trim());
    if !path.is_dir() {
        return Err(bad_req(format!(
            "repository directory not found: {}",
            path.display()
        )));
    }
    let code = Arc::clone(&layer.code);
    tokio::task::spawn_blocking(move || code.index_repo(req.repo.as_deref(), &path))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(internal_err)
}

#[derive(Debug, Deserialize)]
pub struct CodeIndexWorkspaceRequest {
    pub path: String,
}

pub async fn code_index_workspace_post(
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<CodeIndexWorkspaceRequest>,
) -> Result<Json<WorkspaceIndexStats>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let path = PathBuf::from(req.path.trim());
    if !path.is_dir() {
        return Err(bad_req(format!(
            "workspace directory not found: {}",
            path.display()
        )));
    }
    let code = Arc::clone(&layer.code);
    tokio::task::spawn_blocking(move || code.index_workspace(&path))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(internal_err)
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
}

fn default_code_limit() -> usize {
    10
}

#[derive(Debug, Serialize)]
pub struct CodeSearchResponse {
    pub hits: Vec<CodeHit>,
    pub took_ms: f64,
}

pub async fn code_search_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<CodeSearchRequest>,
) -> Result<Json<CodeSearchResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    if req.query.trim().is_empty() {
        return Err(bad_req("query cannot be empty"));
    }
    let semantic_terms = mgr.semantic_expansion_terms(&req.query, 8).await;
    let code = Arc::clone(&layer.code);
    let hits = tokio::task::spawn_blocking(move || {
        code.search(
            &req.query,
            req.repo.as_deref(),
            req.kind.as_deref(),
            req.include_tests,
            &semantic_terms,
            req.limit,
        )
    })
    .await
    .map_err(|e| internal_err(e.into()))?
    .map_err(internal_err)?;
    Ok(Json(CodeSearchResponse {
        hits,
        took_ms: started.elapsed().as_secs_f64() * 1000.0,
    }))
}

#[derive(Debug, Deserialize)]
pub struct CodeGraphRequest {
    pub symbol: String,
    #[serde(default)]
    pub repo: Option<String>,
}

pub async fn code_graph_post(
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<CodeGraphRequest>,
) -> Result<Json<CodeGraphResult>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    if req.symbol.trim().is_empty() {
        return Err(bad_req("symbol cannot be empty"));
    }
    let code = Arc::clone(&layer.code);
    tokio::task::spawn_blocking(move || code.graph(&req.symbol, req.repo.as_deref()))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(internal_err)
}

pub async fn code_repos_get(
    layer: Option<Extension<OpsLayer>>,
) -> Result<Json<Vec<RepoMeta>>, (StatusCode, String)> {
    let layer = require_layer(layer)?;
    let code = Arc::clone(&layer.code);
    tokio::task::spawn_blocking(move || code.repos())
        .await
        .map_err(|e| internal_err(e.into()))?
        .map(Json)
        .map_err(internal_err)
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
    pub took_ms: f64,
}

pub async fn sessions_search_post(
    State(mgr): State<Arc<MementoManager>>,
    layer: Option<Extension<OpsLayer>>,
    Json(req): Json<SessionSearchRequest>,
) -> Result<Json<SessionSearchResponse>, (StatusCode, String)> {
    let started = Instant::now();
    let layer = require_layer(layer)?;
    let semantic_terms = if req.query.trim().is_empty() {
        Vec::new()
    } else {
        mgr.semantic_expansion_terms(&req.query, 8).await
    };
    let sessions = Arc::clone(&layer.sessions);
    let hits = tokio::task::spawn_blocking(move || sessions.search(&req, &semantic_terms))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map_err(internal_err)?;
    Ok(Json(SessionSearchResponse {
        hits,
        took_ms: started.elapsed().as_secs_f64() * 1000.0,
    }))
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
            })
            .collect();

        let packed = pack_preflight(
            "fix tantivy build".to_owned(),
            Some("memento".to_owned()),
            320,
            vec!["tantivy".to_owned()],
            vec![sample_hit(
                OpsKind::Handoff,
                "Current WIP",
                "Finish ops layer",
            )],
            pitfalls,
            Vec::new(),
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

        assert!(
            packed.estimated_tokens <= 340,
            "packer exceeded budget: {}",
            packed.estimated_tokens
        );
        assert_eq!(packed.handoffs.len(), 1);
        assert!(!packed.pitfalls.is_empty());
        assert!(packed.prompt_block.contains("Active Handoffs"));
        assert!(packed.prompt_block.contains("Known Pitfalls"));
    }
}
