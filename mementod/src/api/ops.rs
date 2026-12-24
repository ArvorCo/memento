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
    SessionDiscoverConfig, SessionHit, SessionIndexStats, SessionListRequest, SessionSearchRequest,
    SessionStats, SessionStore,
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
    /// When false (default), omit structured arrays and return only the compact `prompt_block`
    /// strictly within `token_budget`. Set true to include structured arrays too.
    #[serde(default)]
    pub verbose: bool,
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
}

#[derive(Debug, Serialize)]
pub struct PreflightResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    pub budget_tokens: usize,
    pub estimated_tokens: usize,
    pub took_ms: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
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
    let budget_tokens = req.token_budget.clamp(300, 8_000);
    let verbose = req.verbose;

    // 1. Sub-millisecond eigenvector neighbor expansion
    let semantic_pairs = mgr.semantic_expansion_terms(&task, 12).await;
    let semantic_terms: Vec<String> = semantic_pairs
        .iter()
        .take(8)
        .map(|(t, _)| t.clone())
        .collect();

    // 2. Parallel retrieval across OpsStore, CodeStore, SessionStore, and optional Vault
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
                limit: 12,
            },
            &sem_ops,
        )
    });

    let pinned_fut = tokio::task::spawn_blocking(move || -> Result<Vec<OpsRecord>> {
        let mut pinned = Vec::new();
        pinned.extend(ops_for_pinned.list(Some(OpsKind::Handoff), repo_pinned.as_deref(), 2)?);
        pinned.extend(ops_for_pinned.list(Some(OpsKind::Preference), repo_pinned.as_deref(), 1)?);
        pinned.extend(ops_for_pinned.list(Some(OpsKind::EnvFact), repo_pinned.as_deref(), 1)?);
        Ok(pinned)
    });

    let code_fut = tokio::task::spawn_blocking(move || {
        if !include_code {
            return Ok(libmemento::code_memory::CodeSearchOutcome::default());
        }
        code_store.search_rich(
            &task_code,
            repo_code.as_deref(),
            None,
            false,
            &sem_code,
            6,
            3,
        )
    });

    let sess_fut = tokio::task::spawn_blocking(move || {
        session_store.search(
            &SessionSearchRequest {
                query: task_sess,
                repo: repo_sess,
                limit: 2,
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
        match h.search(task.clone(), semantic_pairs, 3).await {
            Ok(rows) => rows
                .into_iter()
                .map(|r| PreflightVaultNote {
                    source_path: r.source_path,
                    score: r.score,
                    excerpt: compact_line(&r.content, 200),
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
    let code_outcome = code_res.ok().and_then(|r| r.ok()).unwrap_or_default();
    let session_candidates = sess_res.ok().and_then(|r| r.ok()).unwrap_or_default();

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
    let resp = pack_preflight(
        task,
        req.repo,
        budget_tokens,
        verbose,
        semantic_terms,
        handoff_cands,
        pitfall_cands,
        code_outcome.hits,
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
    // Reserve wrapper JSON overhead so the ENTIRE serialized response fits within `budget_tokens`.
    let json_overhead = if verbose { 140 } else { 48 };
    let prompt_budget = budget_tokens.saturating_sub(json_overhead).max(160);

    let mut prompt = String::new();
    prompt.push_str(&format!(
        "## Memento Preflight ({}, <= {} tok)\n",
        repo.as_deref().unwrap_or("all"),
        budget_tokens
    ));
    for w in &warnings {
        prompt.push_str(&format!("> Aviso: {w}\n"));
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

    // Priority 1: Active Handoffs
    let mut sec = String::new();
    for hit in handoff_cands.into_iter().take(2) {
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

    // Priority 2: Known Pitfalls / Error Fixes
    let mut sec = String::new();
    for hit in pitfall_cands.into_iter().take(3) {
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

    // Priority 3: Relevant Code (top 1–3 include real masked code snippets up to ~40 lines;
    // rank 4+ are 1-liners: `path:Lstart-Lend symbol`)
    let mut sec = String::new();
    if code_candidates.is_empty() {
        if let Some(n) = &code_notice {
            let _ = try_push(
                &mut used_tokens,
                prompt_budget,
                &mut sec,
                &format!("- [code] {n}"),
            );
        }
    } else {
        // Reserve fair per-snippet cap so top hits fit comfortably inside the budget,
        // grouping multiple functions from the same file under one header to save tokens.
        let remaining_for_code = prompt_budget.saturating_sub(used_tokens);
        let per_snippet_char_cap = ((remaining_for_code * 4) / 3).clamp(400, 1_400);
        let top_hits: Vec<CodeHit> = code_candidates.into_iter().take(6).collect();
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
    for hit in command_cands.into_iter().take(3) {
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
    for hit in decision_cands.into_iter().take(2) {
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
    for hit in env_pref_cands.into_iter().take(2) {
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

    // Priority 6.5: Relevant Past Agent & Bot Sessions
    {
        let mut sec = String::new();
        for sess in session_candidates.into_iter().take(2) {
            let line = format!(
                "- [session:{}:{}] {} ({}): {}",
                sess.agent,
                sess.repo,
                compact_line(&sess.title, 80),
                sess.timestamp_iso.get(..10).unwrap_or(&sess.timestamp_iso),
                compact_line(&sess.summary, 140)
            );
            if try_push(&mut used_tokens, prompt_budget, &mut sec, &line) {
                recent_sessions.push(sess);
            }
        }
        if !sec.is_empty() {
            prompt.push_str("\n### Recent Sessions\n");
            prompt.push_str(&sec);
            used_tokens = estimate_tokens(&prompt);
        }
    }

    // Priority 7: Vault Notes (only if remaining budget allows)
    {
        let mut sec = String::new();
        for note in vault_candidates.into_iter().take(2) {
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

    let overall_notice = if handoffs.is_empty()
        && pitfalls.is_empty()
        && code_symbols.is_empty()
        && commands.is_empty()
        && decisions.is_empty()
        && env_and_prefs.is_empty()
        && recent_sessions.is_empty()
        && vault_notes.is_empty()
    {
        if !prompt.contains("nada confiável encontrado") {
            prompt.push_str("\nnada confiável encontrado\n");
        }
        Some("nada confiável encontrado".to_owned())
    } else {
        code_notice
    };

    let mut resp = if verbose {
        PreflightResponse {
            task: Some(task),
            repo,
            budget_tokens,
            estimated_tokens: 0,
            took_ms,
            warnings,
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
            prompt_block: prompt,
        }
    } else {
        // Compact default: omit all duplicate structured lists; enforce strict budget on whole JSON!
        PreflightResponse {
            task: None,
            repo,
            budget_tokens,
            estimated_tokens: 0,
            took_ms,
            warnings,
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
            prompt_block: prompt,
        }
    };

    // Final hard clamp on the ENTIRE serialized JSON response for non-verbose mode
    if !verbose {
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
            serialized = serde_json::to_string(&resp).unwrap_or_default();
            total_tok = estimate_tokens(&serialized);
        }
        resp.estimated_tokens = total_tok;
    } else {
        let serialized = serde_json::to_string(&resp).unwrap_or_default();
        resp.estimated_tokens = estimate_tokens(&serialized);
    }

    resp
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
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
    let resp = CodeSearchResponse {
        hits: outcome.hits,
        warnings: outcome.warnings,
        low_confidence: outcome.low_confidence,
        notice: outcome.notice,
        translated_query: outcome.translated_query,
        timings: outcome.timings,
        took_ms,
    };
    let tokens_sent = serde_json::to_string(&resp)
        .map(|s| estimate_tokens(&s))
        .unwrap_or(0);
    let cited: Vec<String> = resp.hits.iter().map(|h| h.file_path.clone()).collect();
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
    let hits = tokio::task::spawn_blocking(move || sessions.search(&req, &semantic_terms))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map_err(internal_err)?;
    Ok(Json(SessionSearchResponse {
        hits,
        took_ms: started.elapsed().as_secs_f64() * 1000.0,
    }))
}

#[derive(Debug, Serialize)]
pub struct SessionListResponse {
    pub sessions: Vec<SessionHit>,
    pub count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recent_days: Option<u64>,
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
    let sessions = tokio::task::spawn_blocking(move || sessions_store.list_recent(&req))
        .await
        .map_err(|e| internal_err(e.into()))?
        .map_err(internal_err)?;
    let count = sessions.len();
    Ok(Json(SessionListResponse {
        sessions,
        count,
        recent_days,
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
    fn tdd_p2_8_empty_preflight_prompt_block_says_nada_confiavel() {
        let packed = pack_preflight(
            "nonexistent_xyzzy_feature".to_owned(),
            Some("aginus".to_owned()),
            1500,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec!["índice desatualizado: aginus".to_owned()],
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            2.1,
        );
        assert_eq!(packed.notice.as_deref(), Some("nada confiável encontrado"));
        assert!(
            packed.prompt_block.contains("nada confiável encontrado"),
            "empty preflight prompt_block must explicitly say 'nada confiável encontrado', got:\n{}",
            packed.prompt_block
        );
    }
}
