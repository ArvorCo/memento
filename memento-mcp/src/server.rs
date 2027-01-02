use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use rmcp::handler::server::{router::tool::ToolRouter, wrapper::Parameters};
use rmcp::model::{InitializeRequestParams, InitializeResult, MetaObject};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::{tool, tool_handler, tool_router, ErrorData as McpError, ServerHandler};
use serde_json::Value;

use crate::client::DaemonClient;
use crate::models::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpProfile {
    /// Lean 5-tool profile for coding agents (~400 tokens fixed overhead):
    /// preflight, search_code, code_graph, search_memory, remember.
    Minimal,
    /// Full 13-tool profile with compact schemas.
    Full,
}

impl McpProfile {
    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "minimal" | "min" | "lean" | "core" => Ok(Self::Minimal),
            "full" | "all" => Ok(Self::Full),
            other => anyhow::bail!("invalid MCP profile `{other}`; expected minimal or full"),
        }
    }

    pub fn from_env() -> Self {
        std::env::var("MEMENTO_MCP_PROFILE")
            .ok()
            .and_then(|v| Self::parse(&v).ok())
            .unwrap_or(Self::Full)
    }
}

const MINIMAL_TOOLS: &[&str] = &[
    "memento_preflight",
    "memento_search_code",
    "memento_code_graph",
    "memento_search_memory",
    "memento_remember",
];

#[derive(Debug, Clone)]
pub struct MementoMcp {
    client: DaemonClient,
    tool_router: ToolRouter<Self>,
    process_session_id: String,
    client_label: Arc<RwLock<Option<String>>>,
}

impl MementoMcp {
    pub fn new() -> Self {
        Self::with_profile(McpProfile::from_env())
    }

    pub fn with_profile(profile: McpProfile) -> Self {
        let mut router = Self::tool_router();
        if profile == McpProfile::Minimal {
            let to_remove: Vec<String> = router
                .list_all()
                .into_iter()
                .map(|t| t.name.to_string())
                .filter(|name| !MINIMAL_TOOLS.contains(&name.as_str()))
                .collect();
            for name in to_remove {
                router.remove_route(&name);
            }
        }
        if let Some(route) = router.map.get_mut("memento_search_code") {
            let mut meta = serde_json::Map::new();
            meta.insert("anthropic/alwaysLoad".to_owned(), Value::Bool(true));
            route.attr.meta = Some(MetaObject(meta));
        }
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let process_session_id = format!("mcp-{}-{:x}", std::process::id(), ts);
        Self {
            client: DaemonClient::from_environment(),
            tool_router: router,
            process_session_id,
            client_label: Arc::new(RwLock::new(None)),
        }
    }

    /// Resolve a real per-conversation session ID (env override from host runtime, or
    /// unique per-MCP-process ID so every call in one conversation correlates cleanly).
    pub fn resolve_session_id(&self) -> String {
        for var in [
            "MEMENTO_SESSION_ID",
            "CLAUDE_SESSION_ID",
            "CODEX_THREAD_ID",
            "T3_THREAD_ID",
            "OPENCLAW_SESSION_ID",
            "AGINUS_SESSION_ID",
        ] {
            if let Ok(v) = std::env::var(var) {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_owned();
                }
            }
        }
        if let Some(cl) = self.resolve_client() {
            let clean: String = cl
                .chars()
                .take(24)
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' {
                        c.to_ascii_lowercase()
                    } else {
                        '-'
                    }
                })
                .collect();
            return format!("{}-{}", clean.trim_matches('-'), self.process_session_id);
        }
        self.process_session_id.clone()
    }

    /// Resolve the connected MCP client identity (from MCP `initialize.client_info`,
    /// or `MEMENTO_CLIENT` / host runtime env vars).
    pub fn resolve_client(&self) -> Option<String> {
        if let Ok(guard) = self.client_label.read() {
            if let Some(label) = guard.as_ref() {
                return Some(label.clone());
            }
        }
        if let Ok(v) = std::env::var("MEMENTO_CLIENT") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
        for (var, name) in [
            ("CLAUDE_SESSION_ID", "claude-code"),
            ("CODEX_THREAD_ID", "codex"),
            ("T3_THREAD_ID", "t3-code"),
            ("OPENCLAW_SESSION_ID", "openclaw"),
            ("AGINUS_SESSION_ID", "aginus"),
        ] {
            if std::env::var(var).is_ok_and(|v| !v.trim().is_empty()) {
                return Some(name.to_owned());
            }
        }
        Some("memento-mcp".to_owned())
    }
}

impl Default for MementoMcp {
    fn default() -> Self {
        Self::new()
    }
}

#[tool_router(router = tool_router)]
impl MementoMcp {
    /// Search local memory/vault notes and return bounded evidence.
    #[tool(
        name = "memento_search_memory",
        annotations(
            title = "Search Memory",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn search_memory(
        &self,
        Parameters(request): Parameters<SearchRequest>,
    ) -> Result<String, String> {
        let query = request.query.trim();
        if query.is_empty() || query.chars().count() > 2_000 {
            return Err("query must contain 1-2000 characters".to_string());
        }
        let limit = request.limit.unwrap_or(5).clamp(1, 20);
        let max_chars = request.max_chars_per_result.unwrap_or(600).clamp(80, 4_000);
        let response: QueryResponse = self
            .client
            .post(
                "/query",
                &QueryRequest {
                    query: query.to_string(),
                    top_k: limit,
                },
            )
            .await
            .map_err(actionable_error)?;
        let compact =
            compact_search_response(response, max_chars, request.include_answer.unwrap_or(true));
        serde_json::to_string(&compact).map_err(|e| e.to_string())
    }

    /// Read a bounded page from an ingested document by exact source_path.
    #[tool(
        name = "memento_get_document",
        annotations(
            title = "Read Document",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn get_document(
        &self,
        Parameters(request): Parameters<GetDocumentRequest>,
    ) -> Result<String, String> {
        if request.source_path.trim().is_empty() {
            return Err("source_path is required".to_string());
        }
        let val: Value = self
            .client
            .post(
                "/document",
                &DocumentRequest {
                    source_path: request.source_path,
                    offset_chars: request.offset_chars.unwrap_or(0),
                    max_chars: request.max_chars.unwrap_or(4_000).clamp(1, 20_000),
                },
            )
            .await
            .map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Check Memento daemon readiness and index stats.
    #[tool(
        name = "memento_get_status",
        annotations(
            title = "Get Status",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn get_status(&self) -> Result<String, String> {
        let val: Value = self.client.get("/status").await.map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Sync one local source into memory.
    #[tool(
        name = "memento_sync_source",
        annotations(
            title = "Sync Source",
            read_only_hint = false,
            destructive_hint = true,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn sync_source(
        &self,
        Parameters(request): Parameters<SyncSourceRequest>,
    ) -> Result<String, String> {
        if !matches!(
            request.source.as_str(),
            "file" | "folder" | "obsidian" | "claude" | "codex"
        ) {
            return Err("source must be file, folder, obsidian, claude, or codex".to_string());
        }
        if matches!(request.source.as_str(), "file" | "folder" | "obsidian")
            && request.path.as_deref().is_none_or(str::is_empty)
        {
            return Err(format!("path is required for source {}", request.source));
        }
        let val: Value = self
            .client
            .post(
                "/sync",
                &ImportRequest {
                    source: request.source,
                    path: request.path,
                },
            )
            .await
            .map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Recompute local spectral signals after ingest.
    #[tool(
        name = "memento_learn",
        annotations(
            title = "Learn",
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn learn(&self) -> Result<String, String> {
        let val: Value = self
            .client
            .post("/learn", &serde_json::json!({}))
            .await
            .map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Budgeted context pack (handoffs, pitfalls, decisions, top code snippets) for resuming work or open questions without a filename.
    #[tool(
        name = "memento_preflight",
        annotations(
            title = "Preflight Context",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn preflight(
        &self,
        Parameters(request): Parameters<PreflightToolRequest>,
    ) -> Result<String, String> {
        if request.task.trim().is_empty() {
            return Err("task cannot be empty".to_string());
        }
        let verbose = request.verbose.unwrap_or(false);
        let val: Value = self
            .client
            .post(
                "/v1/preflight",
                &serde_json::json!({
                    "task": request.task,
                    "repo": request.repo,
                    "token_budget": request.token_budget.unwrap_or(1500).clamp(80, 8_000),
                    "include_code": request.include_code.unwrap_or(true),
                    "include_vault": request.include_vault.unwrap_or(true),
                    "format": request.format,
                    "top_level_only": request.top_level_only.unwrap_or(false),
                    "exclude_session": request.exclude_session,
                    "verbose": verbose,
                    "session_id": self.resolve_session_id(),
                    "client": self.resolve_client(),
                }),
            )
            .await
            .map_err(actionable_error)?;
        if !verbose && request.format.as_deref() != Some("json") {
            if let Some(block) = val.get("prompt_block").and_then(Value::as_str) {
                if !block.is_empty() {
                    return Ok(block.to_owned());
                }
            }
        }
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Match an error or stack trace against stored error_fix memories and related code.
    #[tool(
        name = "memento_diagnose",
        annotations(
            title = "Diagnose Error",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn diagnose(
        &self,
        Parameters(request): Parameters<DiagnoseToolRequest>,
    ) -> Result<String, String> {
        if request.error.trim().is_empty() {
            return Err("error text cannot be empty".to_string());
        }
        let val: Value = self
            .client
            .post(
                "/ops/diagnose",
                &serde_json::json!({
                    "error": request.error,
                    "repo": request.repo,
                    "limit": request.limit.unwrap_or(5).clamp(1, 20),
                    "session_id": self.resolve_session_id(),
                    "client": self.resolve_client(),
                }),
            )
            .await
            .map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Save a distilled operational memory (command, tool_recipe, error_fix, decision, env_fact, preference, handoff).
    #[tool(
        name = "memento_remember",
        annotations(
            title = "Remember",
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn remember(
        &self,
        Parameters(request): Parameters<RememberToolRequest>,
    ) -> Result<String, String> {
        let kind = match request
            .kind
            .trim()
            .to_ascii_lowercase()
            .replace('-', "_")
            .as_str()
        {
            "command" | "cmd" | "runbook" => "command",
            "tool_recipe" | "recipe" | "tool" | "trajectory" => "tool_recipe",
            "error_fix" | "error" | "fix" | "gotcha" | "pitfall" => "error_fix",
            "decision" | "adr" => "decision",
            "env_fact" | "env" | "environment" | "infra" => "env_fact",
            "preference" | "pref" | "style" | "policy" => "preference",
            "handoff" | "checkpoint" => "handoff",
            other => {
                return Err(format!(
                    "invalid kind `{other}`; expected command, tool_recipe, error_fix, decision, env_fact, preference, or handoff"
                ))
            }
        };
        if request.title.trim().is_empty() || request.content.trim().is_empty() {
            return Err("title and content cannot be empty".to_string());
        }
        let val: Value = self
            .client
            .post(
                "/ops/remember",
                &serde_json::json!({
                    "kind": kind,
                    "repo": request.repo,
                    "title": request.title,
                    "content": request.content,
                    "command": request.command,
                    "error_signature": request.error_signature,
                    "file_path": request.file_path,
                    "symbol": request.symbol,
                    "decision_id": request.decision_id,
                    "tags": request.tags.unwrap_or_default(),
                    "fingerprint": request.fingerprint,
                }),
            )
            .await
            .map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Use before grep when you know what the code does but not its name. Returns the function body with line numbers.
    #[tool(
        name = "memento_search_code",
        annotations(
            title = "Search Code",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn search_code(
        &self,
        Parameters(request): Parameters<SearchCodeToolRequest>,
    ) -> Result<String, String> {
        if request.query.trim().is_empty() {
            return Err("query cannot be empty".to_string());
        }
        let val: Value = self
            .client
            .post(
                "/code/search",
                &serde_json::json!({
                    "query": request.query,
                    "repo": request.repo,
                    "kind": request.kind,
                    "include_tests": request.include_tests.unwrap_or(false),
                    "limit": request.limit.unwrap_or(6).clamp(1, 20),
                    "session_id": self.resolve_session_id(),
                    "client": self.resolve_client(),
                }),
            )
            .await
            .map_err(actionable_error)?;
        Ok(format_compact_code_search(&val))
    }

    /// Resolve definitions, callers, callees, and related tests for a symbol.
    #[tool(
        name = "memento_code_graph",
        annotations(
            title = "Code Call Graph",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn code_graph(
        &self,
        Parameters(request): Parameters<CodeGraphToolRequest>,
    ) -> Result<String, String> {
        if request.symbol.trim().is_empty() {
            return Err("symbol cannot be empty".to_string());
        }
        let val: Value = self
            .client
            .post(
                "/code/graph",
                &serde_json::json!({
                    "symbol": request.symbol,
                    "repo": request.repo,
                    "session_id": self.resolve_session_id(),
                    "client": self.resolve_client(),
                }),
            )
            .await
            .map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Incrementally index a local code repository.
    #[tool(
        name = "memento_index_code",
        annotations(
            title = "Index Code",
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn index_code(
        &self,
        Parameters(request): Parameters<IndexCodeToolRequest>,
    ) -> Result<String, String> {
        if request.path.trim().is_empty() {
            return Err("path cannot be empty".to_string());
        }
        let val: Value = self
            .client
            .post(
                "/code/index",
                &serde_json::json!({
                    "path": request.path,
                    "repo": request.repo,
                }),
            )
            .await
            .map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Get or store a fingerprint-verified summary for a read-only tool call.
    #[tool(
        name = "memento_tool_cache",
        annotations(
            title = "Tool Cache",
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn tool_cache(
        &self,
        Parameters(request): Parameters<ToolCacheRequest>,
    ) -> Result<String, String> {
        let repo = request.repo.unwrap_or_else(|| "global".to_string());
        let val: Value = match request.action.trim().to_ascii_lowercase().as_str() {
            "get" => self
                .client
                .post(
                    "/ops/cache/get",
                    &serde_json::json!({
                        "tool_name": request.tool_name,
                        "args_key": request.args_key,
                        "repo": repo,
                        "fingerprint": request.fingerprint,
                    }),
                )
                .await
                .map_err(actionable_error)?,
            "put" => {
                let summary = request
                    .summary
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| "summary is required when action is \"put\"".to_string())?;
                self.client
                    .post(
                        "/ops/cache/put",
                        &serde_json::json!({
                            "tool_name": request.tool_name,
                            "args_key": request.args_key,
                            "repo": repo,
                            "fingerprint": request.fingerprint,
                            "summary": summary,
                            "raw_chars_avoided": 0,
                            "ttl_seconds": request.ttl_seconds.unwrap_or(3600),
                        }),
                    )
                    .await
                    .map_err(actionable_error)?
            }
            other => {
                return Err(format!(
                    "invalid action `{other}`; expected \"get\" or \"put\""
                ))
            }
        };
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }

    /// Search past agent & bot session traces across local runtimes.
    #[tool(
        name = "memento_search_sessions",
        annotations(
            title = "Search Sessions",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn search_sessions(
        &self,
        Parameters(request): Parameters<SearchSessionsToolRequest>,
    ) -> Result<String, String> {
        let val: Value = self
            .client
            .post(
                "/v1/sessions/search",
                &serde_json::json!({
                    "query": request.query,
                    "repo": request.repo,
                    "agent": request.agent,
                    "file": request.file,
                    "after": request.after,
                    "before": request.before,
                    "top_level_only": request.top_level_only.unwrap_or(false),
                    "exclude_session": request.exclude_session,
                    "limit": request.limit.unwrap_or(6).clamp(1, 25),
                }),
            )
            .await
            .map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }
    /// Show a single agent/bot session and its normalized, paginated turns.
    #[tool(
        name = "memento_show_session",
        annotations(
            title = "Show Session",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn show_session(
        &self,
        Parameters(request): Parameters<ShowSessionToolRequest>,
    ) -> Result<String, String> {
        if request.id.trim().is_empty() {
            return Err("id is required".to_string());
        }
        let val: Value = self
            .client
            .post(
                "/v1/sessions/show",
                &serde_json::json!({
                    "id": request.id,
                    "after_turn": request.after_turn,
                    "tail": request.tail,
                    "author_kind": request.author_kind,
                    "limit": request.limit.unwrap_or(20).clamp(1, 100),
                    "max_chars": request.max_chars,
                }),
            )
            .await
            .map_err(actionable_error)?;
        serde_json::to_string(&val).map_err(|e| e.to_string())
    }
}

#[tool_handler(
    router = self.tool_router,
    name = "memento-mcp",
    instructions = "For conceptual questions, resuming work, decisions, or known errors, call memento_preflight or memento_search_code before any other tool. Open files only for what is still missing. For a known exact identifier or filename, direct text search (rg/grep) is faster. Save verified fixes, commands, decisions, and handoffs with memento_remember."
)]
impl ServerHandler for MementoMcp {
    async fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<InitializeResult, McpError> {
        let name = request.client_info.name.trim();
        let ver = request.client_info.version.trim();
        if !name.is_empty() {
            let label = if ver.is_empty() {
                name.to_owned()
            } else {
                format!("{name}/{ver}")
            };
            if let Ok(mut guard) = self.client_label.write() {
                *guard = Some(label);
            }
        }
        context.peer.set_peer_info(request.clone());
        Ok(self.get_info())
    }
}

fn format_compact_code_search(val: &Value) -> String {
    let mut out = String::new();
    let mut warned_low_conf = false;
    if let Some(warnings) = val.get("warnings").and_then(Value::as_array) {
        for w in warnings.iter().filter_map(|item| {
            item.as_str()
                .or_else(|| item.get("message").and_then(Value::as_str))
        }) {
            if w.to_ascii_lowercase().contains("low confidence") {
                warned_low_conf = true;
            }
            out.push_str(&format!("> Warning: {w}\n"));
        }
    }
    let hits = val
        .get("hits")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let texts = format_texts(val);
    if hits.is_empty() {
        if texts.is_empty() {
            let notice = val
                .get("notice")
                .and_then(Value::as_str)
                .unwrap_or("no reliable matches found");
            out.push_str(notice);
        } else {
            out.push_str(&texts);
        }
        return out.trim_end().to_owned();
    }
    let low_confidence = val
        .get("low_confidence")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if low_confidence {
        // The code did not answer the query well, so the texts come first.
        out.push_str(&texts);
    }
    if low_confidence && !warned_low_conf {
        let notice = val
            .get("notice")
            .and_then(Value::as_str)
            .unwrap_or("low confidence: showing best candidate matches");
        out.push_str(&format!("> Warning: {notice}\n"));
    }

    // Invert `norm = raw / (raw + 0.55)` so relative cutoffs reflect true pre-normalization score ratios.
    let unnorm = |norm: f64| -> f64 {
        let clamped = norm.clamp(0.0, 0.99);
        clamped / (1.0 - clamped).max(0.01)
    };
    let top1_raw = hits
        .first()
        .and_then(|h| h["score"].as_f64())
        .map(unnorm)
        .unwrap_or(1.0)
        .max(1e-6);

    // Group hits by file_path (preserving first-seen order) so multiple functions from the same
    // file share a single file header and save tokens.
    let mut file_order: Vec<String> = Vec::new();
    let mut grouped: std::collections::HashMap<String, Vec<(usize, &Value)>> =
        std::collections::HashMap::new();
    for (idx, h) in hits.iter().enumerate() {
        let path = h["file_path"].as_str().unwrap_or("").to_owned();
        if !grouped.contains_key(&path) {
            file_order.push(path.clone());
        }
        grouped.entry(path).or_default().push((idx, h));
    }

    for path in file_order {
        let Some(entries) = grouped.get(&path) else {
            continue;
        };
        if entries.len() == 1 {
            let (idx, h) = entries[0];
            let l1 = h["line_start"].as_u64().unwrap_or(0);
            let l2 = h["line_end"].as_u64().unwrap_or(0);
            let qn = h["qualified_name"].as_str().unwrap_or("");
            let kind = h["kind"].as_str().unwrap_or("");
            let lang = h["lang"].as_str().unwrap_or("");
            let sc_raw = unnorm(h["score"].as_f64().unwrap_or(0.0));
            let show_snip = idx < 3 || sc_raw >= top1_raw * 0.82;
            out.push_str(&format!("{}. {path}:L{l1}-L{l2} `{qn}` ({kind})", idx + 1));
            if show_snip {
                if let Some(tests) = h.get("related_tests").and_then(Value::as_array) {
                    let ts: Vec<&str> = tests.iter().take(2).filter_map(Value::as_str).collect();
                    if !ts.is_empty() {
                        out.push_str(&format!(" | tests: {}", ts.join(", ")));
                    }
                }
            }
            out.push('\n');
            if show_snip {
                if let Some(snip) = h.get("snippet").and_then(Value::as_str) {
                    out.push_str(&format!("```{lang}\n{snip}\n```\n"));
                } else if let Some(sig) = h
                    .get("signature")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    out.push_str(&format!("  sig: {sig}\n"));
                }
            }
            if let Some(others) = h.get("other_symbols").and_then(Value::as_array) {
                let os: Vec<&str> = others.iter().filter_map(Value::as_str).collect();
                if !os.is_empty() {
                    out.push_str(&format!("  other candidates: {}\n", os.join(", ")));
                }
            }
        } else {
            out.push_str(&format!("### {path}\n"));
            let mut file_others: Vec<&str> = Vec::new();
            let file_best_raw = entries
                .first()
                .and_then(|(_, h)| h["score"].as_f64())
                .map(unnorm)
                .unwrap_or(top1_raw)
                .max(1e-6);
            for &(idx, h) in entries {
                let l1 = h["line_start"].as_u64().unwrap_or(0);
                let l2 = h["line_end"].as_u64().unwrap_or(0);
                let qn = h["qualified_name"].as_str().unwrap_or("");
                let kind = h["kind"].as_str().unwrap_or("");
                let lang = h["lang"].as_str().unwrap_or("");
                let sc_raw = unnorm(h["score"].as_f64().unwrap_or(0.0));
                let show_snip =
                    idx < 3 || sc_raw >= file_best_raw * 0.80 || sc_raw >= top1_raw * 0.82;
                out.push_str(&format!("{}. L{l1}-L{l2} `{qn}` ({kind})", idx + 1));
                if show_snip {
                    if let Some(tests) = h.get("related_tests").and_then(Value::as_array) {
                        let ts: Vec<&str> =
                            tests.iter().take(2).filter_map(Value::as_str).collect();
                        if !ts.is_empty() {
                            out.push_str(&format!(" | tests: {}", ts.join(", ")));
                        }
                    }
                }
                out.push('\n');
                if show_snip {
                    if let Some(snip) = h.get("snippet").and_then(Value::as_str) {
                        out.push_str(&format!("```{lang}\n{snip}\n```\n"));
                    } else if let Some(sig) = h
                        .get("signature")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        out.push_str(&format!("  sig: {sig}\n"));
                    }
                }
                if let Some(others) = h.get("other_symbols").and_then(Value::as_array) {
                    for s in others.iter().filter_map(Value::as_str) {
                        if !file_others.contains(&s) {
                            file_others.push(s);
                        }
                    }
                }
            }
            if !file_others.is_empty() {
                out.push_str(&format!("  other candidates: {}\n", file_others.join(", ")));
            }
        }
    }
    if !low_confidence {
        out.push_str(&texts);
    }
    out.trim_end().to_owned()
}

/// Passages of plain-text project files, one line of reference and one of excerpt each.
fn format_texts(val: &Value) -> String {
    let texts = val.get("texts").and_then(Value::as_array);
    let mut out = String::new();
    for text in texts.into_iter().flatten() {
        out.push_str(&format!(
            "- {}/{}:L{}-L{} (text, {})\n  {}\n",
            text["repo"].as_str().unwrap_or(""),
            text["file_path"].as_str().unwrap_or(""),
            text["line_start"].as_u64().unwrap_or(0),
            text["line_end"].as_u64().unwrap_or(0),
            text["lang"].as_str().unwrap_or(""),
            text["snippet"].as_str().unwrap_or(""),
        ));
    }
    out
}

fn compact_search_response(
    response: QueryResponse,
    max_chars: usize,
    include_answer: bool,
) -> SearchResponse {
    SearchResponse {
        answer: include_answer.then_some(response.answer),
        confidence: response.confidence,
        query_tokens: response.query_tokens,
        concepts: response.key_concepts,
        evidence: response
            .results
            .into_iter()
            .map(|result| {
                let (excerpt, excerpt_truncated) = truncate_chars(&result.content, max_chars);
                EvidenceResult {
                    source_path: result.source_path,
                    chunk_index: result.chunk_index,
                    score: result.score,
                    excerpt,
                    excerpt_truncated,
                }
            })
            .collect(),
    }
}

fn truncate_chars(value: &str, limit: usize) -> (String, bool) {
    if value.chars().count() <= limit {
        return (value.to_string(), false);
    }
    let mut output = value.chars().take(limit).collect::<String>();
    output.push('…');
    (output, true)
}

fn actionable_error(error: anyhow::Error) -> String {
    format!("Memento operation failed: {error}")
}

#[cfg(test)]
mod tests {
    use rmcp::{ServerHandler, ServiceExt};

    use super::*;

    #[test]
    fn search_response_is_unicode_bounded_and_traceable() {
        let response = QueryResponse {
            answer: "answer".to_string(),
            confidence: 0.9,
            query_tokens: 3,
            key_concepts: vec!["wiki".to_string()],
            results: vec![QueryResult {
                content: "áβcdef".to_string(),
                score: 0.8,
                source_path: "notes/ação.md".to_string(),
                chunk_index: 2,
            }],
        };

        let compact = compact_search_response(response, 3, true);

        assert_eq!(compact.evidence[0].excerpt, "áβc…");
        assert!(compact.evidence[0].excerpt_truncated);
        assert_eq!(compact.evidence[0].source_path, "notes/ação.md");
    }

    #[test]
    fn tool_catalog_has_schemas_and_safety_annotations() {
        let server = MementoMcp::with_profile(McpProfile::Full);
        let info = server.get_info();
        assert!(info.capabilities.tools.is_some());
        let tools = server.tool_router.list_all();
        assert_eq!(tools.len(), 14);
        for expected in [
            "memento_search_memory",
            "memento_get_document",
            "memento_get_status",
            "memento_sync_source",
            "memento_learn",
            "memento_preflight",
            "memento_diagnose",
            "memento_remember",
            "memento_search_code",
            "memento_code_graph",
            "memento_index_code",
            "memento_tool_cache",
            "memento_search_sessions",
            "memento_show_session",
        ] {
            assert!(
                tools.iter().any(|t| t.name == expected),
                "missing expected MCP tool `{expected}`"
            );
        }
        let search = tools
            .iter()
            .find(|tool| tool.name == "memento_search_memory")
            .unwrap();
        assert_eq!(
            search
                .annotations
                .as_ref()
                .and_then(|value| value.read_only_hint),
            Some(true)
        );
        let sync = tools
            .iter()
            .find(|tool| tool.name == "memento_sync_source")
            .unwrap();
        assert_eq!(
            sync.annotations
                .as_ref()
                .and_then(|value| value.destructive_hint),
            Some(true)
        );
    }

    #[test]
    fn minimal_profile_exposes_exact_five_lean_tools() {
        let server = MementoMcp::with_profile(McpProfile::Minimal);
        let tools = server.tool_router.list_all();
        assert_eq!(tools.len(), 5);
        for expected in MINIMAL_TOOLS {
            assert!(
                tools.iter().any(|t| t.name == *expected),
                "minimal profile missing `{expected}`"
            );
        }
        let serialized = serde_json::to_string(&tools).unwrap();
        let est_tokens = serialized.chars().count().div_ceil(4);
        assert!(
            est_tokens <= 1_000,
            "minimal profile tool catalog must stay <= 1000 tokens, got {est_tokens}"
        );
    }

    #[tokio::test]
    async fn protocol_handshake_lists_all_tools() -> anyhow::Result<()> {
        let (server_transport, client_transport) = tokio::io::duplex(64 * 1024);
        let server = tokio::spawn(async move {
            MementoMcp::with_profile(McpProfile::Full)
                .serve(server_transport)
                .await?
                .waiting()
                .await?;
            anyhow::Ok(())
        });
        let client = ().serve(client_transport).await?;

        let catalog = client.list_tools(None).await?;

        assert_eq!(catalog.tools.len(), 14);
        assert!(catalog
            .tools
            .iter()
            .all(|tool| !tool.input_schema.is_empty()));
        client.cancel().await?;
        server.await??;
        Ok(())
    }

    #[test]
    fn p1_6_and_7_mcp_tool_schemas_are_lean_and_instructions_state_when_not_to_call() {
        let server = MementoMcp::with_profile(McpProfile::Full);
        let tools = server.tool_router.list_all();
        let serialized = serde_json::to_string(&tools).unwrap();
        let est_tokens = serialized.chars().count().div_ceil(4);
        assert!(
            est_tokens <= 2200,
            "full tool catalog schema overhead must be <= 2200 tokens (was ~7029), got {est_tokens}"
        );
        let instructions = server
            .get_info()
            .instructions
            .unwrap_or_default()
            .to_lowercase();
        assert!(
            instructions.contains("grep")
                || instructions.contains("rg")
                || instructions.contains("text search"),
            "instructions must clarify when direct text search suffices for known identifiers"
        );
    }

    #[tokio::test]
    async fn tdd_p0_2_always_load_meta_only_on_search_code_under_250_tokens() -> anyhow::Result<()>
    {
        for profile in [McpProfile::Full, McpProfile::Minimal] {
            let (server_transport, client_transport) = tokio::io::duplex(64 * 1024);
            let server = tokio::spawn(async move {
                MementoMcp::with_profile(profile)
                    .serve(server_transport)
                    .await?
                    .waiting()
                    .await?;
                anyhow::Ok(())
            });
            let client = ().serve(client_transport).await?;
            let catalog = client.list_tools(None).await?;

            let mut saw_search_code = false;
            for tool in &catalog.tools {
                let raw = serde_json::to_value(tool)?;
                let always_load = raw
                    .get("_meta")
                    .and_then(|m| m.get("anthropic/alwaysLoad"))
                    .and_then(Value::as_bool);
                if tool.name == "memento_search_code" {
                    saw_search_code = true;
                    assert_eq!(
                        always_load,
                        Some(true),
                        "memento_search_code must carry _meta[\"anthropic/alwaysLoad\"] = true, got: {raw}"
                    );
                    assert_eq!(
                        tool.description.as_deref(),
                        Some("Use before grep when you know what the code does but not its name. Returns the function body with line numbers."),
                        "memento_search_code description mismatch"
                    );
                    let serialized = serde_json::to_string(&raw)?;
                    let est_tokens = serialized.chars().count().div_ceil(4);
                    assert!(
                        est_tokens < 250,
                        "memento_search_code tool definition must be < 250 tokens, got {est_tokens} ({} chars):\n{serialized}",
                        serialized.len()
                    );
                } else {
                    assert!(
                        always_load.is_none(),
                        "only memento_search_code may have anthropic/alwaysLoad, found on {}: {raw}",
                        tool.name
                    );
                }
            }
            assert!(saw_search_code, "memento_search_code missing from catalog");

            client.cancel().await?;
            server.await??;
        }

        // Also verify compact code search groups same-file hits under one header and shows other_symbols
        let sample = serde_json::json!({
            "hits": [
                {
                    "repo": "demo",
                    "file_path": "src/billing.rs",
                    "lang": "rust",
                    "symbol": "fn_a",
                    "qualified_name": "fn_a",
                    "kind": "fn",
                    "line_start": 10,
                    "line_end": 20,
                    "score": 0.9,
                    "snippet": "10: pub fn fn_a() {}",
                    "other_symbols": ["fn_d (L70-L80)", "fn_e (L90-L100)"]
                },
                {
                    "repo": "demo",
                    "file_path": "src/other.rs",
                    "lang": "rust",
                    "symbol": "fn_x",
                    "qualified_name": "fn_x",
                    "kind": "fn",
                    "line_start": 5,
                    "line_end": 12,
                    "score": 0.85,
                    "snippet": "5: pub fn fn_x() {}"
                },
                {
                    "repo": "demo",
                    "file_path": "src/billing.rs",
                    "lang": "rust",
                    "symbol": "fn_b",
                    "qualified_name": "fn_b",
                    "kind": "fn",
                    "line_start": 30,
                    "line_end": 42,
                    "score": 0.8,
                    "snippet": "30: pub fn fn_b() {}"
                }
            ]
        });
        let rendered = format_compact_code_search(&sample);
        assert_eq!(
            rendered.matches("src/billing.rs").count(),
            1,
            "same-file hits must be grouped under a single file header:\n{rendered}"
        );
        assert!(
            rendered.contains("fn_d (L70-L80)"),
            "rendered output must include other candidate symbols line:\n{rendered}"
        );
        Ok(())
    }

    #[test]
    fn texts_follow_good_code_hits_and_lead_when_the_code_did_not_answer() {
        let text = serde_json::json!({
            "repo": "radio", "file_path": "roteiros/roteiro1.txt", "lang": "pt",
            "line_start": 3, "line_end": 9, "snippet": "A **polícia** prendeu quinze", "score": 0.9
        });
        let code = serde_json::json!({
            "repo": "radio", "file_path": "src/a.py", "lang": "python", "symbol": "publicar",
            "qualified_name": "publicar", "kind": "fn", "line_start": 1, "line_end": 2, "score": 0.9
        });
        let render = |hits: Value, low: bool| {
            format_compact_code_search(&serde_json::json!({
                "hits": hits, "texts": [text.clone()], "low_confidence": low
            }))
        };
        let reference = "radio/roteiros/roteiro1.txt:L3-L9 (text, pt)";
        let alone = render(serde_json::json!([]), false);
        assert!(
            alone.contains(reference) && !alone.contains("no reliable matches"),
            "{alone}"
        );
        for (low, texts_first) in [(false, false), (true, true)] {
            let out = render(serde_json::json!([code.clone()]), low);
            let at = |needle: &str| out.find(needle).unwrap_or(usize::MAX);
            assert_eq!(at(reference) < at("src/a.py"), texts_first, "{out}");
        }
    }

    #[test]
    fn tdd_p1_6_and_p2_9_instructions_and_non_default_session_tracking() {
        let server = MementoMcp::with_profile(McpProfile::Minimal);
        let instructions = server.get_info().instructions.unwrap_or_default();
        assert!(
            instructions.contains("Open files only for what is still missing."),
            "instructions must include 'Open files only for what is still missing.': {instructions}"
        );
        assert!(
            instructions.to_lowercase().contains("before any other tool"),
            "instructions must mention calling preflight/search_code before any other tool for conceptual questions: {instructions}"
        );
        let sid = server.resolve_session_id();
        assert!(
            !sid.is_empty() && sid != "default",
            "MCP server must emit a real per-session ID, never 'default', got `{sid}`"
        );
    }
}
