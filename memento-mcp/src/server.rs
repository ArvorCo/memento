use rmcp::handler::server::{router::tool::ToolRouter, wrapper::Parameters};
use rmcp::{tool, tool_handler, tool_router, ServerHandler};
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
        Self {
            client: DaemonClient::from_environment(),
            tool_router: router,
        }
    }

    fn session_id() -> Option<String> {
        std::env::var("MEMENTO_SESSION_ID")
            .ok()
            .filter(|s| !s.trim().is_empty())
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
                "/ops/preflight",
                &serde_json::json!({
                    "task": request.task,
                    "repo": request.repo,
                    "token_budget": request.token_budget.unwrap_or(1500).clamp(300, 8_000),
                    "include_code": request.include_code.unwrap_or(true),
                    "include_vault": request.include_vault.unwrap_or(true),
                    "verbose": verbose,
                    "session_id": Self::session_id(),
                }),
            )
            .await
            .map_err(actionable_error)?;
        if !verbose {
            if let Some(block) = val.get("prompt_block").and_then(Value::as_str) {
                return Ok(block.to_owned());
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

    /// Search indexed code by concept or question; returns masked code snippets for top 1-3 hits and 1-liners for the rest.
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
                    "session_id": Self::session_id(),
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
                "/sessions/search",
                &serde_json::json!({
                    "query": request.query,
                    "repo": request.repo,
                    "agent": request.agent,
                    "file": request.file,
                    "after": request.after,
                    "before": request.before,
                    "limit": request.limit.unwrap_or(6).clamp(1, 25),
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
    instructions = "Use memento_preflight when resuming work, checking decisions/known errors, or answering codebase questions without a filename. Use memento_search_code for conceptual code questions when you do not know the file or exact symbol. For a known exact identifier or filename, direct text search (rg/grep) is faster. Save verified fixes, commands, decisions, and handoffs with memento_remember."
)]
impl ServerHandler for MementoMcp {}

fn format_compact_code_search(val: &Value) -> String {
    let mut out = String::new();
    if let Some(warnings) = val.get("warnings").and_then(Value::as_array) {
        for w in warnings.iter().filter_map(Value::as_str) {
            out.push_str(&format!("> Aviso: {w}\n"));
        }
    }
    let hits = val
        .get("hits")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if hits.is_empty() {
        let notice = val
            .get("notice")
            .and_then(Value::as_str)
            .unwrap_or("nada confiável encontrado");
        out.push_str(notice);
        return out;
    }
    for (idx, h) in hits.iter().enumerate() {
        let path = h["file_path"].as_str().unwrap_or("");
        let l1 = h["line_start"].as_u64().unwrap_or(0);
        let l2 = h["line_end"].as_u64().unwrap_or(0);
        let qn = h["qualified_name"].as_str().unwrap_or("");
        let kind = h["kind"].as_str().unwrap_or("");
        let lang = h["lang"].as_str().unwrap_or("");
        if idx < 3 {
            out.push_str(&format!("{}. {path}:L{l1}-L{l2} `{qn}` ({kind})", idx + 1));
            if let Some(tests) = h.get("related_tests").and_then(Value::as_array) {
                let ts: Vec<&str> = tests.iter().take(2).filter_map(Value::as_str).collect();
                if !ts.is_empty() {
                    out.push_str(&format!(" | tests: {}", ts.join(", ")));
                }
            }
            out.push('\n');
            if let Some(snip) = h.get("snippet").and_then(Value::as_str) {
                out.push_str(&format!("```{lang}\n{snip}\n```\n"));
            } else if let Some(sig) = h.get("signature").and_then(Value::as_str) {
                out.push_str(&format!("  sig: {sig}\n"));
            }
        } else {
            out.push_str(&format!("{}. {path}:L{l1}-L{l2} {qn} ({kind})\n", idx + 1));
        }
    }
    out.trim_end().to_owned()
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
        assert_eq!(tools.len(), 13);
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

        assert_eq!(catalog.tools.len(), 13);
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
}
