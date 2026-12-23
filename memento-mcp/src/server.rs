use rmcp::handler::server::{router::tool::ToolRouter, wrapper::Parameters};
use rmcp::{tool, tool_handler, tool_router, Json, ServerHandler};

use crate::client::DaemonClient;
use crate::models::*;

#[derive(Debug, Clone)]
pub struct MementoMcp {
    client: DaemonClient,
    tool_router: ToolRouter<Self>,
}

impl MementoMcp {
    pub fn new() -> Self {
        Self {
            client: DaemonClient::from_environment(),
            tool_router: Self::tool_router(),
        }
    }
}

impl Default for MementoMcp {
    fn default() -> Self {
        Self::new()
    }
}

#[tool_router(router = tool_router)]
impl MementoMcp {
    /// Search local memory and return a bounded answer plus ranked, traceable evidence.
    #[tool(
        name = "memento_search_memory",
        annotations(
            title = "Search Memento Memory",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn search_memory(
        &self,
        Parameters(request): Parameters<SearchRequest>,
    ) -> Result<Json<SearchResponse>, String> {
        let query = request.query.trim();
        if query.is_empty() || query.chars().count() > 2_000 {
            return Err("query must contain 1-2000 characters".to_string());
        }
        let limit = request.limit.unwrap_or(5).clamp(1, 20);
        let max_chars = request.max_chars_per_result.unwrap_or(800).clamp(80, 4_000);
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
        Ok(Json(compact_search_response(
            response,
            max_chars,
            request.include_answer.unwrap_or(true),
        )))
    }

    /// Read one bounded page from an already ingested document using an exact search result path.
    #[tool(
        name = "memento_get_document",
        annotations(
            title = "Read Memento Document",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn get_document(
        &self,
        Parameters(request): Parameters<GetDocumentRequest>,
    ) -> Result<Json<DocumentResponse>, String> {
        if request.source_path.trim().is_empty() {
            return Err("source_path must be copied exactly from a search result".to_string());
        }
        self.client
            .post(
                "/document",
                &DocumentRequest {
                    source_path: request.source_path,
                    offset_chars: request.offset_chars.unwrap_or(0),
                    max_chars: request.max_chars.unwrap_or(4_000).clamp(1, 20_000),
                },
            )
            .await
            .map(Json)
            .map_err(actionable_error)
    }

    /// Inspect local memory readiness, corpus size, graph size, and scheduler state.
    #[tool(
        name = "memento_get_status",
        annotations(
            title = "Get Memento Status",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn get_status(&self) -> Result<Json<StatusResponse>, String> {
        self.client
            .get("/status")
            .await
            .map(Json)
            .map_err(actionable_error)
    }

    /// Incrementally synchronize one configured local source into memory; removed source files remove stale chunks.
    #[tool(
        name = "memento_sync_source",
        annotations(
            title = "Sync Memento Source",
            read_only_hint = false,
            destructive_hint = true,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn sync_source(
        &self,
        Parameters(request): Parameters<SyncSourceRequest>,
    ) -> Result<Json<SyncResponse>, String> {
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
        self.client
            .post(
                "/sync",
                &ImportRequest {
                    source: request.source,
                    path: request.path,
                },
            )
            .await
            .map(Json)
            .map_err(actionable_error)
    }

    /// Recompute local spectral memory signals after ingest or synchronization.
    #[tool(
        name = "memento_learn",
        annotations(
            title = "Learn Memento Memory",
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn learn(&self) -> Result<Json<LearnResponse>, String> {
        self.client
            .post("/learn", &serde_json::json!({}))
            .await
            .map(Json)
            .map_err(actionable_error)
    }

    /// Build a single token-budgeted preflight context pack (handoffs, known pitfalls, exact code symbols + line spans, verified commands, decisions, preferences, and vault notes) before starting a task.
    #[tool(
        name = "memento_preflight",
        annotations(
            title = "Memento Preflight Context",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn preflight(
        &self,
        Parameters(request): Parameters<PreflightToolRequest>,
    ) -> Result<Json<PreflightResponse>, String> {
        if request.task.trim().is_empty() {
            return Err("task cannot be empty".to_string());
        }
        self.client
            .post(
                "/ops/preflight",
                &serde_json::json!({
                    "task": request.task,
                    "repo": request.repo,
                    "token_budget": request.token_budget.unwrap_or(1500).clamp(300, 8_000),
                    "include_code": request.include_code.unwrap_or(true),
                    "include_vault": request.include_vault.unwrap_or(true),
                }),
            )
            .await
            .map(Json)
            .map_err(actionable_error)
    }

    /// Diagnose an error message, compiler diagnostic, or stack trace against stored error_fix memories and related code symbols.
    #[tool(
        name = "memento_diagnose",
        annotations(
            title = "Diagnose Error From Memory",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn diagnose(
        &self,
        Parameters(request): Parameters<DiagnoseToolRequest>,
    ) -> Result<Json<DiagnoseResponse>, String> {
        if request.error.trim().is_empty() {
            return Err("error text cannot be empty".to_string());
        }
        self.client
            .post(
                "/ops/diagnose",
                &serde_json::json!({
                    "error": request.error,
                    "repo": request.repo,
                    "limit": request.limit.unwrap_or(5).clamp(1, 20),
                }),
            )
            .await
            .map(Json)
            .map_err(actionable_error)
    }

    /// Store a distilled operational memory (command, tool_recipe, error_fix, decision, env_fact, preference, or handoff). Secrets and tokens are redacted automatically.
    #[tool(
        name = "memento_remember",
        annotations(
            title = "Remember Operational Memory",
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn remember(
        &self,
        Parameters(request): Parameters<RememberToolRequest>,
    ) -> Result<Json<OpsRecordDto>, String> {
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
        self.client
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
            .map(Json)
            .map_err(actionable_error)
    }

    /// Search indexed code symbols (Tree-sitter AST) and return compact signatures, exact line spans, callers, and related tests so you can read only the exact lines needed instead of whole files.
    #[tool(
        name = "memento_search_code",
        annotations(
            title = "Search Structural Code Memory",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn search_code(
        &self,
        Parameters(request): Parameters<SearchCodeToolRequest>,
    ) -> Result<Json<SearchCodeResponse>, String> {
        if request.query.trim().is_empty() {
            return Err("query cannot be empty".to_string());
        }
        self.client
            .post(
                "/code/search",
                &serde_json::json!({
                    "query": request.query,
                    "repo": request.repo,
                    "kind": request.kind,
                    "include_tests": request.include_tests.unwrap_or(false),
                    "limit": request.limit.unwrap_or(10).clamp(1, 30),
                }),
            )
            .await
            .map(Json)
            .map_err(actionable_error)
    }

    /// Resolve definitions, callers, callees, and related tests for a code symbol in under 1 ms.
    #[tool(
        name = "memento_code_graph",
        annotations(
            title = "Inspect Code Call & Test Graph",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn code_graph(
        &self,
        Parameters(request): Parameters<CodeGraphToolRequest>,
    ) -> Result<Json<CodeGraphResponse>, String> {
        if request.symbol.trim().is_empty() {
            return Err("symbol cannot be empty".to_string());
        }
        self.client
            .post(
                "/code/graph",
                &serde_json::json!({
                    "symbol": request.symbol,
                    "repo": request.repo,
                }),
            )
            .await
            .map(Json)
            .map_err(actionable_error)
    }

    /// Incrementally index a local repository into Structural Code Memory (Tree-sitter AST + Call/Test Graph).
    #[tool(
        name = "memento_index_code",
        annotations(
            title = "Index Local Code Repository",
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn index_code(
        &self,
        Parameters(request): Parameters<IndexCodeToolRequest>,
    ) -> Result<Json<CodeIndexResponse>, String> {
        if request.path.trim().is_empty() {
            return Err("path cannot be empty".to_string());
        }
        self.client
            .post(
                "/code/index",
                &serde_json::json!({
                    "path": request.path,
                    "repo": request.repo,
                }),
            )
            .await
            .map(Json)
            .map_err(actionable_error)
    }

    /// Get or put a fingerprint-verified summary for an expensive read-only tool call to avoid repeating large inspections when repo/file state has not changed.
    #[tool(
        name = "memento_tool_cache",
        annotations(
            title = "Memento Tool Output Cache",
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn tool_cache(
        &self,
        Parameters(request): Parameters<ToolCacheRequest>,
    ) -> Result<Json<ToolCacheResponse>, String> {
        let repo = request.repo.unwrap_or_else(|| "global".to_string());
        match request.action.trim().to_ascii_lowercase().as_str() {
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
                .map(Json)
                .map_err(actionable_error),
            "put" => {
                let summary = request
                    .summary
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| "summary is required when action is \"put\"".to_string())?;
                let entry: ToolCacheEntryDto = self
                    .client
                    .post(
                        "/ops/cache/put",
                        &serde_json::json!({
                            "tool_name": request.tool_name,
                            "args_key": request.args_key,
                            "repo": repo,
                            "fingerprint": request.fingerprint,
                            "summary": summary,
                            "raw_chars_avoided": request.raw_chars_avoided.unwrap_or(0),
                            "ttl_seconds": request.ttl_seconds.unwrap_or(3600),
                        }),
                    )
                    .await
                    .map_err(actionable_error)?;
                Ok(Json(ToolCacheResponse {
                    hit: true,
                    entry: Some(entry),
                }))
            }
            other => Err(format!(
                "invalid action `{other}`; expected \"get\" or \"put\""
            )),
        }
    }

    /// Search past agent & bot session traces across T3 Code, Aginus, Entire checkpoints, Claude Code, Codex, Droid, Pi, OpenClaw, and Antigravity (auto-redacted, filterable by repo, agent, file touched, and date).
    #[tool(
        name = "memento_search_sessions",
        annotations(
            title = "Search Agent & Bot Sessions",
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    pub async fn search_sessions(
        &self,
        Parameters(request): Parameters<SearchSessionsToolRequest>,
    ) -> Result<Json<SearchSessionsResponse>, String> {
        self.client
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
            .map(Json)
            .map_err(actionable_error)
    }
}

#[tool_handler(
    router = self.tool_router,
    name = "memento-mcp",
    instructions = "Call memento_preflight first to get a token-budgeted context pack (handoffs, pitfalls, exact code symbols + line spans, commands, decisions). Use memento_search_code and memento_code_graph before reading full files. Use memento_diagnose immediately when a command or test fails. Persist verified fixes, commands, decisions, and handoffs with memento_remember."
)]
impl ServerHandler for MementoMcp {}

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
        let server = MementoMcp::new();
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
        assert!(search.output_schema.is_some());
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

    #[tokio::test]
    async fn protocol_handshake_lists_all_tools() -> anyhow::Result<()> {
        let (server_transport, client_transport) = tokio::io::duplex(64 * 1024);
        let server = tokio::spawn(async move {
            MementoMcp::new()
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
}
