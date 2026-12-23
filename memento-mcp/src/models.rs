use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchRequest {
    /// Natural-language question or exact terms to retrieve.
    pub query: String,
    /// Number of ranked source documents to return (1-20, default 5).
    pub limit: Option<usize>,
    /// Maximum Unicode characters per evidence excerpt (80-4000, default 800).
    pub max_chars_per_result: Option<usize>,
    /// Include Memento's grounded extractive answer (default true).
    pub include_answer: Option<bool>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct SearchResponse {
    pub answer: Option<String>,
    pub confidence: f64,
    pub query_tokens: usize,
    pub concepts: Vec<String>,
    pub evidence: Vec<EvidenceResult>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceResult {
    pub source_path: String,
    pub chunk_index: usize,
    pub score: f64,
    pub excerpt: String,
    pub excerpt_truncated: bool,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct QueryRequest {
    pub query: String,
    pub top_k: usize,
}

#[derive(Debug, Deserialize)]
pub struct QueryResponse {
    pub answer: String,
    pub results: Vec<QueryResult>,
    pub confidence: f64,
    pub query_tokens: usize,
    pub key_concepts: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct QueryResult {
    pub content: String,
    pub score: f64,
    pub source_path: String,
    pub chunk_index: usize,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetDocumentRequest {
    /// Exact source_path returned by memento_search_memory.
    pub source_path: String,
    /// Unicode character offset for pagination (default 0).
    pub offset_chars: Option<usize>,
    /// Maximum Unicode characters to return (1-20000, default 4000).
    pub max_chars: Option<usize>,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct DocumentRequest {
    pub source_path: String,
    pub offset_chars: usize,
    pub max_chars: usize,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct DocumentResponse {
    pub source_path: String,
    pub title: Option<String>,
    pub content: String,
    pub offset_chars: usize,
    pub returned_chars: usize,
    pub total_chars: usize,
    pub has_more: bool,
    pub next_offset_chars: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct StatusResponse {
    pub vocabulary_size: usize,
    pub non_zero_count: usize,
    pub coherence_score: f64,
    pub total_chunks: usize,
    pub total_sources: usize,
    pub document_graph_edges: usize,
    pub domain: String,
    pub runtime_manifest_generation: u64,
    pub runtime_segment_count: usize,
    pub runtime_segments_ready: bool,
    pub runtime_graph_ready: bool,
    pub runtime_embedding_ready: bool,
    pub scheduler_enabled: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SyncSourceRequest {
    /// Source kind: file, folder, obsidian, claude, or codex.
    pub source: String,
    /// Required for file, folder, and obsidian; omitted for local session stores.
    pub path: Option<String>,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct ImportRequest {
    pub source: String,
    pub path: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct SyncResponse {
    pub chunks_synced: usize,
    pub source_type: String,
    pub removed_chunks: usize,
    pub removed_sources: usize,
    pub added_files: usize,
    pub updated_files: usize,
    pub removed_files: usize,
    pub unchanged_files: usize,
    pub coherence_after: f64,
    pub eigenvectors_computed: usize,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct LearnResponse {
    pub coherence_before: f64,
    pub coherence_after: f64,
    pub eigenvectors_computed: usize,
}

// ---------------------------------------------------------------------------
// Universal Operational Memory & Structural Code Memory MCP models
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, JsonSchema)]
pub struct PreflightToolRequest {
    /// Short description of the task you are starting.
    pub task: String,
    /// Optional repository name to prioritize (e.g., "memento", "aginus").
    pub repo: Option<String>,
    /// Strict token budget for the packed context block (300-8000, default 1500).
    pub token_budget: Option<usize>,
    /// Include structural code symbols and exact line spans (default true).
    pub include_code: Option<bool>,
    /// Include relevant vault notes if budget permits (default true).
    pub include_vault: Option<bool>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct OpsRecordDto {
    pub id: String,
    pub kind: String,
    pub repo: String,
    pub title: String,
    pub content: String,
    pub command: Option<String>,
    pub error_signature: Option<String>,
    pub file_path: Option<String>,
    pub symbol: Option<String>,
    pub decision_id: Option<String>,
    pub tags: Vec<String>,
    pub status: String,
    pub use_count: u64,
    pub redacted: bool,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct OpsHitDto {
    pub record: OpsRecordDto,
    pub score: f64,
    pub stale_warning: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct CodeHitDto {
    pub repo: String,
    pub file_path: String,
    pub lang: String,
    pub symbol: String,
    pub qualified_name: String,
    pub kind: String,
    pub signature: String,
    pub doc: String,
    pub line_start: usize,
    pub line_end: usize,
    pub is_test: bool,
    pub callers: Vec<String>,
    pub related_tests: Vec<String>,
    pub score: f64,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct PreflightVaultNoteDto {
    pub source_path: String,
    pub score: f64,
    pub excerpt: String,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct PreflightResponse {
    pub task: String,
    pub repo: Option<String>,
    pub budget_tokens: usize,
    pub estimated_tokens: usize,
    pub took_ms: f64,
    pub semantic_terms: Vec<String>,
    pub handoffs: Vec<OpsHitDto>,
    pub pitfalls: Vec<OpsHitDto>,
    pub code_symbols: Vec<CodeHitDto>,
    pub commands: Vec<OpsHitDto>,
    pub decisions: Vec<OpsHitDto>,
    pub env_and_prefs: Vec<OpsHitDto>,
    #[serde(default)]
    pub recent_sessions: Vec<SessionHitDto>,
    pub vault_notes: Vec<PreflightVaultNoteDto>,
    pub prompt_block: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DiagnoseToolRequest {
    /// Error message, compiler diagnostic, or stack trace to diagnose.
    pub error: String,
    /// Optional repository name.
    pub repo: Option<String>,
    /// Maximum matching fixes to return (1-20, default 5).
    pub limit: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct DiagnoseResponse {
    pub normalized_signature: String,
    pub extracted_codes: Vec<String>,
    pub matches: Vec<OpsHitDto>,
    pub related_symbols: Vec<CodeHitDto>,
    pub took_ms: f64,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RememberToolRequest {
    /// Kind: command, tool_recipe, error_fix, decision, env_fact, preference, or handoff.
    pub kind: String,
    /// Concise title describing the operational memory.
    pub title: String,
    /// Distilled, reusable content (secrets are redacted automatically).
    pub content: String,
    /// Repository name (default "global").
    pub repo: Option<String>,
    /// Optional verified shell command or tool invocation.
    pub command: Option<String>,
    /// Optional error signature for error_fix entries.
    pub error_signature: Option<String>,
    /// Optional associated file path.
    pub file_path: Option<String>,
    /// Optional associated code symbol.
    pub symbol: Option<String>,
    /// Optional stable decision ID (supersedes prior active revisions with the same ID).
    pub decision_id: Option<String>,
    /// Optional tags for filtering.
    pub tags: Option<Vec<String>>,
    /// Optional git SHA or file fingerprint.
    pub fingerprint: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchCodeToolRequest {
    /// Symbol name, identifier, or natural-language code query.
    pub query: String,
    /// Optional repository name filter.
    pub repo: Option<String>,
    /// Optional symbol kind filter (fn, method, struct, trait, enum, class, interface, test).
    pub kind: Option<String>,
    /// Include test functions in results (default false).
    pub include_tests: Option<bool>,
    /// Maximum symbols to return (1-30, default 10).
    pub limit: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct SearchCodeResponse {
    pub hits: Vec<CodeHitDto>,
    pub took_ms: f64,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CodeGraphToolRequest {
    /// Exact or qualified symbol name (e.g. "search_hybrid_question").
    pub symbol: String,
    /// Optional repository name filter.
    pub repo: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct CodeSymbolDto {
    pub id: String,
    pub repo: String,
    pub file_path: String,
    pub lang: String,
    pub symbol: String,
    pub qualified_name: String,
    pub kind: String,
    pub signature: String,
    pub doc: String,
    pub line_start: usize,
    pub line_end: usize,
    pub is_test: bool,
    pub calls: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct CodeGraphResponse {
    pub symbol: String,
    pub repo: Option<String>,
    pub definitions: Vec<CodeSymbolDto>,
    pub callers: Vec<CodeSymbolDto>,
    pub callees: Vec<CodeSymbolDto>,
    pub related_tests: Vec<CodeSymbolDto>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct IndexCodeToolRequest {
    /// Absolute local path to the repository root to index.
    pub path: String,
    /// Optional repository name override (defaults to folder name).
    pub repo: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct CodeIndexResponse {
    pub repo: String,
    pub root: String,
    pub git_head: Option<String>,
    pub files_scanned: usize,
    pub files_updated: usize,
    pub files_unchanged: usize,
    pub files_deleted: usize,
    pub total_symbols: usize,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ToolCacheRequest {
    /// Action: "get" to lookup a fingerprint-verified summary, or "put" to store one.
    pub action: String,
    /// Tool or command name (e.g., "cargo_test", "git_status", "read_architecture").
    pub tool_name: String,
    /// Canonical argument key identifying this invocation.
    pub args_key: String,
    /// Repository name (default "global").
    pub repo: Option<String>,
    /// Current repo HEAD SHA or file mtime:size fingerprint for freshness verification.
    pub fingerprint: String,
    /// Distilled summary to store (required when action == "put"; secrets are redacted).
    pub summary: Option<String>,
    /// Approximate raw output chars avoided by reusing this summary (optional for "put").
    pub raw_chars_avoided: Option<usize>,
    /// TTL in seconds (optional for "put", default 3600).
    pub ttl_seconds: Option<i64>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct ToolCacheEntryDto {
    pub cache_key: String,
    pub tool_name: String,
    pub args_key: String,
    pub repo: String,
    pub fingerprint: String,
    pub summary: String,
    pub raw_chars_avoided: usize,
    pub hits: u64,
    pub redacted: bool,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct ToolCacheResponse {
    pub hit: bool,
    pub entry: Option<ToolCacheEntryDto>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchSessionsToolRequest {
    /// Natural-language query, topic, error, or Entire checkpoint ID to locate across past agent/bot sessions.
    pub query: String,
    /// Optional repository/project filter (e.g., "memento", "aginus", "PNAD", "vault").
    pub repo: Option<String>,
    /// Optional agent runtime filter (t3, aginus, entire, claude, codex, droid, pi, openclaw, antigravity).
    pub agent: Option<String>,
    /// Optional touched file path filter (e.g., "vault_search/mod.rs").
    pub file: Option<String>,
    /// Inclusive UTC start date `YYYY-MM-DD`.
    pub after: Option<String>,
    /// Inclusive UTC end date `YYYY-MM-DD`.
    pub before: Option<String>,
    /// Maximum sessions to return (1-25, default 6).
    pub limit: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct SessionHitDto {
    pub id: String,
    pub session_id: String,
    pub agent: String,
    pub repo: String,
    pub title: String,
    pub summary: String,
    pub source_path: String,
    pub checkpoint_id: Option<String>,
    pub branch: Option<String>,
    pub files_touched: Vec<String>,
    pub timestamp_iso: String,
    pub turn_count: usize,
    pub score: f64,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct SearchSessionsResponse {
    pub hits: Vec<SessionHitDto>,
    pub took_ms: f64,
}
