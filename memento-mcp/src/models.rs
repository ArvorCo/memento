use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchRequest {
    pub query: String,
    pub limit: Option<usize>,
    pub max_chars_per_result: Option<usize>,
    pub include_answer: Option<bool>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SearchResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
    pub confidence: f64,
    pub query_tokens: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub concepts: Vec<String>,
    pub evidence: Vec<EvidenceResult>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EvidenceResult {
    pub source_path: String,
    pub chunk_index: usize,
    pub score: f64,
    pub excerpt: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub excerpt_truncated: bool,
}

#[derive(Debug, Serialize)]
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
    pub source_path: String,
    pub offset_chars: Option<usize>,
    pub max_chars: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct DocumentRequest {
    pub source_path: String,
    pub offset_chars: usize,
    pub max_chars: usize,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SyncSourceRequest {
    /// file|folder|obsidian|claude|codex
    pub source: String,
    pub path: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ImportRequest {
    pub source: String,
    pub path: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct PreflightToolRequest {
    pub task: String,
    pub repo: Option<String>,
    /// Max response tokens (80-8000, default 1500).
    pub token_budget: Option<usize>,
    pub include_code: Option<bool>,
    pub include_vault: Option<bool>,
    /// markdown|json|both
    pub format: Option<String>,
    pub top_level_only: Option<bool>,
    pub exclude_session: Option<String>,
    /// Include structured JSON lists (default false).
    pub verbose: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DiagnoseToolRequest {
    pub error: String,
    pub repo: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RememberToolRequest {
    /// command|tool_recipe|error_fix|decision|env_fact|preference|handoff
    pub kind: String,
    pub title: String,
    pub content: String,
    pub repo: Option<String>,
    pub command: Option<String>,
    pub error_signature: Option<String>,
    pub file_path: Option<String>,
    pub symbol: Option<String>,
    pub decision_id: Option<String>,
    pub tags: Option<Vec<String>>,
    pub fingerprint: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchCodeToolRequest {
    pub query: String,
    pub repo: Option<String>,
    /// fn|method|struct|class|actor|interface|enum|const|test|doc|text (.txt files)
    pub kind: Option<String>,
    pub include_tests: Option<bool>,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CodeGraphToolRequest {
    pub symbol: String,
    pub repo: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct IndexCodeToolRequest {
    pub path: String,
    pub repo: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ToolCacheRequest {
    /// get|put
    pub action: String,
    pub tool_name: String,
    pub args_key: String,
    pub repo: Option<String>,
    pub fingerprint: String,
    pub summary: Option<String>,
    pub ttl_seconds: Option<i64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchSessionsToolRequest {
    pub query: String,
    pub repo: Option<String>,
    pub agent: Option<String>,
    pub file: Option<String>,
    pub after: Option<String>,
    pub before: Option<String>,
    pub top_level_only: Option<bool>,
    pub exclude_session: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ShowSessionToolRequest {
    /// Full session record id (e.g. `t3::...`, `codex::...`) or raw session_id
    pub id: String,
    /// Return only turns after this 1-based turn_index (for live tailing)
    pub after_turn: Option<usize>,
    /// Return the last N turns directly
    pub tail: Option<usize>,
    /// Filter turns by author_kind (human|assistant|tool|system|synthetic)
    pub author_kind: Option<String>,
    /// Max turns to return in this page (default 20, max 100)
    pub limit: Option<usize>,
    /// Max character budget for returned turns (default 32000)
    pub max_chars: Option<usize>,
}
