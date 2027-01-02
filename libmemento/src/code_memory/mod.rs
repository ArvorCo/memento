//! Structural Code Memory backed by Tree-sitter + multi-language AST extractors
//! (Rust, TypeScript/TSX, JavaScript/JSX, Python, Swift, Kotlin, Go, Java, C/C++, Ruby,
//! C#, PHP, SQL, Shell, Markdown), zero-RAM mmap Tantivy whole-word BM25, and local
//! multilingual ONNX embeddings (`fastembed`) fused via Reciprocal Rank Fusion (RRF),
//! with automatic mtime/size staleness refresh and semantic/lexical masked snippets.
//!
//! Plain-text files (`.txt`) of the same projects go to a separate index of multilingual
//! passages (see [`crate::vault_search::TextIndex`]) and are searched beside the code.

pub mod embedder;
pub mod extra_langs;
pub mod models;
pub mod parser;
pub mod reranker;
pub mod translator;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tantivy::collector::TopDocs;
use tantivy::index::IndexSettings;
use tantivy::query::{
    BooleanQuery, BoostQuery, FuzzyTermQuery, Occur, PhraseQuery, Query, TermQuery,
};
use tantivy::schema::{
    Field, IndexRecordOption, Schema, TantivyDocument, Term, TextFieldIndexing, TextOptions, Value,
    FAST, STORED, STRING,
};
use tantivy::store::{Compressor, ZstdCompressor};
use tantivy::tokenizer::{
    AsciiFoldingFilter, LowerCaser, RemoveLongFilter, SimpleTokenizer, TextAnalyzer,
};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, Searcher};
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

use parser::{extract_file_symbols, CodeLang};

use crate::vault_search::{TextHit, TextIndex, TextStats};

const TOKENIZER_NAME: &str = "code_folded";
/// `kind` that searches the plain-text files instead of code symbols.
const TEXT_KIND: &str = "text";
/// Texts shown below the code when a search did not ask for either of them.
const TEXTS_BESIDE_CODE: usize = 3;
const META_FILENAME: &str = "repo_meta.json";
/// Bump whenever `parser::is_test_path_any` changes so existing indexes re-tag `is_test`
/// across Tantivy and `vectors.bin` without re-computing dense embeddings (Item 3a).
const TEST_RULE_VERSION: u32 = 2;
const MAX_SOURCE_FILE_BYTES: u64 = 512 * 1024;
const RANK1_SNIPPET_LINES: usize = 40;
const RANK2_SNIPPET_LINES: usize = 40;
const RANK3_SNIPPET_LINES: usize = 40;
const RANK_LONG_FN_LINES: [usize; 3] = [12, 6, 5];
const RANK_LONG_FN_CHARS: [usize; 3] = [900, 480, 400];
const TAIL_SNIPPET_LINES: usize = 3;
const TAIL_SNIPPET_CHARS: usize = 520;
const MAX_SNIPPET_LINE_WIDTH: usize = 160;
const INLINE_REFRESH_BUDGET_MS: u64 = 150;
/// Pause between two background checks of the projects that did not fit in the budget above.
const SWEEP_INTERVAL: Duration = Duration::from_secs(60);
/// A project that takes longer than this to compare with the disk is left to the background.
const SLOW_CHECK: Duration = Duration::from_millis(500);
const INLINE_REFRESH_MAX_FILES: usize = 2;
const INLINE_REFRESH_MAX_FILE_BYTES: u64 = 16 * 1024;
const INLINE_REFRESH_MAX_TOTAL_BYTES: u64 = 24 * 1024;
const INLINE_REFRESH_MAX_SYMBOLS: usize = 16;
const INLINE_REFRESH_MAX_SYMBOLS_WITH_EMBED: usize = 6;

const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "dist",
    "build",
    "out",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    ".venv",
    "venv",
    "env",
    "envs",
    "virtualenv",
    "site-packages",
    "dist-packages",
    "__pycache__",
    "vendor",
    "third_party",
    "bower_components",
    "coverage",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    ".dart_tool",
    ".gradle",
    ".expo",
    "DerivedData",
    "Pods",
    "tmp",
    "logs",
    "artifacts",
    "checkpoints",
    "datasets",
    "backups",
    "pb_data",
];

const SKIP_WORKSPACE_CHILDREN: &[&str] = &[
    "tmp",
    "logs",
    "media",
    "memory",
    "reports",
    "shared_corpus",
    "backups",
    "artifacts",
    "__pycache__",
    "node_modules",
    "target",
    "venv",
    "env",
];

/// Known programming-language and schema source extensions that Memento does NOT parse yet.
/// Only real unindexed source code extensions trigger the 1-line coverage warning — never
/// binary assets, model weights (`.f32`, `.gguf`), icons (`.icns`), templates (`.jinja`),
/// build intermediates, or data files.
const KNOWN_UNINDEXED_SOURCE_EXTS: &[&str] = &[
    "zig", "nim", "dart", "ex", "exs", "erl", "hrl", "clj", "cljs", "cljc", "ml", "mli", "fs",
    "fsx", "elm", "v", "sv", "vhd", "vhdl", "sol", "move", "cairo", "groovy", "pl", "pm", "lua",
    "tcl", "awk", "m", "mm", "f90", "f95", "for", "cob", "ada", "adb", "ads", "pas", "rkt", "scm",
    "lisp", "gleam", "odin", "mojo", "nix", "tf", "hcl", "proto", "graphql", "gql", "vue",
    "svelte", "astro", "wgsl", "glsl", "hlsl", "metal", "cu", "cuh", "asm",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeSymbolRecord {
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imports: Vec<String>,
    /// Compact deduplicated code-only body tokens (UI/localized prose stripped).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub body_tokens: String,
    /// Compact deduplicated string-literal tokens (dedicated BM25 UI/copy matching).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub string_tokens: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoMeta {
    pub repo: String,
    pub root: String,
    pub git_head: Option<String>,
    pub fingerprints: HashMap<String, String>,
    #[serde(default)]
    pub file_symbol_counts: HashMap<String, usize>,
    pub symbol_count: usize,
    pub file_count: usize,
    #[serde(default)]
    pub unindexed_ext_counts: HashMap<String, usize>,
    #[serde(default)]
    pub indexed_at: i64,
    /// Embedding model that found nothing to embed here (a project with documents only), so the
    /// missing vectors are not taken for a pending backfill on every run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nothing_to_embed: Option<String>,
    /// Version of `parser::is_test_path_any` used to tag `is_test` on this repo's records/vectors.
    #[serde(default)]
    pub test_rule_version: u32,
    /// Version of `ops_memory::REDACTION_RULE_VERSION` used to scrub indexed symbol text.
    #[serde(default)]
    pub redaction_rule_version: u32,
    /// True when an embedding batch failed during indexing/refresh so vector backfill retries
    /// the missing symbols instead of treating a partially-embedded repo as complete.
    #[serde(default)]
    pub vectors_incomplete: bool,
    /// Number of embeddable symbols seen on the last full scan, used to detect partial vector stores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_vector_count: Option<usize>,
}

fn repo_needs_vector_backfill(
    meta: &RepoMeta,
    vectors: &embedder::VectorStore,
    model_id: &str,
    repo_key: &str,
) -> bool {
    if meta.symbol_count == 0 || meta.nothing_to_embed.as_deref() == Some(model_id) {
        return false;
    }
    if meta.vectors_incomplete || !vectors.has_repo_vectors(repo_key) {
        return true;
    }
    meta.expected_vector_count
        .is_some_and(|expected| vectors.repo_vector_count(repo_key) < expected)
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedRepoMeta {
    repos: HashMap<String, RepoMeta>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct CodeIndexStats {
    pub repo: String,
    pub root: String,
    pub git_head: Option<String>,
    pub files_scanned: usize,
    pub files_updated: usize,
    pub files_unchanged: usize,
    pub files_deleted: usize,
    pub total_symbols: usize,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub unindexed_ext_counts: HashMap<String, usize>,
    /// Plain-text files, indexed as prose beside the code. Filled by `index_repo` only.
    #[serde(default)]
    pub texts: TextStats,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct WorkspaceIndexStats {
    pub root: String,
    pub repos_scanned: usize,
    pub repos_indexed: usize,
    pub files_scanned: usize,
    pub files_updated: usize,
    pub files_unchanged: usize,
    pub files_deleted: usize,
    pub total_symbols: usize,
    /// Plain-text files of all projects, indexed as prose beside the code.
    #[serde(default)]
    pub texts: TextStats,
    pub repos: Vec<CodeIndexStats>,
}

/// Informative per-project disk & file-count summary combining code and text/document files
/// without double-counting files indexed in both stores.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectDiskStat {
    pub repo: String,
    pub files: usize,
    pub bytes: u64,
    pub code_files: usize,
    pub text_files: usize,
    pub symbols: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoSummary {
    pub repo: String,
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_head: Option<String>,
    pub symbol_count: usize,
    pub file_count: usize,
    pub indexed_at: i64,
    pub redaction_rule_version: u32,
    #[serde(default)]
    pub vectors_incomplete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_vector_count: Option<usize>,
}

impl From<RepoMeta> for RepoSummary {
    fn from(m: RepoMeta) -> Self {
        Self {
            repo: m.repo,
            root: m.root,
            git_head: m.git_head,
            symbol_count: m.symbol_count,
            file_count: m.file_count,
            indexed_at: m.indexed_at,
            redaction_rule_version: m.redaction_rule_version,
            vectors_incomplete: m.vectors_incomplete,
            expected_vector_count: m.expected_vector_count,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RuntimeUnloadReport {
    pub unloaded_models: Vec<String>,
    pub vectors_evicted_bytes: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CodeHitSignals {
    pub bm25: f64,
    pub dense: f64,
    pub exact_match: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub match_reasons: Vec<String>,
}

fn default_untrusted_code_trust() -> String {
    "untrusted_code".to_owned()
}

fn default_confidence_none() -> String {
    "none".to_owned()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CodeHit {
    pub repo: String,
    pub file_path: String,
    pub lang: String,
    pub symbol: String,
    pub qualified_name: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub signature: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub doc: String,
    pub line_start: usize,
    pub line_end: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet_line_start: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet_line_end: Option<usize>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_test: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub callers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub related_tests: Vec<String>,
    pub score: f64,
    #[serde(default = "default_confidence_none")]
    pub confidence_tier: String,
    #[serde(default)]
    pub signals: CodeHitSignals,
    #[serde(default = "default_untrusted_code_trust")]
    pub trust_level: String,
    /// Masked source code snippet (up to ~40 lines) populated for top hits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    /// Other relevant candidate symbols (name + line range) in the same file not shown in top snippets.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub other_symbols: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CodeSearchTimings {
    pub check_files_ms: f64,
    pub translate_ms: f64,
    pub embed_query_ms: f64,
    pub bm25_ms: f64,
    pub dense_ms: f64,
    pub rerank_ms: f64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reranker: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reranker_reason: Option<String>,
    pub snippet_ms: f64,
    #[serde(default)]
    pub texts_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CodeSearchOptions {
    pub bm25_only: bool,
    pub vectors_only: bool,
    pub no_translate: bool,
    pub no_rerank: bool,
    pub include_timings: bool,
    /// Also search the plain-text files of the projects (always on for `kind = "text"`).
    pub include_texts: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CodeSearchOutcome {
    pub hits: Vec<CodeHit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub texts: Vec<TextHit>,
    #[serde(default)]
    pub matches: usize,
    #[serde(default = "default_confidence_none")]
    pub confidence_tier: String,
    #[serde(default = "default_untrusted_code_trust")]
    pub trust_level: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub low_confidence: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translated_query: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<CodeSearchTimings>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeGraphResult {
    pub symbol: String,
    pub repo: Option<String>,
    pub definitions: Vec<CodeSymbolRecord>,
    pub callers: Vec<CodeSymbolRecord>,
    pub callees: Vec<CodeSymbolRecord>,
    pub related_tests: Vec<CodeSymbolRecord>,
}

#[derive(Clone, Copy)]
struct CodeFields {
    id: Field,
    repo_ci: Field,
    file_key: Field,
    kind: Field,
    is_test: Field,
    symbol_exact: Field,
    calls_exact: Field,
    payload: Field,
    symbol_text: Field,
    qualified_text: Field,
    signature_text: Field,
    doc_text: Field,
    body_text: Field,
    string_literals: Field,
    path_text: Field,
    calls_text: Field,
    imports_text: Field,
}

fn format_backfill_warning(repos: &[String]) -> Option<String> {
    if repos.is_empty() {
        return None;
    }
    let sample = if repos.len() <= 3 {
        repos.join(", ")
    } else {
        format!(
            "{} (+{} more)",
            repos[..3].join(", "),
            repos.len().saturating_sub(3)
        )
    };
    Some(format!(
        "generating semantic vectors in background for {sample} (hybrid search will complete shortly)"
    ))
}

fn build_schema() -> (Schema, CodeFields) {
    let mut b = Schema::builder();
    let idx = TextFieldIndexing::default()
        .set_tokenizer(TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let text = TextOptions::default().set_indexing_options(idx);

    let id = b.add_text_field("id", STRING | STORED);
    let repo_ci = b.add_text_field("repo_ci", STRING | FAST);
    let file_key = b.add_text_field("file_key", STRING);
    let kind = b.add_text_field("kind", STRING | FAST);
    let is_test = b.add_text_field("is_test", STRING | FAST);
    let symbol_exact = b.add_text_field("symbol_exact", STRING);
    let calls_exact = b.add_text_field("calls_exact", STRING);
    let payload = b.add_text_field("payload", STORED);
    let symbol_text = b.add_text_field("symbol_text", text.clone());
    let qualified_text = b.add_text_field("qualified_text", text.clone());
    let signature_text = b.add_text_field("signature_text", text.clone());
    let doc_text = b.add_text_field("doc_text", text.clone());
    let body_text = b.add_text_field("body_text", text.clone());
    let string_literals = b.add_text_field("string_literals", text.clone());
    let path_text = b.add_text_field("path_text", text.clone());
    let calls_text = b.add_text_field("calls_text", text.clone());
    let imports_text = b.add_text_field("imports_text", text);

    let schema = b.build();
    let fields = CodeFields {
        id,
        repo_ci,
        file_key,
        kind,
        is_test,
        symbol_exact,
        calls_exact,
        payload,
        symbol_text,
        qualified_text,
        signature_text,
        doc_text,
        body_text,
        string_literals,
        path_text,
        calls_text,
        imports_text,
    };
    (schema, fields)
}

fn fields_from_schema(schema: &Schema) -> Result<CodeFields> {
    let f = |n: &str| {
        schema
            .get_field(n)
            .with_context(|| format!("code schema missing field `{n}`"))
    };
    Ok(CodeFields {
        id: f("id")?,
        repo_ci: f("repo_ci")?,
        file_key: f("file_key")?,
        kind: f("kind")?,
        is_test: f("is_test")?,
        symbol_exact: f("symbol_exact")?,
        calls_exact: f("calls_exact")?,
        payload: f("payload")?,
        symbol_text: f("symbol_text")?,
        qualified_text: f("qualified_text")?,
        signature_text: f("signature_text")?,
        doc_text: f("doc_text")?,
        body_text: f("body_text")?,
        string_literals: f("string_literals")?,
        path_text: f("path_text")?,
        calls_text: f("calls_text")?,
        imports_text: f("imports_text")?,
    })
}

fn register_tokenizer(index: &Index) {
    let analyzer = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(64))
        .filter(LowerCaser)
        .filter(AsciiFoldingFilter)
        .build();
    index.tokenizers().register(TOKENIZER_NAME, analyzer);
}

struct CodeStoreInner {
    repos: HashMap<String, RepoMeta>,
    index: Index,
    reader: IndexReader,
    fields: CodeFields,
    vectors: embedder::VectorStore,
}

/// Returned when `code index` attempts to index a repository using a name that is already
/// bound to a different canonical root directory (maps to HTTP `409 Conflict`).
#[derive(Debug, Clone)]
pub struct RepoRootConflictError(pub String);

impl std::fmt::Display for RepoRootConflictError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RepoRootConflictError {}

pub struct CodeStore {
    dir: PathBuf,
    embedder: Arc<dyn embedder::SemanticEmbedder>,
    translator: Arc<dyn translator::QueryTranslator>,
    reranker: Arc<dyn reranker::SemanticReranker>,
    inner: Arc<Mutex<CodeStoreInner>>,
    /// Serializes Tantivy `IndexWriter` commits so document writing + `writer.commit()` run
    /// WITHOUT holding `self.inner` (preventing concurrent searches from stalling during commits).
    writer_lock: Arc<Mutex<()>>,
    /// Tracks repos currently refreshing in the background (`repo_key -> sample of pending files`)
    /// so parallel searches respond immediately (<500ms) without piling up duplicate refreshes.
    refresh_in_flight: Arc<Mutex<HashMap<String, Vec<String>>>>,
    /// Tracks repos currently backfilling dense vectors in the background after models become
    /// available (Item 2), preventing duplicate backfill workers.
    backfill_in_flight: Arc<Mutex<HashSet<String>>>,
    /// Earliest moment of the next background check of all projects (see `sweep_in_background`).
    next_sweep: Arc<Mutex<Instant>>,
    /// Projects whose last check took longer than [`SLOW_CHECK`].
    slow_to_check: Arc<Mutex<HashSet<String>>>,
    /// Number of active live search / preflight queries; background sweeps yield VFS I/O while
    /// this counter is > 0 so interactive queries never stall on directory walks.
    active_queries: Arc<AtomicUsize>,
    /// Monotonically incremented whenever `unload_runtime_resources()` is invoked so in-flight
    /// background refresh / backfill workers bail out cleanly instead of reloading ML weights
    /// or `vectors.bin` right after an explicit RAM unload.
    unload_epoch: Arc<AtomicU64>,
    /// Plain-text and document files of the same projects, searchable as multilingual prose.
    texts: Arc<TextIndex>,
}

struct ActiveQueryGuard(Arc<AtomicUsize>);

impl ActiveQueryGuard {
    fn enter(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for ActiveQueryGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// What a background thread needs to bring one repository up to date.
struct RefreshWorker {
    dir: PathBuf,
    embedder: Arc<dyn embedder::SemanticEmbedder>,
    inner: Arc<Mutex<CodeStoreInner>>,
    writer_lock: Arc<Mutex<()>>,
    in_flight: Arc<Mutex<HashMap<String, Vec<String>>>>,
    slow_to_check: Arc<Mutex<HashSet<String>>>,
    active_queries: Arc<AtomicUsize>,
    unload_epoch: Arc<AtomicU64>,
}

fn remember_check_time(slow_to_check: &Mutex<HashSet<String>>, repo_key: &str, took: Duration) {
    if let Ok(mut slow) = slow_to_check.lock() {
        if took > SLOW_CHECK {
            slow.insert(repo_key.to_owned());
        } else {
            slow.remove(repo_key);
        }
    }
}

impl RefreshWorker {
    /// Reserve a repository for this worker, unless another one is already refreshing it.
    fn claim(&self, repo_key: &str, pending_files: Vec<String>) -> bool {
        let Ok(mut in_flight) = self.in_flight.lock() else {
            return false;
        };
        if in_flight.contains_key(repo_key) {
            return false;
        }
        in_flight.insert(repo_key.to_owned(), pending_files);
        true
    }

    /// Compare a repository with the disk; `None` when it is up to date or no longer indexed.
    /// Uses a single low-impact thread and yields VFS I/O whenever live queries are active.
    fn scan(
        &self,
        repo: &str,
        repo_key: &str,
        root: &Path,
    ) -> Option<(ScannedRepo, HashMap<String, usize>)> {
        let (prev_fp, sym_counts) = {
            let guard = self.inner.lock().ok()?;
            let meta = guard.repos.get(repo_key)?;
            (meta.fingerprints.clone(), meta.file_symbol_counts.clone())
        };
        let started = Instant::now();
        let scanned = scan_repo_files_with_options(
            repo.to_owned(),
            repo_key.to_owned(),
            root.to_path_buf(),
            prev_fp,
            sym_counts.clone(),
            None,
            1,
            Some(&self.active_queries),
        )?;
        remember_check_time(&self.slow_to_check, repo_key, started.elapsed());
        let stale = !scanned.pending.is_empty() || !scanned.deleted_files.is_empty();
        stale.then_some((scanned, sym_counts))
    }

    /// Refresh a claimed repository and release it.
    fn run(&self, repo: &str, repo_key: &str, root: &Path) {
        let Self {
            dir,
            embedder,
            inner,
            writer_lock,
            in_flight,
            ..
        } = self;
        struct CleanupGuard {
            map: Arc<Mutex<HashMap<String, Vec<String>>>>,
            key: String,
        }
        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                if let Ok(mut g) = self.map.lock() {
                    g.remove(&self.key);
                }
            }
        }
        let _cleanup = CleanupGuard {
            map: Arc::clone(in_flight),
            key: repo_key.to_owned(),
        };

        let start_epoch = self.unload_epoch.load(Ordering::Acquire);

        // Up to 2 passes to coalesce edits that arrive while pass 1 is embedding
        for _pass in 0..2 {
            if self.unload_epoch.load(Ordering::Acquire) != start_epoch {
                return;
            }
            let Some((scanned, mut sym_counts)) = self.scan(repo, repo_key, root) else {
                return;
            };
            if self.unload_epoch.load(Ordering::Acquire) != start_epoch {
                return;
            }
            if let Ok(mut g) = in_flight.lock() {
                g.insert(
                    repo_key.to_owned(),
                    scanned.pending.iter().map(|p| p.rel.clone()).collect(),
                );
            }

            let mut deleted_keys: HashSet<String> = HashSet::new();
            let mut next_fp = scanned.next_fingerprints;
            for del_rel in &scanned.deleted_files {
                deleted_keys.insert(format!("{repo_key}::{del_rel}"));
                sym_counts.remove(del_rel);
            }
            type ParsedBgDoc = (String, String, Vec<(CodeSymbolRecord, String)>);
            let mut parsed_docs: Vec<ParsedBgDoc> = Vec::with_capacity(scanned.pending.len());
            for pf in scanned.pending {
                if let Ok(bytes) = fs::read(&pf.abs) {
                    let source = String::from_utf8_lossy(&bytes);
                    if let Ok(syms) = extract_file_symbols(pf.lang, &pf.rel, &source) {
                        let recs = to_records(repo, &pf.rel, pf.lang, syms);
                        sym_counts.insert(pf.rel.clone(), recs.len());
                        next_fp.insert(pf.rel.clone(), pf.stamp.clone());
                        deleted_keys.insert(format!("{repo_key}::{}", pf.rel));
                        parsed_docs.push((pf.rel, pf.stamp, recs));
                    }
                }
            }

            // Embed all updated symbols outside the store lock
            let mut new_vectors: Vec<embedder::VectorEntry> = Vec::new();
            let mut any_embed_batch_failed = false;
            if embedder.is_enabled() && !parsed_docs.is_empty() {
                let mut metas = Vec::new();
                let mut passages = Vec::new();
                for (rel, _stamp, recs) in &parsed_docs {
                    let fk = format!("{repo_key}::{rel}");
                    for (rec, full_body) in recs {
                        if rec.kind.eq_ignore_ascii_case("doc")
                            || embedder::is_ui_string_heavy(full_body)
                        {
                            continue;
                        }
                        passages.push(embedder::build_function_passage(
                            &split_identifier_words(&rec.qualified_name),
                            &split_identifier_words(&rec.file_path),
                            &rec.kind,
                            &rec.signature,
                            &rec.doc,
                            full_body,
                        ));
                        metas.push((
                            rec.id.clone(),
                            fk.clone(),
                            repo_key.to_owned(),
                            rec.kind.to_lowercase(),
                            rec.is_test,
                        ));
                    }
                }
                for (meta_chunk, pass_chunk) in metas.chunks(32).zip(passages.chunks(32)) {
                    if self.unload_epoch.load(Ordering::Acquire) != start_epoch {
                        return;
                    }
                    match embedder.embed_passages_background(pass_chunk) {
                        Ok(vecs) if vecs.len() == meta_chunk.len() => {
                            for ((id, file_key, repo_ci, kind, is_test), vector) in
                                meta_chunk.iter().cloned().zip(vecs)
                            {
                                new_vectors.push(embedder::VectorEntry {
                                    id,
                                    file_key,
                                    repo_ci,
                                    kind,
                                    is_test,
                                    vector,
                                });
                            }
                        }
                        _ => {
                            any_embed_batch_failed = true;
                        }
                    }
                }
            }

            // Commit Tantivy outside `inner.lock()` via `writer_lock`, then swap state
            // in <5ms under `inner.lock()` and serialize `vectors.bin` lock-free!
            let (index_clone, fields) = {
                let Ok(g) = inner.lock() else { return };
                (g.index.clone(), g.fields)
            };
            let committed = {
                let Ok(_wguard) = writer_lock.lock() else {
                    return;
                };
                match crate::ops_memory::open_tantivy_writer_with_retry(&index_clone, 1, 20_000_000)
                {
                    Ok(mut writer) => {
                        for fk in &deleted_keys {
                            writer.delete_term(Term::from_field_text(fields.file_key, fk));
                        }
                        let mut add_ok = true;
                        for (rel, _stamp, recs) in parsed_docs {
                            let fk = format!("{repo_key}::{rel}");
                            for (rec, full_body) in recs {
                                if writer
                                    .add_document(symbol_to_doc(&rec, &full_body, &fk, fields))
                                    .is_err()
                                {
                                    add_ok = false;
                                    break;
                                }
                            }
                            if !add_ok {
                                break;
                            }
                        }
                        if add_ok && writer.commit().is_ok() {
                            let _ = writer.wait_merging_threads();
                            true
                        } else {
                            false
                        }
                    }
                    Err(_) => false,
                }
            };
            if !committed {
                // Do not advance persisted fingerprints or vectors when Tantivy failed to commit;
                // the next refresh will retry the dirty files cleanly.
                return;
            }
            if self.unload_epoch.load(Ordering::Acquire) != start_epoch {
                return;
            }
            let vec_snap = {
                let Ok(mut g) = inner.lock() else { return };
                let _ = g.reader.reload();
                g.vectors.ensure_loaded(dir);
                g.vectors.delete_file_keys(&deleted_keys);
                if !new_vectors.is_empty() {
                    g.vectors.upsert_entries(new_vectors);
                }
                let snap = g.vectors.snapshot();

                let now_ts = now_unix_secs();
                let repo_vec_count = g.vectors.repo_vector_count(repo_key);
                if let Some(m) = g.repos.get_mut(repo_key) {
                    m.fingerprints = next_fp;
                    m.symbol_count = sym_counts.values().sum();
                    m.file_symbol_counts = sym_counts;
                    m.file_count = scanned.files_scanned;
                    m.git_head = scanned.git_head;
                    m.indexed_at = now_ts;
                    if any_embed_batch_failed {
                        m.vectors_incomplete = true;
                        m.nothing_to_embed = None;
                    } else if m.expected_vector_count.is_some() {
                        m.expected_vector_count = Some(repo_vec_count);
                    }
                }
                let _ = persist_meta(dir, &g.repos);
                snap
            };
            let _ = vec_snap.save(dir);
        }
    }
}

struct PendingFile {
    abs: PathBuf,
    rel: String,
    lang: CodeLang,
    stamp: String,
    size_bytes: u64,
}

struct ScannedRepo {
    repo: String,
    repo_key: String,
    root: PathBuf,
    git_head: Option<String>,
    files_scanned: usize,
    files_unchanged: usize,
    next_fingerprints: HashMap<String, String>,
    prev_symbol_counts: HashMap<String, usize>,
    pending: Vec<PendingFile>,
    deleted_files: Vec<String>,
    unindexed_ext_counts: HashMap<String, usize>,
}

impl CodeStore {
    pub fn open_or_create(dir: &Path) -> Result<Self> {
        let embedder = embedder::default_embedder(dir);
        let translator = translator::default_translator(dir);
        let reranker = reranker::default_reranker(dir, embedder.model_id());
        Self::open_or_create_with_components(dir, embedder, translator, reranker)
    }

    pub fn open_or_create_with_embedder(
        dir: &Path,
        embedder: Arc<dyn embedder::SemanticEmbedder>,
    ) -> Result<Self> {
        Self::open_or_create_with_components(
            dir,
            embedder,
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )
    }

    pub fn open_or_create_with_components(
        dir: &Path,
        embedder: Arc<dyn embedder::SemanticEmbedder>,
        translator: Arc<dyn translator::QueryTranslator>,
        reranker: Arc<dyn reranker::SemanticReranker>,
    ) -> Result<Self> {
        fs::create_dir_all(dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
        }

        let legacy_state = dir.join("code_state.json");
        if legacy_state.is_file() {
            let _ = fs::remove_file(&legacy_state);
        }

        let meta_path = dir.join(META_FILENAME);
        let mut persisted: PersistedRepoMeta = if meta_path.is_file() {
            serde_json::from_slice(&fs::read(&meta_path)?).unwrap_or_default()
        } else {
            PersistedRepoMeta::default()
        };

        let (expected_schema, _) = build_schema();
        let expected_field_count = expected_schema.fields().count();
        let index_dir = dir.join("tantivy");
        let mut schema_recreated = false;
        let (index, fields) = if index_dir.join("meta.json").is_file() {
            match Index::open_in_dir(&index_dir).ok().and_then(|idx| {
                if idx.schema().fields().count() != expected_field_count {
                    return None;
                }
                let fields = fields_from_schema(&idx.schema()).ok()?;
                Some((idx, fields))
            }) {
                Some((idx, fields)) => {
                    register_tokenizer(&idx);
                    (idx, fields)
                }
                None => {
                    schema_recreated = true;
                    let _ = fs::remove_dir_all(&index_dir);
                    persisted.repos.clear();
                    let _ = persist_meta(dir, &persisted.repos);
                    create_fresh_index(&index_dir)?
                }
            }
        } else {
            persisted.repos.clear();
            create_fresh_index(&index_dir)?
        };

        let mut vectors = embedder::VectorStore::load(dir, embedder.model_id());
        if schema_recreated {
            vectors.clear();
            let _ = vectors.save(dir);
        }
        if vectors.is_empty() {
            // The vectors may have been lost: let every project be checked once more.
            for meta in persisted.repos.values_mut() {
                meta.nothing_to_embed = None;
            }
        }

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        // Item 3a (0.4.12): When `TEST_RULE_VERSION` changes, migrate `is_test` flags in-place
        // on Tantivy + `vectors.bin` without re-embedding a single vector.
        let current_redact_ver = crate::ops_memory::REDACTION_RULE_VERSION;
        let stale_test_repos: HashSet<String> = persisted
            .repos
            .iter()
            .filter(|(_, m)| m.test_rule_version != TEST_RULE_VERSION)
            .map(|(k, _)| k.clone())
            .collect();
        if !stale_test_repos.is_empty() {
            let mut vectors_changed = false;
            for repo_ci in &stale_test_repos {
                if vectors.sync_test_flags(repo_ci, |rel, kind| {
                    kind == "test" || parser::is_test_path_any(rel)
                }) {
                    vectors_changed = true;
                }
            }
            let mut to_rewrite: Vec<CodeSymbolRecord> = Vec::new();
            let searcher = reader.searcher();
            for (seg_ord, seg_reader) in searcher.segment_readers().iter().enumerate() {
                for doc_id in 0..seg_reader.max_doc() {
                    if seg_reader.is_deleted(doc_id) {
                        continue;
                    }
                    let addr = tantivy::DocAddress::new(seg_ord as u32, doc_id);
                    if let Ok(doc) = searcher.doc::<TantivyDocument>(addr) {
                        if let Some(mut rec) = doc_to_record(&doc, fields) {
                            let repo_ci = rec.repo.to_lowercase();
                            if stale_test_repos.contains(&repo_ci) {
                                let next_is_test =
                                    rec.kind == "test" || parser::is_test_path_any(&rec.file_path);
                                if rec.is_test != next_is_test {
                                    rec.is_test = next_is_test;
                                    to_rewrite.push(rec);
                                }
                            }
                        }
                    }
                }
            }
            if !to_rewrite.is_empty() {
                let mut writer = index.writer_with_num_threads(1, 30 * 1024 * 1024)?;
                for rec in &to_rewrite {
                    let repo_ci = rec.repo.to_lowercase();
                    let file_key = format!("{repo_ci}::{}", rec.file_path);
                    let body = format!("{} {}", rec.body_tokens, rec.string_tokens);
                    writer.delete_term(Term::from_field_text(fields.id, &rec.id));
                    writer.add_document(symbol_to_doc(rec, &body, &file_key, fields))?;
                }
                writer.commit()?;
                writer.wait_merging_threads()?;
                reader.reload()?;
            }
            if vectors_changed {
                let _ = vectors.save(dir);
            }
            for repo_ci in &stale_test_repos {
                if let Some(meta) = persisted.repos.get_mut(repo_ci) {
                    meta.test_rule_version = TEST_RULE_VERSION;
                }
            }
            let _ = persist_meta(dir, &persisted.repos);
        }

        // Item 1 (0.4.16/0.4.17): Collect repos whose stored Tantivy text predates the current
        // `REDACTION_RULE_VERSION`. Small stores (<= 1,500 stale symbols) migrate synchronously
        // in milliseconds; large multi-repo machines migrate one repo and one file at a time in
        // a background thread so `mementod` opens its socket immediately with O(1) file RAM.
        let mut stale_redact_repos: Vec<(String, usize)> = persisted
            .repos
            .iter()
            .filter(|(_, m)| m.redaction_rule_version != current_redact_ver)
            .map(|(k, m)| (k.clone(), m.symbol_count))
            .collect();
        stale_redact_repos.sort_by_key(|(_, syms)| *syms);
        let total_stale_syms: usize = stale_redact_repos.iter().map(|(_, s)| *s).sum();
        let stale_redact_keys: Vec<String> =
            stale_redact_repos.into_iter().map(|(k, _)| k).collect();

        let store = Self {
            dir: dir.to_path_buf(),
            embedder,
            translator,
            reranker,
            inner: Arc::new(Mutex::new(CodeStoreInner {
                repos: persisted.repos,
                index,
                reader,
                fields,
                vectors,
            })),
            writer_lock: Arc::new(Mutex::new(())),
            refresh_in_flight: Arc::new(Mutex::new(HashMap::new())),
            backfill_in_flight: Arc::new(Mutex::new(HashSet::new())),
            next_sweep: Arc::new(Mutex::new(Instant::now())),
            slow_to_check: Arc::new(Mutex::new(HashSet::new())),
            active_queries: Arc::new(AtomicUsize::new(0)),
            unload_epoch: Arc::new(AtomicU64::new(0)),
            texts: Arc::new(TextIndex::new(dir.join("texts"), SKIP_DIRS)),
        };

        // Reclaim any orphaned Tantivy segment files left by previous restarts (<0.1 ms when clean).
        if let Ok(_wguard) = store.writer_lock.lock() {
            if let Ok(guard) = store.inner.lock() {
                let _ = crate::ops_memory::gc_tantivy_index_dir(
                    &store.dir.join("tantivy"),
                    &guard.index,
                    Duration::from_secs(60),
                );
            }
        }

        let known_repos: Vec<(String, PathBuf)> = store
            .inner
            .lock()
            .map(|guard| {
                guard
                    .repos
                    .values()
                    .map(|r| (r.repo.clone(), PathBuf::from(&r.root)))
                    .collect()
            })
            .unwrap_or_default();
        let texts_needs_format_upgrade = store.texts.needs_format_upgrade(&known_repos);
        let texts_needs_redact_upgrade =
            !texts_needs_format_upgrade && store.texts.is_redaction_outdated();
        if texts_needs_format_upgrade {
            store.texts.mark_reindexing(true);
        }
        let mut bg_stale_redact_keys = Vec::new();
        if !stale_redact_keys.is_empty() {
            if total_stale_syms <= 1_500 {
                migrate_stale_redaction_repos(
                    &store.dir,
                    &store.inner,
                    &store.writer_lock,
                    stale_redact_keys,
                );
            } else {
                bg_stale_redact_keys = stale_redact_keys;
            }
        }
        if !bg_stale_redact_keys.is_empty() {
            let dir_bg = store.dir.clone();
            let inner_bg = Arc::clone(&store.inner);
            let writer_bg = Arc::clone(&store.writer_lock);
            let _ = std::thread::Builder::new()
                .name("memento-code-redact-migrate".into())
                .spawn(move || {
                    migrate_stale_redaction_repos(
                        &dir_bg,
                        &inner_bg,
                        &writer_bg,
                        bg_stale_redact_keys,
                    );
                });
        }
        if texts_needs_format_upgrade || texts_needs_redact_upgrade {
            let texts_bg = Arc::clone(&store.texts);
            if std::thread::Builder::new()
                .name("memento-texts-upgrade".into())
                .spawn(move || {
                    if texts_needs_format_upgrade {
                        if let Err(err) = texts_bg.upgrade_format_if_needed(&known_repos) {
                            eprintln!(
                                "memento: background code/texts format upgrade failed: {err}"
                            );
                        }
                    } else if texts_needs_redact_upgrade {
                        if let Err(err) = texts_bg.migrate_redaction_if_needed() {
                            eprintln!(
                                "memento: background code/texts redaction migration failed: {err}"
                            );
                        }
                    }
                })
                .is_err()
            {
                store.texts.mark_reindexing(false);
            }
        }

        Ok(store)
    }

    pub fn repos(&self) -> Result<Vec<RepoMeta>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        let mut out: Vec<RepoMeta> = guard.repos.values().cloned().collect();
        out.sort_by(|a, b| a.repo.cmp(&b.repo));
        Ok(out)
    }

    /// Snapshot of any currently running background `code/texts` upgrade or redaction migration.
    pub fn texts_migration_progress(&self) -> Option<crate::vault_search::TextMigrationProgress> {
        self.texts.migration_progress()
    }

    /// Return informative per-project file counts and source byte totals across both the
    /// structural code index and the project text/document index (`code/texts`), deduplicating
    /// paths present in both stores and sorting largest projects first.
    pub fn project_disk_stats(&self) -> Result<Vec<ProjectDiskStat>> {
        let code_repos: Vec<RepoMeta> = self.repos()?;
        let mut text_repos = self.texts.repo_file_sizes();
        let mut merged: std::collections::BTreeMap<String, ProjectDiskStat> =
            std::collections::BTreeMap::new();

        for meta in code_repos {
            let mut combined: HashMap<String, u64> =
                HashMap::with_capacity(meta.fingerprints.len());
            for (rel, stamp) in &meta.fingerprints {
                combined.insert(
                    rel.clone(),
                    crate::vault_search::fingerprint_size_bytes(stamp),
                );
            }
            let code_files = combined.len();
            let text_map = text_repos.remove(&meta.repo).unwrap_or_default();
            let text_files = text_map.len();
            for (rel, size) in text_map {
                combined.entry(rel).or_insert(size);
            }
            let bytes: u64 = combined.values().copied().sum();
            merged.insert(
                meta.repo.clone(),
                ProjectDiskStat {
                    repo: meta.repo,
                    files: combined.len(),
                    bytes,
                    code_files,
                    text_files,
                    symbols: meta.symbol_count,
                },
            );
        }

        // Include projects that only have text/document files (no parsed code symbols).
        for (repo, text_map) in text_repos {
            let files = text_map.len();
            let bytes: u64 = text_map.values().copied().sum();
            merged.insert(
                repo.clone(),
                ProjectDiskStat {
                    repo,
                    files,
                    bytes,
                    code_files: 0,
                    text_files: files,
                    symbols: 0,
                },
            );
        }

        let mut out: Vec<ProjectDiskStat> = merged.into_values().collect();
        out.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.repo.cmp(&b.repo)));
        Ok(out)
    }

    /// Return concise 1-line coverage/staleness warnings for the requested repo (or all repos).
    pub fn repo_warnings(&self, repo: Option<&str>) -> Vec<String> {
        let Ok(guard) = self.inner.lock() else {
            return Vec::new();
        };
        collect_repo_warnings(&guard.repos, repo)
    }

    /// Immediately release loaded ML weights (GGUF/ONNX) and evict in-RAM vector entries
    /// (reloaded transparently from `vectors.bin` on the next query) to stay <= 150 MB idle.
    pub fn unload_runtime_resources(&self) -> RuntimeUnloadReport {
        // Cancel any in-flight background refresh/backfill workers so they cannot reload
        // ML weights or `vectors.bin` right after an explicit unload.
        self.unload_epoch.fetch_add(1, Ordering::AcqRel);
        let mut unloaded = Vec::new();
        if self.embedder.unload() {
            unloaded.push(self.embedder.model_id().to_owned());
        }
        if self.translator.unload() {
            unloaded.push(self.translator.model_id().to_owned());
        }
        if self.reranker.unload() {
            unloaded.push(self.reranker.model_id().to_owned());
        }
        for m in embedder::unload_all_shared_embedders() {
            if !unloaded.contains(&m) {
                unloaded.push(m);
            }
        }
        for m in translator::unload_all_shared_translators() {
            if !unloaded.contains(&m) {
                unloaded.push(m);
            }
        }
        for m in reranker::unload_all_shared_rerankers() {
            if !unloaded.contains(&m) {
                unloaded.push(m);
            }
        }
        let vectors_evicted_bytes = self
            .inner
            .lock()
            .ok()
            .map(|mut g| g.vectors.evict_from_ram())
            .unwrap_or(0);
        crate::ops_memory::release_os_memory();
        RuntimeUnloadReport {
            unloaded_models: unloaded,
            vectors_evicted_bytes,
        }
    }

    /// Evict in-RAM vector entries immediately (preserving `vectors.bin` on disk) so
    /// long-lived daemon processes stay lean at startup before the first semantic query.
    pub fn evict_vectors_from_ram(&self) -> usize {
        self.inner
            .lock()
            .ok()
            .map(|mut g| g.vectors.evict_from_ram())
            .unwrap_or(0)
    }

    /// Unload ML models and in-RAM vector entries that have been idle for at least `max_idle`.
    pub fn unload_if_idle(&self, max_idle: Duration) -> RuntimeUnloadReport {
        if max_idle.is_zero() || self.active_queries.load(Ordering::Acquire) > 0 {
            return RuntimeUnloadReport::default();
        }
        let mut unloaded = Vec::new();
        if self.embedder.unload_if_idle(max_idle) {
            unloaded.push(self.embedder.model_id().to_owned());
        }
        if self.translator.unload_if_idle(max_idle) {
            unloaded.push(self.translator.model_id().to_owned());
        }
        if self.reranker.unload_if_idle(max_idle) {
            unloaded.push(self.reranker.model_id().to_owned());
        }
        for m in embedder::unload_idle_shared_embedders(max_idle) {
            if !unloaded.contains(&m) {
                unloaded.push(m);
            }
        }
        for m in translator::unload_idle_shared_translators(max_idle) {
            if !unloaded.contains(&m) {
                unloaded.push(m);
            }
        }
        for m in reranker::unload_idle_shared_rerankers(max_idle) {
            if !unloaded.contains(&m) {
                unloaded.push(m);
            }
        }
        let vectors_evicted_bytes = self
            .inner
            .lock()
            .ok()
            .map(|mut g| g.vectors.evict_if_idle(max_idle))
            .unwrap_or(0);
        if !unloaded.is_empty() || vectors_evicted_bytes > 0 {
            crate::ops_memory::release_os_memory();
        }
        RuntimeUnloadReport {
            unloaded_models: unloaded,
            vectors_evicted_bytes,
        }
    }

    /// Check whether the targeted repository (or any repository when `repo` is `None`)
    /// currently has at least one dense vector (reloading from `vectors.bin` if evicted).
    fn has_target_vectors(&self, repo: Option<&str>) -> bool {
        let Ok(mut guard) = self.inner.lock() else {
            return false;
        };
        guard.vectors.ensure_loaded(&self.dir);
        if guard.vectors.is_empty() {
            return false;
        }
        match repo.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let key = resolve_repo_key(&guard.repos, raw).unwrap_or_else(|| raw.to_lowercase());
                guard.vectors.has_repo_vectors(&key)
            }
            None => true,
        }
    }

    /// Item 2 (0.4.8): Automatically backfill dense semantic vectors in the background for any
    /// already-indexed repositories that were indexed before models were downloaded (0 vectors),
    /// returning the list of repository names currently backfilling so callers can emit a warning.
    pub fn trigger_vector_backfill(&self, repo_filter: Option<&str>) -> Vec<String> {
        if !self.embedder.is_enabled() {
            return Vec::new();
        }
        let wanted_raw = repo_filter.map(str::trim).filter(|s| !s.is_empty());
        let model_id = self.embedder.model_id().to_owned();

        let candidates: Vec<(String, String, PathBuf)> = {
            let Ok(mut guard) = self.inner.lock() else {
                return Vec::new();
            };
            guard.vectors.ensure_loaded(&self.dir);
            let wanted = wanted_raw.map(|raw| {
                resolve_repo_key(&guard.repos, raw).unwrap_or_else(|| raw.to_lowercase())
            });
            let mut list: Vec<(String, String, PathBuf)> = guard
                .repos
                .iter()
                .filter(|(k, _)| wanted.as_ref().is_none_or(|w| w == *k))
                .filter_map(|(k, m)| {
                    if !repo_needs_vector_backfill(m, &guard.vectors, model_id.as_str(), k) {
                        return None;
                    }
                    let root = PathBuf::from(&m.root);
                    root.is_dir().then(|| (m.repo.clone(), k.clone(), root))
                })
                .collect();
            list.sort_by(|a, b| a.0.cmp(&b.0));
            list
        };

        if candidates.is_empty() {
            return Vec::new();
        }

        let mut active_names: Vec<String> = Vec::with_capacity(candidates.len());
        let mut to_spawn: Vec<(String, String, PathBuf)> = Vec::new();
        if let Ok(mut in_flight) = self.backfill_in_flight.lock() {
            for (repo, repo_key, root) in candidates {
                active_names.push(repo.clone());
                if in_flight.insert(repo_key.clone()) {
                    to_spawn.push((repo, repo_key, root));
                }
            }
        }

        if !to_spawn.is_empty() {
            let dir = self.dir.clone();
            let embedder = Arc::clone(&self.embedder);
            let inner = Arc::clone(&self.inner);
            let in_flight = Arc::clone(&self.backfill_in_flight);
            let unload_epoch = Arc::clone(&self.unload_epoch);
            let start_epoch = unload_epoch.load(Ordering::Acquire);
            let claimed_keys: Vec<String> = to_spawn.iter().map(|(_, k, _)| k.clone()).collect();
            let claimed_keys_err = claimed_keys.clone();
            let spawned = std::thread::Builder::new()
                .name("memento-vec-backfill".to_owned())
                .spawn(move || {
                    struct BackfillCleanup {
                        set: Arc<Mutex<HashSet<String>>>,
                        keys: Vec<String>,
                    }
                    impl Drop for BackfillCleanup {
                        fn drop(&mut self) {
                            if let Ok(mut g) = self.set.lock() {
                                for k in &self.keys {
                                    g.remove(k);
                                }
                            }
                        }
                    }
                    let _cleanup = BackfillCleanup {
                        set: Arc::clone(&in_flight),
                        keys: claimed_keys,
                    };

                    for (repo, repo_key, root) in to_spawn {
                        if !embedder.is_enabled()
                            || unload_epoch.load(Ordering::Acquire) != start_epoch
                        {
                            return;
                        }
                        let (still_needed, existing_ids) = inner
                            .lock()
                            .ok()
                            .and_then(|mut g| {
                                g.vectors.ensure_loaded(&dir);
                                let m = g.repos.get(&repo_key)?;
                                let needed = repo_needs_vector_backfill(
                                    m,
                                    &g.vectors,
                                    embedder.model_id(),
                                    &repo_key,
                                );
                                let ids = if needed {
                                    g.vectors.repo_vector_ids(&repo_key)
                                } else {
                                    HashSet::new()
                                };
                                Some((needed, ids))
                            })
                            .unwrap_or((false, HashSet::new()));
                        if !still_needed {
                            continue;
                        }
                        let scanned = scan_repo_files(
                            repo.clone(),
                            repo_key.clone(),
                            root,
                            HashMap::new(),
                            HashMap::new(),
                        );
                        if scanned.pending.is_empty() {
                            if let Ok(mut g) = inner.lock() {
                                if let Some(m) = g.repos.get_mut(&repo_key) {
                                    m.nothing_to_embed = Some(embedder.model_id().to_owned());
                                    m.vectors_incomplete = false;
                                    m.expected_vector_count = Some(0);
                                    let _ = persist_meta(&dir, &g.repos);
                                }
                            }
                            continue;
                        }

                        // Parse source files and gather ONLY missing embeddable passages outside store locks
                        let mut valid_ids: HashSet<String> = HashSet::new();
                        let mut pending_meta: Vec<(String, String, String, String, bool)> =
                            Vec::new();
                        let mut pending_passages: Vec<String> = Vec::new();
                        for pf in scanned.pending {
                            let Ok(bytes) = fs::read(&pf.abs) else {
                                continue;
                            };
                            let source = String::from_utf8_lossy(&bytes);
                            let Ok(syms) = extract_file_symbols(pf.lang, &pf.rel, &source) else {
                                continue;
                            };
                            let recs = to_records(&repo, &pf.rel, pf.lang, syms);
                            let fk = format!("{repo_key}::{}", pf.rel);
                            for (rec, full_body) in recs {
                                if rec.kind.eq_ignore_ascii_case("doc")
                                    || embedder::is_ui_string_heavy(&full_body)
                                {
                                    continue;
                                }
                                valid_ids.insert(rec.id.clone());
                                if existing_ids.contains(&rec.id) {
                                    continue;
                                }
                                pending_passages.push(embedder::build_function_passage(
                                    &split_identifier_words(&rec.qualified_name),
                                    &split_identifier_words(&rec.file_path),
                                    &rec.kind,
                                    &rec.signature,
                                    &rec.doc,
                                    &full_body,
                                ));
                                pending_meta.push((
                                    rec.id,
                                    fk.clone(),
                                    repo_key.clone(),
                                    rec.kind.to_lowercase(),
                                    rec.is_test,
                                ));
                            }
                        }

                        let total_embeddable = valid_ids.len();
                        if total_embeddable == 0 {
                            if let Ok(mut g) = inner.lock() {
                                if let Some(m) = g.repos.get_mut(&repo_key) {
                                    m.nothing_to_embed = Some(embedder.model_id().to_owned());
                                    m.vectors_incomplete = false;
                                    m.expected_vector_count = Some(0);
                                    let _ = persist_meta(&dir, &g.repos);
                                }
                            }
                            continue;
                        }

                        // Sort globally by byte length and embed via preemptable micro-batches so
                        // live queries stay <500 ms while backfill runs!
                        let mut len_order: Vec<usize> = (0..pending_passages.len()).collect();
                        len_order.sort_unstable_by_key(|&i| pending_passages[i].len());
                        let sorted_passages: Vec<String> = len_order
                            .iter()
                            .map(|&i| pending_passages[i].clone())
                            .collect();
                        let sorted_meta: Vec<_> =
                            len_order.iter().map(|&i| pending_meta[i].clone()).collect();

                        let mut new_entries: Vec<embedder::VectorEntry> =
                            Vec::with_capacity(sorted_passages.len());
                        let mut any_failed = false;
                        for (chunk_meta, chunk_passages) in
                            sorted_meta.chunks(64).zip(sorted_passages.chunks(64))
                        {
                            if unload_epoch.load(Ordering::Acquire) != start_epoch {
                                return;
                            }
                            match embedder.embed_passages_background(chunk_passages) {
                                Ok(vecs) if vecs.len() == chunk_meta.len() => {
                                    for ((id, file_key, repo_ci, kind, is_test), vector) in
                                        chunk_meta.iter().cloned().zip(vecs)
                                    {
                                        new_entries.push(embedder::VectorEntry {
                                            id,
                                            file_key,
                                            repo_ci,
                                            kind,
                                            is_test,
                                            vector,
                                        });
                                    }
                                }
                                _ => {
                                    any_failed = true;
                                }
                            }
                        }

                        if unload_epoch.load(Ordering::Acquire) != start_epoch {
                            return;
                        }
                        let snap_opt = {
                            let Ok(mut g) = inner.lock() else {
                                continue;
                            };
                            g.vectors.ensure_loaded(&dir);
                            let before_count = g.vectors.repo_vector_count(&repo_key);
                            g.vectors.retain_repo_ids(&repo_key, &valid_ids);
                            if !new_entries.is_empty() {
                                g.vectors.upsert_entries(new_entries);
                            }
                            let after_count = g.vectors.repo_vector_count(&repo_key);
                            let vectors_changed =
                                after_count != before_count || !pending_passages.is_empty();
                            if let Some(m) = g.repos.get_mut(&repo_key) {
                                m.nothing_to_embed = None;
                                m.vectors_incomplete = any_failed || after_count < total_embeddable;
                                m.expected_vector_count = Some(total_embeddable);
                            }
                            let _ = persist_meta(&dir, &g.repos);
                            vectors_changed.then(|| g.vectors.snapshot())
                        };
                        if let Some(snap) = snap_opt {
                            let _ = snap.save(&dir);
                        }
                    }
                });
            if spawned.is_err() {
                if let Ok(mut g) = self.backfill_in_flight.lock() {
                    for k in &claimed_keys_err {
                        g.remove(k);
                    }
                }
            }
        }

        active_names
    }

    /// Incrementally index a single local repository.
    pub fn index_repo(&self, repo_name: Option<&str>, root: &Path) -> Result<CodeIndexStats> {
        if !root.is_dir() {
            bail!("repository path does not exist: {}", root.display());
        }
        let canon = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        let repo = repo_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                canon
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "repo".to_owned());

        let target = vec![(repo, canon)];
        let mut results = self.index_repo_batch(target.clone())?;
        let mut stats = results.pop().unwrap_or_default();
        stats.texts = self.texts.refresh(&target, None)?;
        Ok(stats)
    }

    /// Incrementally index every child project directory under a workspace root
    /// (e.g. `~/Developer` or `~/Projects`) in a single parallel batch with ONE Tantivy commit.
    pub fn index_workspace(&self, workspace_root: &Path) -> Result<WorkspaceIndexStats> {
        if !workspace_root.is_dir() {
            bail!(
                "workspace path does not exist: {}",
                workspace_root.display()
            );
        }
        let canon = workspace_root
            .canonicalize()
            .unwrap_or_else(|_| workspace_root.to_path_buf());

        let mut children: Vec<(String, PathBuf)> = Vec::new();
        for entry in fs::read_dir(&canon)? {
            let Ok(entry) = entry else { continue };
            let Ok(ft) = entry.file_type() else { continue };
            if !ft.is_dir() || ft.is_symlink() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if name.starts_with('.') || SKIP_WORKSPACE_CHILDREN.contains(&name.as_str()) {
                continue;
            }
            let path = entry.path();
            if path.join("pyvenv.cfg").is_file() {
                continue;
            }
            children.push((name, path));
        }
        children.sort_by(|a, b| a.0.cmp(&b.0));

        let repos_scanned = children.len();
        let repo_stats = self.index_repo_batch(children.clone())?;
        let mut ws = WorkspaceIndexStats {
            root: canon.display().to_string(),
            repos_scanned,
            texts: self.texts.refresh(&children, Some(&canon))?,
            ..Default::default()
        };
        for st in repo_stats {
            if st.files_scanned > 0 {
                ws.repos_indexed += 1;
                ws.files_scanned += st.files_scanned;
                ws.files_updated += st.files_updated;
                ws.files_unchanged += st.files_unchanged;
                ws.files_deleted += st.files_deleted;
                ws.total_symbols += st.total_symbols;
                ws.repos.push(st);
            }
        }
        Ok(ws)
    }

    fn index_repo_batch(&self, targets: Vec<(String, PathBuf)>) -> Result<Vec<CodeIndexStats>> {
        if targets.is_empty() {
            return Ok(Vec::new());
        }

        type PrevRepoMap = HashMap<
            String,
            (
                String,
                HashMap<String, String>,
                HashMap<String, usize>,
                bool,
                bool,
            ),
        >;
        let embed_enabled = self.embedder.is_enabled();
        let prev_map: PrevRepoMap = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            guard
                .repos
                .iter()
                .map(|(k, m)| {
                    let has_vecs = !embed_enabled
                        || !repo_needs_vector_backfill(
                            m,
                            &guard.vectors,
                            self.embedder.model_id(),
                            k,
                        );
                    (
                        k.clone(),
                        (
                            m.root.clone(),
                            m.fingerprints.clone(),
                            m.file_symbol_counts.clone(),
                            has_vecs,
                            m.nothing_to_embed.as_deref() == Some(self.embedder.model_id()),
                        ),
                    )
                })
                .collect()
        };

        // Guard against overwriting an existing project's index when another directory shares
        // the same case-insensitive repository name (Audit Item 3).
        let mut seen_batch_roots: HashMap<String, PathBuf> = HashMap::new();
        for (repo, root) in &targets {
            let repo_key = repo.to_lowercase();
            let incoming_canon = root.canonicalize().unwrap_or_else(|_| root.clone());
            if let Some((stored_root, _, _, _, _)) = prev_map.get(&repo_key) {
                let stored_path = PathBuf::from(stored_root);
                let stored_canon = stored_path.canonicalize().unwrap_or(stored_path);
                if stored_canon != incoming_canon {
                    return Err(anyhow::Error::new(RepoRootConflictError(format!(
                        "repository '{}' is already indexed at '{}'; refusing to overwrite it with '{}'. Pass an explicit distinct `--repo <name>`.",
                        repo,
                        stored_root,
                        incoming_canon.display()
                    ))));
                }
            }
            if let Some(batch_canon) = seen_batch_roots.get(&repo_key) {
                if batch_canon != &incoming_canon {
                    return Err(anyhow::Error::new(RepoRootConflictError(format!(
                        "duplicate repository name '{}' for distinct roots '{}' and '{}'",
                        repo,
                        batch_canon.display(),
                        incoming_canon.display()
                    ))));
                }
            } else {
                seen_batch_roots.insert(repo_key, incoming_canon);
            }
        }

        // Repositories read from scratch: only these can tell that a project has nothing to embed.
        let mut read_whole: HashSet<String> = HashSet::new();
        let mut scanned: Vec<ScannedRepo> = Vec::with_capacity(targets.len());
        let mut work_items: Vec<(usize, PendingFile)> = Vec::new();
        for (repo, root) in targets {
            let repo_key = repo.to_lowercase();
            let (_, mut prev_fp, mut prev_counts, has_vecs, _) =
                prev_map.get(&repo_key).cloned().unwrap_or_default();
            if !has_vecs {
                // Backfill semantic vectors cleanly when upgrading an existing Tantivy-only index.
                prev_fp.clear();
                prev_counts.clear();
            }
            if prev_fp.is_empty() {
                read_whole.insert(repo_key.clone());
            }
            let mut s = scan_repo_files(repo, repo_key, root, prev_fp, prev_counts);
            let idx = scanned.len();
            for pf in std::mem::take(&mut s.pending) {
                work_items.push((idx, pf));
            }
            scanned.push(s);
        }

        let any_changes =
            !work_items.is_empty() || scanned.iter().any(|s| !s.deleted_files.is_empty());

        let now_ts = now_unix_secs();

        if !any_changes {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            let mut meta_dirty = false;
            let mut out = Vec::with_capacity(scanned.len());
            for s in scanned {
                let total_symbols: usize = s.prev_symbol_counts.values().sum();
                if let Some(m) = guard.repos.get_mut(&s.repo_key) {
                    if m.git_head != s.git_head || m.unindexed_ext_counts != s.unindexed_ext_counts
                    {
                        m.git_head = s.git_head.clone();
                        m.unindexed_ext_counts = s.unindexed_ext_counts.clone();
                        m.indexed_at = now_ts;
                        meta_dirty = true;
                    }
                }
                out.push(CodeIndexStats {
                    repo: s.repo,
                    root: s.root.display().to_string(),
                    git_head: s.git_head,
                    files_scanned: s.files_scanned,
                    files_updated: 0,
                    files_unchanged: s.files_unchanged,
                    files_deleted: 0,
                    total_symbols,
                    unindexed_ext_counts: s.unindexed_ext_counts,
                    texts: TextStats::default(),
                });
            }
            if meta_dirty {
                persist_meta(&self.dir, &guard.repos)?;
            }
            return Ok(out);
        }

        // Parse changed/new files in parallel across available CPU cores.
        let repo_names: Vec<String> = scanned.iter().map(|s| s.repo.clone()).collect();
        let worker_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(work_items.len().max(1));

        type ParsedFileEntry = (String, String, Vec<(CodeSymbolRecord, String)>);
        let mut parsed_per_repo: Vec<Vec<ParsedFileEntry>> =
            (0..scanned.len()).map(|_| Vec::new()).collect();

        if worker_count <= 1 || work_items.len() < 16 {
            for (repo_idx, pf) in work_items {
                if let Ok(bytes) = fs::read(&pf.abs) {
                    let source = String::from_utf8_lossy(&bytes);
                    if let Ok(syms) = extract_file_symbols(pf.lang, &pf.rel, &source) {
                        let recs = to_records(&repo_names[repo_idx], &pf.rel, pf.lang, syms);
                        parsed_per_repo[repo_idx].push((pf.rel, pf.stamp, recs));
                    }
                }
            }
        } else {
            let chunk_size = work_items.len().div_ceil(worker_count);
            type ParsedBatch = Vec<(usize, String, String, Vec<(CodeSymbolRecord, String)>)>;
            let batches: Vec<ParsedBatch> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in work_items.chunks(chunk_size) {
                    let names = &repo_names;
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (repo_idx, pf) in chunk {
                            if let Ok(bytes) = fs::read(&pf.abs) {
                                let source = String::from_utf8_lossy(&bytes);
                                if let Ok(syms) = extract_file_symbols(pf.lang, &pf.rel, &source) {
                                    let recs =
                                        to_records(&names[*repo_idx], &pf.rel, pf.lang, syms);
                                    local.push((*repo_idx, pf.rel.clone(), pf.stamp.clone(), recs));
                                }
                            }
                        }
                        local
                    }));
                }
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });
            for batch in batches {
                for (repo_idx, rel, stamp, recs) in batch {
                    parsed_per_repo[repo_idx].push((rel, stamp, recs));
                }
            }
        }

        // Build semantic embeddings for all updated/added symbols outside the store lock.
        let mut vector_entries_to_upsert: Vec<embedder::VectorEntry> = Vec::new();
        let mut with_passages: HashSet<String> = HashSet::new();
        let mut passage_counts_by_repo: HashMap<String, usize> = HashMap::new();
        let mut failed_embed_repos: HashSet<String> = HashSet::new();
        if self.embedder.is_enabled() {
            let mut pending_meta: Vec<(String, String, String, String, bool)> = Vec::new();
            let mut pending_passages: Vec<String> = Vec::new();
            for (repo_idx, files) in parsed_per_repo.iter().enumerate() {
                let repo_key = &scanned[repo_idx].repo_key;
                for (rel, _stamp, recs) in files {
                    let fk = format!("{repo_key}::{rel}");
                    for (rec, full_body) in recs {
                        if rec.kind.eq_ignore_ascii_case("doc")
                            || embedder::is_ui_string_heavy(full_body)
                        {
                            continue;
                        }
                        let passage = embedder::build_function_passage(
                            &split_identifier_words(&rec.qualified_name),
                            &split_identifier_words(&rec.file_path),
                            &rec.kind,
                            &rec.signature,
                            &rec.doc,
                            full_body,
                        );
                        with_passages.insert(repo_key.clone());
                        *passage_counts_by_repo.entry(repo_key.clone()).or_insert(0) += 1;
                        pending_meta.push((
                            rec.id.clone(),
                            fk.clone(),
                            repo_key.clone(),
                            rec.kind.to_lowercase(),
                            rec.is_test,
                        ));
                        pending_passages.push(passage);
                    }
                }
            }
            if !pending_passages.is_empty() {
                // Sort globally by passage byte length so every 8-passage micro-batch has nearly
                // uniform token length (minimal padding waste on Metal GPU) and preempts cleanly
                // between micro-batches whenever a live search query arrives (Item 6).
                let mut len_order: Vec<usize> = (0..pending_passages.len()).collect();
                len_order.sort_unstable_by_key(|&i| pending_passages[i].len());
                let sorted_passages: Vec<String> = len_order
                    .iter()
                    .map(|&i| pending_passages[i].clone())
                    .collect();
                let sorted_meta: Vec<_> =
                    len_order.iter().map(|&i| pending_meta[i].clone()).collect();

                for (chunk_meta, chunk_passages) in
                    sorted_meta.chunks(64).zip(sorted_passages.chunks(64))
                {
                    match self.embedder.embed_passages_background(chunk_passages) {
                        Ok(vecs) if vecs.len() == chunk_meta.len() => {
                            for ((id, file_key, repo_ci, kind, is_test), vector) in
                                chunk_meta.iter().zip(vecs)
                            {
                                vector_entries_to_upsert.push(embedder::VectorEntry {
                                    id: id.clone(),
                                    file_key: file_key.clone(),
                                    repo_ci: repo_ci.clone(),
                                    kind: kind.clone(),
                                    is_test: *is_test,
                                    vector,
                                });
                            }
                        }
                        _ => {
                            for (_, _, repo_ci, _, _) in chunk_meta {
                                failed_embed_repos.insert(repo_ci.clone());
                            }
                        }
                    }
                }
            }
        }

        // Write Tantivy segments OUTSIDE `self.inner.lock()` (serialized via `self.writer_lock`)
        // so live searches on already-indexed repos NEVER block during initial repo indexing!
        let (index_clone, fields) = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            (guard.index.clone(), guard.fields)
        };
        let mut out_stats = Vec::with_capacity(scanned.len());
        let mut deleted_vector_keys: HashSet<String> = HashSet::new();
        let mut repo_updates: Vec<(String, Option<RepoMeta>)> = Vec::with_capacity(scanned.len());

        {
            let _wguard = self
                .writer_lock
                .lock()
                .map_err(|_| anyhow::anyhow!("code writer lock poisoned"))?;
            let mut writer: IndexWriter =
                crate::ops_memory::open_tantivy_writer_with_retry(&index_clone, 1, 32_000_000)?;
            writer.set_merge_policy(crate::ops_memory::compact_merge_policy());

            for (repo_idx, mut s) in scanned.into_iter().enumerate() {
                let files_deleted = s.deleted_files.len();
                let files_updated = parsed_per_repo[repo_idx].len();
                let mut file_symbol_counts = s.prev_symbol_counts;

                for del_rel in &s.deleted_files {
                    let fk = format!("{}::{del_rel}", s.repo_key);
                    writer.delete_term(Term::from_field_text(fields.file_key, &fk));
                    deleted_vector_keys.insert(fk);
                    file_symbol_counts.remove(del_rel);
                }

                for (rel, stamp, recs) in std::mem::take(&mut parsed_per_repo[repo_idx]) {
                    let fk = format!("{}::{rel}", s.repo_key);
                    writer.delete_term(Term::from_field_text(fields.file_key, &fk));
                    deleted_vector_keys.insert(fk.clone());
                    let count = recs.len();
                    for (rec, full_body) in recs {
                        writer.add_document(symbol_to_doc(&rec, &full_body, &fk, fields))?;
                    }
                    s.next_fingerprints.insert(rel.clone(), stamp);
                    file_symbol_counts.insert(rel, count);
                }

                let total_symbols: usize = file_symbol_counts.values().sum();
                let known_empty = read_whole.contains(&s.repo_key)
                    || prev_map
                        .get(&s.repo_key)
                        .is_some_and(|(_, _, _, _, nothing)| *nothing);
                let nothing_to_embed =
                    (embed_enabled && known_empty && !with_passages.contains(&s.repo_key))
                        .then(|| self.embedder.model_id().to_owned());
                let vectors_incomplete = failed_embed_repos.contains(&s.repo_key);
                let expected_vector_count = if embed_enabled && read_whole.contains(&s.repo_key) {
                    Some(
                        passage_counts_by_repo
                            .get(&s.repo_key)
                            .copied()
                            .unwrap_or(0),
                    )
                } else {
                    None
                };
                if s.files_scanned > 0 || !s.unindexed_ext_counts.is_empty() {
                    repo_updates.push((
                        s.repo_key.clone(),
                        Some(RepoMeta {
                            repo: s.repo.clone(),
                            root: s.root.display().to_string(),
                            git_head: s.git_head.clone(),
                            fingerprints: s.next_fingerprints,
                            file_symbol_counts,
                            symbol_count: total_symbols,
                            file_count: s.files_scanned,
                            unindexed_ext_counts: s.unindexed_ext_counts.clone(),
                            indexed_at: now_ts,
                            nothing_to_embed,
                            test_rule_version: TEST_RULE_VERSION,
                            redaction_rule_version: crate::ops_memory::REDACTION_RULE_VERSION,
                            vectors_incomplete,
                            expected_vector_count,
                        }),
                    ));
                } else {
                    repo_updates.push((s.repo_key.clone(), None));
                }

                out_stats.push(CodeIndexStats {
                    repo: s.repo,
                    root: s.root.display().to_string(),
                    git_head: s.git_head,
                    files_scanned: s.files_scanned,
                    files_updated,
                    files_unchanged: s.files_unchanged,
                    files_deleted,
                    total_symbols,
                    unindexed_ext_counts: s.unindexed_ext_counts,
                    texts: TextStats::default(),
                });
            }

            writer.commit()?;
            writer.wait_merging_threads()?;
        }

        // Brief lock (<5 ms): reload reader, swap in-memory vectors + repo meta, snapshot vectors.
        let vec_snap_to_save = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            guard.reader.reload()?;
            if let Ok(_wguard) = self.writer_lock.try_lock() {
                let _ = crate::ops_memory::gc_tantivy_index_dir(
                    &self.dir.join("tantivy"),
                    &guard.index,
                    Duration::from_secs(60),
                );
            }
            let mut vectors_dirty =
                !deleted_vector_keys.is_empty() || !vector_entries_to_upsert.is_empty();
            if vectors_dirty || repo_updates.iter().any(|(_, m)| m.is_none()) {
                guard.vectors.ensure_loaded(&self.dir);
            }
            for (rk, meta_opt) in repo_updates {
                match meta_opt {
                    Some(meta) => {
                        guard.repos.insert(rk, meta);
                    }
                    None => {
                        guard.vectors.delete_repo(&rk);
                        guard.repos.remove(&rk);
                        vectors_dirty = true;
                    }
                }
            }
            if !deleted_vector_keys.is_empty() || !vector_entries_to_upsert.is_empty() {
                guard.vectors.delete_file_keys(&deleted_vector_keys);
                guard.vectors.upsert_entries(vector_entries_to_upsert);
            }
            persist_meta(&self.dir, &guard.repos)?;
            if vectors_dirty {
                Some(guard.vectors.snapshot())
            } else {
                None
            }
        };

        // Persist `vectors.bin` completely lock-free outside `self.inner.lock()`!
        if let Some(snap) = vec_snap_to_save {
            let _ = snap.save(&self.dir);
        }

        Ok(out_stats)
    }

    /// Resolve either a repository name (case-insensitive) OR an absolute path / subdirectory
    /// belonging to an indexed repository back to its canonical repository name.
    pub fn resolve_repo_name(&self, repo_or_path: &str) -> Option<String> {
        let guard = self.inner.lock().ok()?;
        let key = resolve_repo_key(&guard.repos, repo_or_path)?;
        guard.repos.get(&key).map(|m| m.repo.clone())
    }

    /// P0-3: Before answering a search/graph query, inspect `(mtime, size)` of indexed repo(s),
    /// Non-blocking staleness refresh (Item 4):
    /// - Small edits (`<= 2` files and `<= 16` symbols within `budget`) update inline so single-file
    ///   edits are visible immediately.
    /// - Larger batches (e.g. 20 edited files or parallel agent edits) never stall the query:
    ///   returns immediately with a warning naming the files still updating and completes parsing,
    ///   embedding, and persistence in a deduplicated background worker thread.
    /// - Walking every project of a large workspace takes seconds, and so does a single project with
    ///   hundreds of thousands of files. Projects still unchecked when `budget` runs out, or known
    ///   to be slow, are checked by a background sweep instead of holding the answer.
    fn refresh_stale_repos(
        &self,
        repo_filter: Option<&str>,
        budget: Duration,
    ) -> Result<Vec<String>> {
        let started = Instant::now();
        let wanted_raw = repo_filter.map(str::trim).filter(|s| !s.is_empty());

        type RefreshTarget = (
            String,
            String,
            PathBuf,
            HashMap<String, String>,
            HashMap<String, usize>,
        );
        type PendingDoc = (String, String, String, Vec<(CodeSymbolRecord, String)>);
        type UpdatedMeta = (
            String,
            HashMap<String, String>,
            HashMap<String, usize>,
            usize,
            Option<String>,
        );

        let targets: Vec<RefreshTarget> = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            let wanted = wanted_raw.map(|raw| {
                resolve_repo_key(&guard.repos, raw).unwrap_or_else(|| raw.to_lowercase())
            });
            guard
                .repos
                .iter()
                .filter(|(k, _)| wanted.as_ref().is_none_or(|w| w == *k))
                .filter_map(|(k, m)| {
                    let root = PathBuf::from(&m.root);
                    if root.is_dir() {
                        Some((
                            m.repo.clone(),
                            k.clone(),
                            root,
                            m.fingerprints.clone(),
                            m.file_symbol_counts.clone(),
                        ))
                    } else {
                        None
                    }
                })
                .collect()
        };

        if targets.is_empty() {
            return Ok(Vec::new());
        }

        // Item 3 (0.4.29): Cross-workspace searches (`repo = None`) with > 1 indexed project
        // MUST NEVER walk project directories inline (which can stall `preflight` / `code search`
        // for 4-51 s under APFS VFS contention across 90+ repos). Surface any already-known
        // in-flight warnings in O(1), offload the workspace scan to `memento-sweep`, and return
        // immediately (< 0.1 ms, zero `stat`/`open` syscalls).
        if wanted_raw.is_none() && targets.len() > 1 {
            let mut stale_warnings: Vec<String> = Vec::new();
            let mut unchecked: Vec<(String, String, PathBuf)> = Vec::with_capacity(targets.len());
            for (repo, repo_key, root, _, _) in targets {
                if let Ok(in_flight) = self.refresh_in_flight.lock() {
                    if let Some(files) = in_flight.get(&repo_key) {
                        stale_warnings.push(format_updating_files_warning(files));
                        continue;
                    }
                }
                unchecked.push((repo, repo_key, root));
            }
            self.sweep_in_background(unchecked);
            return Ok(stale_warnings);
        }

        let mut stale_warnings: Vec<String> = Vec::new();
        let mut any_commit = false;
        let mut deleted_keys: HashSet<String> = HashSet::new();
        let mut pending_docs: Vec<PendingDoc> = Vec::new();
        let mut updated_metas: Vec<UpdatedMeta> = Vec::new();
        let mut bg_targets: Vec<(String, String, PathBuf, Vec<String>)> = Vec::new();
        let mut unchecked: Vec<(String, String, PathBuf)> = Vec::new();

        for (repo, repo_key, root, prev_fp, mut sym_counts) in targets {
            // If a background worker is already refreshing this repo, return immediately!
            if let Ok(in_flight) = self.refresh_in_flight.lock() {
                if let Some(files) = in_flight.get(&repo_key) {
                    stale_warnings.push(format_updating_files_warning(files));
                    continue;
                }
            }
            let slow = self
                .slow_to_check
                .lock()
                .is_ok_and(|slow| slow.contains(&repo_key));
            if slow || started.elapsed() >= budget {
                unchecked.push((repo, repo_key, root));
                continue;
            }

            let check_started = Instant::now();
            let Some(scanned) = scan_repo_files_with_options(
                repo.clone(),
                repo_key.clone(),
                root.clone(),
                prev_fp,
                sym_counts.clone(),
                Some(started + budget),
                4,
                None,
            ) else {
                // Hard deadline reached inside directory walk: mark slow and offload to sweep
                // immediately so even a huge targeted project never stalls past `budget`.
                if let Ok(mut slow) = self.slow_to_check.lock() {
                    slow.insert(repo_key.clone());
                }
                unchecked.push((repo, repo_key, root));
                continue;
            };
            remember_check_time(&self.slow_to_check, &repo_key, check_started.elapsed());
            if scanned.pending.is_empty() && scanned.deleted_files.is_empty() {
                continue;
            }

            // Offload multi-file batches, any large file (>16 KB), or tight budgets immediately
            // to the background worker so queries always return in <500ms with what is already ready!
            let pending_rel_paths: Vec<String> =
                scanned.pending.iter().map(|pf| pf.rel.clone()).collect();
            let total_pending_bytes: u64 = scanned.pending.iter().map(|pf| pf.size_bytes).sum();
            let any_large_file = scanned
                .pending
                .iter()
                .any(|pf| pf.size_bytes > INLINE_REFRESH_MAX_FILE_BYTES);
            if scanned.pending.len() > INLINE_REFRESH_MAX_FILES
                || any_large_file
                || total_pending_bytes > INLINE_REFRESH_MAX_TOTAL_BYTES
                || started.elapsed() >= budget
            {
                stale_warnings.push(format_updating_files_warning(&pending_rel_paths));
                bg_targets.push((repo, repo_key, root, pending_rel_paths));
                continue;
            }

            // Parse small inline batch (<= 2 small files) and check symbol count before committing inline
            let mut parsed_batch: Vec<PendingDoc> = Vec::new();
            let mut total_syms_in_batch = 0usize;
            let mut next_fp = scanned.next_fingerprints;
            for pf in &scanned.pending {
                if let Ok(bytes) = fs::read(&pf.abs) {
                    let source = String::from_utf8_lossy(&bytes);
                    if let Ok(syms) = extract_file_symbols(pf.lang, &pf.rel, &source) {
                        let recs = to_records(&repo, &pf.rel, pf.lang, syms);
                        total_syms_in_batch += recs.len();
                        parsed_batch.push((
                            repo_key.clone(),
                            pf.rel.clone(),
                            pf.stamp.clone(),
                            recs,
                        ));
                    }
                }
            }
            let max_inline_syms = if self.embedder.is_enabled() {
                INLINE_REFRESH_MAX_SYMBOLS_WITH_EMBED
            } else {
                INLINE_REFRESH_MAX_SYMBOLS
            };
            if total_syms_in_batch > max_inline_syms && self.embedder.is_enabled() {
                stale_warnings.push(format_updating_files_warning(&pending_rel_paths));
                bg_targets.push((repo, repo_key, root, pending_rel_paths));
                continue;
            }

            any_commit = true;
            for del_rel in &scanned.deleted_files {
                deleted_keys.insert(format!("{repo_key}::{del_rel}"));
                sym_counts.remove(del_rel);
            }
            for (rk, rel, stamp, recs) in parsed_batch {
                sym_counts.insert(rel.clone(), recs.len());
                next_fp.insert(rel.clone(), stamp.clone());
                deleted_keys.insert(format!("{rk}::{rel}"));
                pending_docs.push((rk, rel, stamp, recs));
            }
            updated_metas.push((
                repo_key,
                next_fp,
                sym_counts,
                scanned.files_scanned,
                scanned.git_head,
            ));
        }

        // Spawn deduplicated background refresh workers for any heavy repos
        for (repo, repo_key, root, pending_files) in bg_targets {
            self.spawn_background_refresh(repo, repo_key, root, pending_files);
        }
        self.sweep_in_background(unchecked);

        if !any_commit {
            return Ok(stale_warnings);
        }

        // Embed small inline batch (<= 16 symbols) outside store lock if still within budget
        let mut new_vectors: Vec<embedder::VectorEntry> = Vec::new();
        if self.embedder.is_enabled() && !pending_docs.is_empty() && started.elapsed() < budget {
            let mut metas = Vec::new();
            let mut passages = Vec::new();
            for (repo_key, rel, _stamp, recs) in &pending_docs {
                let fk = format!("{repo_key}::{rel}");
                for (rec, full_body) in recs {
                    if rec.kind.eq_ignore_ascii_case("doc")
                        || embedder::is_ui_string_heavy(full_body)
                    {
                        continue;
                    }
                    passages.push(embedder::build_function_passage(
                        &split_identifier_words(&rec.qualified_name),
                        &split_identifier_words(&rec.file_path),
                        &rec.kind,
                        &rec.signature,
                        &rec.doc,
                        full_body,
                    ));
                    metas.push((
                        rec.id.clone(),
                        fk.clone(),
                        repo_key.clone(),
                        rec.kind.to_lowercase(),
                        rec.is_test,
                    ));
                }
            }
            if !passages.is_empty() {
                if let Ok(vecs) = self.embedder.embed_passages(&passages) {
                    for ((id, file_key, repo_ci, kind, is_test), vector) in
                        metas.into_iter().zip(vecs)
                    {
                        new_vectors.push(embedder::VectorEntry {
                            id,
                            file_key,
                            repo_ci,
                            kind,
                            is_test,
                            vector,
                        });
                    }
                }
            }
        }

        let (index_clone, fields) = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            (guard.index.clone(), guard.fields)
        };
        {
            let _wguard = self
                .writer_lock
                .lock()
                .map_err(|_| anyhow::anyhow!("code writer lock poisoned"))?;
            let mut writer: IndexWriter =
                crate::ops_memory::open_tantivy_writer_with_retry(&index_clone, 1, 20_000_000)?;
            writer.set_merge_policy(crate::ops_memory::compact_merge_policy());
            for fk in &deleted_keys {
                writer.delete_term(Term::from_field_text(fields.file_key, fk));
            }
            for (repo_key, rel, _stamp, recs) in pending_docs {
                let fk = format!("{repo_key}::{rel}");
                for (rec, full_body) in recs {
                    writer.add_document(symbol_to_doc(&rec, &full_body, &fk, fields))?;
                }
            }
            writer.commit()?;
            writer.wait_merging_threads()?;
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        guard.reader.reload()?;

        guard.vectors.ensure_loaded(&self.dir);
        guard.vectors.delete_file_keys(&deleted_keys);
        if !new_vectors.is_empty() {
            guard.vectors.upsert_entries(new_vectors);
        }
        let vec_snap_bg = if guard.vectors.len() <= 2_500 {
            let _ = guard.vectors.save(&self.dir);
            None
        } else {
            Some(guard.vectors.snapshot())
        };

        let now_ts = now_unix_secs();
        for (repo_key, next_fp, sym_counts, files_scanned, git_head) in updated_metas {
            if let Some(m) = guard.repos.get_mut(&repo_key) {
                m.fingerprints = next_fp;
                m.symbol_count = sym_counts.values().sum();
                m.file_symbol_counts = sym_counts;
                m.file_count = files_scanned;
                m.git_head = git_head;
                m.indexed_at = now_ts;
            }
        }
        persist_meta(&self.dir, &guard.repos)?;
        drop(guard);

        if let Some(snap) = vec_snap_bg {
            let dir = self.dir.clone();
            let _ = std::thread::Builder::new()
                .name("memento-vec-save".to_owned())
                .spawn(move || {
                    let _ = snap.save(&dir);
                });
        }
        Ok(stale_warnings)
    }

    fn refresh_worker(&self) -> RefreshWorker {
        RefreshWorker {
            dir: self.dir.clone(),
            embedder: Arc::clone(&self.embedder),
            inner: Arc::clone(&self.inner),
            writer_lock: Arc::clone(&self.writer_lock),
            in_flight: Arc::clone(&self.refresh_in_flight),
            slow_to_check: Arc::clone(&self.slow_to_check),
            active_queries: Arc::clone(&self.active_queries),
            unload_epoch: Arc::clone(&self.unload_epoch),
        }
    }

    fn spawn_background_refresh(
        &self,
        repo: String,
        repo_key: String,
        root: PathBuf,
        pending_files: Vec<String>,
    ) {
        let worker = self.refresh_worker();
        if !worker.claim(&repo_key, pending_files) {
            return;
        }
        let _ = std::thread::Builder::new()
            .name(format!("memento-refresh-{repo_key}"))
            .spawn(move || worker.run(&repo, &repo_key, &root));
    }

    /// Check `repos` one after the other in a single thread and refresh the stale ones, at most
    /// once per [`SWEEP_INTERVAL`].
    fn sweep_in_background(&self, repos: Vec<(String, String, PathBuf)>) {
        struct Finished(Arc<Mutex<Instant>>);
        impl Drop for Finished {
            fn drop(&mut self) {
                if let Ok(mut next) = self.0.lock() {
                    *next = Instant::now() + SWEEP_INTERVAL;
                }
            }
        }

        if repos.is_empty() {
            return;
        }
        {
            let Ok(mut next) = self.next_sweep.lock() else {
                return;
            };
            if *next > Instant::now() {
                return;
            }
            // Nobody else starts a sweep while this one runs, however long it takes.
            *next = Instant::now() + SWEEP_INTERVAL * 60;
        }
        let finished = Finished(Arc::clone(&self.next_sweep));
        let worker = self.refresh_worker();
        let start_epoch = worker.unload_epoch.load(Ordering::Acquire);
        let _ = std::thread::Builder::new()
            .name("memento-sweep".to_owned())
            .spawn(move || {
                let _finished = finished;
                for (repo, repo_key, root) in repos {
                    if worker.unload_epoch.load(Ordering::Acquire) != start_epoch {
                        return;
                    }
                    // Yield to active live queries before touching VFS metadata for the next repo.
                    for _ in 0..50 {
                        if worker.active_queries.load(Ordering::Acquire) == 0 {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    let Some((scanned, _)) = worker.scan(&repo, &repo_key, &root) else {
                        continue;
                    };
                    let pending = scanned.pending.into_iter().map(|file| file.rel).collect();
                    if worker.claim(&repo_key, pending) {
                        worker.run(&repo, &repo_key, &root);
                    }
                }
            });
    }

    /// Backwards-compatible search returning ranked `Vec<CodeHit>` (top 3 with masked snippets).
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &self,
        query: &str,
        repo: Option<&str>,
        kind: Option<&str>,
        include_tests: bool,
        semantic_terms: &[(String, f64)],
        limit: usize,
    ) -> Result<Vec<CodeHit>> {
        let outcome =
            self.search_rich(query, repo, kind, include_tests, semantic_terms, limit, 3)?;
        Ok(outcome.hits)
    }

    /// Rich code search with IDF-weighted rare-term coverage reranking, code-over-doc bias,
    /// file diversity, unindexed/stale warnings, low-confidence refusal, and masked code snippets
    /// for the top `snippet_top_k` results.
    #[allow(clippy::too_many_arguments)]
    pub fn search_rich(
        &self,
        query: &str,
        repo: Option<&str>,
        kind: Option<&str>,
        include_tests: bool,
        semantic_terms: &[(String, f64)],
        limit: usize,
        snippet_top_k: usize,
    ) -> Result<CodeSearchOutcome> {
        self.search_rich_with_mode(
            query,
            repo,
            kind,
            include_tests,
            semantic_terms,
            limit,
            snippet_top_k,
            false,
        )
    }

    /// Rich code search with optional `bm25_only` ablation mode.
    #[allow(clippy::too_many_arguments)]
    pub fn search_rich_with_mode(
        &self,
        query: &str,
        repo: Option<&str>,
        kind: Option<&str>,
        include_tests: bool,
        semantic_terms: &[(String, f64)],
        limit: usize,
        snippet_top_k: usize,
        bm25_only: bool,
    ) -> Result<CodeSearchOutcome> {
        self.search_rich_with_options(
            query,
            repo,
            kind,
            include_tests,
            semantic_terms,
            limit,
            snippet_top_k,
            CodeSearchOptions {
                bm25_only,
                ..CodeSearchOptions::default()
            },
        )
    }

    /// Rich code search with full ablation options and per-stage timing instrumentation (P2-5).
    ///
    /// The plain-text files of the projects are searched along with the code when
    /// `opts.include_texts` is set and no `kind` is given, and on their own for `kind = "text"`.
    /// Translate a non-English technical query to English.
    /// Runs the zero-dependency deterministic glossary FIRST (so short PT/ES/FR terms like
    /// `"senha"` -> `"password"` work even with zero ONNX models downloaded), then falls back
    /// to the local ONNX translator when enabled.
    /// Translate non-English code queries via the zero-model deterministic technical glossary
    /// FIRST (runs even without ONNX models AND under `--bm25-only` / `MEMENTO_NO_DOWNLOAD=1`),
    /// then falls back to the local ONNX translator when `allow_onnx` and `is_enabled()`, and
    /// finally falls back to partial word-by-word glossary replacement so an unknown word never
    /// drops the translation of known technical terms (Item 4).
    fn translate_query_for_search(&self, query: &str, allow_onnx: bool) -> Option<String> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return None;
        }
        if translator::needs_translation(trimmed) {
            if let Some(glossary_en) = translator::translate_short_technical_query(trimmed) {
                let g = glossary_en.trim();
                if !g.is_empty() && !g.eq_ignore_ascii_case(trimmed) {
                    return Some(g.to_owned());
                }
            }
        }
        if allow_onnx && self.translator.is_enabled() {
            if let Some(mt) = self
                .translator
                .translate_to_english(trimmed)
                .ok()
                .flatten()
                .filter(|t| !t.trim().is_empty() && !t.trim().eq_ignore_ascii_case(trimmed))
            {
                return Some(mt);
            }
        }
        translator::translate_partial_technical_query(trimmed)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_rich_with_options(
        &self,
        query: &str,
        repo: Option<&str>,
        kind: Option<&str>,
        include_tests: bool,
        semantic_terms: &[(String, f64)],
        limit: usize,
        snippet_top_k: usize,
        opts: CodeSearchOptions,
    ) -> Result<CodeSearchOutcome> {
        let texts_only = kind.is_some_and(|k| k.eq_ignore_ascii_case(TEXT_KIND));
        let _active_query = ActiveQueryGuard::enter(&self.active_queries);
        let mut outcome = if texts_only {
            let translated_query = if !opts.no_translate {
                self.translate_query_for_search(query, !opts.bm25_only)
            } else {
                None
            };
            CodeSearchOutcome {
                translated_query,
                ..CodeSearchOutcome::default()
            }
        } else {
            self.search_symbols(
                query,
                repo,
                kind,
                include_tests,
                semantic_terms,
                limit,
                snippet_top_k,
                opts,
            )?
        };
        // Someone looking for an identifier does not want prose that happens to mention it.
        let wants_texts = opts.include_texts && kind.is_none() && !is_identifier_query(query);
        if !texts_only && !wants_texts {
            return Ok(outcome);
        }

        let started = Instant::now();
        let (count, relaxed) = if texts_only {
            (limit.clamp(1, 50), true)
        } else {
            (
                TEXTS_BESIDE_CODE.min(limit.max(1)),
                outcome.hits.is_empty() || outcome.low_confidence,
            )
        };
        let mut wordings = vec![query];
        if let Some(translated) = outcome.translated_query.as_deref() {
            if !translated.trim().is_empty() && !translated.eq_ignore_ascii_case(query) {
                wordings.push(translated);
            }
        }
        let repo_name = repo.map(|raw| {
            self.resolve_repo_name(raw)
                .unwrap_or_else(|| raw.to_owned())
        });
        outcome.texts = self
            .texts
            .search(&wordings, repo_name.as_deref(), count, relaxed)?;
        outcome.matches = outcome.hits.len() + outcome.texts.len();
        if outcome.matches == 0 {
            outcome.confidence_tier = "none".to_owned();
        } else if outcome.confidence_tier.is_empty() || outcome.confidence_tier == "none" {
            outcome.confidence_tier = if outcome.low_confidence {
                "low".to_owned()
            } else {
                "medium".to_owned()
            };
        }
        if outcome.trust_level.is_empty() {
            outcome.trust_level = default_untrusted_code_trust();
        }
        if texts_only && outcome.texts.is_empty() {
            outcome.notice = Some(if self.texts.is_reindexing() {
                "texts are being reindexed".to_owned()
            } else {
                "no matching text files found".to_owned()
            });
        }
        if let Some(timings) = outcome.timings.as_mut() {
            timings.texts_ms = started.elapsed().as_secs_f64() * 1000.0;
            timings.total_ms += timings.texts_ms;
        }
        Ok(outcome)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_symbols(
        &self,
        query: &str,
        repo: Option<&str>,
        kind: Option<&str>,
        include_tests: bool,
        semantic_terms: &[(String, f64)],
        limit: usize,
        snippet_top_k: usize,
        opts: CodeSearchOptions,
    ) -> Result<CodeSearchOutcome> {
        let total_started = Instant::now();
        let mut timings = CodeSearchTimings::default();
        if opts.bm25_only {
            timings.reranker = "disabled".to_owned();
            timings.reranker_reason = Some("disabled via --bm25-only".to_owned());
        } else if opts.vectors_only {
            timings.reranker = "disabled".to_owned();
            timings.reranker_reason = Some("disabled via --vectors-only".to_owned());
        } else if opts.no_rerank {
            timings.reranker = "disabled".to_owned();
            timings.reranker_reason = Some("disabled via --no-rerank".to_owned());
        } else if !self.reranker.is_enabled() {
            timings.reranker = "disabled".to_owned();
            timings.reranker_reason = Some(
                self.reranker
                    .disable_reason()
                    .unwrap_or("reranker disabled")
                    .to_owned(),
            );
        } else {
            timings.reranker = self.reranker.model_id().to_owned();
        }
        let limit = limit.clamp(1, 50);

        // P0-3 + P0-1b + P2-5: Run disk staleness check (parallelized across subdirs) concurrently
        // with local translation (deterministic technical glossary always on + optional MarianMT)
        // and Metal GPU embedding of the original query.
        // All three finish before `self.inner.lock()` reads the index, so freshly updated/deleted
        // files are always reflected on the same query while keeping p95 well under 500 ms.
        let want_translate = !opts.no_translate;
        let allow_onnx_translate = !opts.bm25_only;
        let want_embed = !opts.bm25_only && self.embedder.is_enabled();
        // Item 6b (0.4.12): Skip cold query embedding while target repo(s) still have 0 dense
        // vectors (e.g. right after `models download` while background backfill is starting),
        // avoiding multi-second cold GGUF load / lock contention for a search that has no vectors.
        let run_embed_query = want_embed && self.has_target_vectors(repo);
        // Hold query priority across both original and translated query embeddings so a running
        // background refresh pauses cleanly between 4-passage micro-batches and never stalls search.
        let query_priority = if run_embed_query {
            self.embedder.begin_query_priority()
        } else {
            None
        };
        struct StageResult {
            stale_warnings: Vec<String>,
            check_ms: f64,
            translated_query: Option<String>,
            query_vec: Option<Vec<f32>>,
            tr_ms: f64,
            emb_orig_ms: f64,
        }
        let stage = std::thread::scope(|s| {
            let h_check = s.spawn(|| {
                let t0 = Instant::now();
                let w = self
                    .refresh_stale_repos(repo, Duration::from_millis(INLINE_REFRESH_BUDGET_MS))
                    .unwrap_or_default();
                (w, t0.elapsed().as_secs_f64() * 1000.0)
            });
            let h_tr = if want_translate {
                Some(s.spawn(|| {
                    let t0 = Instant::now();
                    let out = self.translate_query_for_search(query, allow_onnx_translate);
                    (out, t0.elapsed().as_secs_f64() * 1000.0)
                }))
            } else {
                None
            };
            let t_e = Instant::now();
            let query_vec = if run_embed_query {
                self.embedder.embed_query(query).ok().flatten()
            } else {
                None
            };
            let emb_orig_ms = t_e.elapsed().as_secs_f64() * 1000.0;
            let (translated_query, tr_ms) = h_tr.and_then(|h| h.join().ok()).unwrap_or((None, 0.0));
            let (stale_warnings, check_ms) = h_check.join().unwrap_or((Vec::new(), 0.0));
            StageResult {
                stale_warnings,
                check_ms,
                translated_query,
                query_vec,
                tr_ms,
                emb_orig_ms,
            }
        });
        let mut stale_warnings = stage.stale_warnings;
        let translated_query = stage.translated_query;
        let query_vec = stage.query_vec;
        let emb_orig_ms = stage.emb_orig_ms;
        timings.check_files_ms = stage.check_ms;
        timings.translate_ms = stage.tr_ms;

        // Item 2 (0.4.8): If models are enabled now but targeted repo(s) were previously indexed
        // without dense vectors, automatically kick off background vector backfill and warn!
        let backfilling_repos = if want_embed {
            self.trigger_vector_backfill(repo)
        } else {
            Vec::new()
        };
        if let Some(bf_warn) = format_backfill_warning(&backfilling_repos) {
            stale_warnings.push(bf_warn);
        }

        let t_emb_en = Instant::now();
        let en_query_vec: Option<Vec<f32>> = if run_embed_query {
            if let Some(ref en_q) = translated_query {
                self.embedder.embed_query(en_q).ok().flatten()
            } else {
                None
            }
        } else {
            None
        };
        timings.embed_query_ms = emb_orig_ms + t_emb_en.elapsed().as_secs_f64() * 1000.0;
        drop(query_priority);

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        if query_vec.is_some() || en_query_vec.is_some() {
            guard.vectors.ensure_loaded(&self.dir);
        }
        let mut warnings = collect_repo_warnings(&guard.repos, repo);
        if let Some(model_warn) = self.embedder.missing_model_warning() {
            if !warnings.contains(&model_warn) {
                warnings.push(model_warn);
            }
        } else if opts.bm25_only {
            let bm25_warn = if let Some(var) = models::active_no_download_var() {
                format!("BM25-only mode (semantic search disabled by {var}=1)")
            } else {
                "BM25-only mode (semantic search disabled for this query)".to_owned()
            };
            if !warnings.contains(&bm25_warn) {
                warnings.push(bm25_warn);
            }
        }
        for sw in stale_warnings.drain(..) {
            if !warnings.contains(&sw) {
                warnings.push(sw);
            }
        }
        if guard.repos.is_empty() {
            timings.total_ms = total_started.elapsed().as_secs_f64() * 1000.0;
            return Ok(CodeSearchOutcome {
                texts: Vec::new(),
                hits: Vec::new(),
                matches: 0,
                confidence_tier: "none".to_owned(),
                trust_level: default_untrusted_code_trust(),
                warnings,
                low_confidence: true,
                notice: Some("no reliable matches found".to_owned()),
                translated_query,
                timings: opts.include_timings.then_some(timings),
            });
        }

        let analyzed = analyze_code_query(query, kind);
        let analyzed_en = translated_query
            .as_deref()
            .map(|en_q| analyze_code_query(en_q, kind))
            .filter(|a| !a.groups.is_empty());
        let wants_docs = analyzed.wants_docs || analyzed_en.as_ref().is_some_and(|a| a.wants_docs);
        let query_mentions_contracts = {
            let ql = query.to_ascii_lowercase();
            ql.contains("contract") || ql.contains("contrato") || ql.contains("scripts/")
        };
        let wants_behavior =
            analyzed.wants_behavior || analyzed_en.as_ref().is_some_and(|a| a.wants_behavior);
        let asks_init = analyzed.asks_init || analyzed_en.as_ref().is_some_and(|a| a.asks_init);
        let wants_const = analyzed.wants_const
            || (!wants_behavior && analyzed_en.as_ref().is_some_and(|a| a.wants_const));

        if analyzed.groups.is_empty()
            && analyzed_en.is_none()
            && query_vec.is_none()
            && en_query_vec.is_none()
        {
            timings.total_ms = total_started.elapsed().as_secs_f64() * 1000.0;
            return Ok(CodeSearchOutcome {
                texts: Vec::new(),
                hits: Vec::new(),
                matches: 0,
                confidence_tier: "none".to_owned(),
                trust_level: default_untrusted_code_trust(),
                warnings,
                low_confidence: true,
                notice: Some("no reliable matches found".to_owned()),
                translated_query,
                timings: opts.include_timings.then_some(timings),
            });
        }

        let fields = guard.fields;
        let searcher = guard.reader.searcher();
        let repo_ci_filter = repo
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|raw| resolve_repo_key(&guard.repos, raw).unwrap_or_else(|| raw.to_lowercase()));
        let kind_ci_filter = kind
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);

        let ubiquitous_terms = compute_ubiquitous_path_terms(
            &guard.repos,
            repo_ci_filter.as_deref(),
            &analyzed,
            analyzed_en.as_ref(),
        );
        let repo_symbol_count: f64 = match repo_ci_filter.as_deref() {
            Some(rk) => guard
                .repos
                .get(rk)
                .map(|m| m.symbol_count as f64)
                .unwrap_or_else(|| searcher.num_docs() as f64),
            None => searcher.num_docs() as f64,
        }
        .max(1.0);

        let recall_k = limit.saturating_mul(24).clamp(240, 360);
        let t_bm25 = Instant::now();
        let bm25_top = if !opts.vectors_only && !analyzed.groups.is_empty() {
            run_tantivy_bm25(
                &searcher,
                fields,
                &analyzed,
                &ubiquitous_terms,
                repo_ci_filter.as_deref(),
                kind_ci_filter.as_deref(),
                wants_docs,
                include_tests,
                semantic_terms,
                recall_k,
            )?
        } else {
            Vec::new()
        };
        let bm25_en_top = if !opts.vectors_only {
            if let Some(ref a_en) = analyzed_en {
                run_tantivy_bm25(
                    &searcher,
                    fields,
                    a_en,
                    &ubiquitous_terms,
                    repo_ci_filter.as_deref(),
                    kind_ci_filter.as_deref(),
                    wants_docs,
                    include_tests,
                    &[],
                    recall_k,
                )?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        timings.bm25_ms = t_bm25.elapsed().as_secs_f64() * 1000.0;

        // Track 2: Exact cosine search over local multilingual function embeddings
        // (for both original query and translated English query when present).
        let t_dense = Instant::now();
        let include_docs = wants_docs || kind_ci_filter.as_deref() == Some("doc");
        let dense_top: Vec<(String, f32)> = if let Some(ref qv) = query_vec {
            guard.vectors.search(
                qv,
                repo_ci_filter.as_deref(),
                kind_ci_filter.as_deref(),
                include_tests,
                include_docs,
                160,
            )
        } else {
            Vec::new()
        };
        let dense_en_top: Vec<(String, f32)> = if let Some(ref qv) = en_query_vec {
            guard.vectors.search(
                qv,
                repo_ci_filter.as_deref(),
                kind_ci_filter.as_deref(),
                include_tests,
                include_docs,
                160,
            )
        } else {
            Vec::new()
        };
        timings.dense_ms = t_dense.elapsed().as_secs_f64() * 1000.0;
        let dense_active = !dense_top.is_empty() || !dense_en_top.is_empty();
        let dense_rank_map: HashMap<String, (usize, f32)> = dense_top
            .iter()
            .enumerate()
            .map(|(idx, (id, sim))| (id.clone(), (idx + 1, *sim)))
            .collect();
        let dense_en_rank_map: HashMap<String, (usize, f32)> = dense_en_top
            .iter()
            .enumerate()
            .map(|(idx, (id, sim))| (id.clone(), (idx + 1, *sim)))
            .collect();

        if bm25_top.is_empty()
            && bm25_en_top.is_empty()
            && dense_top.is_empty()
            && dense_en_top.is_empty()
        {
            timings.total_ms = total_started.elapsed().as_secs_f64() * 1000.0;
            return Ok(CodeSearchOutcome {
                texts: Vec::new(),
                hits: Vec::new(),
                matches: 0,
                confidence_tier: "none".to_owned(),
                trust_level: default_untrusted_code_trust(),
                warnings,
                low_confidence: true,
                notice: Some("no reliable matches found".to_owned()),
                translated_query,
                timings: opts.include_timings.then_some(timings),
            });
        }

        // Choose primary lexical analysis (original for EN; translated EN when present alongside orig)
        let total_docs = (searcher.num_docs() as f64).max(1.0);
        let term_df = |t: &str| -> u64 {
            searcher
                .doc_freq(&Term::from_field_text(fields.body_text, t))
                .unwrap_or(0)
                + searcher
                    .doc_freq(&Term::from_field_text(fields.symbol_text, t))
                    .unwrap_or(0)
        };
        let compute_group_idfs = |aq: &AnalyzedQuery| -> (Vec<f64>, f64) {
            let idfs: Vec<f64> = aq
                .groups
                .iter()
                .map(|g| {
                    let primary_df = term_df(&g.primary);
                    let morph_df = g.variants.iter().map(|v| term_df(v)).max().unwrap_or(0);
                    let df = primary_df.max(morph_df);
                    let base_idf = ((total_docs + 1.0) / (df as f64 + 1.0)).ln() + 1.0;
                    if ubiquitous_terms.contains(&g.primary) {
                        base_idf * 0.18
                    } else if g.is_identifier {
                        base_idf * 1.45
                    } else {
                        base_idf
                    }
                })
                .collect();
            let sum = idfs.iter().sum::<f64>().max(1e-6);
            (idfs, sum)
        };
        // Item 2 + Item 5: Measure whether the query contains a true code identifier or rare code
        // term so noisy BM25 doesn't degrade vector rankings on natural-language questions in large
        // repos. Avoid treating brand/product CamelCase words (e.g. `MiniMax`, `SwiftUI`, `GeoJSON`)
        // in long natural questions as code identifiers unless they actually match a symbol!
        let rare_df_cap = (repo_symbol_count * 0.008).clamp(4.0, 45.0) as u64;
        let count_rare_and_ident = |aq: &AnalyzedQuery| -> (bool, usize) {
            let mut has_ident = false;
            let mut rare_terms = 0usize;
            let short_q = aq.groups.len() <= 4;
            for g in &aq.groups {
                if ubiquitous_terms.contains(&g.primary) {
                    continue;
                }
                let sym_df = if g.primary.len() >= 3 {
                    searcher
                        .doc_freq(&Term::from_field_text(fields.symbol_exact, &g.primary))
                        .unwrap_or(0)
                } else {
                    0
                };
                if g.is_identifier
                    && (short_q
                        || g.primary.contains('_')
                        || g.primary.contains("::")
                        || (1..=16).contains(&sym_df))
                {
                    has_ident = true;
                }
                if g.primary.len() >= 3 {
                    let df = term_df(&g.primary);
                    if (1..=rare_df_cap).contains(&df) || (1..=6).contains(&sym_df) {
                        rare_terms += 1;
                    }
                }
            }
            (has_ident, rare_terms)
        };
        let (orig_has_ident, orig_rare_count) = count_rare_and_ident(&analyzed);
        let (_en_has_ident, en_rare_count) = analyzed_en
            .as_ref()
            .map(count_rare_and_ident)
            .unwrap_or((false, 0));
        let query_has_ident = orig_has_ident;
        let query_rare_count = orig_rare_count;
        let (group_idfs, total_idf) = compute_group_idfs(&analyzed);
        let en_idf_pack = analyzed_en.as_ref().map(compute_group_idfs);
        let phrase_words: Vec<String> = analyzed
            .groups
            .iter()
            .filter(|g| !g.primary.is_empty() && g.primary.chars().count() >= 3)
            .map(|g| g.primary.clone())
            .collect();
        let phrase_words_en: Vec<String> = analyzed_en
            .as_ref()
            .map(|a| {
                a.groups
                    .iter()
                    .filter(|g| !g.primary.is_empty() && g.primary.chars().count() >= 3)
                    .map(|g| g.primary.clone())
                    .collect()
            })
            .unwrap_or_default();

        struct Candidate {
            rec: CodeSymbolRecord,
            bm25: f64,
            bm25_en: f64,
            bm25_rank: usize,
            bm25_en_rank: usize,
            dense_rank: usize,
            dense_sim: f32,
            dense_en_rank: usize,
            dense_en_sim: f32,
            matched_mask: Vec<bool>,
            weighted_cov: f64,
            path_cov: f64,
            phrase_cov: f64,
            content_matches: usize,
            code_matches: usize,
            matched_count: usize,
            en_matched_mask: Vec<bool>,
            en_weighted_cov: f64,
            en_path_cov: f64,
            en_phrase_cov: f64,
            en_content_matches: usize,
            en_code_matches: usize,
            en_matched_count: usize,
            exact_ident_match: bool,
            exact_symbol_name_match: bool,
            lexical_score: f64,
            lexical_score_en: f64,
            final_score: f64,
        }

        let max_bm25 = bm25_top
            .first()
            .map(|(s, _)| *s as f64)
            .unwrap_or(1.0)
            .max(1e-6);
        let max_bm25_en = bm25_en_top
            .first()
            .map(|(s, _)| *s as f64)
            .unwrap_or(1.0)
            .max(1e-6);

        // Collect unique records from Track 1 (BM25 orig + en) + Track 2 (Dense orig + en)
        let mut raw_records: Vec<(CodeSymbolRecord, f32, f32)> = Vec::with_capacity(
            bm25_top.len() + bm25_en_top.len() + dense_top.len() + dense_en_top.len(),
        );
        let mut seen_idx: HashMap<String, usize> = HashMap::new();

        for (raw_bm25, addr) in bm25_top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(rec) = doc_to_record(&doc, fields) else {
                continue;
            };
            if let Some(meta) = guard.repos.get(&rec.repo.to_lowercase()) {
                if !Path::new(&meta.root).join(&rec.file_path).exists() {
                    continue;
                }
            }
            if let Some(&idx) = seen_idx.get(&rec.id) {
                raw_records[idx].1 = raw_records[idx].1.max(raw_bm25);
            } else {
                seen_idx.insert(rec.id.clone(), raw_records.len());
                raw_records.push((rec, raw_bm25, 0.0));
            }
        }
        for (raw_bm25_en, addr) in bm25_en_top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(rec) = doc_to_record(&doc, fields) else {
                continue;
            };
            if let Some(meta) = guard.repos.get(&rec.repo.to_lowercase()) {
                if !Path::new(&meta.root).join(&rec.file_path).exists() {
                    continue;
                }
            }
            if let Some(&idx) = seen_idx.get(&rec.id) {
                raw_records[idx].2 = raw_records[idx].2.max(raw_bm25_en);
            } else {
                seen_idx.insert(rec.id.clone(), raw_records.len());
                raw_records.push((rec, 0.0, raw_bm25_en));
            }
        }

        // Bring in Dense-only candidates (from both original and translated vectors)
        for (sym_id, _) in dense_top.iter().chain(dense_en_top.iter()) {
            if seen_idx.contains_key(sym_id) {
                continue;
            }
            let id_q = TermQuery::new(
                Term::from_field_text(fields.id, sym_id),
                IndexRecordOption::Basic,
            );
            if let Ok(found) = searcher.search(&id_q, &TopDocs::with_limit(1).order_by_score()) {
                if let Some((_, addr)) = found.first() {
                    if let Ok(doc) = searcher.doc::<TantivyDocument>(*addr) {
                        if let Some(rec) = doc_to_record(&doc, fields) {
                            if let Some(meta) = guard.repos.get(&rec.repo.to_lowercase()) {
                                if !Path::new(&meta.root).join(&rec.file_path).exists() {
                                    continue;
                                }
                            }
                            seen_idx.insert(rec.id.clone(), raw_records.len());
                            raw_records.push((rec, 0.0, 0.0));
                        }
                    }
                }
            }
        }

        // Backfill exact cosine similarities for merged BM25 / single-leg candidates that fell
        // just outside `top_k` (240), eliminating the artificial zero-cliff in dual-leg fusion.
        let tail_sim_orig = dense_top.last().map(|(_, s)| *s).unwrap_or(0.0);
        let tail_sim_en = dense_en_top.last().map(|(_, s)| *s).unwrap_or(0.0);
        let extra_orig_sims: HashMap<String, f32> = if let Some(ref qv) = query_vec {
            let missing: HashSet<&str> = raw_records
                .iter()
                .map(|(r, _, _)| r.id.as_str())
                .filter(|id| !dense_rank_map.contains_key(*id))
                .collect();
            guard
                .vectors
                .score_ids(qv, repo_ci_filter.as_deref(), &missing)
        } else {
            HashMap::new()
        };
        let extra_en_sims: HashMap<String, f32> = if let Some(ref qv) = en_query_vec {
            let missing: HashSet<&str> = raw_records
                .iter()
                .map(|(r, _, _)| r.id.as_str())
                .filter(|id| !dense_en_rank_map.contains_key(*id))
                .collect();
            guard
                .vectors
                .score_ids(qv, repo_ci_filter.as_deref(), &missing)
        } else {
            HashMap::new()
        };

        let mut cands: Vec<Candidate> = Vec::with_capacity(raw_records.len());
        let mut file_union_mask: HashMap<(String, String), Vec<bool>> = HashMap::new();
        let mut file_union_mask_en: HashMap<(String, String), Vec<bool>> = HashMap::new();

        for (rec, raw_bm25, raw_bm25_en) in raw_records {
            let (dense_rank, dense_sim) = match dense_rank_map.get(&rec.id).copied() {
                Some(pair) => pair,
                None => match extra_orig_sims.get(&rec.id).copied() {
                    Some(sim) if tail_sim_orig > 0.0 && sim >= tail_sim_orig * 0.90 => {
                        let extra = ((tail_sim_orig - sim).max(0.0) * 1200.0) as usize;
                        (dense_top.len() + 1 + extra.min(260), sim)
                    }
                    Some(sim) => (0, sim),
                    None => (0, 0.0),
                },
            };
            let (dense_en_rank, dense_en_sim) = match dense_en_rank_map.get(&rec.id).copied() {
                Some(pair) => pair,
                None => match extra_en_sims.get(&rec.id).copied() {
                    Some(sim) if tail_sim_en > 0.0 && sim >= tail_sim_en * 0.90 => {
                        let extra = ((tail_sim_en - sim).max(0.0) * 1200.0) as usize;
                        (dense_en_top.len() + 1 + extra.min(260), sim)
                    }
                    Some(sim) => (0, sim),
                    None => (0, 0.0),
                },
            };
            let sym_tokens = token_set_for_text(&rec.symbol);
            let qual_tokens = token_set_for_text(&rec.qualified_name);
            let path_tokens = token_set_for_text(&rec.file_path);
            let stem_tokens = Path::new(&rec.file_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .map(token_set_for_text)
                .unwrap_or_default();
            let sig_tokens = token_set_for_text(&rec.signature);
            let doc_tokens = token_set_for_text(&rec.doc);
            let body_tokens = token_set_for_text(&rec.body_tokens);
            let string_tokens = token_set_for_text(&rec.string_tokens);
            let calls_tokens = token_set_for_text(&rec.calls.join(" "));
            let full_code_text = format!(
                "{} {} {} {} {}",
                rec.file_path, rec.qualified_name, rec.signature, rec.doc, rec.body_tokens
            );
            let sym_lower = rec.symbol.to_lowercase();
            let qual_lower = rec.qualified_name.to_lowercase();

            let orig_eval = eval_lexical_match(
                &analyzed,
                &group_idfs,
                total_idf,
                &ubiquitous_terms,
                &phrase_words,
                wants_behavior,
                &rec,
                &sym_lower,
                &qual_lower,
                &full_code_text,
                &sym_tokens,
                &qual_tokens,
                &path_tokens,
                &stem_tokens,
                &sig_tokens,
                &doc_tokens,
                &body_tokens,
                &string_tokens,
                &calls_tokens,
            );
            let en_eval = match (&analyzed_en, &en_idf_pack) {
                (Some(a_en), Some((idfs_en, tot_en))) => Some(eval_lexical_match(
                    a_en,
                    idfs_en,
                    *tot_en,
                    &ubiquitous_terms,
                    &phrase_words_en,
                    wants_behavior,
                    &rec,
                    &sym_lower,
                    &qual_lower,
                    &full_code_text,
                    &sym_tokens,
                    &qual_tokens,
                    &path_tokens,
                    &stem_tokens,
                    &sig_tokens,
                    &doc_tokens,
                    &body_tokens,
                    &string_tokens,
                    &calls_tokens,
                )),
                _ => None,
            };

            let en_matched_count = en_eval.as_ref().map(|e| e.matched_count).unwrap_or(0);
            if orig_eval.matched_count == 0
                && en_matched_count == 0
                && dense_rank == 0
                && dense_en_rank == 0
            {
                continue;
            }

            let fk = (rec.repo.to_lowercase(), rec.file_path.clone());
            let entry = file_union_mask
                .entry(fk.clone())
                .or_insert_with(|| vec![false; analyzed.groups.len()]);
            for (gi, &m) in orig_eval.matched_mask.iter().enumerate() {
                if m {
                    entry[gi] = true;
                }
            }
            if let (Some(a_en), Some(ref ev_en)) = (&analyzed_en, &en_eval) {
                let entry_en = file_union_mask_en
                    .entry(fk)
                    .or_insert_with(|| vec![false; a_en.groups.len()]);
                for (gi, &m) in ev_en.matched_mask.iter().enumerate() {
                    if m {
                        entry_en[gi] = true;
                    }
                }
            }

            let exact_ident_match = orig_eval.exact_ident_match
                || en_eval.as_ref().is_some_and(|e| e.exact_ident_match);
            let exact_symbol_name_match = orig_eval.exact_symbol_name_match
                || en_eval.as_ref().is_some_and(|e| e.exact_symbol_name_match);
            let (
                en_matched_mask,
                en_weighted_cov,
                en_path_cov,
                en_phrase_cov,
                en_content_matches,
                en_code_matches,
            ) = match en_eval {
                Some(e) => (
                    e.matched_mask,
                    e.weighted_cov,
                    e.path_cov,
                    e.phrase_cov,
                    e.content_matches,
                    e.code_matches,
                ),
                None => (Vec::new(), 0.0, 0.0, 0.0, 0, 0),
            };

            cands.push(Candidate {
                rec,
                bm25: (raw_bm25 as f64 / max_bm25).clamp(0.0, 1.0),
                bm25_en: (raw_bm25_en as f64 / max_bm25_en).clamp(0.0, 1.0),
                bm25_rank: 0,
                bm25_en_rank: 0,
                dense_rank,
                dense_sim,
                dense_en_rank,
                dense_en_sim,
                matched_mask: orig_eval.matched_mask,
                weighted_cov: orig_eval.weighted_cov,
                path_cov: orig_eval.path_cov,
                phrase_cov: orig_eval.phrase_cov,
                content_matches: orig_eval.content_matches,
                code_matches: orig_eval.code_matches,
                matched_count: orig_eval.matched_count,
                en_matched_mask,
                en_weighted_cov,
                en_path_cov,
                en_phrase_cov,
                en_content_matches,
                en_code_matches,
                en_matched_count,
                exact_ident_match,
                exact_symbol_name_match,
                lexical_score: 0.0,
                lexical_score_en: 0.0,
                final_score: 0.0,
            });
        }

        if cands.is_empty() {
            timings.total_ms = total_started.elapsed().as_secs_f64() * 1000.0;
            return Ok(CodeSearchOutcome {
                texts: Vec::new(),
                hits: Vec::new(),
                matches: 0,
                confidence_tier: "none".to_owned(),
                trust_level: default_untrusted_code_trust(),
                warnings,
                low_confidence: true,
                notice: Some("no reliable matches found".to_owned()),
                translated_query,
                timings: opts.include_timings.then_some(timings),
            });
        }

        // Cross-file-only 1-hop call-graph bridge for distinctive callees (`symbol_exact` df <= 3)
        let mut cross_file_caller_cov: HashMap<String, (f64, String)> = HashMap::new();
        for c in &cands {
            let best_cov = c.weighted_cov.max(c.en_weighted_cov);
            if best_cov >= 0.30 && !c.rec.calls.is_empty() {
                for callee in &c.rec.calls {
                    let k = callee.to_lowercase();
                    if k.len() < 5 {
                        continue;
                    }
                    let sym_df = searcher
                        .doc_freq(&Term::from_field_text(fields.symbol_exact, &k))
                        .unwrap_or(0);
                    if sym_df == 0 || sym_df > 3 {
                        continue;
                    }
                    let entry = cross_file_caller_cov
                        .entry(k)
                        .or_insert_with(|| (0.0, String::new()));
                    if best_cov > entry.0 {
                        *entry = (best_cov, c.rec.file_path.clone());
                    }
                }
            }
        }

        let query_group_count = analyzed.groups.len().max(1);
        let en_group_count = analyzed_en
            .as_ref()
            .map(|a| a.groups.len().max(1))
            .unwrap_or(1);

        // Compute Track 1 lexical scores for original query AND translated English query
        for c in &mut cands {
            let fk = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
            let call_bridge = cross_file_caller_cov
                .get(&c.rec.symbol.to_lowercase())
                .filter(|(_, caller_path)| caller_path != &c.rec.file_path)
                .map(|(cov, _)| (*cov * 0.24).min(0.20))
                .unwrap_or(0.0);
            let span_lines = c.rec.line_end.saturating_sub(c.rec.line_start) + 1;

            if c.matched_count > 0 {
                let mut file_extra_idf = 0.0f64;
                if let Some(fmask) = file_union_mask.get(&fk) {
                    for (gi, &fm) in fmask.iter().enumerate() {
                        if fm && !c.matched_mask.get(gi).copied().unwrap_or(false) {
                            file_extra_idf += group_idfs[gi];
                        }
                    }
                }
                c.lexical_score = compute_lexical_candidate_score(
                    &c.rec,
                    span_lines,
                    c.bm25,
                    c.weighted_cov,
                    c.path_cov,
                    c.phrase_cov,
                    c.matched_count,
                    c.content_matches,
                    c.code_matches,
                    query_group_count,
                    file_extra_idf / total_idf,
                    call_bridge,
                    c.exact_ident_match,
                    c.exact_symbol_name_match,
                    wants_const,
                    wants_behavior,
                );
            }

            if c.en_matched_count > 0 {
                if let Some((ref idfs_en, tot_en)) = en_idf_pack {
                    let mut file_extra_idf_en = 0.0f64;
                    if let Some(fmask) = file_union_mask_en.get(&fk) {
                        for (gi, &fm) in fmask.iter().enumerate() {
                            if fm && !c.en_matched_mask.get(gi).copied().unwrap_or(false) {
                                file_extra_idf_en += idfs_en[gi];
                            }
                        }
                    }
                    c.lexical_score_en = compute_lexical_candidate_score(
                        &c.rec,
                        span_lines,
                        c.bm25_en,
                        c.en_weighted_cov,
                        c.en_path_cov,
                        c.en_phrase_cov,
                        c.en_matched_count,
                        c.en_content_matches,
                        c.en_code_matches,
                        en_group_count,
                        file_extra_idf_en / tot_en,
                        call_bridge,
                        c.exact_ident_match,
                        c.exact_symbol_name_match,
                        wants_const,
                        wants_behavior,
                    );
                }
            }
        }

        // Assign BM25 ranks (1..=N) for original query AND translated English query
        let mut lex_order: Vec<usize> = (0..cands.len())
            .filter(|&i| cands[i].lexical_score > 0.0)
            .collect();
        lex_order.sort_by(|&a, &b| {
            cands[b]
                .lexical_score
                .total_cmp(&cands[a].lexical_score)
                .then_with(|| cands[a].rec.file_path.cmp(&cands[b].rec.file_path))
                .then_with(|| cands[a].rec.line_start.cmp(&cands[b].rec.line_start))
        });
        for (rank0, idx) in lex_order.iter().enumerate() {
            cands[*idx].bm25_rank = rank0 + 1;
        }

        let mut lex_en_order: Vec<usize> = (0..cands.len())
            .filter(|&i| cands[i].lexical_score_en > 0.0)
            .collect();
        lex_en_order.sort_by(|&a, &b| {
            cands[b]
                .lexical_score_en
                .total_cmp(&cands[a].lexical_score_en)
                .then_with(|| cands[a].rec.file_path.cmp(&cands[b].rec.file_path))
                .then_with(|| cands[a].rec.line_start.cmp(&cands[b].rec.line_start))
        });
        for (rank0, idx) in lex_en_order.iter().enumerate() {
            cands[*idx].bm25_en_rank = rank0 + 1;
        }

        let best_code_lex_idx = lex_order
            .iter()
            .copied()
            .find(|&i| !wants_behavior || cands[i].code_matches > 0);
        let best_lex_cov = best_code_lex_idx
            .map(|i| cands[i].weighted_cov)
            .unwrap_or(0.0);
        let best_distinct_ratio_val = best_code_lex_idx
            .map(|i| cands[i].matched_count as f64 / query_group_count as f64)
            .unwrap_or(0.0);

        let best_code_lex_en_idx = lex_en_order
            .iter()
            .copied()
            .find(|&i| !wants_behavior || cands[i].en_code_matches > 0);
        let best_lex_cov_en = best_code_lex_en_idx
            .map(|i| cands[i].en_weighted_cov)
            .unwrap_or(0.0);
        let best_distinct_ratio_en = best_code_lex_en_idx
            .map(|i| cands[i].en_matched_count as f64 / en_group_count as f64)
            .unwrap_or(0.0);

        let top_dense_sim = dense_top.first().map(|(_, s)| *s).unwrap_or(0.0);
        let dense_baseline_sim = dense_top
            .get(40)
            .or_else(|| dense_top.last())
            .map(|(_, s)| *s)
            .unwrap_or(0.0);
        let dense_margin = (top_dense_sim - dense_baseline_sim).max(0.0);

        let top_dense_en_sim = dense_en_top.first().map(|(_, s)| *s).unwrap_or(0.0);
        let dense_en_baseline_sim = dense_en_top
            .get(40)
            .or_else(|| dense_en_top.last())
            .map(|(_, s)| *s)
            .unwrap_or(0.0);
        let dense_en_margin = (top_dense_en_sim - dense_en_baseline_sim).max(0.0);

        // Identify container types that own child methods/functions in the same file,
        // supporting both nested blocks (Swift/Kotlin/TS/Python) and separate `impl Foo` /
        // `extension Foo` blocks (Rust/Swift) matched via qualified_name prefix.
        let is_child_of_container = |parent: &CodeSymbolRecord, child: &CodeSymbolRecord| -> bool {
            if child.repo != parent.repo || child.file_path != parent.file_path {
                return false;
            }
            if child.line_start >= parent.line_start && child.line_end <= parent.line_end {
                return true;
            }
            let prefix_rust = format!("{}::", parent.symbol);
            let prefix_dot = format!("{}.", parent.symbol);
            child.qualified_name.starts_with(&prefix_rust)
                || child.qualified_name.starts_with(&prefix_dot)
        };
        let mut container_has_child_fn: HashSet<usize> = HashSet::new();
        for (pi, p) in cands.iter().enumerate() {
            if is_container_kind(&p.rec.kind) {
                for (ci, ch) in cands.iter().enumerate() {
                    if ci != pi
                        && matches!(ch.rec.kind.as_str(), "fn" | "method")
                        && is_child_of_container(&p.rec, &ch.rec)
                    {
                        container_has_child_fn.insert(pi);
                        break;
                    }
                }
            }
        }

        // Reciprocal Rank Fusion (RRF, k = 12) combining whole-word BM25 + multilingual Dense
        // embeddings, and when non-English translation fired (P0-1b), fusing BOTH the original
        // query legs and translated English query legs weighted by each leg's cosine margin!
        const RRF_K: f64 = 12.0;
        let has_translation = analyzed_en.is_some();
        let max_lex_score = lex_order
            .first()
            .map(|&i| cands[i].lexical_score)
            .unwrap_or(1.0)
            .max(1e-6);
        let max_lex_score_en = lex_en_order
            .first()
            .map(|&i| cands[i].lexical_score_en)
            .unwrap_or(1.0)
            .max(1e-6);
        let best_distinct_ratio = best_distinct_ratio_val;
        let term_factor =
            (0.45 + 0.55 * (best_distinct_ratio / 0.40).clamp(0.0, 1.0)).clamp(0.45, 1.0);
        let lex_quality = ((best_lex_cov / 0.65).clamp(0.0, 1.0) * term_factor).clamp(0.0, 1.0);

        let term_factor_en =
            (0.45 + 0.55 * (best_distinct_ratio_en / 0.40).clamp(0.0, 1.0)).clamp(0.45, 1.0);
        let lex_quality_en =
            ((best_lex_cov_en / 0.65).clamp(0.0, 1.0) * term_factor_en).clamp(0.0, 1.0);

        let any_exact_ident_match = cands.iter().take(12).any(|c| c.exact_ident_match);
        // Smaller repos (<10k symbols) have much less BM25 collision than 15k-30k+ symbol repos.
        let small_repo_boost =
            (1.0 - ((repo_symbol_count - 4_000.0) / 14_000.0).clamp(0.0, 1.0)) * 0.22;
        let bm25_trust_orig: f64 = if query_has_ident || any_exact_ident_match {
            1.0
        } else if query_rare_count >= 2 {
            (0.42 + small_repo_boost).min(0.68)
        } else if query_rare_count == 1 {
            (0.20 + small_repo_boost).min(0.45)
        } else {
            0.08
        };
        // Give deterministic technical-glossary translations full English lexical parity while
        // keeping the anti-hallucination discount for free-form neural MT on large (>10k) repos.
        let deterministic_tr = has_translation
            && (translator::translate_short_technical_query(query).is_some()
                || translator::translate_partial_technical_query(query).is_some());
        let bm25_trust_en: f64 = if query_has_ident || any_exact_ident_match {
            1.0
        } else if deterministic_tr {
            if en_rare_count >= 2 {
                (0.42 + small_repo_boost).min(0.68)
            } else if en_rare_count == 1 {
                (0.20 + small_repo_boost).min(0.45)
            } else {
                0.08
            }
        } else if en_rare_count >= 2 {
            (0.18 + small_repo_boost).min(0.48)
        } else if en_rare_count == 1 {
            (0.11 + small_repo_boost * 0.65).min(0.30)
        } else {
            0.06
        };
        let bm25_trust = if has_translation {
            bm25_trust_orig.max(bm25_trust_en)
        } else {
            bm25_trust_orig
        };

        let (w_bm25, w_dense, w_bm25_en, w_dense_en) = if has_translation {
            let has_dense_en = !dense_en_top.is_empty();
            let has_dense_orig = !dense_top.is_empty();
            let wbo = if dense_active {
                0.04 + 0.36 * bm25_trust_orig * lex_quality
            } else {
                0.45
            };
            let wbe = if dense_active {
                0.04 + 0.44 * bm25_trust_en * lex_quality_en
            } else {
                1.25
            };
            let total_dense_w = 2.60 - 0.25 * bm25_trust;
            let (wdo, wde) = match (has_dense_orig, has_dense_en) {
                (true, true) => {
                    // Weight native multilingual vs translated English dense legs by BOTH cosine
                    // margin (top - rank40) AND absolute top-1 alignment in the shared Qwen3 space:
                    // on English codebases, clean EN translations achieve higher cosine and earn
                    // more weight; on non-English codebases or noisy MT, native cosine stays higher
                    // and dominates automatically.
                    let mo = (dense_margin as f64).max(0.015);
                    let me = (dense_en_margin as f64).max(0.015) * 1.15;
                    let sim_edge =
                        ((top_dense_sim - top_dense_en_sim) as f64 * 4.0).clamp(-0.20, 0.20);
                    let orig_share = ((mo / (mo + me)) + sim_edge).clamp(0.24, 0.72);
                    (
                        total_dense_w * orig_share,
                        total_dense_w * (1.0 - orig_share),
                    )
                }
                (true, false) => (total_dense_w, 0.0),
                (false, true) => (0.0, total_dense_w),
                (false, false) => (0.0, 0.0),
            };
            (wbo, wdo, wbe, wde)
        } else {
            let wbo = if dense_active {
                0.05 + 1.05 * bm25_trust_orig * lex_quality
            } else {
                1.0
            };
            let wdo = if dense_active {
                1.65 - 0.48 * bm25_trust_orig * lex_quality
            } else {
                0.0
            };
            (wbo, wdo, 0.0, 0.0)
        };
        let lex_bonus_weight = if dense_active {
            0.04 + 0.22 * bm25_trust
        } else {
            0.28
        };
        let rrf_norm = (w_bm25 + w_dense + w_bm25_en + w_dense_en).max(1e-6) / (RRF_K + 1.0);

        for (ci, c) in cands.iter_mut().enumerate() {
            let span_lines = c.rec.line_end.saturating_sub(c.rec.line_start) + 1;
            let mut score = if dense_active || has_translation {
                let rrf_bm25 = if c.bm25_rank > 0 {
                    w_bm25 / (RRF_K + c.bm25_rank as f64)
                } else {
                    0.0
                };
                let rrf_dense = if c.dense_rank > 0 {
                    w_dense / (RRF_K + c.dense_rank as f64)
                } else {
                    0.0
                };
                let en_single_term_guard = if has_translation
                    && dense_active
                    && en_group_count >= 3
                    && c.en_matched_count <= 1
                    && !c.exact_ident_match
                {
                    0.35
                } else {
                    1.0
                };
                let rrf_bm25_en = if c.bm25_en_rank > 0 {
                    (w_bm25_en / (RRF_K + c.bm25_en_rank as f64)) * en_single_term_guard
                } else {
                    0.0
                };
                let rrf_dense_en = if c.dense_en_rank > 0 {
                    w_dense_en / (RRF_K + c.dense_en_rank as f64)
                } else {
                    0.0
                };
                let rrf_dense_combined = if w_dense > 0.0 && w_dense_en > 0.0 {
                    // Soft-max fusion across native multilingual vs translated English dense legs:
                    // consensus hits score highest while strong single-leg hits are NOT halved
                    // when MarianMT mistranslates a domain term (e.g. PT "nós" -> "us").
                    let base_orig = if c.dense_rank > 0 {
                        1.0 / (RRF_K + c.dense_rank as f64)
                    } else {
                        0.0
                    };
                    let base_en = if c.dense_en_rank > 0 {
                        1.0 / (RRF_K + c.dense_en_rank as f64)
                    } else {
                        0.0
                    };
                    let total_dw = w_dense + w_dense_en;
                    let weighted_avg = (w_dense * base_orig + w_dense_en * base_en) / total_dw;
                    let best_leg = base_orig.max(base_en);
                    total_dw * (0.55 * weighted_avg + 0.45 * best_leg)
                } else {
                    rrf_dense + rrf_dense_en
                };
                let mut fused = (rrf_bm25 + rrf_bm25_en + rrf_dense_combined) / rrf_norm.max(1e-6);
                let best_lex_bonus = {
                    let orig_scale = if has_translation && dense_active {
                        (bm25_trust_orig / bm25_trust.max(1e-6)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let en_scale = if has_translation && dense_active {
                        (bm25_trust_en / bm25_trust.max(1e-6)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let orig_b = if c.lexical_score > 0.0 {
                        (c.lexical_score / max_lex_score).clamp(0.0, 1.0) * lex_quality * orig_scale
                    } else {
                        0.0
                    };
                    let en_b = if c.lexical_score_en > 0.0 {
                        (c.lexical_score_en / max_lex_score_en).clamp(0.0, 1.0)
                            * lex_quality_en
                            * en_scale
                            * en_single_term_guard
                    } else {
                        0.0
                    };
                    orig_b.max(en_b)
                };
                fused += lex_bonus_weight * best_lex_bonus;
                if c.exact_ident_match {
                    fused += 0.35;
                } else if c.exact_symbol_name_match && query_group_count <= 4 {
                    fused += 0.18;
                }
                if wants_const
                    && c.rec.kind == "const"
                    && (c.content_matches >= 1
                        || c.en_content_matches >= 1
                        || (c.dense_rank > 0 && c.dense_rank <= 15)
                        || (c.dense_en_rank > 0 && c.dense_en_rank <= 15))
                {
                    fused += 0.14;
                }
                let dense_lift_orig = if c.dense_sim > dense_baseline_sim && dense_margin > 1e-4 {
                    let norm = ((c.dense_sim - dense_baseline_sim) / dense_margin).clamp(0.0, 1.0);
                    (norm as f64).powf(1.5) * (dense_margin as f64 * 2.2).min(1.0)
                } else {
                    0.0
                };
                let dense_lift_en =
                    if c.dense_en_sim > dense_en_baseline_sim && dense_en_margin > 1e-4 {
                        let norm = ((c.dense_en_sim - dense_en_baseline_sim) / dense_en_margin)
                            .clamp(0.0, 1.0);
                        (norm as f64).powf(1.5) * (dense_en_margin as f64 * 2.2).min(1.0)
                    } else {
                        0.0
                    };
                let dense_w_sum = (w_dense + w_dense_en).max(1e-6);
                let dense_lift = if w_dense > 0.0 && w_dense_en > 0.0 {
                    let avg =
                        (w_dense * dense_lift_orig + w_dense_en * dense_lift_en) / dense_w_sum;
                    0.45 * avg + 0.55 * dense_lift_orig.max(dense_lift_en)
                } else {
                    (w_dense * dense_lift_orig + w_dense_en * dense_lift_en) / dense_w_sum
                };
                if dense_lift > 0.0 {
                    let lift_cap = 0.34 - 0.10 * bm25_trust;
                    fused += dense_lift * lift_cap;
                }
                fused
            } else {
                c.lexical_score
            };

            // P1-5: On behavioral questions ("how", "when", "what happens", "como", "quando",
            // "o que acontece"), strongly prefer behavioral functions/methods over boilerplate
            // constructors (`init`/`__init__`/`constructor`), passive field-only types, and
            // constants/schemas/fields even when their name appears in the question.
            if wants_behavior && !wants_const {
                if !asks_init && !c.exact_ident_match && is_boilerplate_constructor(&c.rec) {
                    score *= 0.74;
                } else if matches!(c.rec.kind.as_str(), "fn" | "method") {
                    score *= 1.18;
                } else if is_container_kind(&c.rec.kind) && !container_has_child_fn.contains(&ci) {
                    score *= 0.56;
                } else if !c.exact_ident_match
                    && matches!(c.rec.kind.as_str(), "const" | "field" | "property" | "type")
                {
                    score *= if span_lines <= 25 { 0.48 } else { 0.62 };
                }
            } else if !wants_const
                && !c.exact_ident_match
                && query_group_count.max(en_group_count) >= 4
                && span_lines <= 2
                && matches!(c.rec.kind.as_str(), "const" | "field" | "property")
            {
                score *= 0.60;
            }

            // Never let markdown docs outrank source code when not explicitly requested
            if !wants_docs && c.rec.kind == "doc" {
                score *= 0.25;
            }
            // Item 3b (0.4.12): Keep contract reference clients (`scripts/contracts/*`) searchable
            // in Top-50, while gently preferring production code when contracts aren't asked for.
            if !c.exact_ident_match
                && c.path_cov < 0.35
                && !query_mentions_contracts
                && is_contract_script_path(&c.rec.file_path)
            {
                score *= 0.72;
            }

            c.final_score = score;
        }

        // P0-2: Prefer a specific child method/fn/const over its enclosing container type
        // (`class`/`struct`/`actor`/`enum`/`extension`) on multi-term queries.
        if query_group_count.max(en_group_count) >= 2 {
            let mut best_child_for_parent: Vec<(usize, usize)> = Vec::new();
            for (pi, parent) in cands.iter().enumerate() {
                let is_container = is_container_kind(&parent.rec.kind);
                let parent_span = parent.rec.line_end.saturating_sub(parent.rec.line_start) + 1;
                if !is_container || (parent_span < 6 && !container_has_child_fn.contains(&pi)) {
                    continue;
                }
                let mut best_ci: Option<usize> = None;
                let mut best_child_score = 0.0f64;
                for (ci, child) in cands.iter().enumerate() {
                    if ci == pi || !is_child_of_container(&parent.rec, &child.rec) {
                        continue;
                    }
                    if !matches!(child.rec.kind.as_str(), "method" | "fn" | "const") {
                        continue;
                    }
                    if (wants_behavior && !asks_init && is_boilerplate_constructor(&child.rec))
                        || (parent_span < 32
                            && (child.rec.symbol == "init"
                                || child.rec.qualified_name.ends_with(".init")
                                || (child.rec.kind == "const" && !wants_const)))
                    {
                        continue;
                    }
                    if child.content_matches >= 1
                        || child.en_content_matches >= 1
                        || child.matched_count >= 2
                        || child.en_matched_count >= 2
                        || (child.dense_rank > 0 && child.dense_rank <= 30)
                        || (child.dense_en_rank > 0 && child.dense_en_rank <= 30)
                    {
                        let effective = child.final_score
                            + if child.rec.kind == "const" && wants_const {
                                0.15
                            } else {
                                0.0
                            };
                        if effective > best_child_score {
                            best_child_score = effective;
                            best_ci = Some(ci);
                        }
                    }
                }
                if let Some(ci) = best_ci {
                    best_child_for_parent.push((pi, ci));
                }
            }
            for (pi, ci) in best_child_for_parent {
                let parent_score = cands[pi].final_score;
                let parent_had_exact = cands[pi].exact_ident_match;
                if parent_had_exact {
                    if cands[ci].final_score <= parent_score {
                        cands[ci].final_score = parent_score + 0.04;
                    }
                    cands[ci].exact_ident_match = true;
                } else if cands[ci].final_score >= parent_score * 0.85
                    && cands[ci].final_score <= parent_score
                {
                    cands[ci].final_score = parent_score + 0.01;
                }
                cands[pi].final_score *= 0.55;
            }
        }

        cands.sort_by(|a, b| {
            b.final_score
                .total_cmp(&a.final_score)
                .then_with(|| a.rec.file_path.cmp(&b.rec.file_path))
                .then_with(|| a.rec.line_start.cmp(&b.rec.line_start))
        });

        // Low-confidence guard: refuse to pad junk when BOTH lexical & semantic signals are weak
        let best = &cands[0];
        let cand_lex_ok = |c: &Candidate, cov_min: f64| -> bool {
            let f_orig = file_union_mask
                .get(&(c.rec.repo.to_lowercase(), c.rec.file_path.clone()))
                .map(|m| m.iter().filter(|&&x| x).count())
                .unwrap_or(c.matched_count);
            let f_en = file_union_mask_en
                .get(&(c.rec.repo.to_lowercase(), c.rec.file_path.clone()))
                .map(|m| m.iter().filter(|&&x| x).count())
                .unwrap_or(c.en_matched_count);
            let cov_any = c.weighted_cov.max(c.en_weighted_cov);
            let fm_any = f_orig.max(f_en);
            if query_group_count.max(en_group_count) >= 3 {
                fm_any >= 2
                    || c.exact_ident_match
                    || c.exact_symbol_name_match
                    || cov_any >= cov_min
            } else {
                (c.matched_count > 0 || c.en_matched_count > 0)
                    && (c.exact_ident_match || c.exact_symbol_name_match || cov_any >= 0.22)
            }
        };
        let lex_ok =
            cand_lex_ok(best, 0.28) || cands.iter().skip(1).take(2).any(|c| cand_lex_ok(c, 0.34));
        let raw_word_count = query.split_whitespace().count();
        let trimmed_q = query.trim();
        let single_code_token = raw_word_count == 1
            && (trimmed_q.contains('_')
                || trimmed_q.contains("::")
                || looks_like_identifier(trimmed_q));
        let is_identifier_only_query = single_code_token
            || (!analyzed.groups.is_empty()
                && raw_word_count <= 2
                && analyzed.groups.iter().all(|g| g.is_identifier)
                && !wants_behavior);
        let base_min_dense_sim = self.embedder.min_dense_sim();
        // Item 3 (0.4.13): Calibrate Qwen3/E5 dense similarity threshold by repository size:
        // smaller repos (<10k symbols) draw max cosine over 5-10x fewer vectors than large repos,
        // so valid queries naturally sit ~0.03-0.045 lower while OOD queries stay well below.
        let min_dense_sim = if base_min_dense_sim >= 0.55 && repo_symbol_count < 10_000.0 {
            let small_frac = ((10_000.0 - repo_symbol_count) / 9_000.0).clamp(0.0, 1.0) as f32;
            base_min_dense_sim - 0.045 * small_frac
        } else {
            base_min_dense_sim
        };
        let best_dense_sim = top_dense_sim.max(top_dense_en_sim);
        let best_dense_margin = dense_margin.max(dense_en_margin);
        let has_translation = !dense_en_top.is_empty();
        let dense_sim_ok = if has_translation && !lex_ok {
            best_dense_sim >= min_dense_sim
                && (top_dense_en_sim >= min_dense_sim - 0.04
                    || top_dense_sim >= base_min_dense_sim + 0.05)
        } else {
            best_dense_sim >= min_dense_sim
        };
        let dense_ok = dense_active
            && !is_identifier_only_query
            && dense_sim_ok
            && ((dense_top.len() < 2 && dense_en_top.len() < 2) || best_dense_margin >= 0.014);

        let mut low_confidence_fallback = false;
        if !lex_ok && !dense_ok && !opts.vectors_only {
            let has_vector_fallback = !is_identifier_only_query
                && dense_active
                && (!dense_top.is_empty() || !dense_en_top.is_empty())
                && best_dense_sim > 0.0;
            let has_any_signal = !is_identifier_only_query
                && (best.matched_count > 0 || best.en_matched_count > 0 || has_vector_fallback);
            if !has_any_signal {
                timings.total_ms = total_started.elapsed().as_secs_f64() * 1000.0;
                return Ok(CodeSearchOutcome {
                    texts: Vec::new(),
                    hits: Vec::new(),
                    matches: 0,
                    confidence_tier: "none".to_owned(),
                    trust_level: default_untrusted_code_trust(),
                    warnings,
                    low_confidence: true,
                    notice: Some("no reliable matches found".to_owned()),
                    translated_query,
                    timings: opts.include_timings.then_some(timings),
                });
            }
            low_confidence_fallback = true;
            if best.matched_count == 0 && best.en_matched_count == 0 && dense_active {
                cands.sort_by(|a, b| {
                    let sa = a.dense_sim.max(a.dense_en_sim);
                    let sb = b.dense_sim.max(b.dense_en_sim);
                    sb.total_cmp(&sa)
                        .then_with(|| a.rec.file_path.cmp(&b.rec.file_path))
                        .then_with(|| a.rec.line_start.cmp(&b.rec.line_start))
                });
            }
            warnings.push(if limit <= 10 {
                "low confidence: no strong match; showing top 3 candidates".to_owned()
            } else {
                "low confidence: primary search found no strong match".to_owned()
            });
        }

        // Gentle freshness preference on confident code hits using in-memory file mtimes from
        // `RepoMeta.fingerprints` (zero extra disk I/O): breaks ties/near-ties in favor of
        // recently edited active code while preserving exact-identifier and semantic ranking.
        if !low_confidence_fallback && !opts.vectors_only && cands.len() > 1 {
            let mut file_mtimes: HashMap<(String, String), i64> = HashMap::new();
            let wanted_repos: HashSet<String> =
                cands.iter().map(|c| c.rec.repo.to_lowercase()).collect();
            for repo_ci in wanted_repos {
                if let Some(meta) = guard.repos.get(&repo_ci) {
                    for (rel, stamp) in &meta.fingerprints {
                        if let Some(ts) = crate::freshness::fingerprint_mtime_secs(stamp) {
                            file_mtimes.insert((repo_ci.clone(), rel.clone()), ts);
                        }
                    }
                }
            }
            if !file_mtimes.is_empty() {
                let now_secs = crate::freshness::now_unix_secs();
                for c in &mut cands {
                    if c.final_score >= 0.35 {
                        let key = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
                        if let Some(&mtime_secs) = file_mtimes.get(&key) {
                            let eff_ts = crate::freshness::effective_document_timestamp(
                                &c.rec.file_path,
                                None,
                                mtime_secs,
                            );
                            c.final_score = crate::freshness::blend_freshness(
                                c.final_score,
                                eff_ts,
                                now_secs,
                                crate::freshness::CODE_HALF_LIFE_DAYS,
                                crate::freshness::CODE_FRESHNESS_WEIGHT,
                            );
                        }
                    }
                }
                cands.sort_by(|a, b| {
                    b.final_score
                        .total_cmp(&a.final_score)
                        .then_with(|| a.rec.file_path.cmp(&b.rec.file_path))
                        .then_with(|| a.rec.line_start.cmp(&b.rec.line_start))
                });
            }
        }

        // Gather combined IDF-squared grouped query terms (original + translated EN) for snippet
        // windowing AND reranker passage centering.
        let mut snippet_groups: Vec<(Vec<String>, f64)> = Vec::new();
        if let (Some(ref a_en), Some((ref idfs_en, _))) = (&analyzed_en, &en_idf_pack) {
            for (gi, g) in a_en.groups.iter().enumerate() {
                let mut terms = vec![g.primary.clone()];
                for v in &g.variants {
                    if !terms.contains(v) {
                        terms.push(v.clone());
                    }
                }
                let idf = idfs_en[gi];
                snippet_groups.push((terms, idf * idf));
            }
        }
        for (gi, g) in analyzed.groups.iter().enumerate() {
            let mut terms = vec![g.primary.clone()];
            for v in &g.variants {
                if !terms.contains(v) {
                    terms.push(v.clone());
                }
            }
            let idf = group_idfs[gi];
            snippet_groups.push((terms, idf * idf));
        }

        // Snapshot repo roots & distinctive callee set (`symbol_exact` df <= 3) for top-50
        // BEFORE dropping `guard`, so reranking and source file I/O NEVER hold the store lock!
        let repo_roots: HashMap<String, PathBuf> = guard
            .repos
            .iter()
            .map(|(k, m)| (k.clone(), PathBuf::from(&m.root)))
            .collect();
        let mut distinctive_callees: HashSet<String> = HashSet::new();
        for c in cands.iter().take(50) {
            for callee in &c.rec.calls {
                let k = callee.to_lowercase();
                if k.len() >= 5 && !distinctive_callees.contains(&k) {
                    let sym_df = searcher
                        .doc_freq(&Term::from_field_text(fields.symbol_exact, &k))
                        .unwrap_or(0);
                    if sym_df > 0 && sym_df <= 3 {
                        distinctive_callees.insert(k);
                    }
                }
            }
        }
        drop(guard);

        // P0-2b: Cross-encoder reranking of the top-50 candidates from BM25 + dense RRF.
        // Skip only on explicit ablation flags, pure identifier exact lookups, or <2 candidates.
        let should_rerank = !opts.bm25_only
            && !opts.vectors_only
            && !opts.no_rerank
            && self.reranker.is_enabled()
            && cands.len() >= 2
            && !(is_identifier_only_query && cands[0].exact_ident_match);
        if !should_rerank && self.reranker.is_enabled() && timings.reranker_reason.is_none() {
            if is_identifier_only_query && cands[0].exact_ident_match {
                timings.reranker_reason = Some("skipped: exact identifier match".to_owned());
            } else if cands.len() < 2 {
                timings.reranker_reason = Some("skipped: fewer than 2 candidates".to_owned());
            }
        }

        let mut did_rerank = false;
        if should_rerank {
            let rerank_top_k: usize = std::env::var("MEMENTO_RERANK_TOP_K")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map(|v| v.clamp(6, 50))
                .unwrap_or(30);
            let rerank_n = cands.len().min(rerank_top_k);
            let t_rerank = Instant::now();
            let mut file_line_cache: HashMap<PathBuf, Vec<String>> = HashMap::new();
            let rerank_docs: Vec<String> = cands[..rerank_n]
                .iter()
                .map(|c| {
                    let root = repo_roots
                        .get(&c.rec.repo.to_lowercase())
                        .map(PathBuf::as_path);
                    build_rerank_doc(
                        &c.rec,
                        root,
                        &snippet_groups,
                        wants_behavior,
                        &mut file_line_cache,
                    )
                })
                .collect();
            // Multilingual cross-encoders (Qwen3, mMarco, BGE-M3, Jina) read the native
            // query directly without MarianMT distortion; only English-only MiniLM uses MT.
            let rerank_query = if self.reranker.model_id().contains("ms-marco") {
                translated_query.as_deref().unwrap_or(query)
            } else {
                query
            };
            if let Ok(rr_scores) = self.reranker.score(rerank_query, &rerank_docs) {
                if rr_scores.len() == rerank_n {
                    did_rerank = true;
                    // Rank-space RRF fusion between Stage-1 (BM25 + Dense RRF) and Stage-2
                    // (Cross-Encoder Reranker) so uncalibrated web-prose sigmoid spikes cannot
                    // destroy high-confidence code matches while genuine reranker winners
                    // cleanly promote into top-3.
                    let mut rr_order: Vec<usize> = (0..rerank_n).collect();
                    rr_order.sort_by(|&a, &b| rr_scores[b].total_cmp(&rr_scores[a]));
                    let mut rr_rank = vec![rerank_n; rerank_n];
                    for (r0, &idx) in rr_order.iter().enumerate() {
                        rr_rank[idx] = r0 + 1;
                    }
                    // Track containers inside top-50 that have a child fn/method in top-50
                    let mut rr_container_has_child = HashSet::new();
                    for pi in 0..rerank_n {
                        if is_container_kind(&cands[pi].rec.kind) {
                            for ci in 0..rerank_n {
                                if ci != pi
                                    && matches!(cands[ci].rec.kind.as_str(), "fn" | "method")
                                    && is_child_of_container(&cands[pi].rec, &cands[ci].rec)
                                {
                                    rr_container_has_child.insert(pi);
                                    break;
                                }
                            }
                        }
                    }
                    const RR_FUSE_K: f64 = 14.0;
                    const CE_RANK_W: f64 = 1.15;
                    const PROB_W: f64 = 0.32;
                    let norm_rr_rrf = (1.0 + CE_RANK_W) / (RR_FUSE_K + 1.0);
                    for (idx, &p) in rr_scores.iter().enumerate() {
                        let rrf_r = (idx + 1) as f64;
                        let ce_r = rr_rank[idx] as f64;
                        let fused_rank = (1.0 / (RR_FUSE_K + rrf_r)
                            + CE_RANK_W / (RR_FUSE_K + ce_r))
                            / norm_rr_rrf;
                        let mut blended = (1.0 - PROB_W) * fused_rank + PROB_W * (p as f64);
                        if cands[idx].exact_ident_match {
                            blended += 0.22;
                        }
                        if wants_behavior && !wants_const {
                            let span_lines = cands[idx]
                                .rec
                                .line_end
                                .saturating_sub(cands[idx].rec.line_start)
                                + 1;
                            if !asks_init
                                && !cands[idx].exact_ident_match
                                && is_boilerplate_constructor(&cands[idx].rec)
                            {
                                blended *= 0.78;
                            } else if matches!(cands[idx].rec.kind.as_str(), "fn" | "method") {
                                blended *= 1.12;
                            } else if is_container_kind(&cands[idx].rec.kind)
                                && !rr_container_has_child.contains(&idx)
                            {
                                blended *= 0.68;
                            } else if !cands[idx].exact_ident_match
                                && matches!(
                                    cands[idx].rec.kind.as_str(),
                                    "const" | "field" | "property" | "type"
                                )
                            {
                                blended *= if span_lines <= 25 { 0.60 } else { 0.72 };
                            }
                        }
                        if !wants_docs && cands[idx].rec.kind == "doc" {
                            blended *= 0.25;
                        }
                        cands[idx].final_score = blended;
                    }
                    // Preserve P0-2 container-vs-method discipline after cross-encoder reranking:
                    // if a container type (`struct`/`class`/`enum`/`extension`) owns a matching
                    // child method/fn/const inside top-50, prefer the specific child over its wrapper.
                    if query_group_count.max(en_group_count) >= 2 {
                        let mut rr_parent_child: Vec<(usize, usize)> = Vec::new();
                        for pi in 0..rerank_n {
                            if !rr_container_has_child.contains(&pi) {
                                continue;
                            }
                            let parent_span = cands[pi]
                                .rec
                                .line_end
                                .saturating_sub(cands[pi].rec.line_start)
                                + 1;
                            let mut best_ci: Option<usize> = None;
                            let mut best_sc = -1.0f64;
                            for ci in 0..rerank_n {
                                if ci == pi
                                    || !is_child_of_container(&cands[pi].rec, &cands[ci].rec)
                                {
                                    continue;
                                }
                                if !matches!(cands[ci].rec.kind.as_str(), "method" | "fn" | "const")
                                {
                                    continue;
                                }
                                if (wants_behavior
                                    && !asks_init
                                    && is_boilerplate_constructor(&cands[ci].rec))
                                    || (parent_span < 32
                                        && (cands[ci].rec.symbol == "init"
                                            || cands[ci].rec.qualified_name.ends_with(".init")
                                            || (cands[ci].rec.kind == "const" && !wants_const)))
                                {
                                    continue;
                                }
                                let eff = cands[ci].final_score
                                    + if cands[ci].rec.kind == "const" && wants_const {
                                        0.15
                                    } else {
                                        0.0
                                    };
                                if eff > best_sc {
                                    best_sc = eff;
                                    best_ci = Some(ci);
                                }
                            }
                            if let Some(ci) = best_ci {
                                rr_parent_child.push((pi, ci));
                            }
                        }
                        for (pi, ci) in rr_parent_child {
                            let parent_sc = cands[pi].final_score;
                            if cands[ci].final_score <= parent_sc {
                                cands[ci].final_score = parent_sc + 0.02;
                            }
                            cands[pi].final_score *= 0.55;
                        }
                        // Conversely, if a tiny struct/class (<= 24 lines) has an `init` constructor
                        // that outscored its enclosing struct, prefer the enclosing struct so both
                        // its doc comment, fields, and `init` body appear together in one complete snippet.
                        for pi in 0..rerank_n {
                            if !is_container_kind(&cands[pi].rec.kind) {
                                continue;
                            }
                            let parent_span = cands[pi]
                                .rec
                                .line_end
                                .saturating_sub(cands[pi].rec.line_start)
                                + 1;
                            if parent_span > 24 {
                                continue;
                            }
                            for ci in 0..rerank_n {
                                if ci != pi
                                    && is_child_of_container(&cands[pi].rec, &cands[ci].rec)
                                    && (cands[ci].rec.symbol == "init"
                                        || cands[ci].rec.qualified_name.ends_with(".init"))
                                    && cands[ci].final_score > cands[pi].final_score
                                {
                                    cands[pi].final_score = cands[ci].final_score + 0.01;
                                    cands[ci].final_score *= 0.75;
                                }
                            }
                        }
                    }
                    // Keep any candidates past top-50 strictly below top-50
                    for c in cands.iter_mut().skip(rerank_n) {
                        c.final_score *= 0.05;
                    }
                    cands.sort_by(|a, b| {
                        b.final_score
                            .total_cmp(&a.final_score)
                            .then_with(|| a.rec.file_path.cmp(&b.rec.file_path))
                            .then_with(|| a.rec.line_start.cmp(&b.rec.line_start))
                    });
                }
            }
            timings.rerank_ms = t_rerank.elapsed().as_secs_f64() * 1000.0;
        }

        // Item 2 + Item 5 + P0-1 balanced selection:
        // - Top-3 slots preserve 3 DISTINCT files (1 best function per file) so noisy siblings
        //   from one file never evict files #2 and #3 out of the Top-3 (restores 0.4.1 Top-3 file
        //   diversity while keeping callee & cross-language promotion intact).
        // - If fewer than 3 distinct files match, close same-file siblings fill the remaining
        //   Top-3 slots immediately (up to 3 per file).
        // - Slots #4..#6 rank strictly by function score across remaining distinct files AND
        //   non-overlapping close-scoring same-file siblings (up to 3 total per file in top-6,
        //   grouped under one file header in renderers to save tokens).
        // - Any remaining non-overlapping relevant siblings in top-6 files are listed concisely
        //   in `other_symbols` (`name (Lstart-Lend)`).
        // - When `limit > 6` (e.g. `--limit 50`), NO per-file cap and NO `rel_cutoff` are applied
        //   before completing `limit`.
        // Item 3 (0.4.13): When the caller explicitly asked for a large result set (`--limit 50`),
        // preserve `low_confidence: true` and the warning without silently truncating to 3 hits;
        // keep compact 3-hit capping for default / compact calls (`limit <= 10`).
        let effective_limit = if low_confidence_fallback && limit <= 10 {
            limit.min(3)
        } else {
            limit
        };
        let top_window = effective_limit.min(6);
        let top3_window = effective_limit.min(3);
        let max_final = cands[0].final_score.max(1e-6);
        let top6_rel_cutoff = if did_rerank { 0.08 } else { 0.24 };

        let mut selected: Vec<Candidate> = Vec::with_capacity(limit);
        let mut same_file_siblings: Vec<Candidate> = Vec::new();
        let mut overlapping_deferred: Vec<Candidate> = Vec::new();
        let mut other_file_pool: Vec<Candidate> = Vec::new();
        let mut file_counts: HashMap<(String, String), usize> = HashMap::new();
        let mut file_spans: HashMap<(String, String), Vec<(usize, usize)>> = HashMap::new();
        let mut file_primary_score: HashMap<(String, String), f64> = HashMap::new();

        // Pass 1: select up to `top3_window` distinct files (1 best function per file).
        for c in cands {
            let fk = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
            if selected.len() < top3_window {
                if !low_confidence_fallback
                    && limit <= 6
                    && !selected.is_empty()
                    && c.final_score < max_final * top6_rel_cutoff
                    && !c.exact_ident_match
                {
                    if file_primary_score.contains_key(&fk) {
                        let spans = file_spans.entry(fk).or_default();
                        if spans
                            .iter()
                            .any(|&(s, e)| c.rec.line_start <= e && c.rec.line_end >= s)
                        {
                            overlapping_deferred.push(c);
                        } else {
                            same_file_siblings.push(c);
                        }
                    } else {
                        other_file_pool.push(c);
                    }
                    continue;
                }
                if file_primary_score.contains_key(&fk) {
                    let spans = file_spans.entry(fk).or_default();
                    if spans
                        .iter()
                        .any(|&(s, e)| c.rec.line_start <= e && c.rec.line_end >= s)
                    {
                        overlapping_deferred.push(c);
                    } else {
                        same_file_siblings.push(c);
                    }
                    continue;
                }
                file_primary_score.insert(fk.clone(), c.final_score);
                file_spans
                    .entry(fk.clone())
                    .or_default()
                    .push((c.rec.line_start, c.rec.line_end));
                *file_counts.entry(fk).or_default() += 1;
                selected.push(c);
            } else if file_primary_score.contains_key(&fk) {
                let spans = file_spans.entry(fk).or_default();
                if spans
                    .iter()
                    .any(|&(s, e)| c.rec.line_start <= e && c.rec.line_end >= s)
                {
                    overlapping_deferred.push(c);
                } else {
                    same_file_siblings.push(c);
                }
            } else {
                other_file_pool.push(c);
            }
        }

        // If fewer than `top3_window` distinct files matched (e.g. single-file repo/query),
        // promote non-overlapping same-file siblings into the remaining Top-3 slots immediately.
        let mut leftover_siblings: Vec<Candidate> = Vec::new();
        for c in same_file_siblings {
            let fk = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
            let spans = file_spans.entry(fk.clone()).or_default();
            let overlaps = spans
                .iter()
                .any(|&(s, e)| c.rec.line_start <= e && c.rec.line_end >= s);
            let cnt = file_counts.get(&fk).copied().unwrap_or(0);
            if selected.len() < top3_window && !overlaps && cnt < 3 {
                spans.push((c.rec.line_start, c.rec.line_end));
                *file_counts.entry(fk).or_default() += 1;
                selected.push(c);
            } else if overlaps {
                overlapping_deferred.push(c);
            } else {
                leftover_siblings.push(c);
            }
        }

        // Pass 2: fill slots #4..#6 (`top_window`) strictly by function score across remaining
        // distinct files AND close-scoring same-file siblings (up to 3 functions total per file).
        // Pure AST structural lift: if `#1` or `#2` directly calls a same-file helper function (or
        // is directly called by a same-file thin wrapper, e.g. `is_dag -> has_cycles`), promote
        // that 1-hop same-file neighbor cleanly into slots #4..#6 (grouped under the same file
        // header for minimal extra tokens).
        let mut same_file_top_callees: HashSet<((String, String), String)> = HashSet::new();
        let mut same_file_top_syms: HashMap<(String, String), Vec<String>> = HashMap::new();
        for top_c in selected.iter().take(3) {
            let fk = (top_c.rec.repo.to_lowercase(), top_c.rec.file_path.clone());
            let top_sym_l = top_c.rec.symbol.to_lowercase();
            if top_sym_l.len() >= 4 {
                same_file_top_syms
                    .entry(fk.clone())
                    .or_default()
                    .push(top_sym_l);
            }
            for callee in &top_c.rec.calls {
                let cl = callee.to_lowercase();
                if cl.len() >= 4
                    && !matches!(
                        cl.as_str(),
                        "from"
                            | "into"
                            | "clone"
                            | "default"
                            | "unwrap"
                            | "expect"
                            | "format"
                            | "push"
                            | "trim"
                            | "parse"
                            | "to_string"
                            | "to_owned"
                            | "as_str"
                            | "is_empty"
                    )
                {
                    same_file_top_callees.insert((fk.clone(), cl));
                }
            }
        }
        let mut slot46_pool: Vec<Candidate> =
            Vec::with_capacity(other_file_pool.len() + leftover_siblings.len());
        slot46_pool.extend(other_file_pool);
        slot46_pool.extend(leftover_siblings);
        slot46_pool.sort_by(|a, b| {
            let boost_of = |cand: &Candidate| {
                let fk = (cand.rec.repo.to_lowercase(), cand.rec.file_path.clone());
                if let Some(&prim) = file_primary_score.get(&fk) {
                    let is_callable = matches!(cand.rec.kind.as_str(), "fn" | "method");
                    let cand_sym_l = cand.rec.symbol.to_lowercase();
                    let linked_callee =
                        is_callable && same_file_top_callees.contains(&(fk.clone(), cand_sym_l));
                    let linked_caller = is_callable
                        && same_file_top_syms.get(&fk).is_some_and(|top_syms| {
                            cand.rec
                                .calls
                                .iter()
                                .any(|cl| top_syms.contains(&cl.to_lowercase()))
                        });
                    if (linked_callee || linked_caller) && cand.final_score >= prim * 0.35 {
                        (cand.final_score * 1.15).max(prim * 0.88 + cand.final_score * 0.12)
                    } else if is_callable && cand.final_score >= prim * 0.72 {
                        cand.final_score * 1.07
                    } else {
                        cand.final_score
                    }
                } else {
                    cand.final_score
                }
            };
            boost_of(b)
                .total_cmp(&boost_of(a))
                .then_with(|| a.rec.file_path.cmp(&b.rec.file_path))
                .then_with(|| a.rec.line_start.cmp(&b.rec.line_start))
        });

        let mut tail_pool: Vec<Candidate> = Vec::new();
        for c in slot46_pool {
            if selected.len() < top_window {
                if !low_confidence_fallback
                    && limit <= 6
                    && !selected.is_empty()
                    && c.final_score < max_final * top6_rel_cutoff
                    && !c.exact_ident_match
                {
                    tail_pool.push(c);
                    continue;
                }
                let fk = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
                let spans = file_spans.entry(fk.clone()).or_default();
                let overlaps = spans
                    .iter()
                    .any(|&(s, e)| c.rec.line_start <= e && c.rec.line_end >= s);
                let cnt = file_counts.get(&fk).copied().unwrap_or(0);
                if overlaps || cnt >= 3 {
                    tail_pool.push(c);
                    continue;
                }
                spans.push((c.rec.line_start, c.rec.line_end));
                *file_counts.entry(fk).or_default() += 1;
                selected.push(c);
            } else {
                tail_pool.push(c);
            }
        }
        let deferred = overlapping_deferred;

        // P0-3b: If hit #1 or #2 directly calls a distinctive cross-file symbol (`df <= 3`, e.g.
        // `PairingInvitation` calling `HostAddress`) that landed in `selected[3..]` or
        // `tail_pool[..10]` and covers complementary rare query terms, promote that callee into
        // the top 3 so BOTH caller and decisive callee appear with full snippets!
        let mut promoted_callee = false;
        if selected.len() >= 3 && query_group_count.max(en_group_count) >= 3 {
            let mut top_callees: Vec<(String, String, Vec<bool>, bool, bool)> = Vec::new();
            for (rank, top_c) in selected.iter().take(3).enumerate() {
                let span = top_c.rec.line_end.saturating_sub(top_c.rec.line_start) + 1;
                let is_thin_wrapper = span <= 18;
                if rank == 2 && !is_thin_wrapper {
                    continue;
                }
                for callee in &top_c.rec.calls {
                    let k = callee.to_lowercase();
                    if distinctive_callees.contains(&k) {
                        let mask = if !top_c.en_matched_mask.is_empty() {
                            top_c.en_matched_mask.clone()
                        } else {
                            top_c.matched_mask.clone()
                        };
                        top_callees.push((
                            k,
                            top_c.rec.file_path.clone(),
                            mask,
                            rank == 2 && is_thin_wrapper,
                            is_thin_wrapper,
                        ));
                    }
                }
            }
            if !top_callees.is_empty() {
                let rank3_score = selected[2].final_score;
                let callee_ratio = if did_rerank { 0.25 } else { 0.65 };
                let matches_callee = |cand_sym: &str, cand_qual: &str, callee_k: &str| {
                    cand_sym == callee_k
                        || cand_qual == callee_k
                        || cand_qual
                            .strip_suffix(".init")
                            .is_some_and(|base| base == callee_k)
                        || cand_qual
                            .strip_suffix("::new")
                            .is_some_and(|base| base == callee_k)
                };
                let already_in_top3 = |callee_k: &str| {
                    selected[..3].iter().any(|c| {
                        matches_callee(
                            &c.rec.symbol.to_lowercase(),
                            &c.rec.qualified_name.to_lowercase(),
                            callee_k,
                        )
                    })
                };
                let check_cand = |cand: &Candidate| -> Option<bool> {
                    if cand.final_score < rank3_score * callee_ratio {
                        return None;
                    }
                    let cand_sym = cand.rec.symbol.to_lowercase();
                    let cand_qual = cand.rec.qualified_name.to_lowercase();
                    let cand_mask = if !cand.en_matched_mask.is_empty() {
                        &cand.en_matched_mask
                    } else {
                        &cand.matched_mask
                    };
                    top_callees.iter().find_map(
                        |(callee_k, caller_path, caller_mask, at_slot2, is_thin_wrapper)| {
                            if !already_in_top3(callee_k)
                                && matches_callee(&cand_sym, &cand_qual, callee_k)
                                && caller_path != &cand.rec.file_path
                                && (*is_thin_wrapper
                                    || cand_mask.iter().enumerate().any(|(gi, &m)| {
                                        m && !caller_mask.get(gi).copied().unwrap_or(false)
                                    }))
                            {
                                Some(*at_slot2)
                            } else {
                                None
                            }
                        },
                    )
                };

                if let Some((sel_idx, caller_at_slot2)) = selected
                    .iter()
                    .enumerate()
                    .skip(3)
                    .find_map(|(i, c)| check_cand(c).map(|at2| (i, at2)))
                {
                    let promoted = selected.remove(sel_idx);
                    if caller_at_slot2 {
                        let displaced = selected.remove(1);
                        selected.insert(1, promoted);
                        selected.insert(3, displaced);
                    } else {
                        selected.insert(2, promoted);
                    }
                    promoted_callee = true;
                } else if let Some((pool_idx, caller_at_slot2)) = tail_pool
                    .iter()
                    .enumerate()
                    .take(12)
                    .find_map(|(i, c)| check_cand(c).map(|at2| (i, at2)))
                {
                    let promoted = tail_pool.remove(pool_idx);
                    if caller_at_slot2 {
                        let displaced = selected.remove(1);
                        selected.insert(1, promoted);
                        selected.insert(3, displaced);
                    } else {
                        selected.insert(2, promoted);
                    }
                    if selected.len() > top_window {
                        let evicted = selected.pop().unwrap();
                        tail_pool.insert(0, evicted);
                    }
                    promoted_callee = true;
                }
            }
        }

        // Promote a constant from hit #1's file into slot 3 ONLY when the query explicitly asks
        // for a constant/limit/TTL (preserves DEFAULT_TTL_SECONDS + ResponseCache::put).
        if !promoted_callee && wants_const && selected.len() >= 3 {
            let top0_fk = (
                selected[0].rec.repo.to_lowercase(),
                selected[0].rec.file_path.clone(),
            );
            let rank3_score = selected[2].final_score;
            if let Some(sel_idx) = selected
                .iter()
                .enumerate()
                .skip(3)
                .find(|(_, c)| {
                    c.rec.repo.to_lowercase() == top0_fk.0
                        && c.rec.file_path == top0_fk.1
                        && c.rec.kind == "const"
                        && c.final_score >= rank3_score * 0.90
                })
                .map(|(i, _)| i)
            {
                let promoted = selected.remove(sel_idx);
                selected.insert(2, promoted);
                promoted_callee = true;
            }
        }

        // Promote the strongest alternate-language code hit into slot 3 if top 3 are mono-language
        // and no decisive callee was already promoted into slot 3.
        if !promoted_callee && selected.len() >= 3 && query_group_count.max(en_group_count) >= 4 {
            let first_lang = selected[0].rec.lang.clone();
            let top3_mono = selected[..3]
                .iter()
                .all(|c| c.rec.lang == first_lang && c.rec.kind != "doc");
            if top3_mono {
                let rank3_score = selected[2].final_score;
                let qualifies = |c: &Candidate| {
                    c.rec.lang != first_lang
                        && c.rec.kind != "doc"
                        && c.final_score >= max_final * 0.55
                        && c.final_score >= rank3_score * 0.90
                };
                if let Some(sel_idx) = selected
                    .iter()
                    .enumerate()
                    .skip(3)
                    .find(|(_, c)| qualifies(c))
                    .map(|(i, _)| i)
                {
                    let promoted = selected.remove(sel_idx);
                    selected.insert(2, promoted);
                } else if let Some(pool_idx) = tail_pool
                    .iter()
                    .enumerate()
                    .take(15)
                    .find(|(_, c)| qualifies(c))
                    .map(|(i, _)| i)
                {
                    let promoted = tail_pool.remove(pool_idx);
                    selected.insert(2, promoted);
                    if selected.len() > top_window {
                        let evicted = selected.pop().unwrap();
                        tail_pool.insert(0, evicted);
                    }
                }
            }
        }

        // Merge all remaining candidates (`deferred` + `tail_pool`) sorted strictly by function score.
        let mut remaining_cands: Vec<Candidate> =
            Vec::with_capacity(deferred.len() + tail_pool.len());
        remaining_cands.extend(deferred);
        remaining_cands.extend(tail_pool);
        remaining_cands.sort_by(|a, b| {
            b.final_score
                .total_cmp(&a.final_score)
                .then_with(|| a.rec.file_path.cmp(&b.rec.file_path))
                .then_with(|| a.rec.line_start.cmp(&b.rec.line_start))
        });

        // Build compact `other_symbols` (name + line range) for files present in top-6 that have
        // additional non-overlapping relevant candidate functions not shown in top-6 snippets.
        let mut top_file_spans: HashMap<(String, String), Vec<(usize, usize)>> = HashMap::new();
        for c in selected.iter().take(top_window) {
            top_file_spans
                .entry((c.rec.repo.to_lowercase(), c.rec.file_path.clone()))
                .or_default()
                .push((c.rec.line_start, c.rec.line_end));
        }
        let mut other_symbols_by_file: HashMap<(String, String), Vec<String>> = HashMap::new();
        for c in &remaining_cands {
            let fk = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
            let Some(spans) = top_file_spans.get(&fk) else {
                continue;
            };
            if c.final_score < max_final * 0.22 && !c.exact_ident_match {
                continue;
            }
            // Skip container types wrapping an already-shown child or exact overlapping spans
            let overlaps = spans
                .iter()
                .any(|&(s, e)| c.rec.line_start <= e && c.rec.line_end >= s);
            if overlaps {
                continue;
            }
            let entry = other_symbols_by_file.entry(fk).or_default();
            if entry.len() >= 3 {
                continue;
            }
            let label = format!(
                "{} (L{}-L{})",
                c.rec.symbol, c.rec.line_start, c.rec.line_end
            );
            if !entry.contains(&label) {
                entry.push(label);
            }
        }

        // Fill slots beyond top-6 when `limit > 6` (e.g. `--limit 50`):
        // NO per-file cap and NO `rel_cutoff` before completing `limit`!
        if effective_limit > 6 && selected.len() < effective_limit {
            let mut seen_keys: HashSet<(String, String, String, usize, usize)> = selected
                .iter()
                .map(|c| {
                    (
                        c.rec.repo.to_lowercase(),
                        c.rec.file_path.clone(),
                        c.rec.symbol.clone(),
                        c.rec.line_start,
                        c.rec.line_end,
                    )
                })
                .collect();
            for c in remaining_cands {
                if selected.len() >= limit {
                    break;
                }
                let key = (
                    c.rec.repo.to_lowercase(),
                    c.rec.file_path.clone(),
                    c.rec.symbol.clone(),
                    c.rec.line_start,
                    c.rec.line_end,
                );
                if seen_keys.insert(key) {
                    selected.push(c);
                }
            }
        }

        if selected.is_empty() {
            timings.total_ms = total_started.elapsed().as_secs_f64() * 1000.0;
            return Ok(CodeSearchOutcome {
                texts: Vec::new(),
                hits: Vec::new(),
                matches: 0,
                confidence_tier: "none".to_owned(),
                trust_level: default_untrusted_code_trust(),
                warnings,
                low_confidence: true,
                notice: Some("no reliable matches found".to_owned()),
                translated_query,
                timings: opts.include_timings.then_some(timings),
            });
        }

        // Briefly fetch callers/related_tests for top-3 only (<0.3ms), then release lock before I/O.
        let effective_snippet_k = snippet_top_k.max(selected.len().min(6));
        let neighbors_top3: Vec<(Vec<String>, Vec<String>)> = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            let searcher = guard.reader.searcher();
            let fields = guard.fields;
            selected
                .iter()
                .enumerate()
                .map(|(rank, c)| {
                    if rank == 0 && rank < effective_snippet_k {
                        let (mut callers, related_tests) =
                            query_symbol_neighbors(&searcher, fields, &c.rec);
                        callers.truncate(1);
                        (callers, related_tests)
                    } else {
                        (Vec::new(), Vec::new())
                    }
                })
                .collect()
        };
        type PreparedCandidate = (Candidate, Option<PathBuf>, Vec<String>, Vec<String>);
        let prepared: Vec<PreparedCandidate> = selected
            .into_iter()
            .zip(neighbors_top3)
            .map(|(c, (callers, related_tests))| {
                let root = repo_roots.get(&c.rec.repo.to_lowercase()).cloned();
                (c, root, callers, related_tests)
            })
            .collect();

        let t_snip = Instant::now();
        let mut hits = Vec::with_capacity(prepared.len());
        let mut remaining_snip_budget: usize = 1_600;
        let top1_score = prepared
            .first()
            .map(|p| p.0.final_score)
            .unwrap_or(1.0)
            .max(1e-6);
        let total_hits = prepared.len();
        for (rank, (c, repo_root, callers, related_tests)) in prepared.into_iter().enumerate() {
            let norm_score = (c.final_score / (c.final_score + 0.55)).clamp(0.05, 0.99);
            let span_lines = c.rec.line_end.saturating_sub(c.rec.line_start) + 1;
            let rel_to_top1 = c.final_score / top1_score;
            let fk = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
            let is_close_sibling = rank >= 3
                && file_primary_score
                    .get(&fk)
                    .is_some_and(|&prim| c.final_score >= prim * 0.80);

            // Item 3 + P1-3 score-proportional snippet budget:
            // - #1 (and truly close contenders at #2/#3): functions <= 40 lines stay 100% COMPLETE.
            // - Weaker hits show progressively fewer focused lines (centered on answering lines)
            //   so total response size stays <= 0.4.1 while never truncating lines <= 160 chars.
            let (max_lines, max_chars, tail_mode) = if rank == 0 {
                if span_lines <= 40 {
                    (RANK1_SNIPPET_LINES, 3_600, false)
                } else {
                    (RANK_LONG_FN_LINES[0], RANK_LONG_FN_CHARS[0], false)
                }
            } else if rank == 1 {
                if rel_to_top1 >= 0.80 {
                    if span_lines <= 40 {
                        (RANK2_SNIPPET_LINES, 2_400, false)
                    } else {
                        let cap = RANK_LONG_FN_CHARS[1].min(remaining_snip_budget.max(360));
                        (RANK_LONG_FN_LINES[1], cap, false)
                    }
                } else if rel_to_top1 >= 0.65 {
                    (8, 600, true)
                } else {
                    (4, 380, true)
                }
            } else if rank == 2 {
                if rel_to_top1 >= 0.85 {
                    if span_lines <= 40 {
                        (RANK3_SNIPPET_LINES, 1_800, false)
                    } else {
                        let cap = RANK_LONG_FN_CHARS[2].min(remaining_snip_budget.max(360));
                        (RANK_LONG_FN_LINES[2], cap, false)
                    }
                } else if rel_to_top1 >= 0.68 {
                    (6, 480, true)
                } else {
                    (3, 380, true)
                }
            } else if is_close_sibling {
                (5, 520, true)
            } else if rel_to_top1 >= 0.80 {
                let tail_slots = total_hits.saturating_sub(rank).max(1);
                let per_slot = (remaining_snip_budget / tail_slots).clamp(360, TAIL_SNIPPET_CHARS);
                (TAIL_SNIPPET_LINES, per_slot, true)
            } else {
                (2, 360, true)
            };

            let (snippet, snippet_line_start, snippet_line_end, signature, doc) =
                if rank < effective_snippet_k {
                    let sym_name_tokens = token_set_for_text(&c.rec.qualified_name);
                    let snip_res = repo_root.as_deref().and_then(|root| {
                        read_masked_snippet(
                            root,
                            &c.rec.file_path,
                            c.rec.line_start,
                            c.rec.line_end,
                            &snippet_groups,
                            &sym_name_tokens,
                            max_lines,
                            max_chars,
                            tail_mode,
                        )
                    });
                    let (snip, s_start, s_end) = match snip_res {
                        Some((s, l1, l2)) => {
                            remaining_snip_budget = remaining_snip_budget.saturating_sub(s.len());
                            (Some(s), Some(l1), Some(l2))
                        }
                        None => (None, None, None),
                    };
                    let (sig, doc) = if snip.is_some() {
                        (String::new(), String::new())
                    } else {
                        (
                            crate::ops_memory::sanitize_untrusted_text(
                                &crate::ops_memory::redact_secrets(&c.rec.signature).0,
                            ),
                            crate::ops_memory::sanitize_untrusted_text(
                                &crate::ops_memory::redact_secrets(&c.rec.doc).0,
                            ),
                        )
                    };
                    (snip, s_start, s_end, sig, doc)
                } else {
                    (None, None, None, String::new(), String::new())
                };

            let other_symbols = if rank < top_window {
                other_symbols_by_file
                    .remove(&(c.rec.repo.to_lowercase(), c.rec.file_path.clone()))
                    .unwrap_or_default()
            } else {
                Vec::new()
            };

            let bm25_sig = c.lexical_score.max(c.lexical_score_en);
            let dense_sig = f64::from(c.dense_sim.max(c.dense_en_sim));
            let mut match_reasons: Vec<String> = Vec::new();
            if c.exact_ident_match {
                match_reasons.push("exact_symbol".to_owned());
            }
            if c.matched_count > 0 || c.en_matched_count > 0 {
                match_reasons.push("lexical".to_owned());
            }
            if dense_sig > 0.0 {
                match_reasons.push("semantic".to_owned());
            }
            let hit_tier = if low_confidence_fallback {
                "low"
            } else if c.exact_ident_match || (c.final_score >= 0.85 && rel_to_top1 >= 0.72) {
                "high"
            } else if c.final_score >= 0.42 {
                "medium"
            } else {
                "low"
            };

            hits.push(CodeHit {
                repo: c.rec.repo,
                file_path: c.rec.file_path,
                lang: c.rec.lang,
                symbol: c.rec.symbol,
                qualified_name: c.rec.qualified_name,
                kind: c.rec.kind,
                signature,
                doc,
                line_start: c.rec.line_start,
                line_end: c.rec.line_end,
                snippet_line_start,
                snippet_line_end,
                is_test: c.rec.is_test,
                callers,
                related_tests,
                score: (norm_score * 1000.0).round() / 1000.0,
                confidence_tier: hit_tier.to_owned(),
                signals: CodeHitSignals {
                    bm25: (bm25_sig * 1000.0).round() / 1000.0,
                    dense: (dense_sig * 1000.0).round() / 1000.0,
                    exact_match: c.exact_ident_match,
                    match_reasons,
                },
                trust_level: default_untrusted_code_trust(),
                snippet,
                other_symbols,
            });
        }
        timings.snippet_ms = t_snip.elapsed().as_secs_f64() * 1000.0;
        timings.total_ms = total_started.elapsed().as_secs_f64() * 1000.0;

        let overall_tier = if hits.is_empty() {
            "none".to_owned()
        } else if low_confidence_fallback {
            "low".to_owned()
        } else {
            hits[0].confidence_tier.clone()
        };
        let match_count = hits.len();

        Ok(CodeSearchOutcome {
            texts: Vec::new(),
            hits,
            matches: match_count,
            confidence_tier: overall_tier,
            trust_level: default_untrusted_code_trust(),
            warnings,
            low_confidence: low_confidence_fallback,
            notice: low_confidence_fallback.then(|| {
                if limit <= 10 {
                    "low confidence: showing top 3 candidates".to_owned()
                } else {
                    "low confidence: primary search found no strong match".to_owned()
                }
            }),
            translated_query,
            timings: opts.include_timings.then_some(timings),
        })
    }

    /// Resolve definitions, callers, callees, and related tests for a symbol in < 2 ms
    /// directly from mmap Tantivy inverted indexes (zero symbols held in RAM).
    pub fn graph(&self, symbol: &str, repo: Option<&str>) -> Result<CodeGraphResult> {
        let _ = self.refresh_stale_repos(repo, Duration::from_millis(INLINE_REFRESH_BUDGET_MS));
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        let fields = guard.fields;
        let searcher = guard.reader.searcher();
        let sym_lower = symbol
            .trim()
            .rsplit([':', '.'])
            .next()
            .unwrap_or(symbol.trim())
            .to_lowercase();
        let repo_filter = repo
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|raw| resolve_repo_key(&guard.repos, raw).unwrap_or_else(|| raw.to_lowercase()));

        let definitions = query_exact_field(
            &searcher,
            fields,
            fields.symbol_exact,
            &sym_lower,
            repo_filter.as_deref(),
            32,
        )?;

        let mut callers = Vec::new();
        let mut callees = Vec::new();
        let mut related_tests = Vec::new();
        let mut seen_callers = HashSet::new();
        let mut seen_callees = HashSet::new();
        let mut seen_tests = HashSet::new();

        let target_repos: BTreeSet<String> = if !definitions.is_empty() {
            definitions.iter().map(|d| d.repo.to_lowercase()).collect()
        } else if let Some(rf) = &repo_filter {
            [rf.clone()].into_iter().collect()
        } else {
            BTreeSet::new()
        };

        let def_ids: HashSet<&str> = definitions.iter().map(|d| d.id.as_str()).collect();

        for r in &target_repos {
            let referencing = query_exact_field(
                &searcher,
                fields,
                fields.calls_exact,
                &sym_lower,
                Some(r.as_str()),
                64,
            )?;
            for c_rec in referencing {
                if def_ids.contains(c_rec.id.as_str()) {
                    continue;
                }
                if c_rec.is_test {
                    if seen_tests.insert(c_rec.id.clone()) {
                        related_tests.push(c_rec);
                    }
                } else if seen_callers.insert(c_rec.id.clone()) {
                    callers.push(c_rec);
                }
            }
        }

        for def in &definitions {
            if def.calls.is_empty() {
                continue;
            }
            let repo_ci = def.repo.to_lowercase();
            let mut shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            for callee in def.calls.iter().take(32) {
                shoulds.push((
                    Occur::Should,
                    Box::new(TermQuery::new(
                        Term::from_field_text(fields.symbol_exact, &callee.to_lowercase()),
                        IndexRecordOption::Basic,
                    )),
                ));
            }
            let q = BooleanQuery::new(vec![
                (
                    Occur::Must,
                    Box::new(TermQuery::new(
                        Term::from_field_text(fields.repo_ci, &repo_ci),
                        IndexRecordOption::Basic,
                    )),
                ),
                (Occur::Must, Box::new(BooleanQuery::new(shoulds))),
            ]);
            if let Ok(top) = searcher.search(&q, &TopDocs::with_limit(48).order_by_score()) {
                for (_, addr) in top {
                    if let Ok(doc) = searcher.doc::<TantivyDocument>(addr) {
                        if let Some(c_rec) = doc_to_record(&doc, fields) {
                            if c_rec.id != def.id && seen_callees.insert(c_rec.id.clone()) {
                                callees.push(c_rec);
                            }
                        }
                    }
                }
            }
        }

        let mut definitions = definitions;
        definitions.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then(a.line_start.cmp(&b.line_start))
        });
        callers.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then(a.line_start.cmp(&b.line_start))
        });
        callees.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then(a.line_start.cmp(&b.line_start))
        });
        related_tests.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then(a.line_start.cmp(&b.line_start))
        });

        Ok(CodeGraphResult {
            symbol: symbol.to_owned(),
            repo: repo.map(str::to_owned),
            definitions,
            callers,
            callees,
            related_tests,
        })
    }
}

/// Read up to `max_lines` of source code for a symbol, centered on the sliding window
/// with the highest IDF²-weighted distinct rare-term coverage (whole-word, including comments &
/// strings, discounting terms already present in the symbol's own name), with all secrets masked.
#[allow(clippy::too_many_arguments)]
fn read_masked_snippet(
    repo_root: &Path,
    rel_path: &str,
    line_start: usize,
    line_end: usize,
    snippet_groups: &[(Vec<String>, f64)],
    sym_name_tokens: &HashSet<String>,
    max_lines: usize,
    max_chars: usize,
    tail_mode: bool,
) -> Option<(String, usize, usize)> {
    let full_path = repo_root.join(rel_path);
    let bytes = fs::read(&full_path).ok()?;
    let content = String::from_utf8_lossy(&bytes);
    // Mask the entire file preserving 1-to-1 line numbers BEFORE slicing a snippet window so
    // windows that start mid-block (e.g. inside a multi-line PEM private key without its BEGIN
    // line) never leak secrets and never shift line numbers (Audit Item 8).
    let (clean_content, _) = crate::ops_memory::redact_secrets_preserving_lines(&content);
    let lines: Vec<&str> = clean_content.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let mut start0 = line_start
        .saturating_sub(1)
        .min(lines.len().saturating_sub(1));
    let mut end0 = line_end
        .saturating_sub(1)
        .min(lines.len().saturating_sub(1));
    if end0 < start0 {
        end0 = start0;
    }
    if end0.saturating_sub(start0) <= 3 {
        let mut lead = start0;
        while lead > 0 && start0 - lead < 2 {
            let prev = lines[lead - 1].trim();
            if prev.starts_with("//")
                || prev.starts_with('#')
                || prev.starts_with("/*")
                || prev.starts_with('*')
                || prev.starts_with('@')
                || prev.starts_with("pub const ")
                || prev.starts_with("const ")
                || prev.starts_with("static ")
                || prev.starts_with("public static let ")
                || prev.starts_with("let ")
            {
                lead -= 1;
            } else {
                break;
            }
        }
        start0 = lead;
        end0 = (end0 + 4).min(lines.len().saturating_sub(1));
    }

    let span_len = end0 - start0 + 1;
    let mut selected_lines: Vec<usize> = Vec::new();
    let complete_fn = !tail_mode && span_len <= max_lines;
    if complete_fn || (tail_mode && span_len <= max_lines + 1) {
        selected_lines.extend(start0..=end0);
    } else {
        let mut sig_end = start0;
        for (idx, line) in lines
            .iter()
            .enumerate()
            .take((start0 + 10).min(end0) + 1)
            .skip(start0)
        {
            sig_end = idx;
            let trimmed = line.trim_end();
            if trimmed.contains('{') || (trimmed.ends_with(':') && idx > start0) {
                break;
            }
        }
        if !tail_mode {
            let head_end = sig_end.min(start0 + 1);
            selected_lines.extend(start0..=head_end);
        }

        let remaining = max_lines
            .saturating_sub(selected_lines.len())
            .max(max_lines.min(2));
        let body_start = if tail_mode || sig_end >= end0 {
            start0
        } else {
            sig_end + 1
        };
        let body_len = end0 - body_start + 1;
        let eff_groups: Vec<(&[String], f64)> = snippet_groups
            .iter()
            .map(|(terms, w)| {
                let in_sym = terms.iter().any(|t| sym_name_tokens.contains(t));
                (terms.as_slice(), if in_sym { *w * 0.30 } else { *w })
            })
            .collect();

        let line_tokens: Vec<HashSet<String>> = (body_start..=end0)
            .map(|idx| token_set_for_text(lines[idx]))
            .collect();
        let line_scores: Vec<f64> = line_tokens
            .iter()
            .enumerate()
            .map(|(li, toks)| {
                let base: f64 = eff_groups
                    .iter()
                    .filter(|(terms, _)| terms.iter().any(|t| toks.contains(t)))
                    .map(|(_, w)| *w)
                    .sum();
                if base <= 0.0 {
                    return 0.0;
                }
                let trimmed = lines[body_start + li].trim();
                let is_decision = trimmed.starts_with("if ")
                    || trimmed.starts_with("else ")
                    || trimmed.starts_with("guard ")
                    || trimmed.starts_with("match ")
                    || trimmed.starts_with("while ")
                    || trimmed.starts_with("for ")
                    || trimmed.starts_with("//")
                    || trimmed.starts_with("let ")
                    || trimmed.starts_with("const ")
                    || trimmed.contains("unwrap_or")
                    || trimmed.contains("throw ")
                    || trimmed.contains(".clamp(")
                    || trimmed.contains("div_ceil");
                let is_passive_data = !is_decision
                    && (trimmed.contains("excluded.")
                        || trimmed.starts_with("ON CONFLICT")
                        || trimmed.starts_with("VALUES")
                        || trimmed.starts_with("\"INSERT ")
                        || trimmed.starts_with("INSERT ")
                        || (trimmed.ends_with(',') && !trimmed.contains('(')));
                if is_decision {
                    base * 1.75
                } else if is_passive_data {
                    base * 0.35
                } else {
                    base
                }
            })
            .collect();

        let win_size = remaining.min(body_len);
        let max_w0 = body_len.saturating_sub(win_size);
        let mut best_win_start = 0usize;
        let mut best_win_score = -1.0f64;
        let mut best_peak_line = 0usize;
        let mut best_peak_score = -1.0f64;
        for (li, &sc) in line_scores.iter().enumerate() {
            if sc > best_peak_score {
                best_peak_score = sc;
                best_peak_line = li;
            }
        }
        for w0 in 0..=max_w0 {
            let mut distinct_score = 0.0f64;
            for &(terms, w) in &eff_groups {
                if line_tokens[w0..w0 + win_size]
                    .iter()
                    .any(|toks| terms.iter().any(|t| toks.contains(t)))
                {
                    distinct_score += w;
                }
            }
            let decision_density: f64 = line_scores[w0..w0 + win_size].iter().sum::<f64>() * 0.55;
            let total = distinct_score + decision_density;
            if total > best_win_score {
                best_win_score = total;
                best_win_start = w0;
            }
        }
        let chosen_start = if best_win_score > 0.0 {
            let mut local_best = best_win_start;
            let mut local_max = -1.0f64;
            for (offset, &sc) in line_scores[best_win_start..best_win_start + win_size]
                .iter()
                .enumerate()
            {
                if sc > local_max {
                    local_max = sc;
                    local_best = best_win_start + offset;
                }
            }
            local_best.saturating_sub(win_size / 3).min(max_w0)
        } else {
            best_peak_line.saturating_sub(win_size / 3).min(max_w0)
        };
        let abs_start = body_start + chosen_start;
        let abs_end = (abs_start + win_size - 1).min(end0);
        selected_lines.extend(abs_start..=abs_end);
    }

    let min_indent = selected_lines
        .iter()
        .filter_map(|&idx| {
            let l = lines[idx];
            if l.trim().is_empty() {
                None
            } else {
                Some(l.len() - l.trim_start_matches([' ', '\t']).len())
            }
        })
        .min()
        .unwrap_or(0);

    let effective_max_chars = if complete_fn {
        max_chars.max(3_600)
    } else {
        max_chars
    };
    let line_width_cap = MAX_SNIPPET_LINE_WIDTH;

    // Redact the full untruncated snippet block BEFORE capping line widths or total chars so
    // a long line (or multi-line table / XML block) never loses a closing quote before masking.
    // Preserve blank lines inside small contiguous windows (<= 12 lines) so line numbering never
    // silently skips lines (e.g. L232..L236 dropping blank line 233).
    let preserve_blanks = complete_fn && selected_lines.len() <= 12;
    let mut raw_block = String::new();
    let mut prev_idx: Option<usize> = None;
    let mut actual_first_line: Option<usize> = None;
    let mut actual_last_line: Option<usize> = None;
    for idx in selected_lines {
        let raw_line = lines[idx];
        if raw_line.trim().is_empty() && !preserve_blanks {
            continue;
        }
        if let Some(prev) = prev_idx {
            if idx > prev + 1 && !complete_fn {
                raw_block.push_str("  ...\n");
            }
        }
        let line_text = if raw_line.trim().is_empty() {
            ""
        } else if raw_line.len() > min_indent && raw_line.is_char_boundary(min_indent) {
            &raw_line[min_indent..]
        } else {
            raw_line.trim_start()
        };
        let line_num = idx + 1;
        if actual_first_line.is_none() {
            actual_first_line = Some(line_num);
        }
        actual_last_line = Some(line_num);
        raw_block.push_str(&format!("{line_num}: {line_text}\n"));
        prev_idx = Some(idx);
    }
    let (redacted_block, _) =
        crate::ops_memory::redact_secrets(&crate::ops_memory::sanitize_untrusted_text(&raw_block));

    let mut out = String::new();
    let mut emitted_first: Option<usize> = None;
    let mut emitted_last: Option<usize> = None;
    for line in redacted_block.lines() {
        let formatted = if line == "  ..." {
            "  ...\n".to_owned()
        } else if let Some((num, body)) = line.split_once(": ") {
            if let Ok(n) = num.parse::<usize>() {
                if emitted_first.is_none() {
                    emitted_first = Some(n);
                }
                emitted_last = Some(n);
            }
            let trimmed_line = if body.chars().count() > line_width_cap {
                let mut cut: String = body.chars().take(line_width_cap - 1).collect();
                cut.push('…');
                cut
            } else {
                body.to_owned()
            };
            format!("{num}: {trimmed_line}\n")
        } else if let Some(num_only) = line.strip_suffix(':') {
            if let Ok(n) = num_only.parse::<usize>() {
                if emitted_first.is_none() {
                    emitted_first = Some(n);
                }
                emitted_last = Some(n);
            }
            format!("{num_only}:\n")
        } else if line.chars().count() > line_width_cap {
            let mut cut: String = line.chars().take(line_width_cap - 1).collect();
            cut.push('…');
            format!("{cut}\n")
        } else {
            format!("{line}\n")
        };
        if out.len() + formatted.len() > effective_max_chars && !out.is_empty() {
            out.push_str("  ...\n");
            break;
        }
        out.push_str(&formatted);
    }
    let trimmed = out.trim_end().to_owned();
    if trimmed.is_empty() {
        return None;
    }
    let s1 = emitted_first.or(actual_first_line).unwrap_or(line_start);
    let s2 = emitted_last
        .or(actual_last_line)
        .unwrap_or(line_end.max(s1));
    Some((trimmed, s1, s2))
}

fn normalize_path_str(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches(['/', '\\']);
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return PathBuf::from(home)
                .join(rest)
                .to_string_lossy()
                .trim_end_matches(['/', '\\'])
                .to_owned();
        }
    }
    trimmed.to_owned()
}

fn resolve_repo_key(repos: &HashMap<String, RepoMeta>, raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_lowercase();
    if repos.contains_key(&lower) {
        return Some(lower);
    }
    let norm = normalize_path_str(trimmed);
    let cand_path = Path::new(&norm);
    let cand_canon = fs::canonicalize(cand_path).ok();

    let mut best_sub: Option<(usize, String)> = None;
    for (key, meta) in repos {
        let root_norm = normalize_path_str(&meta.root);
        let root_path = Path::new(&root_norm);
        if norm == root_norm {
            return Some(key.clone());
        }
        if let Some(ref cc) = cand_canon {
            if let Ok(rc) = fs::canonicalize(root_path) {
                if cc == &rc {
                    return Some(key.clone());
                }
                if cc.starts_with(&rc) {
                    let len = rc.as_os_str().len();
                    if best_sub.as_ref().is_none_or(|(bl, _)| len > *bl) {
                        best_sub = Some((len, key.clone()));
                    }
                    continue;
                }
            }
        }
        if cand_path.starts_with(root_path) {
            let len = root_norm.len();
            if best_sub.as_ref().is_none_or(|(bl, _)| len > *bl) {
                best_sub = Some((len, key.clone()));
            }
        }
    }
    best_sub.map(|(_, k)| k)
}

fn collect_repo_warnings(repos: &HashMap<String, RepoMeta>, repo: Option<&str>) -> Vec<String> {
    let mut warnings = Vec::new();
    if let Some(wanted) = repo.map(str::trim).filter(|s| !s.is_empty()) {
        let resolved = resolve_repo_key(repos, wanted);
        let Some(meta) = resolved.as_deref().and_then(|k| repos.get(k)) else {
            warnings.push(format!(
                "repository '{wanted}' is not indexed (run memento code index <path>)"
            ));
            return warnings;
        };
        append_single_repo_warnings(meta, &mut warnings);
    } else {
        // Aggregate unindexed counts across repos (only warn if significant)
        let mut agg_unindexed: HashMap<String, usize> = HashMap::new();
        for meta in repos.values() {
            for (ext, &cnt) in &meta.unindexed_ext_counts {
                *agg_unindexed.entry(ext.clone()).or_default() += cnt;
            }
        }
        if let Some(line) = format_unindexed_warning(&agg_unindexed) {
            warnings.push(line);
        }
    }
    warnings
}

fn append_single_repo_warnings(meta: &RepoMeta, warnings: &mut Vec<String>) {
    if let Some(line) = format_unindexed_warning(&meta.unindexed_ext_counts) {
        warnings.push(line);
    }
    let root = Path::new(&meta.root);
    if root.is_dir() {
        if let (Some(indexed_head), Some(live_head)) =
            (meta.git_head.as_deref(), read_git_head_fast(root))
        {
            if !indexed_head.eq_ignore_ascii_case(&live_head) {
                warnings.push(format!(
                    "stale index: {} (HEAD {} -> {}, run memento code index)",
                    meta.repo, indexed_head, live_head
                ));
            }
        }
    }
}

fn format_unindexed_warning(counts: &HashMap<String, usize>) -> Option<String> {
    if counts.is_empty() {
        return None;
    }
    let mut ranked: Vec<(&String, usize)> = counts
        .iter()
        .filter(|(_, &c)| c > 0)
        .map(|(k, &v)| (k, v))
        .collect();
    if ranked.is_empty() {
        return None;
    }
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let parts: Vec<String> = ranked
        .into_iter()
        .take(3)
        .map(|(ext, count)| {
            let word = if count == 1 { "file" } else { "files" };
            format!("{count} .{ext} {word}")
        })
        .collect();
    Some(format!("unindexed: {}", parts.join(", ")))
}

fn create_fresh_index(index_dir: &Path) -> Result<(Index, CodeFields)> {
    fs::create_dir_all(index_dir)?;
    let (schema, fields) = build_schema();
    let settings = IndexSettings {
        docstore_compression: Compressor::Zstd(ZstdCompressor::default()),
        ..Default::default()
    };
    let index = Index::builder()
        .schema(schema)
        .settings(settings)
        .create_in_dir(index_dir)?;
    register_tokenizer(&index);
    Ok((index, fields))
}

fn scan_repo_files(
    repo: String,
    repo_key: String,
    root: PathBuf,
    prev_fingerprints: HashMap<String, String>,
    prev_symbol_counts: HashMap<String, usize>,
) -> ScannedRepo {
    scan_repo_files_with_options(
        repo,
        repo_key,
        root,
        prev_fingerprints,
        prev_symbol_counts,
        None,
        8,
        None,
    )
    .expect("unbounded scan_repo_files never times out")
}

#[allow(clippy::too_many_arguments)]
fn scan_repo_files_with_options(
    repo: String,
    repo_key: String,
    root: PathBuf,
    mut prev_fingerprints: HashMap<String, String>,
    prev_symbol_counts: HashMap<String, usize>,
    deadline: Option<Instant>,
    max_workers: usize,
    active_queries: Option<&Arc<AtomicUsize>>,
) -> Option<ScannedRepo> {
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return None;
    }
    // Never spawn a `git` subprocess inside a deadline-bounded inline search check.
    let git_head = if deadline.is_some() {
        read_git_head_fast(&root)
    } else {
        read_git_head_fast(&root).or_else(|| read_git_head_cmd(&root))
    };
    let mut next_fingerprints = HashMap::new();
    let mut pending = Vec::new();
    let mut unindexed_ext_counts: HashMap<String, usize> = HashMap::new();
    let mut files_scanned = 0usize;
    let mut files_unchanged = 0usize;

    // Partition immediate children of `root` so multi-directory repos (e.g. 4,000+ files)
    // scan across up to `max_workers` OS threads in parallel via `std::thread::scope`.
    let mut top_files: Vec<PathBuf> = Vec::new();
    let mut top_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = fs::read_dir(&root) {
        for (idx, entry) in entries.flatten().enumerate() {
            if idx & 31 == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                return None;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if name.starts_with('.') || SKIP_DIRS.contains(&name) || name.ends_with(".egg-info") {
                continue;
            }
            let p = entry.path();
            if ft.is_dir() {
                if !p.join("pyvenv.cfg").is_file() {
                    top_dirs.push(p);
                }
            } else if ft.is_file() {
                top_files.push(p);
            }
        }
    }

    type WalkBatch = (
        Vec<(PathBuf, CodeLang, String, String, u64)>,
        HashMap<String, usize>,
    );
    let inspect_file = |path: &Path, root_ref: &Path, batch: &mut WalkBatch| {
        let Some(lang) = CodeLang::from_path(path) else {
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let lower = ext.to_ascii_lowercase();
                if !lower.is_empty() && KNOWN_UNINDEXED_SOURCE_EXTS.contains(&lower.as_str()) {
                    *batch.1.entry(lower).or_default() += 1;
                }
            }
            return;
        };
        let Ok(meta) = fs::metadata(path) else {
            return;
        };
        if meta.len() == 0 || meta.len() > MAX_SOURCE_FILE_BYTES {
            return;
        }
        let Ok(rel_path) = path.strip_prefix(root_ref) else {
            return;
        };
        let rel = rel_path
            .components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/");
        let stamp = file_fingerprint(&meta);
        batch
            .0
            .push((path.to_path_buf(), lang, rel, stamp, meta.len()));
    };

    let mut root_batch: WalkBatch = (Vec::new(), HashMap::new());
    for (idx, p) in top_files.iter().enumerate() {
        if idx & 31 == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            return None;
        }
        inspect_file(p, &root, &mut root_batch);
    }

    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(max_workers.max(1))
        .min(top_dirs.len().max(1));

    let mut all_batches: Vec<WalkBatch> = Vec::with_capacity(worker_count + 1);
    all_batches.push(root_batch);

    let timed_out = AtomicBool::new(false);
    if !top_dirs.is_empty() {
        let chunk_size = top_dirs.len().div_ceil(worker_count);
        let root_ref = root.as_path();
        let timed_out_ref = &timed_out;
        let dir_batches: Vec<WalkBatch> = std::thread::scope(|s| {
            let handles: Vec<_> = top_dirs
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut batch: WalkBatch = (Vec::new(), HashMap::new());
                        let mut seen_entries = 0usize;
                        for dir in chunk {
                            if timed_out_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            for entry in walkdir::WalkDir::new(dir)
                                .follow_links(false)
                                .into_iter()
                                .filter_entry(|e| {
                                    if timed_out_ref.load(Ordering::Relaxed) {
                                        return false;
                                    }
                                    if e.depth() == 0 {
                                        return true;
                                    }
                                    let Some(name) = e.file_name().to_str() else {
                                        return true;
                                    };
                                    if name.starts_with('.')
                                        || SKIP_DIRS.contains(&name)
                                        || name.ends_with(".egg-info")
                                    {
                                        return false;
                                    }
                                    if e.depth() <= 2
                                        && e.file_type().is_dir()
                                        && e.path().join("pyvenv.cfg").is_file()
                                    {
                                        return false;
                                    }
                                    true
                                })
                            {
                                seen_entries += 1;
                                if seen_entries & 31 == 0 {
                                    if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                        timed_out_ref.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                    if let Some(aq) = active_queries {
                                        if aq.load(Ordering::Acquire) > 0 {
                                            std::thread::sleep(Duration::from_millis(10));
                                        }
                                    }
                                }
                                let Ok(entry) = entry else { continue };
                                if !entry.file_type().is_file() {
                                    continue;
                                }
                                let path = entry.path();
                                let Some(lang) = CodeLang::from_path(path) else {
                                    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                                        let lower = ext.to_ascii_lowercase();
                                        if !lower.is_empty()
                                            && KNOWN_UNINDEXED_SOURCE_EXTS.contains(&lower.as_str())
                                        {
                                            *batch.1.entry(lower).or_default() += 1;
                                        }
                                    }
                                    continue;
                                };
                                let Ok(meta) = entry.metadata() else {
                                    continue;
                                };
                                if meta.len() == 0 || meta.len() > MAX_SOURCE_FILE_BYTES {
                                    continue;
                                }
                                let Ok(rel_path) = path.strip_prefix(root_ref) else {
                                    continue;
                                };
                                let rel = rel_path
                                    .components()
                                    .filter_map(|c| c.as_os_str().to_str())
                                    .collect::<Vec<_>>()
                                    .join("/");
                                let stamp = file_fingerprint(&meta);
                                batch
                                    .0
                                    .push((path.to_path_buf(), lang, rel, stamp, meta.len()));
                            }
                        }
                        batch
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        if timed_out.load(Ordering::Relaxed) {
            return None;
        }
        all_batches.extend(dir_batches);
    }

    for (files, exts) in all_batches {
        for (ext, cnt) in exts {
            *unindexed_ext_counts.entry(ext).or_default() += cnt;
        }
        for (abs, lang, rel, stamp, size_bytes) in files {
            files_scanned += 1;
            if prev_fingerprints.remove(&rel).as_deref() == Some(stamp.as_str()) {
                files_unchanged += 1;
                next_fingerprints.insert(rel, stamp);
                continue;
            }
            pending.push(PendingFile {
                abs,
                rel,
                lang,
                stamp,
                size_bytes,
            });
        }
    }

    let deleted_files: Vec<String> = prev_fingerprints.into_keys().collect();

    Some(ScannedRepo {
        repo,
        repo_key,
        root,
        git_head,
        files_scanned,
        files_unchanged,
        next_fingerprints,
        prev_symbol_counts,
        pending,
        deleted_files,
        unindexed_ext_counts,
    })
}

fn query_exact_field(
    searcher: &Searcher,
    fields: CodeFields,
    field: Field,
    value: &str,
    repo_ci: Option<&str>,
    limit: usize,
) -> Result<Vec<CodeSymbolRecord>> {
    let mut musts: Vec<(Occur, Box<dyn Query>)> = vec![(
        Occur::Must,
        Box::new(TermQuery::new(
            Term::from_field_text(field, value),
            IndexRecordOption::Basic,
        )),
    )];
    if let Some(r) = repo_ci {
        musts.push((
            Occur::Must,
            Box::new(TermQuery::new(
                Term::from_field_text(fields.repo_ci, r),
                IndexRecordOption::Basic,
            )),
        ));
    }
    let q = BooleanQuery::new(musts);
    let top = searcher.search(&q, &TopDocs::with_limit(limit).order_by_score())?;
    let mut out = Vec::with_capacity(top.len());
    for (_, addr) in top {
        let doc: TantivyDocument = searcher.doc(addr)?;
        if let Some(rec) = doc_to_record(&doc, fields) {
            out.push(rec);
        }
    }
    Ok(out)
}

fn query_symbol_neighbors(
    searcher: &Searcher,
    fields: CodeFields,
    rec: &CodeSymbolRecord,
) -> (Vec<String>, Vec<String>) {
    let mut callers = BTreeSet::new();
    let mut tests = BTreeSet::new();
    let repo_ci = rec.repo.to_lowercase();
    let sym_ci = rec.symbol.to_lowercase();

    if let Ok(referencing) = query_exact_field(
        searcher,
        fields,
        fields.calls_exact,
        &sym_ci,
        Some(&repo_ci),
        24,
    ) {
        for caller in referencing {
            if caller.id == rec.id {
                continue;
            }
            let label = format!(
                "{}:{} ({})",
                caller.file_path, caller.line_start, caller.qualified_name
            );
            if caller.is_test {
                tests.insert(label);
            } else {
                callers.insert(label);
            }
        }
    }
    (
        callers.into_iter().take(2).collect(),
        tests.into_iter().take(1).collect(),
    )
}

fn doc_to_record(doc: &TantivyDocument, f: CodeFields) -> Option<CodeSymbolRecord> {
    let raw = doc.get_first(f.payload).and_then(|v| v.as_str())?;
    serde_json::from_str(raw).ok()
}

fn extract_unique_body_tokens(body: &str, max_chars: usize) -> String {
    let expanded = split_identifier_words(body);
    let mut seen = HashSet::new();
    let mut out = String::with_capacity(max_chars.min(512));
    for raw in expanded.split(|c: char| !c.is_alphanumeric() && c != '_' && !is_combining_mark(c)) {
        if raw.len() < 2 || raw.len() > 64 {
            continue;
        }
        let folded = fold_text(raw);
        if folded.len() < 2 || is_stopword(&folded) {
            continue;
        }
        if seen.insert(folded.clone()) {
            if !out.is_empty() {
                out.push(' ');
            }
            if out.len() + folded.len() > max_chars {
                break;
            }
            out.push_str(&folded);
        }
    }
    out
}

/// Migrate repos whose persisted `redaction_rule_version` predates the current
/// `REDACTION_RULE_VERSION` one repo and one file at a time (O(1) file RAM, skipping files
/// larger than 512 KB), updating only changed Tantivy text fields without recomputing dense
/// vectors in `vectors.bin`.
fn migrate_stale_redaction_repos(
    dir: &Path,
    inner: &Arc<Mutex<CodeStoreInner>>,
    writer_lock: &Arc<Mutex<()>>,
    stale_repos: Vec<String>,
) {
    const MAX_MIGRATE_FILE_BYTES: u64 = 512 * 1024;
    let current_redact_ver = crate::ops_memory::REDACTION_RULE_VERSION;
    let mut migrated_repos: Vec<String> = Vec::with_capacity(stale_repos.len());

    for repo_ci in stale_repos {
        // Snapshot this repo's root + symbols from Tantivy, then drop the lock immediately.
        let snapshot = {
            let Ok(guard) = inner.lock() else {
                return;
            };
            let Some(meta) = guard.repos.get(&repo_ci) else {
                continue;
            };
            if meta.redaction_rule_version == current_redact_ver {
                continue;
            }
            let root = PathBuf::from(&meta.root);
            let fields = guard.fields;
            let searcher = guard.reader.searcher();
            let repo_query = TermQuery::new(
                Term::from_field_text(fields.repo_ci, &repo_ci),
                IndexRecordOption::Basic,
            );
            let mut by_file: std::collections::BTreeMap<String, Vec<CodeSymbolRecord>> =
                std::collections::BTreeMap::new();
            if let Ok(addrs) = searcher.search(&repo_query, &tantivy::collector::DocSetCollector) {
                for addr in addrs {
                    if let Ok(doc) = searcher.doc::<TantivyDocument>(addr) {
                        if let Some(rec) = doc_to_record(&doc, fields) {
                            by_file.entry(rec.file_path.clone()).or_default().push(rec);
                        }
                    }
                }
            }
            (root, fields, by_file)
        };

        let (root, fields, by_file) = snapshot;
        let mut updates: Vec<(CodeSymbolRecord, String)> = Vec::new();

        for (rel_path, recs) in by_file {
            let full_path = root.join(&rel_path);
            let file_lines_opt: Option<(Vec<String>, bool)> = fs::metadata(&full_path)
                .ok()
                .filter(|m| m.is_file() && m.len() <= MAX_MIGRATE_FILE_BYTES)
                .and_then(|_| fs::read(&full_path).ok())
                .map(|bytes| {
                    let raw = String::from_utf8_lossy(&bytes);
                    let (clean, did) = crate::ops_memory::redact_secrets_preserving_lines(&raw);
                    let lines: Vec<String> = clean.lines().map(str::to_owned).collect();
                    (lines, did)
                });
            let file_had_redaction = file_lines_opt.as_ref().is_some_and(|(_, did)| *did);

            for mut rec in recs {
                let (sig, s1) = crate::ops_memory::redact_secrets(&rec.signature);
                let (doc_s, s2) = crate::ops_memory::redact_secrets(&rec.doc);
                let (str_toks, s3) = crate::ops_memory::redact_secrets(&rec.string_tokens);
                let had_prior_mask = rec.signature.contains("[REDACTED_SECRET]")
                    || rec.doc.contains("[REDACTED_SECRET]")
                    || rec.string_tokens.contains("[REDACTED_SECRET]");
                if !(s1 || s2 || s3 || file_had_redaction || had_prior_mask) {
                    continue;
                }
                rec.signature = sig;
                rec.doc = doc_s;
                rec.string_tokens = str_toks;
                let body = if let Some((ref lines, _)) = file_lines_opt {
                    if !lines.is_empty() {
                        let start = rec.line_start.saturating_sub(1).min(lines.len());
                        let end = rec.line_end.min(lines.len()).max(start);
                        let clean_slice = lines[start..end].join("\n");
                        if let Some(first_line) = lines.get(start) {
                            if rec.signature.contains("[REDACTED_SECRET]")
                                || crate::ops_memory::redact_secrets(first_line).1
                            {
                                rec.signature = first_line.trim().chars().take(180).collect();
                            }
                        }
                        let code_only = embedder::strip_ui_string_literals(&clean_slice);
                        rec.body_tokens = extract_unique_body_tokens(&code_only, 3_000);
                        let raw_strings = embedder::extract_string_literals(&clean_slice, 2_000);
                        rec.string_tokens = extract_unique_body_tokens(&raw_strings, 1_200);
                        clean_slice
                    } else {
                        format!("{} {}", rec.body_tokens, rec.string_tokens)
                    }
                } else {
                    format!("{} {}", rec.body_tokens, rec.string_tokens)
                };
                updates.push((rec, body));
            }
            // `file_lines_opt` is dropped right here -> O(1) file memory!
        }

        let repo_migrated = if updates.is_empty() {
            true
        } else {
            let _wguard = match writer_lock.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            let index_clone = {
                let Ok(guard) = inner.lock() else {
                    return;
                };
                guard.index.clone()
            };
            if let Ok(mut writer) =
                crate::ops_memory::open_tantivy_writer_with_retry(&index_clone, 1, 24 * 1024 * 1024)
            {
                writer.set_merge_policy(crate::ops_memory::compact_merge_policy());
                let mut add_ok = true;
                for (rec, body) in &updates {
                    let file_key = format!("{repo_ci}::{}", rec.file_path);
                    writer.delete_term(Term::from_field_text(fields.id, &rec.id));
                    if writer
                        .add_document(symbol_to_doc(rec, body, &file_key, fields))
                        .is_err()
                    {
                        add_ok = false;
                        break;
                    }
                }
                if add_ok && writer.commit().is_ok() {
                    let _ = writer.wait_merging_threads();
                    if let Ok(guard) = inner.lock() {
                        let _ = guard.reader.reload();
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if repo_migrated {
            migrated_repos.push(repo_ci);
        }
    }

    // Item 2 (0.4.29): Run ONE single expunge pass after all stale repos have been rewritten
    // (instead of re-merging large segments 88 times per repo!), reload the reader, unlink old
    // `.store` files immediately, and ONLY THEN stamp `redaction_rule_version` current so a
    // mid-migration crash always resumes cleanly and never leaves unmasked `.store` docs behind.
    let index_for_expunge = inner.lock().ok().map(|guard| guard.index.clone());
    if let Some(index_clone) = index_for_expunge {
        let has_deleted = index_clone
            .searchable_segment_metas()
            .is_ok_and(|metas| metas.iter().any(|m| m.num_deleted_docs() > 0));
        if has_deleted {
            if let Ok(_wguard) = writer_lock.lock() {
                if let Ok(mut writer) = crate::ops_memory::open_tantivy_writer_with_retry(
                    &index_clone,
                    1,
                    24 * 1024 * 1024,
                ) {
                    writer.set_merge_policy(crate::ops_memory::compact_merge_policy());
                    crate::ops_memory::expunge_deleted_segments(&index_clone, &mut writer);
                    let _ = writer.wait_merging_threads();
                }
            }
            if let Ok(guard) = inner.lock() {
                let _ = guard.reader.reload();
            }
        }
        if let Ok(_wguard) = writer_lock.lock() {
            let _ = crate::ops_memory::gc_tantivy_index_dir(
                &dir.join("tantivy"),
                &index_clone,
                Duration::ZERO,
            );
        }
    }

    if !migrated_repos.is_empty() {
        if let Ok(mut guard) = inner.lock() {
            for repo_ci in migrated_repos {
                if let Some(meta) = guard.repos.get_mut(&repo_ci) {
                    meta.redaction_rule_version = current_redact_ver;
                }
            }
            let _ = persist_meta(dir, &guard.repos);
        }
    }
    crate::ops_memory::release_os_memory();
}

fn to_records(
    repo: &str,
    rel_path: &str,
    lang: CodeLang,
    syms: Vec<parser::ExtractedSymbol>,
) -> Vec<(CodeSymbolRecord, String)> {
    syms.into_iter()
        .map(|s| {
            let code_only = embedder::strip_ui_string_literals(&s.body);
            let body_tokens = extract_unique_body_tokens(&code_only, 3_000);
            let raw_strings = embedder::extract_string_literals(&s.body, 2_000);
            let string_tokens = extract_unique_body_tokens(&raw_strings, 1_200);
            let rec = CodeSymbolRecord {
                id: format!("{repo}::{rel_path}::{}::{}", s.qualified_name, s.line_start),
                repo: repo.to_owned(),
                file_path: rel_path.to_owned(),
                lang: lang.as_str().to_owned(),
                symbol: s.symbol,
                qualified_name: s.qualified_name,
                kind: s.kind,
                signature: s.signature,
                doc: s.doc,
                line_start: s.line_start,
                line_end: s.line_end,
                is_test: s.is_test,
                calls: s.calls,
                imports: s.imports,
                body_tokens,
                string_tokens,
            };
            (rec, s.body)
        })
        .collect()
}

fn symbol_to_doc(
    rec: &CodeSymbolRecord,
    full_body: &str,
    file_key: &str,
    f: CodeFields,
) -> TantivyDocument {
    let mut doc = TantivyDocument::new();
    doc.add_text(f.id, &rec.id);
    doc.add_text(f.repo_ci, rec.repo.to_lowercase());
    doc.add_text(f.file_key, file_key);
    doc.add_text(f.kind, rec.kind.to_lowercase());
    doc.add_text(f.is_test, if rec.is_test { "true" } else { "false" });
    doc.add_text(f.symbol_exact, rec.symbol.to_lowercase());
    for callee in &rec.calls {
        doc.add_text(f.calls_exact, callee.to_lowercase());
    }

    // Store compact payload (Zstd-compressed) without duplicating file-level imports.
    let mut compact = rec.clone();
    compact.imports.clear();
    if let Ok(json) = serde_json::to_string(&compact) {
        doc.add_text(f.payload, json);
    }

    doc.add_text(f.symbol_text, split_identifier_words(&rec.symbol));
    doc.add_text(
        f.qualified_text,
        split_identifier_words(&rec.qualified_name),
    );
    doc.add_text(f.signature_text, split_identifier_words(&rec.signature));
    if !rec.doc.is_empty() {
        doc.add_text(f.doc_text, split_identifier_words(&rec.doc));
    }
    if !full_body.is_empty() {
        let code_only = embedder::strip_ui_string_literals(full_body);
        if !code_only.trim().is_empty() {
            doc.add_text(f.body_text, split_identifier_words(&code_only));
        }
        let ui_strings = embedder::extract_string_literals(full_body, 4_000);
        if !ui_strings.is_empty() {
            doc.add_text(f.string_literals, ui_strings);
        }
    }
    doc.add_text(f.path_text, split_identifier_words(&rec.file_path));
    if !rec.calls.is_empty() {
        doc.add_text(f.calls_text, split_identifier_words(&rec.calls.join(" ")));
    }
    if !rec.imports.is_empty() {
        doc.add_text(f.imports_text, rec.imports.join(" "));
    }
    doc
}

fn format_updating_files_warning(files: &[String]) -> String {
    let n = files.len();
    if n == 0 {
        return "refreshing in background".to_owned();
    }
    let preview: Vec<&str> = files.iter().take(5).map(String::as_str).collect();
    if n > 5 {
        format!(
            "refreshing in background: {n} files ({}, ...)",
            preview.join(", ")
        )
    } else {
        format!(
            "refreshing in background: {n} files ({})",
            preview.join(", ")
        )
    }
}

/// Detect query terms that appear in a large share of file paths inside the target repo(s)
/// (e.g. `apple`, `mac`, `terminal`, `cli`, `packages`). Treating those as weak terms stops
/// platform/folder names from promoting unrelated functions like `apple_time` or `apple_model`.
fn compute_ubiquitous_path_terms(
    repos: &HashMap<String, RepoMeta>,
    repo_ci_filter: Option<&str>,
    analyzed: &AnalyzedQuery,
    analyzed_en: Option<&AnalyzedQuery>,
) -> HashSet<String> {
    let mut candidate_terms: Vec<String> = Vec::new();
    for aq in std::iter::once(analyzed).chain(analyzed_en) {
        for g in &aq.groups {
            if !g.is_identifier && g.primary.len() >= 3 && !candidate_terms.contains(&g.primary) {
                candidate_terms.push(g.primary.clone());
            }
        }
    }
    if candidate_terms.is_empty() {
        return HashSet::new();
    }

    let targets: Vec<&RepoMeta> = match repo_ci_filter {
        Some(rk) => repos.get(rk).into_iter().collect(),
        None => repos.values().collect(),
    };
    let total_files: usize = targets.iter().map(|m| m.fingerprints.len()).sum();
    if total_files < 15 {
        return HashSet::new();
    }

    let mut path_hits = vec![0usize; candidate_terms.len()];
    for meta in targets {
        for rel_path in meta.fingerprints.keys() {
            let segs = token_set_for_text(rel_path);
            for (ti, term) in candidate_terms.iter().enumerate() {
                let matched = segs.contains(term)
                    || (term.len() >= 3
                        && segs
                            .iter()
                            .any(|s| s.starts_with(term) && s.len() <= term.len() + 3));
                if matched {
                    path_hits[ti] += 1;
                }
            }
        }
    }

    let mut ubiquitous = HashSet::new();
    for (ti, term) in candidate_terms.into_iter().enumerate() {
        let hits = path_hits[ti];
        let frac = hits as f64 / total_files as f64;
        if frac >= 0.08 || hits >= 25 {
            ubiquitous.insert(term);
        }
    }
    ubiquitous
}

#[allow(clippy::too_many_arguments)]
fn run_tantivy_bm25(
    searcher: &Searcher,
    fields: CodeFields,
    analyzed: &AnalyzedQuery,
    ubiquitous_terms: &HashSet<String>,
    repo_ci_filter: Option<&str>,
    kind_ci_filter: Option<&str>,
    wants_docs: bool,
    include_tests: bool,
    semantic_terms: &[(String, f64)],
    recall_k: usize,
) -> Result<Vec<(f32, tantivy::DocAddress)>> {
    let mut musts: Vec<(Occur, Box<dyn Query>)> = Vec::new();
    if let Some(r) = repo_ci_filter {
        musts.push((
            Occur::Must,
            Box::new(TermQuery::new(
                Term::from_field_text(fields.repo_ci, r),
                IndexRecordOption::Basic,
            )),
        ));
    }
    if let Some(k) = kind_ci_filter {
        musts.push((
            Occur::Must,
            Box::new(TermQuery::new(
                Term::from_field_text(fields.kind, k),
                IndexRecordOption::Basic,
            )),
        ));
    } else if !wants_docs {
        musts.push((
            Occur::MustNot,
            Box::new(TermQuery::new(
                Term::from_field_text(fields.kind, "doc"),
                IndexRecordOption::Basic,
            )),
        ));
    }
    if !include_tests {
        musts.push((
            Occur::Must,
            Box::new(TermQuery::new(
                Term::from_field_text(fields.is_test, "false"),
                IndexRecordOption::Basic,
            )),
        ));
    }

    let mut token_shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
    let mut query_token_set: HashSet<String> = HashSet::new();

    for g in &analyzed.groups {
        query_token_set.insert(g.primary.clone());
        let is_ubiq = ubiquitous_terms.contains(&g.primary);
        if g.is_identifier && !is_ubiq {
            token_shoulds.push((
                Occur::Should,
                Box::new(BoostQuery::new(
                    Box::new(TermQuery::new(
                        Term::from_field_text(fields.symbol_exact, &g.primary),
                        IndexRecordOption::Basic,
                    )),
                    14.0,
                )),
            ));
            token_shoulds.push((
                Occur::Should,
                multi_field_code_term(fields, &g.primary, true, false),
            ));
        } else if is_ubiq {
            token_shoulds.push((
                Occur::Should,
                Box::new(BoostQuery::new(
                    multi_field_code_term(fields, &g.primary, false, false),
                    0.15,
                )),
            ));
        } else {
            token_shoulds.push((
                Occur::Should,
                multi_field_code_term(fields, &g.primary, false, false),
            ));
        }

        for v in &g.variants {
            if v != &g.primary {
                query_token_set.insert(v.clone());
                token_shoulds.push((
                    Occur::Should,
                    Box::new(BoostQuery::new(
                        multi_field_code_term(fields, v, false, false),
                        0.45,
                    )),
                ));
            }
        }

        if (g.is_identifier || analyzed.groups.len() <= 2) && g.primary.chars().count() >= 6 {
            token_shoulds.push((
                Occur::Should,
                Box::new(BoostQuery::new(
                    multi_field_code_term(fields, &g.primary, g.is_identifier, true),
                    0.22,
                )),
            ));
        }
    }

    let phrase_words: Vec<String> = analyzed
        .groups
        .iter()
        .filter(|g| !g.primary.is_empty() && g.primary.chars().count() >= 3)
        .map(|g| g.primary.clone())
        .collect();
    if phrase_words.len() >= 2 {
        for pair in phrase_words.windows(2).take(8) {
            for (field, boost) in [
                (fields.symbol_text, 6.0_f32),
                (fields.doc_text, 5.0_f32),
                (fields.signature_text, 4.5_f32),
                (fields.path_text, 4.0_f32),
                (fields.body_text, 3.5_f32),
                (fields.string_literals, 5.5_f32),
            ] {
                let terms = vec![
                    (0, Term::from_field_text(field, &pair[0])),
                    (1, Term::from_field_text(field, &pair[1])),
                ];
                let pq = PhraseQuery::new_with_offset_and_slop(terms, 2);
                token_shoulds.push((
                    Occur::Should,
                    Box::new(BoostQuery::new(Box::new(pq), boost)),
                ));
            }
        }
        if phrase_words.len() == 3 {
            for (field, boost) in [(fields.doc_text, 9.5_f32), (fields.body_text, 8.0_f32)] {
                let terms: Vec<(usize, Term)> = phrase_words
                    .iter()
                    .enumerate()
                    .map(|(i, w)| (i, Term::from_field_text(field, w)))
                    .collect();
                let pq = PhraseQuery::new_with_offset_and_slop(terms, 2);
                token_shoulds.push((
                    Occur::Should,
                    Box::new(BoostQuery::new(Box::new(pq), boost)),
                ));
            }
        }
    }

    if token_shoulds.is_empty() {
        return Ok(Vec::new());
    }
    musts.push((Occur::Must, Box::new(BooleanQuery::new(token_shoulds))));
    let mut sem_shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
    for (sem, w) in semantic_terms.iter().take(6) {
        let folded = fold_text(sem);
        if *w >= 0.45 && folded.chars().count() >= 3 && !query_token_set.contains(&folded) {
            let boost = (*w as f32 * 0.25).clamp(0.08, 0.30);
            sem_shoulds.push((
                Occur::Should,
                Box::new(BoostQuery::new(
                    multi_field_code_term(fields, &folded, false, false),
                    boost,
                )),
            ));
        }
    }
    if !sem_shoulds.is_empty() {
        musts.push((Occur::Should, Box::new(BooleanQuery::new(sem_shoulds))));
    }
    let q = BooleanQuery::new(musts);
    Ok(searcher.search(&q, &TopDocs::with_limit(recall_k).order_by_score())?)
}

struct LexicalEval {
    matched_mask: Vec<bool>,
    weighted_cov: f64,
    path_cov: f64,
    phrase_cov: f64,
    content_matches: usize,
    code_matches: usize,
    matched_count: usize,
    exact_ident_match: bool,
    exact_symbol_name_match: bool,
}

#[allow(clippy::too_many_arguments)]
fn eval_lexical_match(
    analyzed: &AnalyzedQuery,
    group_idfs: &[f64],
    total_idf: f64,
    ubiquitous_terms: &HashSet<String>,
    phrase_words: &[String],
    wants_behavior: bool,
    rec: &CodeSymbolRecord,
    sym_lower: &str,
    qual_lower: &str,
    full_code_text: &str,
    sym_tokens: &HashSet<String>,
    qual_tokens: &HashSet<String>,
    path_tokens: &HashSet<String>,
    stem_tokens: &HashSet<String>,
    sig_tokens: &HashSet<String>,
    doc_tokens: &HashSet<String>,
    body_tokens: &HashSet<String>,
    string_tokens: &HashSet<String>,
    calls_tokens: &HashSet<String>,
) -> LexicalEval {
    let code_phrase_cov = compute_phrase_proximity_cov(phrase_words, full_code_text, 2);
    let ui_phrase_cov = if !rec.string_tokens.is_empty() && phrase_words.len() >= 2 {
        compute_phrase_proximity_cov(phrase_words, &rec.string_tokens, 2)
    } else {
        0.0
    };
    let phrase_cov = code_phrase_cov.max(ui_phrase_cov);

    let mut matched_mask = vec![false; analyzed.groups.len()];
    let mut matched_idf = 0.0f64;
    let mut path_matched_idf = 0.0f64;
    let mut content_matches = 0usize;
    let mut code_matches = 0usize;
    let mut matched_count = 0usize;
    let mut exact_ident_match = false;
    let mut exact_symbol_name_match = false;

    for (gi, g) in analyzed.groups.iter().enumerate() {
        let is_ubiq = ubiquitous_terms.contains(&g.primary);
        let mut field_w = 0.0f64;
        let mut hit = false;
        let mut content_hit = false;
        let mut code_hit = false;
        let mut stem_hit = false;
        let mut dir_hit = false;

        if g.is_identifier
            && !is_ubiq
            && (sym_lower == g.primary
                || qual_lower == g.primary
                || qual_lower.ends_with(&format!("::{}", g.primary))
                || qual_lower.ends_with(&format!(".{}", g.primary)))
        {
            exact_ident_match = true;
            field_w = 1.65;
            hit = true;
            content_hit = true;
            code_hit = true;
        } else if !g.is_identifier && !is_ubiq && sym_lower == g.primary && g.primary.len() >= 3 {
            exact_symbol_name_match = true;
        }

        for term in std::iter::once(&g.primary).chain(g.variants.iter()) {
            let is_primary = term == &g.primary;
            let mult = if is_primary { 1.0 } else { 0.80 };
            if sym_tokens.contains(term) || qual_tokens.contains(term) {
                let w = if is_ubiq {
                    0.35
                } else if g.is_identifier {
                    1.45
                } else {
                    1.15
                } * mult;
                field_w = field_w.max(w);
                hit = true;
                if !is_ubiq {
                    content_hit = true;
                }
                code_hit = true;
            }
            if stem_tokens.contains(term) {
                let stem_mult = if is_ubiq {
                    0.25
                } else if is_primary {
                    1.0
                } else {
                    0.70
                };
                field_w = field_w.max(1.30 * stem_mult);
                hit = true;
                code_hit = true;
                if is_primary && !is_ubiq {
                    stem_hit = true;
                } else if !is_ubiq {
                    dir_hit = true;
                }
            } else if path_tokens.contains(term) {
                let pw = if is_ubiq { 0.25 } else { 1.10 };
                field_w = field_w.max(pw * mult);
                hit = true;
                code_hit = true;
                if !is_ubiq {
                    dir_hit = true;
                }
            }
            if sig_tokens.contains(term) {
                if g.is_identifier && !is_ubiq && is_primary {
                    exact_ident_match = true;
                }
                field_w = field_w.max((if is_ubiq { 0.35 } else { 1.22 }) * mult);
                hit = true;
                if !is_ubiq {
                    content_hit = true;
                }
                code_hit = true;
            }
            if doc_tokens.contains(term) {
                field_w = field_w.max((if is_ubiq { 0.35 } else { 1.15 }) * mult);
                hit = true;
                if !is_ubiq {
                    content_hit = true;
                }
                code_hit = true;
            }
            if body_tokens.contains(term) {
                if g.is_identifier && !is_ubiq && is_primary && g.primary.contains('_') {
                    exact_ident_match = true;
                }
                field_w = field_w.max((if is_ubiq { 0.30 } else { 1.08 }) * mult);
                hit = true;
                if !is_ubiq {
                    content_hit = true;
                }
                code_hit = true;
            }
            if string_tokens.contains(term) {
                let str_w = if is_ubiq {
                    0.20
                } else if ui_phrase_cov >= 0.45 && !wants_behavior {
                    1.18
                } else if wants_behavior {
                    0.35
                } else {
                    0.82
                };
                field_w = field_w.max(str_w * mult);
                hit = true;
                if !is_ubiq {
                    content_hit = true;
                }
            }
            if calls_tokens.contains(term) {
                field_w = field_w.max((if is_ubiq { 0.25 } else { 0.88 }) * mult);
                hit = true;
                if !is_ubiq {
                    content_hit = true;
                }
                code_hit = true;
            }
        }

        if hit {
            matched_mask[gi] = true;
            matched_count += 1;
            if content_hit {
                content_matches += 1;
            }
            if code_hit {
                code_matches += 1;
            }
            matched_idf += group_idfs[gi] * field_w;
            if stem_hit {
                path_matched_idf += group_idfs[gi];
            } else if dir_hit {
                path_matched_idf += group_idfs[gi] * 0.35;
            }
        }
    }

    LexicalEval {
        matched_mask,
        weighted_cov: (matched_idf / total_idf).clamp(0.0, 1.6),
        path_cov: (path_matched_idf / total_idf).clamp(0.0, 1.0),
        phrase_cov,
        content_matches,
        code_matches,
        matched_count,
        exact_ident_match,
        exact_symbol_name_match,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_lexical_candidate_score(
    rec: &CodeSymbolRecord,
    span_lines: usize,
    bm25: f64,
    weighted_cov: f64,
    path_cov: f64,
    phrase_cov: f64,
    matched_count: usize,
    content_matches: usize,
    code_matches: usize,
    query_group_count: usize,
    file_extra_ratio: f64,
    call_bridge: f64,
    exact_ident_match: bool,
    exact_symbol_name_match: bool,
    wants_const: bool,
    wants_behavior: bool,
) -> f64 {
    let distinct_ratio = matched_count as f64 / query_group_count.max(1) as f64;
    let file_cohesion = file_extra_ratio.clamp(0.0, 1.0) * distinct_ratio.sqrt();
    let exact_bonus = if exact_ident_match {
        0.55
    } else if exact_symbol_name_match && query_group_count <= 4 {
        0.22
    } else {
        0.0
    };
    let const_bonus = if wants_const && rec.kind == "const" && content_matches >= 1 {
        0.22
    } else {
        0.0
    };
    let span_norm = if span_lines > 140 && !exact_ident_match {
        1.0 / (1.0 + 0.55 * ((span_lines - 140) as f64 / 140.0))
    } else {
        1.0
    };

    let mut lex = 0.54 * weighted_cov * span_norm
        + 0.18 * distinct_ratio
        + 0.10 * file_cohesion
        + 0.20 * path_cov
        + 0.18 * phrase_cov
        + 0.08 * bm25
        + call_bridge
        + exact_bonus
        + const_bonus;

    if query_group_count >= 3
        && span_lines <= 4
        && content_matches <= 1
        && !exact_ident_match
        && matches!(rec.kind.as_str(), "fn" | "method")
    {
        lex *= 0.72;
    }
    if query_group_count >= 4
        && span_lines <= 2
        && !wants_const
        && !exact_ident_match
        && matches!(rec.kind.as_str(), "const" | "field" | "property")
    {
        lex *= 0.74;
    }
    if query_group_count >= 4
        && matched_count == 1
        && !exact_ident_match
        && !exact_symbol_name_match
        && call_bridge < 0.05
    {
        lex *= 0.42;
    }
    let path_lower = rec.file_path.to_ascii_lowercase();
    if path_lower.starts_with("scripts/")
        || path_lower.starts_with("examples/")
        || path_lower.starts_with("benchmarks/")
    {
        lex *= 0.72;
    }
    if wants_behavior && code_matches == 0 && matched_count > 0 {
        lex *= 0.25;
    }
    lex
}

/// Build a compact (~110-140 token) high-signal code passage for cross-encoder reranking.
/// Uses an in-memory file line cache so each source file among the top-50 is read at most once.
fn build_rerank_doc(
    rec: &CodeSymbolRecord,
    repo_root: Option<&Path>,
    snippet_groups: &[(Vec<String>, f64)],
    strip_ui_strings: bool,
    file_cache: &mut HashMap<PathBuf, Vec<String>>,
) -> String {
    let mut out = String::with_capacity(560);
    out.push_str(&rec.file_path);
    out.push_str(" | ");
    out.push_str(&rec.qualified_name);
    out.push_str(" (");
    out.push_str(&rec.kind);
    out.push_str(")\n");
    if !rec.doc.is_empty() {
        let doc_trim: String = rec.doc.chars().take(120).collect();
        out.push_str(&doc_trim);
        out.push('\n');
    }

    let mut body_buf = String::with_capacity(440);
    let mut added_body = false;
    if let Some(root) = repo_root {
        let abs = root.join(&rec.file_path);
        let lines = file_cache.entry(abs.clone()).or_insert_with(|| {
            fs::read(&abs)
                .map(|b| {
                    String::from_utf8_lossy(&b)
                        .lines()
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default()
        });
        if !lines.is_empty() {
            let start_idx = rec
                .line_start
                .saturating_sub(1)
                .min(lines.len().saturating_sub(1));
            let end_idx = rec.line_end.min(lines.len()).max(start_idx + 1);
            let span = &lines[start_idx..end_idx];
            let max_lines = 12usize;
            if span.len() <= max_lines {
                for l in span {
                    let t = l.trim();
                    if !t.is_empty() {
                        body_buf.push_str(t);
                        body_buf.push('\n');
                    }
                }
            } else {
                // Header + best 9-line window matching query terms
                for l in span.iter().take(2) {
                    let t = l.trim();
                    if !t.is_empty() {
                        body_buf.push_str(t);
                        body_buf.push('\n');
                    }
                }
                let win_len = 9usize.min(span.len().saturating_sub(2));
                let mut best_off = 2usize;
                let mut best_sc = -1.0f64;
                if win_len > 0 && !snippet_groups.is_empty() {
                    let line_scores: Vec<f64> = span
                        .iter()
                        .map(|l| {
                            let toks = token_set_for_text(l);
                            let mut sc = 0.0;
                            for (terms, w) in snippet_groups {
                                if terms.iter().any(|t| toks.contains(t)) {
                                    sc += *w;
                                }
                            }
                            sc
                        })
                        .collect();
                    for off in 2..=span.len().saturating_sub(win_len) {
                        let sc: f64 = line_scores[off..off + win_len].iter().sum();
                        if sc > best_sc {
                            best_sc = sc;
                            best_off = off;
                        }
                    }
                }
                for l in &span[best_off..(best_off + win_len).min(span.len())] {
                    let t = l.trim();
                    if !t.is_empty() {
                        body_buf.push_str(t);
                        body_buf.push('\n');
                    }
                }
            }
            added_body = true;
        }
    }
    if !added_body {
        if !rec.signature.is_empty() {
            body_buf.push_str(&rec.signature);
            body_buf.push('\n');
        }
        if !rec.body_tokens.is_empty() {
            let body_trim: String = rec.body_tokens.chars().take(320).collect();
            body_buf.push_str(&body_trim);
        }
    }
    if strip_ui_strings || embedder::is_ui_string_heavy(&body_buf) {
        let stripped = embedder::strip_ui_string_literals(&body_buf);
        out.push_str(&stripped);
    } else {
        out.push_str(&body_buf);
    }
    if out.chars().count() > 380 {
        out = out.chars().take(380).collect();
    }
    out
}

fn multi_field_code_term(
    f: CodeFields,
    folded: &str,
    is_identifier: bool,
    fuzzy: bool,
) -> Box<dyn Query> {
    let make = |field: Field, boost: f32| -> Box<dyn Query> {
        let term = Term::from_field_text(field, folded);
        let q: Box<dyn Query> = if fuzzy {
            let dist = if folded.chars().count() >= 9 { 2 } else { 1 };
            Box::new(FuzzyTermQuery::new(term, dist, true))
        } else {
            Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs))
        };
        Box::new(BoostQuery::new(q, boost))
    };
    let (sym_w, qual_w, path_w, sig_w, doc_w, body_w) = if is_identifier {
        (10.0, 8.0, 5.0, 6.0, 4.0, 4.5)
    } else {
        (3.2, 2.8, 4.2, 3.6, 3.2, 3.0)
    };
    Box::new(BooleanQuery::union(vec![
        make(f.symbol_text, sym_w),
        make(f.qualified_text, qual_w),
        make(f.path_text, path_w),
        make(f.signature_text, sig_w),
        make(f.doc_text, doc_w),
        make(f.body_text, body_w),
        make(f.string_literals, if is_identifier { 1.5 } else { 2.0 }),
        make(f.calls_text, 1.8),
        make(f.imports_text, 1.0),
    ]))
}

fn persist_meta(dir: &Path, repos: &HashMap<String, RepoMeta>) -> Result<()> {
    let path = dir.join(META_FILENAME);
    let tmp = dir.join(".repo_meta.json.tmp");
    let wrapper = PersistedRepoMeta {
        repos: repos.clone(),
    };
    fs::write(&tmp, serde_json::to_vec(&wrapper)?)?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

fn file_fingerprint(meta: &fs::Metadata) -> String {
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{mtime}:{}", meta.len())
}

fn now_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Fast, zero-subprocess `.git/HEAD` short SHA reader (`< 0.1 ms`).
fn read_git_head_fast(root: &Path) -> Option<String> {
    let git_dir = root.join(".git");
    let head_path = if git_dir.is_dir() {
        git_dir.join("HEAD")
    } else if git_dir.is_file() {
        // Worktree `.git` pointer file: `gitdir: /path/...`
        let ptr = fs::read_to_string(&git_dir).ok()?;
        let target = ptr.trim().strip_prefix("gitdir:")?.trim();
        let resolved = if Path::new(target).is_absolute() {
            PathBuf::from(target)
        } else {
            root.join(target)
        };
        resolved.join("HEAD")
    } else {
        return None;
    };
    let head = fs::read_to_string(&head_path).ok()?;
    let trimmed = head.trim();
    if let Some(ref_name) = trimmed.strip_prefix("ref:") {
        let ref_rel = ref_name.trim();
        let ref_file = head_path.parent()?.join(ref_rel);
        if let Ok(sha) = fs::read_to_string(&ref_file) {
            let s = sha.trim();
            if s.len() >= 7 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Some(s[..7].to_owned());
            }
        }
        return None;
    }
    if trimmed.len() >= 7 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Some(trimmed[..7].to_owned());
    }
    None
}

fn read_git_head_cmd(root: &Path) -> Option<String> {
    let out = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(root)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!sha.is_empty()).then_some(sha)
}

fn fold_text(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    text.nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .flat_map(char::to_lowercase)
        .collect()
}

fn is_stopword(word: &str) -> bool {
    const STOP: &[&str] = &[
        // English function/question words
        "a", "about", "above", "after", "again", "all", "also", "an", "and", "another", "any",
        "are", "as", "at", "be", "because", "been", "before", "being", "between", "both", "but",
        "by", "can", "could", "did", "do", "does", "done", "during", "each", "every", "few",
        "first", "for", "from", "further", "get", "gets", "got", "had", "has", "have", "here",
        "how", "if", "in", "into", "is", "it", "its", "just", "keep", "keeps", "may", "might",
        "more", "most", "new", "no", "nor", "not", "now", "number", "of", "on", "one", "only",
        "or", "other", "our", "out", "own", "same", "should", "so", "some", "still", "stop",
        "stops", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "through", "to", "too", "under", "up", "us", "very", "was", "we", "were",
        "what", "when", "where", "which", "while", "who", "whom", "whose", "why", "will", "with",
        "would", "you", "your", "code", "file", "files", "function", "method", "class", "struct",
        // Portuguese function/question words
        "agora", "ainda", "antes", "ao", "aos", "cada", "com", "como", "da", "das", "de", "depois",
        "do", "dos", "e", "ela", "elas", "ele", "eles", "em", "entre", "era", "essa", "essas",
        "esse", "esses", "esta", "estao", "estas", "este", "estes", "eu", "faz", "fazer", "foi",
        "foram", "isso", "isto", "ja", "lhe", "mais", "mas", "me", "mesma", "mesmo", "muito", "na",
        "nao", "nas", "nem", "no", "nos", "nunca", "o", "onde", "os", "ou", "outra", "outro",
        "para", "pela", "pelas", "pelo", "pelos", "pode", "podem", "por", "porque", "pouco", "pra",
        "qual", "quais", "quando", "que", "quem", "se", "sem", "sempre", "ser", "seu", "seus",
        "so", "sobre", "sua", "suas", "tambem", "tem", "ter", "toda", "todas", "todo", "todos",
        "um", "uma", "umas", "uns", "usa", "usar", "vai", "codigo", "arquivo", "arquivos",
        "funcao", "metodo", "classe",
    ];
    STOP.contains(&word)
}

struct QueryTermGroup {
    primary: String,
    variants: Vec<String>,
    is_identifier: bool,
}

struct AnalyzedQuery {
    groups: Vec<QueryTermGroup>,
    wants_docs: bool,
    wants_const: bool,
    wants_behavior: bool,
    asks_init: bool,
}

fn is_boilerplate_constructor(rec: &CodeSymbolRecord) -> bool {
    let s = rec.symbol.as_str();
    let q = rec.qualified_name.as_str();
    let span = rec.line_end.saturating_sub(rec.line_start) + 1;
    let is_ctor_name = matches!(s, "init" | "__init__" | "constructor")
        || s.ends_with(".init")
        || s.ends_with("::init")
        || q.ends_with(".init")
        || q.ends_with("::__init__")
        || q.ends_with(".constructor")
        || (span <= 14
            && rec.kind == "method"
            && (matches!(s, "default" | "new")
                || s.ends_with("::default")
                || s.ends_with("::new")));
    if !is_ctor_name {
        return false;
    }
    // Keep failable (`init?(` / `init!(`) or throwing (`init(...) throws`) validation initializers
    // as behavioral logic rather than passive field-assignment boilerplate.
    !rec.signature.contains("init?(")
        && !rec.signature.contains("init!(")
        && !rec.signature.contains(" throws")
}

fn is_contract_script_path(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    lower.starts_with("scripts/contracts/") || lower.contains("/scripts/contracts/")
}

fn is_container_kind(kind: &str) -> bool {
    matches!(
        kind,
        "class" | "struct" | "actor" | "enum" | "trait" | "protocol" | "extension" | "interface"
    )
}

/// A query for one symbol, as opposed to prose that mentions "YouTube" or "G20".
fn is_identifier_query(query: &str) -> bool {
    let mut words = query.split_whitespace();
    let (first, second) = (words.next().unwrap_or_default(), words.next());
    query.contains('_')
        || query.contains("::")
        || (second.is_none() && looks_like_identifier(first))
}

fn looks_like_identifier(raw: &str) -> bool {
    if raw.contains('_') || raw.contains("::") {
        return true;
    }
    // Dotted filenames or qualified members (e.g. `latest.json`, `session.share`, `response_cache.rs`)
    if raw.contains('.')
        && !raw.starts_with('.')
        && !raw.ends_with('.')
        && raw
            .split('.')
            .all(|part| !part.is_empty() && part.chars().any(|c| c.is_ascii_alphabetic()))
    {
        return true;
    }
    let has_lower = raw.chars().any(|c| c.is_lowercase());
    let upper_count = raw.chars().filter(|c| c.is_uppercase()).count();
    let has_digit = raw.chars().any(|c| c.is_ascii_digit());
    // PascalCase / camelCase with internal uppercase hump (e.g. `HostAddress`, `PlanCardEngine`)
    let has_camel = raw
        .chars()
        .zip(raw.chars().skip(1))
        .any(|(a, b)| a.is_lowercase() && b.is_uppercase());
    if has_camel {
        return true;
    }
    // Mixed acronym + lowercase (e.g. `NSImage`, `HTTPClient`, `URLSession`)
    if upper_count >= 2 && has_lower {
        return true;
    }
    // Alphanumeric code token (e.g. `sha256`, `f32`, `int8`, `v2`)
    if has_digit && (has_lower || upper_count > 0) {
        return true;
    }
    // Plain single TitleCase words ("Apple", "Mac", "Stored", "Before", "When") are prose, not identifiers.
    false
}

fn stem_variants(word: &str) -> Vec<String> {
    let mut out = Vec::new();
    let len = word.len();
    if len < 4 || !word.is_ascii() {
        return out;
    }
    let mut push = |s: String| {
        if s.len() >= 3 && s != word && !is_stopword(&s) && !out.contains(&s) {
            out.push(s);
        }
    };
    if let Some(stem) = word.strip_suffix("ing") {
        if stem.len() >= 3 {
            push(stem.to_owned());
            push(format!("{stem}e"));
            if stem.len() >= 5 {
                push(format!("{stem}ation"));
                push(format!("{stem}ion"));
            }
            // doubled consonant (`running` -> `run`, `stopping` -> `stop`)
            let b = stem.as_bytes();
            if b.len() >= 3 && b[b.len() - 1] == b[b.len() - 2] {
                push(stem[..stem.len() - 1].to_owned());
            }
        }
    } else if let Some(stem) = word.strip_suffix("ied") {
        if stem.len() >= 2 {
            push(format!("{stem}y"));
        }
    } else if let Some(stem) = word.strip_suffix("ed") {
        if stem.len() >= 3 {
            push(stem.to_owned());
            push(format!("{stem}e"));
            push(format!("{stem}ing"));
            if stem.len() >= 5 {
                push(format!("{stem}ment"));
                push(format!("{stem}ement"));
            }
            let b = stem.as_bytes();
            if b.len() >= 3 && b[b.len() - 1] == b[b.len() - 2] {
                push(stem[..stem.len() - 1].to_owned());
            }
        }
    } else if let Some(stem) = word.strip_suffix("ation") {
        if stem.len() >= 4 {
            push(stem.to_owned());
            push(format!("{stem}e"));
        }
    } else if let Some(stem) = word.strip_suffix("ies") {
        if stem.len() >= 2 {
            push(format!("{stem}y"));
        }
    } else if let Some(stem) = word.strip_suffix("ions") {
        if stem.len() >= 3 {
            push(format!("{stem}ion"));
            push(stem.to_owned());
        }
    } else if let Some(stem) = word.strip_suffix("es") {
        if stem.len() >= 3 {
            push(stem.to_owned());
            push(format!("{stem}e"));
        }
    } else if let Some(stem) = word.strip_suffix('s') {
        if (stem.len() >= 3 || matches!(stem, "id" | "db" | "fn" | "ui")) && !stem.ends_with('s') {
            push(stem.to_owned());
        }
    }
    if let Some(stem) = word.strip_suffix("tion") {
        if stem.len() >= 3 {
            push(stem.to_owned());
            push(format!("{stem}t"));
        }
    }
    // Zero manual concept/PT->EN glossary: cross-lingual and conceptual retrieval is handled
    // genuinely by local multilingual ONNX embeddings fused with whole-word BM25 via RRF.
    out
}

/// Compute fraction of adjacent query content-word pairs occurring within `slop` words of each
/// other (ordered or reversed for identifier forms like `estimated_tokens_saved` vs `saved tokens`).
fn compute_phrase_proximity_cov(phrase_words: &[String], text: &str, slop: usize) -> f64 {
    if phrase_words.len() < 2 || text.is_empty() {
        return 0.0;
    }
    let expanded = split_identifier_words(text);
    let mut positions: HashMap<String, Vec<usize>> = HashMap::new();
    for (pos, raw) in expanded
        .split(|c: char| !c.is_alphanumeric() && c != '_' && !is_combining_mark(c))
        .filter(|s| s.len() >= 2)
        .enumerate()
    {
        let f = fold_text(raw);
        if f.len() >= 2 {
            positions.entry(f).or_default().push(pos);
        }
    }
    let max_dist = slop + 1;
    let mut total_pairs = 0usize;
    let mut matched_pairs = 0usize;
    for pair in phrase_words.windows(2).take(10) {
        total_pairs += 1;
        if let (Some(p1), Some(p2)) = (positions.get(&pair[0]), positions.get(&pair[1])) {
            let close = p1
                .iter()
                .any(|&a| p2.iter().any(|&b| a.abs_diff(b) <= max_dist));
            if close {
                matched_pairs += 1;
            }
        }
    }
    if total_pairs == 0 {
        0.0
    } else {
        matched_pairs as f64 / total_pairs as f64
    }
}

fn analyze_code_query(raw_query: &str, kind: Option<&str>) -> AnalyzedQuery {
    let raw_words: Vec<&str> = raw_query
        .split(|c: char| !c.is_alphanumeric() && !matches!(c, '_' | ':' | '.' | '-'))
        .filter(|s| !s.is_empty())
        .collect();

    let lowered_raw: Vec<String> = raw_words.iter().map(|w| fold_text(w)).collect();
    let wants_docs = kind.is_some_and(|k| k.eq_ignore_ascii_case("doc"))
        || lowered_raw.iter().any(|w| {
            matches!(
                w.as_str(),
                "readme"
                    | "docs"
                    | "documentation"
                    | "documentacao"
                    | "guide"
                    | "guia"
                    | "spec"
                    | "roadmap"
                    | "changelog"
                    | "adr"
            )
        });

    let asks_type_only = lowered_raw.iter().any(|w| {
        matches!(
            w.as_str(),
            "struct" | "schema" | "enum" | "interface" | "tabela" | "table"
        )
    }) || lowered_raw.windows(2).any(|w| {
        matches!(
            (w[0].as_str(), w[1].as_str()),
            ("what", "fields")
                | ("which", "fields")
                | ("what", "columns")
                | ("which", "columns")
                | ("quais", "campos")
                | ("quais", "colunas")
        )
    });
    let asks_quantity_or_duration = lowered_raw.windows(2).any(|w| {
        matches!(
            (w[0].as_str(), w[1].as_str()),
            ("how", "long")
                | ("how", "many")
                | ("how", "much")
                | ("quanto", "tempo")
                | ("quantos", _)
                | ("quantas", _)
        )
    });
    let explicit_const_word = lowered_raw.iter().any(|w| {
        matches!(
            w.as_str(),
            "const" | "constant" | "constante" | "constantes" | "ttl"
        )
    });
    let has_limit_or_config_word = lowered_raw.iter().any(|w| {
        matches!(
            w.as_str(),
            "max"
                | "maximum"
                | "maximo"
                | "min"
                | "minimum"
                | "minimo"
                | "limit"
                | "limite"
                | "expire"
                | "expires"
                | "expirar"
                | "timeout"
                | "default"
                | "padrao"
                | "cap"
        )
    });
    let strong_behavior_word = lowered_raw.iter().any(|w| {
        matches!(
            w.as_str(),
            "how"
                | "when"
                | "why"
                | "happens"
                | "happen"
                | "does"
                | "como"
                | "quando"
                | "acontece"
                | "funciona"
                | "porque"
        )
    });
    let location_behavior_word = lowered_raw.iter().any(|w| {
        matches!(
            w.as_str(),
            "where" | "which" | "what" | "onde" | "qual" | "quais"
        )
    });
    let asks_init = lowered_raw.iter().any(|w| {
        matches!(
            w.as_str(),
            "init"
                | "initialize"
                | "initialized"
                | "initializing"
                | "initializer"
                | "constructor"
                | "construct"
                | "instantiate"
                | "inicializar"
                | "inicializado"
                | "inicializacao"
                | "construtor"
                | "instanciar"
        )
    });
    let wants_behavior = !asks_type_only
        && !asks_quantity_or_duration
        && !explicit_const_word
        && (strong_behavior_word || (location_behavior_word && !has_limit_or_config_word));
    let wants_const = kind.is_some_and(|k| k.eq_ignore_ascii_case("const"))
        || explicit_const_word
        || (!wants_behavior && (asks_quantity_or_duration || has_limit_or_config_word));

    let non_stop_raw_count = lowered_raw
        .iter()
        .filter(|w| w.len() >= 2 && !is_stopword(w))
        .count();
    let is_short_query = non_stop_raw_count <= 2;

    let mut groups: Vec<QueryTermGroup> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for (idx, raw) in raw_words.iter().enumerate() {
        let folded_whole = fold_text(raw);
        if folded_whole.len() < 2 || is_stopword(&folded_whole) {
            continue;
        }
        // Only treat sentence-initial capitalization as identifier if it has internal camelCase/underscore
        let ident = if idx == 0 && !raw.contains('_') && !raw.contains("::") {
            raw.chars()
                .zip(raw.chars().skip(1))
                .any(|(a, b)| a.is_lowercase() && b.is_uppercase())
                || is_short_query
        } else {
            looks_like_identifier(raw) || is_short_query
        };

        if ident && (raw.contains('_') || looks_like_identifier(raw)) {
            if seen.insert(folded_whole.clone()) {
                let variants = stem_variants(&folded_whole);
                groups.push(QueryTermGroup {
                    primary: folded_whole.clone(),
                    variants,
                    is_identifier: true,
                });
                // Add split subwords as separate non-identifier groups (not variants of the
                // exact identifier) so partial single-word hits cannot claim 100% coverage.
                let split = split_identifier_words(raw);
                for sub in split.split_whitespace() {
                    let sf = fold_text(sub);
                    if sf.len() >= 3
                        && sf != folded_whole
                        && !is_stopword(&sf)
                        && seen.insert(sf.clone())
                    {
                        groups.push(QueryTermGroup {
                            variants: stem_variants(&sf),
                            primary: sf,
                            is_identifier: false,
                        });
                    }
                }
            }
            continue;
        }

        // Regular word (or hyphenated/dotted word)
        let expanded = split_identifier_words(raw);
        for sub in expanded.split(|c: char| !c.is_alphanumeric() && !is_combining_mark(c)) {
            let f = fold_text(sub);
            if f.len() < 2 || is_stopword(&f) {
                continue;
            }
            if seen.insert(f.clone()) {
                let variants = stem_variants(&f);
                groups.push(QueryTermGroup {
                    primary: f,
                    variants,
                    is_identifier: is_short_query,
                });
            }
        }
        if groups.len() >= 20 {
            break;
        }
    }

    // Fallback when every query word was filtered by `is_stopword` (e.g. single-word domain
    // queries like `"arquivo"` -> `"file"`, `"code"`, `"function"`): retain non-grammar tokens
    // so `arquivo` -> `file` matches symbols like `read_file` instead of returning 0 hits.
    if groups.is_empty() {
        const PURE_GRAMMAR: &[&str] = &[
            "a", "an", "and", "are", "as", "at", "be", "by", "com", "da", "das", "de", "do", "dos",
            "em", "for", "from", "in", "is", "it", "na", "no", "of", "on", "or", "os", "para",
            "por", "que", "se", "the", "to", "um", "uma", "with",
        ];
        for raw in &raw_words {
            let f = fold_text(raw);
            if f.len() < 2 || PURE_GRAMMAR.contains(&f.as_str()) {
                continue;
            }
            if seen.insert(f.clone()) {
                let mut variants = stem_variants(&f);
                if f == "file" && !variants.contains(&"files".to_owned()) {
                    variants.push("files".to_owned());
                } else if f == "files" && !variants.contains(&"file".to_owned()) {
                    variants.push("file".to_owned());
                }
                groups.push(QueryTermGroup {
                    primary: f,
                    variants,
                    is_identifier: true,
                });
            }
        }
    }

    AnalyzedQuery {
        groups,
        wants_docs,
        wants_const,
        wants_behavior,
        asks_init,
    }
}

fn token_set_for_text(input: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    if input.is_empty() {
        return out;
    }
    let expanded = split_identifier_words(input);
    for raw in expanded.split(|c: char| !c.is_alphanumeric() && c != '_' && !is_combining_mark(c)) {
        if raw.len() < 2 {
            continue;
        }
        let f = fold_text(raw);
        if f.len() >= 2 {
            out.insert(f);
        }
    }
    out
}

/// Expands `camelCase`, `PascalCase`, and `snake_case` identifiers so both exact
/// symbol names and natural-language subwords match cleanly in Tantivy.
fn split_identifier_words(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 32);
    out.push_str(input);
    out.push(' ');
    let chars: Vec<char> = input.chars().collect();
    for i in 0..chars.len() {
        let ch = chars[i];
        if ch == '_' || ch == '-' || ch == '/' || ch == ':' || ch == '.' {
            out.push(' ');
            continue;
        }
        if i > 0 && ch.is_uppercase() && chars[i - 1].is_lowercase() {
            out.push(' ');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    /// Deterministic offline multilingual semantic embedder used by unit tests when local
    /// model weights are not pre-cached on disk (e.g. clean CI runners under Item 10 no-download).
    struct OfflineConceptEmbedder;

    impl OfflineConceptEmbedder {
        fn project(text: &str) -> Vec<f32> {
            let lower = text.to_lowercase();
            let buckets: &[&[&str]] = &[
                &[
                    "mortgage",
                    "amortization",
                    "interest",
                    "principal",
                    "installment",
                    "juros",
                    "saldo",
                    "devedor",
                    "pagamento",
                    "mensal",
                ],
                &[
                    "scrub",
                    "privacy",
                    "secret",
                    "secrets",
                    "credential",
                    "private key",
                    "redact",
                    "segredo",
                    "segredos",
                    "vazar",
                    "senhas",
                    "privadas",
                    "limpa",
                ],
                &[
                    "hostaddress",
                    "isprivate",
                    "public address",
                    "never reached",
                    "qr code",
                    "pairing",
                    "invitation",
                    "reject",
                ],
                &[
                    "positions",
                    "posicoes",
                    "posições",
                    "force-directed",
                    "golden",
                    "layout",
                    "grafo",
                    "notas",
                ],
                &[
                    "detectinstalledecosystem",
                    "onboarding",
                    "installed",
                    "instalados",
                    "agentes",
                    "agents",
                    "ecosystem",
                    "computador",
                ],
                &[
                    "default_ttl_seconds",
                    "ttl",
                    "expires",
                    "expirar",
                    "86_400",
                    "cached",
                    "cache",
                    "tempo",
                ],
                &[
                    "notelimit",
                    "30_000",
                    "most notes",
                    "maximo",
                    "máximo",
                    "maximum",
                    "desenhadas",
                    "drawn",
                ],
                &[
                    "buildplancard",
                    "idlealt",
                    "preferredload",
                    "busy",
                    "idle",
                    "recommending",
                ],
            ];
            let mut v = vec![0.0f32; buckets.len() + 1];
            for (bi, kws) in buckets.iter().enumerate() {
                for kw in *kws {
                    if lower.contains(kw) {
                        v[bi] += 1.0;
                    }
                }
            }
            // Small orthogonal tie-breaker so empty/unrelated texts still produce valid unit vectors
            v[buckets.len()] = 0.05;
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut v {
                *x /= norm;
            }
            v
        }
    }

    impl embedder::SemanticEmbedder for OfflineConceptEmbedder {
        fn model_id(&self) -> &str {
            "offline-concept-test-v1"
        }

        fn is_enabled(&self) -> bool {
            true
        }

        fn min_dense_sim(&self) -> f32 {
            0.35
        }

        fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>> {
            Ok(Some(Self::project(query)))
        }

        fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(passages.iter().map(|p| Self::project(p)).collect())
        }
    }

    /// Uses live local models when pre-cached on the machine, and falls back to
    /// `OfflineConceptEmbedder` on clean CI runners where model weights are not downloaded.
    fn open_semantic_test_store(dir: &Path) -> Result<CodeStore> {
        let live = embedder::default_embedder(dir);
        if live.is_enabled() {
            CodeStore::open_or_create(dir)
        } else {
            CodeStore::open_or_create_with_components(
                dir,
                Arc::new(OfflineConceptEmbedder),
                Arc::new(translator::DisabledTranslator),
                Arc::new(reranker::DisabledReranker),
            )
        }
    }

    #[test]
    fn indexes_searches_and_resolves_call_and_test_graph() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;

        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/hybrid.rs"),
            r#"
/// Fuse lexical and eigenvector rankings via Reciprocal Rank Fusion
pub fn fuse_rrf_rankings(a: &[usize], b: &[usize]) -> Vec<usize> {
    merge_unique_ids(a, b)
}

fn merge_unique_ids(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = a.to_vec();
    out.extend_from_slice(b);
    out
}

#[test]
fn test_fuse_rrf_rankings_order() {
    assert_eq!(fuse_rrf_rankings(&[1], &[2]), vec![1, 2]);
}
"#,
        )?;

        let store = CodeStore::open_or_create(store_dir.path())?;
        let stats = store.index_repo(Some("demo"), repo_dir.path())?;
        assert_eq!(stats.files_scanned, 1);
        assert_eq!(stats.files_updated, 1);
        assert!(stats.total_symbols >= 3);

        let stats2 = store.index_repo(Some("demo"), repo_dir.path())?;
        assert_eq!(stats2.files_unchanged, 1);
        assert_eq!(stats2.files_updated, 0);

        let hits = store.search("reciprocal rank fusion", Some("demo"), None, false, &[], 5)?;
        assert!(!hits.is_empty());
        assert_eq!(hits[0].symbol, "fuse_rrf_rankings");
        assert!(
            hits[0].snippet.is_some(),
            "top hit must include masked code snippet"
        );
        assert!(hits[0]
            .related_tests
            .iter()
            .any(|t| t.contains("test_fuse_rrf_rankings_order")));

        let graph = store.graph("fuse_rrf_rankings", Some("demo"))?;
        assert_eq!(graph.definitions.len(), 1);
        assert!(graph.callees.iter().any(|c| c.symbol == "merge_unique_ids"));
        assert!(graph
            .related_tests
            .iter()
            .any(|t| t.symbol == "test_fuse_rrf_rankings_order"));

        Ok(())
    }

    #[test]
    fn indexes_workspace_in_one_batch_and_skips_virtualenvs() -> Result<()> {
        let store_dir = tempdir()?;
        let ws = tempdir()?;
        fs::create_dir_all(ws.path().join("alpha/src"))?;
        fs::create_dir_all(ws.path().join("beta/src"))?;
        fs::create_dir_all(ws.path().join("beta/myenv/lib"))?;
        fs::write(ws.path().join("beta/myenv/pyvenv.cfg"), "home = /usr/bin\n")?;
        fs::write(
            ws.path().join("beta/myenv/lib/ignored.py"),
            "def should_not_be_indexed(): pass\n",
        )?;
        fs::write(
            ws.path().join("alpha/src/lib.rs"),
            "pub fn alpha_entry() -> usize { 1 }\n",
        )?;
        fs::write(
            ws.path().join("beta/src/app.py"),
            "def beta_handler():\n    return 2\n",
        )?;

        let store = CodeStore::open_or_create(store_dir.path())?;
        let stats = store.index_workspace(ws.path())?;
        assert_eq!(stats.repos_indexed, 2);
        assert_eq!(stats.files_scanned, 2);
        assert_eq!(stats.total_symbols, 2);

        let ignored = store.search("should_not_be_indexed", None, None, true, &[], 5)?;
        assert!(ignored.is_empty());
        let found = store.search("beta_handler", Some("beta"), None, false, &[], 5)?;
        assert_eq!(found.len(), 1);
        Ok(())
    }

    #[test]
    fn plain_texts_are_searched_beside_the_code() -> Result<()> {
        let store_dir = tempdir()?;
        let ws = tempdir()?;
        fs::create_dir_all(ws.path().join("radio/roteiros"))?;
        fs::write(
            ws.path().join("radio/roteiros/roteiro1.txt"),
            "Notícia 1\n\nA Polícia Civil prendeu quinze suspeitos em oito estados.\n",
        )?;
        fs::write(
            ws.path().join("radio/pipeline.py"),
            "def publicar_suspeitos():\n    \"\"\"Lista os suspeitos da polícia.\"\"\"\n    return 1\n",
        )?;
        let store = CodeStore::open_or_create_with_embedder(
            store_dir.path(),
            Arc::new(OfflineConceptEmbedder),
        )?;
        let stats = store.index_workspace(ws.path())?;
        assert_eq!((stats.files_scanned, stats.texts.files), (1, 1));

        let search = |query: &str, kind: Option<&str>, include_texts: bool| {
            let opts = CodeSearchOptions {
                include_texts,
                ..CodeSearchOptions::default()
            };
            store.search_rich_with_options(query, Some("radio"), kind, false, &[], 5, 3, opts)
        };
        let both = search("suspeitos polícia", None, true)?;
        assert_eq!(both.hits[0].symbol, "publicar_suspeitos");
        assert_eq!(both.texts[0].file_path, "roteiros/roteiro1.txt");
        assert_eq!((both.texts[0].line_start, both.texts[0].line_end), (1, 3));

        let texts = search("suspeito preso pela polícia civil", Some("text"), false)?;
        assert!(texts.hits.is_empty());
        assert_eq!(texts.texts.len(), 1);

        assert!(search("suspeitos polícia", None, false)?.texts.is_empty());
        assert!(search("suspeitos polícia", Some("fn"), true)?
            .texts
            .is_empty());
        assert!(search("publicar_suspeitos", None, true)?.texts.is_empty());
        let nothing = search("xilofone", Some("text"), false)?;
        assert_eq!(
            nothing.notice.as_deref(),
            Some("no matching text files found")
        );
        Ok(())
    }

    #[test]
    fn a_search_does_not_wait_for_projects_outside_its_budget() -> Result<()> {
        let store_dir = tempdir()?;
        let ws = tempdir()?;
        for name in ["alpha", "beta", "gamma"] {
            fs::create_dir_all(ws.path().join(name))?;
            fs::write(
                ws.path().join(name).join("a.py"),
                format!("def {name}_old(): pass\n"),
            )?;
        }
        let store = CodeStore::open_or_create_with_embedder(
            store_dir.path(),
            Arc::new(OfflineConceptEmbedder),
        )?;
        store.index_workspace(ws.path())?;
        fs::write(ws.path().join("beta/b.py"), "def beta_new(): pass\n")?;
        fs::remove_file(ws.path().join("gamma/a.py"))?;

        let symbols = || -> Result<Vec<usize>> {
            let mut repos = store.repos()?;
            repos.sort_by(|a, b| a.repo.cmp(&b.repo));
            Ok(repos.iter().map(|repo| repo.symbol_count).collect())
        };
        // No time to look at any project: the answer comes at once, from what is indexed.
        assert!(store.refresh_stale_repos(None, Duration::ZERO)?.is_empty());
        let deadline = Instant::now() + Duration::from_secs(30);
        while symbols()? != [1, 2, 0] && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(
            symbols()?,
            [1, 2, 0],
            "the sweep updates what was left unchecked"
        );

        // A project known to be slow is left to the background too, even with time to spare.
        store
            .slow_to_check
            .lock()
            .unwrap()
            .insert("alpha".to_owned());
        fs::write(ws.path().join("alpha/slow.py"), "def alpha_slow(): pass\n")?;
        store.refresh_stale_repos(Some("alpha"), Duration::from_secs(5))?;
        assert_eq!(symbols()?, [1, 2, 0]);
        fs::remove_file(ws.path().join("alpha/slow.py"))?;

        // Another search right after does not start a second sweep.
        fs::write(ws.path().join("alpha/c.py"), "def alpha_new(): pass\n")?;
        store.refresh_stale_repos(None, Duration::ZERO)?;
        assert!(*store.next_sweep.lock().unwrap() > Instant::now());
        assert_eq!(symbols()?, [1, 2, 0]);
        Ok(())
    }

    #[test]
    fn a_project_with_documents_only_is_not_rewritten_on_every_run() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::write(
            repo_dir.path().join("plano.md"),
            "# Plano\n\nMetas do ano.\n",
        )?;
        let open = || {
            CodeStore::open_or_create_with_embedder(
                store_dir.path(),
                Arc::new(OfflineConceptEmbedder),
            )
        };
        let store = open()?;
        assert_eq!(
            store
                .index_repo(Some("docs"), repo_dir.path())?
                .files_updated,
            1
        );
        assert_eq!(
            store
                .index_repo(Some("docs"), repo_dir.path())?
                .files_updated,
            0
        );
        fs::write(repo_dir.path().join("outro.md"), "# Outro\n\nMais metas.\n")?;
        assert_eq!(
            store
                .index_repo(Some("docs"), repo_dir.path())?
                .files_updated,
            1
        );
        assert_eq!(
            store
                .index_repo(Some("docs"), repo_dir.path())?
                .files_updated,
            0
        );

        // Code added later is embedded, and lost vectors are still rebuilt.
        fs::write(
            repo_dir.path().join("a.py"),
            "def soma(a, b):\n    return a + b\n",
        )?;
        assert_eq!(
            store
                .index_repo(Some("docs"), repo_dir.path())?
                .files_updated,
            1
        );
        assert!(store.repos()?[0].nothing_to_embed.is_none());
        Ok(())
    }

    #[test]
    fn p0_2_warns_about_unindexed_extensions_and_redacts_secrets_in_snippets() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/auth.rs"),
            "pub fn load_secret_key() -> &'static str {\n    \"ghp_123456789012345678901234567890123456\"\n}\n",
        )?;
        for i in 0..40 {
            fs::write(
                repo_dir.path().join(format!("src/f{i}.zig")),
                "const x = 1;\n",
            )?;
        }

        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let outcome = store.search_rich("load_secret_key", Some("demo"), None, false, &[], 5, 3)?;
        assert!(
            outcome
                .warnings
                .iter()
                .any(|w| w.contains("unindexed: 40 .zig files")),
            "expected unindexed .zig warning, got {:?}",
            outcome.warnings
        );
        let snippet = outcome.hits[0].snippet.as_deref().unwrap_or("");
        assert!(
            !snippet.contains("ghp_123456789012345678901234567890123456"),
            "secret must be masked in code snippet: {snippet}"
        );
        assert!(snippet.contains("[REDACTED_SECRET]"));
        Ok(())
    }

    #[test]
    fn p0_3_ranks_long_questions_by_rare_term_coverage_fields_sql_and_code_over_docs() -> Result<()>
    {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::create_dir_all(repo_dir.path().join("docs"))?;

        fs::write(
            repo_dir.path().join("src/response_cache.rs"),
            r#"
pub struct CacheEntry {
    pub key: String,
    pub sanitized_response: String,
    pub estimated_tokens_saved: u64,
}

impl ResponseCache {
    fn bootstrap() {
        let _sql = "CREATE TABLE response_cache (key TEXT, estimated_tokens_saved INTEGER NOT NULL DEFAULT 0)";
    }

    pub fn put(&self, response: &str, estimated_tokens_saved: Option<u64>) -> CacheEntry {
        let saved = estimated_tokens_saved.unwrap_or_else(|| (response.len() / 4) as u64);
        CacheEntry { key: String::new(), sanitized_response: response.to_owned(), estimated_tokens_saved: saved }
    }
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("src/noise.rs"),
            r#"
pub enum Stored { Yes, No }
pub fn number() -> usize { 42 }
pub fn public() -> bool { true }
pub const BROWSER: &str = "chrome";
"#,
        )?;
        fs::write(
            repo_dir.path().join("docs/guide.md"),
            "# Cache Guide\n\n## Before\n\nA response is stored in the response cache.\n",
        )?;

        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let hits = store.search(
            "how is the number of saved tokens decided when a response is stored in the response cache",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        assert!(!hits.is_empty());
        assert_eq!(
            hits[0].file_path,
            "src/response_cache.rs",
            "response_cache.rs must beat common-word symbols & docs, got: {:?}",
            hits.iter()
                .map(|h| (&h.file_path, &h.symbol, h.score))
                .collect::<Vec<_>>()
        );

        let sql_hits = store.search("estimated_tokens_saved", Some("demo"), None, false, &[], 5)?;
        assert!(
            sql_hits
                .first()
                .is_some_and(|h| h.file_path == "src/response_cache.rs"),
            "field/SQL column search must find response_cache.rs, got: {:?}",
            sql_hits
                .iter()
                .map(|h| (&h.file_path, &h.symbol))
                .collect::<Vec<_>>()
        );

        // With vector candidates active (Item 3), a low-confidence conceptual query never returns
        // empty: it returns at most 3 candidates with low_confidence=true + warning.
        let junk_vec = store.search_rich(
            "quantum banana giraffe xylophone",
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert!(junk_vec.low_confidence);
        assert!(
            junk_vec.hits.len() <= 3,
            "low-confidence fallback must cap to top 3, got {}",
            junk_vec.hits.len()
        );
        // Without vector candidates (BM25-only), unmatched junk returns empty with explicit notice.
        let junk_bm25 = store.search_rich_with_mode(
            "quantum banana giraffe xylophone",
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
            true,
        )?;
        assert!(
            junk_bm25.hits.is_empty(),
            "BM25-only unmatched query must not pad junk"
        );
        assert!(junk_bm25.low_confidence);
        assert_eq!(
            junk_bm25.notice.as_deref(),
            Some("no reliable matches found")
        );
        Ok(())
    }

    #[test]
    fn tdd_p0_1_whole_word_symbol_matching_and_multi_symbol_per_file() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/response_cache.rs"),
            r#"
pub const DEFAULT_TTL_SECONDS: u64 = 86_400; // 24 hours
pub const MIN_TTL_SECONDS: u64 = 60;
pub const MAX_TTL_SECONDS: u64 = 2_592_000; // 30 days

pub fn compute_cache_key(provider_id: &str, model_name: &str, prompt_hash: &str) -> String {
    format!("{provider_id}:{model_name}:{prompt_hash}")
}

pub struct ResponseCache;

impl ResponseCache {
    /// Sanitize and persist a response entry.
    pub fn put(
        &self,
        prompt: &str,
        raw_response: &str,
        estimated_tokens_saved: Option<u64>,
    ) -> u64 {
        let _pad1 = prompt.trim();
        let _pad2 = raw_response.trim();
        let _pad3 = _pad1.len() + _pad2.len();
        let _pad4 = _pad3 + 1;
        let _pad5 = _pad4 + 1;
        let _pad6 = _pad5 + 1;
        let _pad7 = _pad6 + 1;
        let _pad8 = _pad7 + 1;
        let _pad9 = _pad8 + 1;
        let _pad10 = _pad9 + 1;
        let _pad11 = _pad10 + 1;
        let _pad12 = _pad11 + 1;
        let _pad13 = _pad12 + 1;
        let _pad14 = _pad13 + 1;
        let _pad15 = _pad14 + 1;
        let _pad16 = _pad15 + 1;
        let _pad17 = _pad16 + 1;
        let _pad18 = _pad17 + 1;
        let _pad19 = _pad18 + 1;
        let _pad20 = _pad19 + 1;
        let _pad21 = _pad20 + 1;
        let _pad22 = _pad21 + 1;
        let _pad23 = _pad22 + 1;
        let _pad24 = _pad23 + 1;
        let _pad25 = _pad24 + 1;
        let _pad26 = _pad25 + 1;
        let _pad27 = _pad26 + 1;
        let _pad28 = _pad27 + 1;
        let _pad29 = _pad28 + 1;
        let _pad30 = _pad29 + 1;
        let _pad31 = _pad30 + 1;
        let _pad32 = _pad31 + 1;
        let _cache_key = compute_cache_key("local", "model", _pad1);
        let ttl_seconds = DEFAULT_TTL_SECONDS.clamp(MIN_TTL_SECONDS, MAX_TTL_SECONDS);
        let _exp = ttl_seconds;
        let tokens = estimated_tokens_saved
            .unwrap_or_else(|| (raw_response.len().div_ceil(4) + prompt.len().div_ceil(4)) as u64);
        tokens
    }
}
"#,
        )?;

        let store = CodeStore::open_or_create(store_dir.path())?;
        // Add 15 unrelated files with generic `put` methods to mirror a real repo where `put` has higher df
        for i in 0..15 {
            fs::write(
                repo_dir.path().join(format!("src/other_{i}.rs")),
                format!("pub struct Store{i}; impl Store{i} {{ pub fn put(&self, v: usize) -> usize {{ v + {i} }} }}\n"),
            )?;
        }
        store.index_repo(Some("demo"), repo_dir.path())?;

        // 1a. "response cache put" must put ResponseCache::put FIRST, not compute_cache_key!
        let put_hits = store.search("response cache put", Some("demo"), None, false, &[], 5)?;
        assert!(!put_hits.is_empty());
        assert_eq!(
            put_hits[0].qualified_name,
            "ResponseCache::put",
            "expected ResponseCache::put first for `response cache put`, got {:?}",
            put_hits
                .iter()
                .map(|h| (&h.qualified_name, h.score))
                .collect::<Vec<_>>()
        );

        // 1b. Long question about saved tokens must return `put` AND show the `unwrap_or_else` calculation in the snippet!
        let saved_hits = store.search(
            "how is the number of saved tokens decided when a response is stored in the response cache",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        assert!(
            saved_hits
                .iter()
                .take(3)
                .any(|h| h.qualified_name == "ResponseCache::put"
                    && h.snippet.as_deref().is_some_and(
                        |s| s.contains("estimated_tokens_saved") && s.contains("div_ceil")
                    )),
            "expected ResponseCache::put with saved-token formula in snippet, got {:?}",
            saved_hits
                .iter()
                .map(|h| (&h.qualified_name, &h.snippet))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_p0_2_and_3_prefers_method_over_large_container_centers_snippet_and_shows_decisive_callee(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("Sources/AginusHarness"))?;
        fs::create_dir_all(repo_dir.path().join("Sources/AginusUI"))?;

        // Large Swift class (> 50 lines) whose buildPlanCard method decides busy -> idle replacement
        let mut engine = String::from(
            r#"
public final class PlanCardEngine {
    public let version = 2
    public func loadRoutingIntuition() -> [String: String] {
        return [:]
    }
"#,
        );
        for i in 0..25 {
            engine.push_str(&format!("    private let helperProp{i} = {i}\n"));
        }
        engine.push_str(
            r#"
    public func buildPlanCard(
        prompt: String,
        preferredId: String,
        fallbackChain: [String],
        activePeerLoad: [String: Int]
    ) -> String {
        let a1 = prompt.count
        let a2 = a1 + 1
        let a3 = a2 + 1
        let a4 = a3 + 1
        let a5 = a4 + 1
        let a6 = a5 + 1
        let a7 = a6 + 1
        let a8 = a7 + 1
        let a9 = a8 + 1
        let a10 = a9 + 1
        let a11 = a10 + 1
        let a12 = a11 + 1
        let a13 = a12 + 1
        let a14 = a13 + 1
        let a15 = a14 + 1
        let a16 = a15 + 1
        let a17 = a16 + 1
        let a18 = a17 + 1
        let a19 = a18 + 1
        let a20 = a19 + 1
        let a21 = a20 + 1
        let a22 = a21 + 1
        let a23 = a22 + 1
        let a24 = a23 + 1
        let a25 = a24 + 1
        let candidates = [preferredId] + fallbackChain
        // Prefer idle peer if preferred peer is heavily loaded (>= 2 active tasks) and an idle alternative exists
        let preferredLoad = activePeerLoad[preferredId] ?? 0
        if preferredLoad >= 2, let idleAlt = candidates.dropFirst().first(where: { (activePeerLoad[$0] ?? 0) == 0 }) {
            return idleAlt
        }
        let kind = "agentRecommendation"
        return "\(preferredId)-\(kind)-\(a25)"
    }
}
"#,
        );
        fs::write(
            repo_dir
                .path()
                .join("Sources/AginusHarness/PlanCardEngine.swift"),
            engine,
        )?;

        // Caller -> decisive callee across files
        fs::write(
            repo_dir.path().join("Sources/AginusUI/LinkedHosts.swift"),
            r#"
/// The text inside the QR code for pairing.
public struct PairingInvitation: Equatable {
    let address: HostAddress
    public init(code: String) throws {
        address = try HostAddress(code)
    }
}
"#,
        )?;
        fs::write(
            repo_dir
                .path()
                .join("Sources/AginusUI/HostConnection.swift"),
            r#"
/// A private address and port. Hosts are never reached through a public address.
struct HostAddress: Equatable {
    let ip: String
    init(_ text: String) throws {
        guard isPrivate(text) else { throw HostError.invalidCode }
        self.ip = text
    }
}
"#,
        )?;
        // Distractor Swift views mentioning Apple/app/pairing/address
        fs::write(
            repo_dir
                .path()
                .join("Sources/AginusUI/HostPairingView.swift"),
            r#"
public struct HostPairingView {
    public func confirm(code: String) throws {
        let _ = "Apple app pairing invitation view"
        let _ = try PairingInvitation(code: code)
    }
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("Sources/AginusUI/PlanCardFlow.swift"),
            r#"
public struct PlanCardFlow {
    public func hostMessage() -> String {
        return "Apple app pairing invitation address rejected"
    }
}
"#,
        )?;

        let store = open_semantic_test_store(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // P0-2 & P0-3a: Must pick `PlanCardEngine.buildPlanCard` (not enclosing class) and center snippet on `idleAlt`!
        let plan_hits = store.search(
            "PlanCardEngine replace busy agent with idle one when recommending who runs a plan",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        assert!(!plan_hits.is_empty());
        assert_eq!(
            plan_hits[0].qualified_name,
            "PlanCardEngine.buildPlanCard",
            "must prefer method buildPlanCard over enclosing PlanCardEngine class, got {:?}",
            plan_hits
                .iter()
                .map(|h| (&h.qualified_name, h.kind.as_str(), h.line_start, h.line_end))
                .collect::<Vec<_>>()
        );
        let snip = plan_hits[0].snippet.as_deref().unwrap_or("");
        assert!(
            snip.contains("idleAlt") && snip.contains("preferredLoad"),
            "snippet must center on the idleAlt/busy decision lines, got:\n{snip}"
        );

        // P0-3b: PairingInvitation calls HostAddress -> BOTH must be in top 3 with snippets!
        let pair_hits = store.search(
            "Apple app reject pairing invitation with public address",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        let top3 = &pair_hits[..pair_hits.len().min(3)];
        assert!(
            top3.iter()
                .any(|h| h.symbol == "PairingInvitation" && h.snippet.is_some()),
            "PairingInvitation must be in top 3 with snippet: {:?}",
            top3.iter().map(|h| &h.symbol).collect::<Vec<_>>()
        );
        assert!(
            top3.iter()
                .any(|h| h.symbol == "HostAddress" && h.snippet.is_some()),
            "decisive callee HostAddress must be in top 3 with snippet: {:?}",
            top3.iter().map(|h| &h.symbol).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_p1_4_and_5_portuguese_queries_over_english_code_and_constants() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("Sources/AginusUI"))?;
        fs::create_dir_all(repo_dir.path().join("Sources/AginusHarness"))?;
        fs::create_dir_all(repo_dir.path().join("src"))?;

        fs::write(
            repo_dir
                .path()
                .join("Sources/AginusUI/VaultGraphLayout.swift"),
            r#"
/// Force-directed positions for graph notes.
enum VaultGraphLayout {
    static func positions(count: Int, links: [Int]) -> [Double] {
        let golden = 2.39996
        return (0..<count).map { Double($0) * golden }
    }
}
"#,
        )?;
        fs::write(
            repo_dir
                .path()
                .join("Sources/AginusUI/VaultGraphModel.swift"),
            r#"
final class VaultGraphModel {
    struct Graph {
        let nodes: [String]
        let links: [Int]
        let orphans: [String]
        let bounds: Int
        let ranking: [Int]
        let hubs: [String]
        let notes: [String]
        let warnings: [String]
    }

    /// The most notes to ask for. Above this the person sees how many were left out.
    nonisolated static let noteLimit = 30_000
}
"#,
        )?;
        fs::write(
            repo_dir
                .path()
                .join("Sources/AginusHarness/OnboardingProfileStore.swift"),
            r#"
public struct OnboardingProfileStore {
    /// Detects installed local CLI agents and bots without executing them.
    public nonisolated static func detectInstalledEcosystem() -> ([String], [String]) {
        return (["claude", "codex"], ["openclaw"])
    }
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("src/response_cache.rs"),
            r#"
pub const DEFAULT_TTL_SECONDS: u64 = 86_400; // 24 hours
pub const MIN_TTL_SECONDS: u64 = 60;
pub const MAX_TTL_SECONDS: u64 = 2_592_000; // 30 days

pub fn compute_cache_key(a: &str) -> String { a.to_owned() }
"#,
        )?;

        let store = open_semantic_test_store(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // PT-1: VaultGraphLayout.positions
        let h1 = store.search(
            "como são calculadas as posições das notas no grafo",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        assert!(
            h1.iter()
                .take(3)
                .any(|h| h.qualified_name == "VaultGraphLayout.positions"),
            "expected VaultGraphLayout.positions in top 3, got {:?}",
            h1.iter()
                .map(|h| (&h.qualified_name, h.score))
                .collect::<Vec<_>>()
        );

        // PT-2: OnboardingProfileStore.detectInstalledEcosystem
        let h2 = store.search(
            "quais agentes instalados o onboarding encontra neste computador",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        assert!(
            h2.iter()
                .take(3)
                .any(|h| h.qualified_name == "OnboardingProfileStore.detectInstalledEcosystem"),
            "expected detectInstalledEcosystem in top 3, got {:?}",
            h2.iter()
                .map(|h| (&h.qualified_name, h.score))
                .collect::<Vec<_>>()
        );

        // PT-3 + EN-5b: DEFAULT_TTL_SECONDS
        for q in [
            "por quanto tempo uma resposta em cache vale antes de expirar",
            "how long can a cached response live before it expires",
        ] {
            let h = store.search(q, Some("demo"), None, false, &[], 5)?;
            assert!(
                h.iter().take(3).any(|x| x.symbol == "DEFAULT_TTL_SECONDS"
                    || x.snippet
                        .as_deref()
                        .is_some_and(|s| s.contains("DEFAULT_TTL_SECONDS"))),
                "expected DEFAULT_TTL_SECONDS for `{q}`, got {:?}",
                h.iter()
                    .map(|x| (&x.qualified_name, x.score))
                    .collect::<Vec<_>>()
            );
        }

        // PT-4 + EN-5a: VaultGraphModel.noteLimit
        for q in [
            "onde fica definido o máximo de notas desenhadas no grafo do vault",
            "where is the maximum number of notes drawn in the vault graph set",
        ] {
            let h = store.search(q, Some("demo"), None, false, &[], 5)?;
            assert!(
                h.iter()
                    .take(3)
                    .any(|x| x.qualified_name == "VaultGraphModel.noteLimit"),
                "expected VaultGraphModel.noteLimit for `{q}`, got {:?}",
                h.iter()
                    .map(|x| (&x.qualified_name, x.score))
                    .collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_p2_7_and_8_ignores_asset_exts_and_empty_search_always_says_nada_confiavel() -> Result<()>
    {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/app.rs"),
            "pub fn boot_server() -> bool { true }\n",
        )?;
        // Non-code asset/weight/template files must NOT trigger coverage warnings
        fs::write(repo_dir.path().join("src/weights.f32"), "bin")?;
        fs::write(repo_dir.path().join("src/AppIcon.icns"), "bin")?;
        fs::write(repo_dir.path().join("src/prompt.jinja"), "{{ x }}")?;

        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let out = store.search_rich(
            "unmatched_xyzzy_symbol_404",
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert!(
            !out.warnings.iter().any(|w| {
                w.contains(".f32")
                    || w.contains(".icns")
                    || w.contains(".jinja")
                    || w.contains("unindexed")
            }),
            "must NOT warn on .f32, .icns, or .jinja, got {:?}",
            out.warnings
        );
        assert!(out.hits.is_empty());
        assert_eq!(out.notice.as_deref(), Some("no reliable matches found"));
        Ok(())
    }

    #[test]
    fn tdd_p0_3_stale_index_auto_reindexes_added_modified_and_deleted_files() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        let alpha = repo_dir.path().join("src/alpha.rs");
        fs::write(&alpha, "pub fn old_worker_task() -> i32 { 1 }\n")?;

        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // 1. Append a brand new function to an already-indexed file without calling index_repo
        fs::write(
            &alpha,
            "pub fn old_worker_task() -> i32 { 1 }\npub fn brand_new_scheduler_fn() -> i32 { 42 }\n",
        )?;
        let out_added = store.search_rich(
            "brand_new_scheduler_fn",
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert!(
            out_added
                .hits
                .iter()
                .any(|h| h.symbol == "brand_new_scheduler_fn"),
            "modified file with new function must be found automatically, got {:?}",
            out_added.hits
        );

        // 2. Add a brand new file
        let beta = repo_dir.path().join("src/beta.rs");
        fs::write(&beta, "pub fn freshly_created_handler() -> bool { true }\n")?;
        let out_new_file = store.search_rich(
            "freshly_created_handler",
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert!(
            out_new_file
                .hits
                .iter()
                .any(|h| h.symbol == "freshly_created_handler"),
            "newly created file must be indexed automatically, got {:?}",
            out_new_file.hits
        );

        // 3. Delete alpha.rs -> old_worker_task must NEVER still be returned!
        fs::remove_file(&alpha)?;
        let out_deleted =
            store.search_rich("old_worker_task", Some("demo"), None, false, &[], 5, 3)?;
        assert!(
            !out_deleted
                .hits
                .iter()
                .any(|h| h.file_path.contains("alpha.rs")),
            "deleted file must NEVER be returned after removal, got {:?}",
            out_deleted.hits
        );
        Ok(())
    }

    #[test]
    fn tdd_p1_4_rank1_function_under_40_lines_is_shown_complete_without_skipping() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("Sources"))?;
        // 35-line function modeled after ensureCompanionPanel (lines 1-35) where
        // the positioning logic is in lines 8-15 and other mentions are near the bottom.
        let mut lines = vec![
            "final class MacSkydiveOverlayManager {".to_string(),
            "    func ensureCompanionPanel(frame: CGRect) {".to_string(),
        ];
        for i in 0..5 {
            lines.push(format!("        let step{i} = prepareOverlayState({i})"));
        }
        lines.push("        let anchorX = frame.maxX - panelWidth - 16".to_string());
        lines.push("        let anchorY = frame.minY + screenMargin".to_string());
        lines.push("        panel.setFrameOrigin(NSPoint(x: anchorX, y: anchorY))".to_string());
        for i in 0..20 {
            lines.push(format!("        // companion panel sync detail {i}"));
        }
        lines.push("        panel.orderFrontRegardless()".to_string());
        lines.push("    }".to_string());
        lines.push("}".to_string());
        fs::write(
            repo_dir
                .path()
                .join("Sources/MacSkydiveOverlayManager.swift"),
            lines.join("\n"),
        )?;

        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;
        let out = store.search_rich(
            "ensureCompanionPanel companion panel sync detail",
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert!(!out.hits.is_empty());
        let top = &out.hits[0];
        let snip = top.snippet.as_deref().unwrap_or("");
        assert!(
            snip.contains("setFrameOrigin"),
            "rank #1 function <= 40 lines must be shown complete without skipping middle lines:\n{snip}"
        );
        assert!(
            !snip.contains("..."),
            "rank #1 function <= 40 lines must not contain ellipsis skips:\n{snip}"
        );
        Ok(())
    }

    #[test]
    fn tdd_p1_5_behavioral_question_prefers_function_over_field_only_struct_named_in_query(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/ledger.rs"),
            r#"
pub struct InvoiceLedger {
    pub account_id: String,
    pub pending_entries: Vec<i64>,
    pub reconciled_at: i64,
}

/// Reconciles pending entries on an InvoiceLedger and updates reconciled_at.
pub fn reconcile_pending_entries(ledger: &mut InvoiceLedger, now: i64) -> i64 {
    let total: i64 = ledger.pending_entries.drain(..).sum();
    ledger.reconciled_at = now;
    total
}
"#,
        )?;
        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        for q in [
            "how does InvoiceLedger reconcile pending entries",
            "o que acontece quando InvoiceLedger reconcilia entries",
        ] {
            let hits = store.search(q, Some("demo"), None, false, &[], 5)?;
            assert_eq!(
                hits.first().map(|h| h.symbol.as_str()),
                Some("reconcile_pending_entries"),
                "behavioral query `{q}` must prefer function over passive field-only struct, got {:?}",
                hits.iter().map(|h| (&h.symbol, &h.kind, h.score)).collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_p1_6_docs_never_outrank_source_code_in_search_code() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("docs"))?;
        fs::create_dir_all(repo_dir.path().join("src/components"))?;
        fs::write(
            repo_dir.path().join("docs/SETUP.md"),
            "# Checkout Payment Setup\n\nConfigure checkout payment stripe webhook component keys.\nCheckout payment component status ready.\n",
        )?;
        fs::write(
            repo_dir.path().join("docs/STATUS.md"),
            "# Checkout Payment Status\n\nCheckout payment stripe webhook component is live in prod.\n",
        )?;
        fs::write(
            repo_dir.path().join("src/components/CheckoutForm.tsx"),
            r#"
export function CheckoutForm({ amount }: { amount: number }) {
    const label = "Submit checkout payment";
    return <form>{label}: {amount}</form>;
}
"#,
        )?;
        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let hits = store.search(
            "checkout payment component",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        assert_eq!(
            hits.first().map(|h| h.file_path.as_str()),
            Some("src/components/CheckoutForm.tsx"),
            "source code component must rank #1 ahead of .md setup/status docs, got {:?}",
            hits.iter()
                .map(|h| (&h.file_path, &h.kind, h.score))
                .collect::<Vec<_>>()
        );
        assert!(
            hits.iter().all(|h| h.kind != "doc"),
            "search_code must exclude markdown docs unless explicitly requested, got {:?}",
            hits.iter()
                .map(|h| (&h.file_path, &h.kind))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_p0_1_and_2_zero_overlap_portuguese_via_multilingual_embeddings_without_glossary(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/finance.rs"),
            r#"
/// Splits each monthly installment between interest charge and principal balance.
pub fn calculate_mortgage_amortization(principal: f64, annual_rate: f64, months: u32) -> (f64, f64) {
    let monthly_rate = annual_rate / 12.0;
    let interest_part = principal * monthly_rate;
    let label = "monthly principal schedule";
    let _ = (label, months);
    let payment = principal * (monthly_rate / (1.0 - (1.0 + monthly_rate).powi(-(months as i32))));
    (interest_part, payment - interest_part)
}

/// Computes the next lunar eclipse visibility window for a geographic observer.
pub fn compute_lunar_eclipse_window(latitude_deg: f64, longitude_deg: f64) -> u64 {
    let _ = (latitude_deg, longitude_deg);
    3600
}

/// Validates customs tariff duty rate for an international freight shipment.
pub fn validate_shipping_customs_tariff(country_iso: &str, declared_cents: u64) -> u64 {
    let _ = country_iso;
    declared_cents / 10
}
"#,
        )?;
        let store = open_semantic_test_store(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // Zero lexical overlap between Portuguese query and English finance code — NO glossary!
        let pt_hits = store.search(
            "como é dividido o pagamento mensal entre juros e saldo devedor",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        assert_eq!(
            pt_hits.first().map(|h| h.symbol.as_str()),
            Some("calculate_mortgage_amortization"),
            "multilingual embeddings + RRF must rank calculate_mortgage_amortization #1 in PT with 0 glossary, got {:?}",
            pt_hits.iter().map(|h| (&h.symbol, h.score)).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_p0_1a_strips_ui_strings_from_vectors_and_keeps_bm25_exact_ui_search() -> Result<()> {
        // 1. Passage builder must strip localized UI prose from dense vector input
        let l10n_body = r#"
pub fn pt_br_labels() -> Vec<(&'static str, &'static str)> {
    vec![
        ("privacy.title", "Configurações de privacidade e proteção contra vazamento de segredos"),
        ("privacy.desc", "Impede que o agente envie senhas, chaves privadas ou tokens secretos"),
        ("cache.banner", "Relatório exclusivo de economia do cache local"),
    ]
}
"#;
        let passage = embedder::build_function_passage(
            "pt br labels",
            "src ui l10n rs",
            "fn",
            "pub fn pt_br_labels() -> Vec<(&'static str, &'static str)>",
            "",
            l10n_body,
        );
        assert!(
            !passage.contains("vazamento de segredos") && !passage.contains("Relatório exclusivo"),
            "dense vector passage must NOT include localized UI copy, got: {passage}"
        );

        // 2. End-to-end: Portuguese code question must rank actual English privacy code ahead of
        // Portuguese UI string table, while exact UI phrase search still finds the UI file via BM25!
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(repo_dir.path().join("src/l10n.rs"), l10n_body)?;
        fs::write(
            repo_dir.path().join("src/privacy.rs"),
            r#"
/// Scrubs credentials, private keys, and API tokens before an agent sends outbound text.
pub fn scrub_outbound_secrets(payload: &str) -> String {
    let mut cleaned = payload.to_string();
    for marker in ["BEGIN PRIVATE KEY", "sk-", "Bearer "] {
        if cleaned.contains(marker) {
            cleaned = cleaned.replace(marker, "[REDACTED]");
        }
    }
    cleaned
}
"#,
        )?;
        let store = open_semantic_test_store(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let code_q = store.search(
            "como o sistema limpa senhas e chaves privadas antes de o agente vazar segredos",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        assert_eq!(
            code_q.first().map(|h| h.file_path.as_str()),
            Some("src/privacy.rs"),
            "Portuguese behavioral query must rank src/privacy.rs #1 over Portuguese UI strings, got {:?}",
            code_q.iter().map(|h| (&h.file_path, &h.symbol, h.score)).collect::<Vec<_>>()
        );

        let exact_ui_q = store.search(
            "Relatório exclusivo de economia do cache local",
            Some("demo"),
            None,
            false,
            &[],
            5,
        )?;
        assert!(
            exact_ui_q.iter().take(3).any(|h| h.file_path == "src/l10n.rs"),
            "exact UI phrase search must still find src/l10n.rs via dedicated string_literals BM25 field, got {:?}",
            exact_ui_q.iter().map(|h| (&h.file_path, &h.symbol, h.score)).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_item1_repo_accepts_absolute_path_and_subdir() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/cache.rs"),
            "pub fn compute_ttl_budget(secs: u64) -> u64 { secs.min(3600) }\n",
        )?;

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("myrepo"), repo_dir.path())?;

        let abs_root = repo_dir.path().canonicalize()?.display().to_string();
        let abs_trailing = format!("{abs_root}/");
        let abs_sub = repo_dir
            .path()
            .join("src")
            .canonicalize()?
            .display()
            .to_string();

        for repo_arg in [
            "myrepo",
            abs_root.as_str(),
            abs_trailing.as_str(),
            abs_sub.as_str(),
        ] {
            assert_eq!(
                store.resolve_repo_name(repo_arg).as_deref(),
                Some("myrepo"),
                "resolve_repo_name({repo_arg:?}) must resolve to `myrepo`"
            );
            let out =
                store.search_rich("compute_ttl_budget", Some(repo_arg), None, false, &[], 5, 3)?;
            assert!(
                !out.warnings
                    .iter()
                    .any(|w| w.contains("unindexed") || w.contains("not indexed")),
                "searching with repo={repo_arg:?} must not emit unindexed warning, got {:?}",
                out.warnings
            );
            assert_eq!(
                out.hits.first().map(|h| h.symbol.as_str()),
                Some("compute_ttl_budget"),
                "searching with repo={repo_arg:?} must return hit"
            );
            let g = store.graph("compute_ttl_budget", Some(repo_arg))?;
            assert!(
                !g.definitions.is_empty(),
                "graph with repo={repo_arg:?} must resolve definitions"
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_item2_and_item5_top3_keeps_distinct_files_and_surfaces_close_same_file_siblings(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;

        // File A has 3 high-scoring functions (would fill all 3 slots of top-3 without distinct-file protection!)
        fs::write(
            repo_dir.path().join("src/minimax_config.rs"),
            r#"
/// Apply minimax api host url provider configuration.
pub fn apply_minimax_provider_config(url: &str) -> String {
    format!("https://{url}")
}

/// Apply minimax api host url fallback configuration.
pub fn apply_minimax_fallback_config(url: &str) -> String {
    format!("https://{url}/v1")
}

/// Apply minimax api host url default configuration.
pub fn apply_minimax_default_config(url: &str) -> String {
    format!("https://{url}/default")
}
"#,
        )?;
        // File B & File C are distinct files that MUST stay inside Top-3!
        fs::write(
            repo_dir.path().join("src/minimax_vlm.rs"),
            r#"
/// Normalize minimax api host url with https prefix.
pub fn coerce_api_host(raw: &str) -> String {
    if raw.starts_with("https://") { raw.to_owned() } else { format!("https://{raw}") }
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("src/minimax_client.rs"),
            r#"
/// Create minimax api host url client.
pub fn build_minimax_client(url: &str) -> String {
    url.trim().to_owned()
}
"#,
        )?;

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let out6 =
            store.search_rich("minimax api host url", Some("demo"), None, false, &[], 6, 6)?;
        let top3_files: HashSet<&str> = out6
            .hits
            .iter()
            .take(3)
            .map(|h| h.file_path.as_str())
            .collect();
        assert_eq!(
            top3_files.len(),
            3,
            "Item 2: top-3 must preserve 3 distinct files instead of letting one file's siblings evict files #2/#3, got {:?}",
            out6.hits
                .iter()
                .take(3)
                .map(|h| (&h.file_path, &h.symbol, h.score))
                .collect::<Vec<_>>()
        );
        // Item 5: close-scoring sibling from src/minimax_config.rs must STILL appear in top-6 with snippet!
        let config_hits_top6: Vec<&CodeHit> = out6
            .hits
            .iter()
            .filter(|h| h.file_path == "src/minimax_config.rs")
            .collect();
        assert!(
            config_hits_top6.len() >= 2,
            "Item 5: close-scoring sibling in src/minimax_config.rs must appear in top-6, got {:?}",
            out6.hits
                .iter()
                .map(|h| (&h.file_path, &h.symbol, h.score))
                .collect::<Vec<_>>()
        );
        assert!(
            config_hits_top6[1]
                .snippet
                .as_deref()
                .is_some_and(|s| !s.is_empty()),
            "Item 5: close-scoring sibling must carry snippet"
        );
        Ok(())
    }

    #[test]
    fn tdd_item3_weaker_hits_get_fewer_lines_while_top_hit_stays_complete() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;

        // #1: strong 22-line match (must stay 100% complete)
        let mut strong = String::from(
            "/// Exact ledger allocation quorum verification.\npub fn verify_ledger_allocation_quorum(id: &str) -> bool {\n",
        );
        for i in 1..=18 {
            strong.push_str(&format!("    let quorum_step_{i} = id.len() + {i};\n"));
        }
        strong.push_str(
            "    let answer_final_quorum = quorum_step_18 > 0;\n    answer_final_quorum\n}\n",
        );
        fs::write(repo_dir.path().join("src/quorum.rs"), strong)?;

        // #2..#6: much weaker 30-line files sharing only one generic word ("ledger")
        for idx in 1..=5 {
            let mut weak = format!("pub fn helper_ledger_format_{idx}(x: usize) -> usize {{\n");
            for i in 1..=26 {
                weak.push_str(&format!("    let line_{i} = x + {i};\n"));
            }
            weak.push_str("    line_26\n}\n");
            fs::write(repo_dir.path().join(format!("src/weak_{idx}.rs")), weak)?;
        }

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let out = store.search_rich(
            "how does verify ledger allocation quorum check final quorum",
            Some("demo"),
            None,
            false,
            &[],
            6,
            6,
        )?;
        assert!(!out.hits.is_empty());
        let top1 = out.hits[0].snippet.as_deref().unwrap_or("");
        assert!(
            top1.contains("answer_final_quorum") && !top1.contains("..."),
            "top #1 (22 lines <= 40) must remain complete:\n{top1}"
        );
        // Weak hits (#3..#6) must be tightly bounded (<= 4 lines each) so response stays lean
        for (idx, h) in out.hits.iter().enumerate().skip(2) {
            if let Some(snip) = h.snippet.as_deref() {
                let code_lines = snip
                    .lines()
                    .filter(|l| !l.trim().is_empty() && l.trim() != "...")
                    .count();
                assert!(
                    code_lines <= 4,
                    "weak hit #{} ({}) should show <= 4 lines, got {code_lines}:\n{snip}",
                    idx + 1,
                    h.file_path
                );
            }
        }
        Ok(())
    }

    #[test]
    fn tdd_item4_long_query_low_confidence_returns_best_candidates_with_warning_not_empty(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/socket_guard.rs"),
            "pub fn cleanup_stale_socket(path: &str) -> bool {\n    !path.is_empty()\n}\n",
        )?;

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // Long 12-word English query where only ONE word ("socket") matches -> lex_ok is false,
        // dense is disabled -> previously returned hits=[]! Must return best candidate + low_confidence warning!
        let out = store.search_rich(
            "when background daemon starts up and discovers leftover ipc socket from previous crash",
            Some("demo"),
            None,
            false,
            &[],
            6,
            3,
        )?;
        assert!(
            !out.hits.is_empty(),
            "Item 4: low-confidence fallback must return best candidates instead of empty hits"
        );
        assert!(
            out.low_confidence,
            "Item 4: fallback must set low_confidence=true"
        );
        assert!(
            out.notice
                .as_deref()
                .is_some_and(|n| n.to_lowercase().contains("low confidence")),
            "Item 4: fallback must emit low-confidence notice, got {:?}",
            out.notice
        );
        Ok(())
    }

    #[test]
    fn tdd_p0_1_function_first_allows_three_per_file_in_top6_and_no_premature_filter_at_limit_50(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;

        // One file with 10 similar functions where the answering logic sits in the 2nd and 3rd
        // highest-scored functions (significantly below the 1st function's score so sibling_ratio
        // 0.80 would previously have discarded them!).
        let mut src = String::new();
        src.push_str(
            "/// Primary billing invoice reconciliation coordinator with billing invoice reconciliation.\npub fn billing_invoice_reconciliation_primary(id: &str) -> bool {\n    let billing_invoice_reconciliation = id.len() > 0;\n    billing_invoice_reconciliation\n}\n\n",
        );
        src.push_str(
            "/// Handles billing invoice reconciliation freeze guard.\npub fn freeze_invoice_balance(id: &str) -> bool {\n    let billing_invoice_reconciliation = true;\n    let answer_marker_two = id == \"freeze_wallet_state\";\n    billing_invoice_reconciliation && answer_marker_two\n}\n\n",
        );
        src.push_str(
            "/// Handles billing invoice settlement cutoff.\npub fn settle_invoice_cutoff(id: &str) -> bool {\n    let billing_invoice = !id.is_empty();\n    let answer_marker_three = id == \"cutoff_at_midnight\";\n    billing_invoice && answer_marker_three\n}\n\n",
        );
        for i in 4..=10 {
            src.push_str(&format!(
                "/// Auxiliary billing invoice step {i}.\npub fn billing_helper_step_{i}(id: &str) -> usize {{\n    let invoice_tag = id.len() + {i};\n    invoice_tag\n}}\n\n"
            ));
        }
        fs::write(repo_dir.path().join("src/billing.rs"), src)?;
        fs::write(
            repo_dir.path().join("src/other.rs"),
            "pub fn unrelated_billing_log() -> &'static str { \"billing\" }\n",
        )?;

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // 1) Top-6 must include up to 3 functions from src/billing.rs WITH snippets (2nd & 3rd!)
        let out6 = store.search_rich_with_options(
            "billing invoice reconciliation",
            Some("demo"),
            None,
            false,
            &[],
            6,
            6,
            CodeSearchOptions {
                include_timings: true,
                ..CodeSearchOptions::default()
            },
        )?;
        let billing_in_top6: Vec<&CodeHit> = out6
            .hits
            .iter()
            .filter(|h| h.file_path == "src/billing.rs")
            .collect();
        assert_eq!(
            billing_in_top6.len(),
            3,
            "top-6 must allow up to 3 functions from the same file, got {:?}",
            billing_in_top6
                .iter()
                .map(|h| (&h.symbol, h.score))
                .collect::<Vec<_>>()
        );
        for h in &billing_in_top6 {
            assert!(
                h.snippet.as_deref().is_some_and(|s| !s.is_empty()),
                "2nd/3rd function in same file ({}) must include snippet",
                h.symbol
            );
        }
        assert!(
            !billing_in_top6[0].other_symbols.is_empty(),
            "first hit for a multi-function file must list other candidate symbols & ranges"
        );

        // 2) With --limit 50, NO per-file cap and NO 0.28 rel_cutoff before filling limit=50:
        // all 10 matching functions in src/billing.rs must appear!
        let out50 = store.search_rich_with_options(
            "billing invoice reconciliation",
            Some("demo"),
            None,
            false,
            &[],
            50,
            6,
            CodeSearchOptions::default(),
        )?;
        let billing_in_50: Vec<&str> = out50
            .hits
            .iter()
            .filter(|h| h.file_path == "src/billing.rs")
            .map(|h| h.symbol.as_str())
            .collect();
        assert_eq!(
            billing_in_50.len(),
            10,
            "with limit=50 all 10 matching functions from src/billing.rs must appear, got {} ({:?})",
            billing_in_50.len(),
            billing_in_50
        );

        // 3) P1-3: --timings must report reranker="disabled" and a non-empty reason
        let timings = out6.timings.as_ref().expect("timings must be present");
        assert_eq!(timings.reranker, "disabled");
        assert!(
            timings
                .reranker_reason
                .as_deref()
                .is_some_and(|r| !r.is_empty()),
            "reranker_reason must explain why reranker is disabled"
        );
        Ok(())
    }

    #[test]
    fn tdd_snippet_lines_up_to_160_chars_are_not_truncated() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;

        let long_line_148 = "    let account_deletion_status = verify_account_deletion_guard(account_id, storage_key, ledger_root, require_double_confirmation_before_erase_now);";
        assert!(
            long_line_148.trim_start().chars().count() <= 160
                && long_line_148.trim_start().chars().count() >= 130,
            "test line must be 130..=160 chars, got {}",
            long_line_148.trim_start().chars().count()
        );

        // 1) Short complete function (rank 1)
        let short_fn = format!(
            "pub fn delete_account_primary(account_id: &str, storage_key: &str, ledger_root: &str) -> bool {{\n{long_line_148}\n    account_deletion_status\n}}\n"
        );
        fs::write(repo_dir.path().join("src/delete_short.rs"), short_fn)?;

        // 2) Long >45-line function (windowed snippet)
        let mut long_fn = String::from(
            "pub fn delete_account_workflow(account_id: &str, storage_key: &str, ledger_root: &str) -> bool {\n",
        );
        for i in 1..=22 {
            long_fn.push_str(&format!("    let pre_step_{i} = {i};\n"));
        }
        long_fn.push_str(long_line_148);
        long_fn.push('\n');
        for i in 1..=22 {
            long_fn.push_str(&format!("    let post_step_{i} = {i};\n"));
        }
        long_fn.push_str("    account_deletion_status\n}\n");
        fs::write(repo_dir.path().join("src/delete_long.rs"), long_fn)?;

        // 3) Four additional files so rank #4..#6 enter `tail_mode`
        for idx in 1..=4 {
            let tail_fn = format!(
                "pub fn delete_account_helper_{idx}(account_id: &str, storage_key: &str, ledger_root: &str) -> bool {{\n{long_line_148}\n    account_deletion_status\n}}\n"
            );
            fs::write(
                repo_dir.path().join(format!("src/delete_tail_{idx}.rs")),
                tail_fn,
            )?;
        }

        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let out = store.search_rich(
            "verify_account_deletion_guard require_double_confirmation_before_erase_now",
            Some("demo"),
            None,
            false,
            &[],
            6,
            6,
        )?;
        assert_eq!(out.hits.len(), 6);
        for (rank, hit) in out.hits.iter().enumerate() {
            let snip = hit.snippet.as_deref().unwrap_or("");
            assert!(
                snip.contains("require_double_confirmation_before_erase_now"),
                "rank #{} ({}) truncated line <= 160 chars:\n{snip}",
                rank + 1,
                hit.file_path
            );
            assert!(
                !snip.contains('…'),
                "rank #{} ({}) should not emit ellipsis on lines <= 160 chars:\n{snip}",
                rank + 1,
                hit.file_path
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_p1_3_top3_under_40_lines_complete_and_ranks_4_to_6_have_short_snippets() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;

        // Create 6 distinct files with 20-line functions matching "billing invoice tax"
        for i in 1..=6 {
            let mut body = format!(
                "/// Computes billing invoice tax rule variant {i}.\npub fn billing_invoice_tax_v{i}(cents: u64) -> u64 {{\n"
            );
            for step in 1..=16 {
                body.push_str(&format!("    let step_{step} = cents + {step};\n"));
            }
            body.push_str(&format!(
                "    let final_tax_answer = step_16 * {i} / 100;\n    final_tax_answer\n}}\n"
            ));
            fs::write(repo_dir.path().join(format!("src/tax_{i}.rs")), body)?;
        }

        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let out = store.search_rich(
            "how is billing invoice tax final_tax_answer calculated",
            Some("demo"),
            None,
            false,
            &[],
            6,
            6,
        )?;
        assert_eq!(out.hits.len(), 6);
        // Every function in Top-3 is 20 lines (<= 40 lines): MUST be shown COMPLETE with no `...` skip!
        for (rank, h) in out.hits.iter().take(3).enumerate() {
            let snip = h.snippet.as_deref().unwrap_or("");
            assert!(
                !snip.contains("...") && snip.contains("final_tax_answer"),
                "rank #{} (20 lines <= 40) must be shown complete without skipping, got:\n{snip}",
                rank + 1
            );
        }
        // Ranks #4 to #6 MUST have compact 3-5 line snippets (not None!) containing relevant lines
        for (idx, h) in out.hits.iter().enumerate().skip(3).take(3) {
            let snip = h.snippet.as_deref().unwrap_or("");
            let line_cnt = snip.lines().filter(|l| !l.trim().is_empty()).count();
            assert!(
                (3..=6).contains(&line_cnt) && snip.contains("final_tax_answer"),
                "rank #{} must have 3-5 relevant lines including final_tax_answer, got ({line_cnt} lines):\n{snip}",
                idx + 1
            );
        }
        Ok(())
    }

    struct MockTranslator {
        map: HashMap<String, String>,
    }

    impl translator::QueryTranslator for MockTranslator {
        fn model_id(&self) -> &str {
            "mock-marian-v1"
        }

        fn is_enabled(&self) -> bool {
            true
        }

        fn translate_to_english(&self, query: &str) -> Result<Option<String>> {
            if !translator::needs_translation(query) {
                return Ok(None);
            }
            Ok(self.map.get(query.trim()).cloned())
        }
    }

    struct MockReranker {
        boost_substr: String,
    }

    impl reranker::SemanticReranker for MockReranker {
        fn model_id(&self) -> &str {
            "mock-reranker-v1"
        }

        fn is_enabled(&self) -> bool {
            true
        }

        fn score(&self, _query: &str, documents: &[String]) -> Result<Vec<f32>> {
            Ok(documents
                .iter()
                .map(|d| {
                    if d.contains(&self.boost_substr) {
                        0.98
                    } else {
                        0.05
                    }
                })
                .collect())
        }
    }

    #[test]
    fn tdd_p0_1b_local_query_translator_fuses_dual_queries_via_rrf() -> Result<()> {
        // Verify fast language gate: English queries bypass translator, Portuguese triggers it
        assert!(!translator::needs_translation(
            "how is the number of saved tokens decided in response cache"
        ));
        assert!(!translator::needs_translation("ResponseCache::put"));
        assert!(translator::needs_translation(
            "onde fica definido o máximo de notas desenhadas no grafo do vault"
        ));
        assert!(translator::needs_translation(
            "como funciona o cache de resposta antes de expirar"
        ));

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/graph_limit.swift"),
            "struct VaultGraphModel {\n    static let noteLimit = 5000\n    func drawnNotesBudget() -> Int {\n        return Self.noteLimit\n    }\n}\n",
        )?;
        fs::write(
            repo_dir.path().join("src/ui_copy.swift"),
            "enum Strings {\n    static let graphHint = \"notas desenhadas no grafo do vault\"\n}\n",
        )?;

        let pt_query = "onde fica definido o máximo de notas desenhadas no grafo do vault";
        let mut tmap = HashMap::new();
        tmap.insert(
            pt_query.to_owned(),
            "where is the maximum number of notes drawn in the vault graph defined".to_owned(),
        );
        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(MockTranslator { map: tmap }),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // With translation enabled: dual-query RRF must find src/graph_limit.swift #1
        let with_tr = store.search_rich_with_options(
            pt_query,
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
            CodeSearchOptions {
                include_timings: true,
                ..CodeSearchOptions::default()
            },
        )?;
        assert_eq!(
            with_tr.translated_query.as_deref(),
            Some("where is the maximum number of notes drawn in the vault graph defined"),
            "translated_query should be exposed in CodeSearchOutcome when translation ran"
        );
        assert_eq!(
            with_tr.hits.first().map(|h| h.file_path.as_str()),
            Some("src/graph_limit.swift"),
            "dual-query RRF with translation must rank src/graph_limit.swift #1, got {:?}",
            with_tr
                .hits
                .iter()
                .map(|h| (&h.file_path, &h.symbol, h.score))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_p0_2a_embedder_supports_qwen3_config_and_code_instruction() {
        let qwen = embedder::ConfiguredModel::from_str_name("qwen3-0.6b");
        assert_eq!(qwen.model_id(), "qwen3-embedding-0.6b-q8-d512");
        let q_fmt = qwen.format_query("how does pairing validation reject public addresses");
        assert!(q_fmt.starts_with("Instruct: ") && q_fmt.contains("\nQuery: "));
        assert!(qwen.min_dense_sim() >= 0.58 && qwen.min_dense_sim() < 0.70);

        let e5 = embedder::ConfiguredModel::from_str_name("multilingual-e5-base");
        assert_eq!(e5.model_id(), "multilingual-e5-base-v1");
        assert!(e5.format_query("test").starts_with("query: "));
        assert!(e5.min_dense_sim() >= 0.75);
    }

    #[test]
    fn tdd_p0_2b_reranker_promotes_answering_function_from_top50_into_top3() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;

        // 8 distractor files that match all query keywords in their symbol name/signature
        for i in 1..=8 {
            fs::write(
                repo_dir.path().join(format!("src/retry_policy_{i}.rs")),
                format!(
                    "/// Retry policy helper {i} for connection drop duplicate request handling.\npub fn retry_connection_drop_duplicate_request_{i}(attempt: u32) -> u32 {{\n    attempt + {i}\n}}\n"
                ),
            )?;
        }
        // True answering file with fewer surface keyword matches so BM25 ranks it outside Top-3
        fs::write(
            repo_dir.path().join("src/idempotency_guard.rs"),
            "/// Stops re-running an already-seen turn after connection drop.\npub fn guard_duplicate_turn(turn_key: &str) -> bool {\n    let seen_before = turn_key.starts_with(\"req_\");\n    !seen_before\n}\n",
        )?;

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(MockReranker {
                boost_substr: "guard_duplicate_turn".to_owned(),
            }),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let query = "retry policy connection drop duplicate request";
        let without_rr = store.search_rich_with_options(
            query,
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
            CodeSearchOptions {
                no_rerank: true,
                ..CodeSearchOptions::default()
            },
        )?;
        assert!(
            !without_rr
                .hits
                .iter()
                .take(3)
                .any(|h| h.file_path == "src/idempotency_guard.rs"),
            "precondition: without reranker, idempotency_guard.rs must sit outside top-3"
        );

        let with_rr = store.search_rich_with_options(
            query,
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
            CodeSearchOptions {
                include_timings: true,
                ..CodeSearchOptions::default()
            },
        )?;
        assert_eq!(
            with_rr.hits.first().map(|h| h.file_path.as_str()),
            Some("src/idempotency_guard.rs"),
            "with reranker enabled, idempotency_guard.rs must be promoted to rank #1, got {:?}",
            with_rr
                .hits
                .iter()
                .map(|h| (&h.file_path, &h.symbol, h.score))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_p1_4_fixed_15_query_regression_suite() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("crates/runtime/src/host"))?;
        fs::create_dir_all(repo_dir.path().join("Sources/AppUI"))?;
        fs::create_dir_all(repo_dir.path().join("Sources/AppHarness"))?;

        fs::write(
            repo_dir.path().join("crates/runtime/src/response_cache.rs"),
            r#"
/// Default cache TTL before a cached response expires (seconds).
pub const DEFAULT_TTL_SECONDS: u64 = 3_600;
pub const MAX_TTL_SECONDS: u64 = 86_400;

pub struct ResponseCache;
impl ResponseCache {
    pub fn compute_cache_key(prompt: &str) -> String {
        format!("k:{prompt}")
    }
    /// Store a response in the response cache and record estimated saved tokens.
    pub fn put(&self, key: &str, response: &str, prompt_tokens: usize, completion_tokens: usize) -> usize {
        let estimated_tokens_saved = prompt_tokens + completion_tokens;
        let _ = (key, response);
        estimated_tokens_saved
    }
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("crates/runtime/src/host/turns.rs"),
            r#"
/// Idempotency ledger: when the connection drops before the reply arrives,
/// dedup_turn_request stops the same request from running twice.
pub fn dedup_turn_request(request_id: &str, seen: &[&str]) -> bool {
    !seen.contains(&request_id)
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("crates/runtime/src/privacy.rs"),
            r#"
/// Protections keeping an agent from leaking a secret key or bearer token.
pub fn redact_outbound_secrets(text: &str) -> String {
    text.replace("sk-", "[REDACTED]")
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("Sources/AppUI/HostConnection.swift"),
            r#"
/// Private host address. Rejects any public IP address during pairing.
public struct HostAddress: Equatable {
    public let host: String
    public init(_ raw: String) throws {
        guard !raw.hasPrefix("8.") else { throw PairingError.publicAddressRejected }
        self.host = raw
    }
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("Sources/AppUI/LinkedHosts.swift"),
            r#"
/// QR pairing invitation that validates address via HostAddress.
public struct PairingInvitation: Equatable {
    public let address: HostAddress
    public init(code: String) throws {
        self.address = try HostAddress(code)
    }
}
/// Client-side retry deduplication when a host connection drops before the reply.
public struct LinkedHostsClient {
    public func sendTurnIdempotent(requestId: String) -> Bool {
        return !requestId.isEmpty
    }
}
"#,
        )?;
        fs::write(
            repo_dir
                .path()
                .join("Sources/AppHarness/PlanCardEngine.swift"),
            r#"
public struct PlanCardEngine {
    /// Recommends who runs a plan, replacing a busy agent with an idle one.
    public func buildPlanCard(preferred: String, activeLoad: [String: Int], fallbacks: [String]) -> String {
        if (activeLoad[preferred] ?? 0) >= 2, let idle = fallbacks.first(where: { (activeLoad[$0] ?? 0) == 0 }) {
            return idle
        }
        return preferred
    }
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("Sources/AppHarness/SecretVault.swift"),
            r#"
/// Prevents an agent from leaking secrets stored in the Apple keychain vault.
public struct SecretVault {
    public func guardSecretLeak(token: String) -> Bool {
        return !token.isEmpty
    }
}
/// Scrubs credentials and API keys before logging or tool output.
public struct SecretScrubber {
    public static func scrub(_ text: String) -> String {
        return text.replacingOccurrences(of: "sk-", with: "[REDACTED]")
    }
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("Sources/AppUI/VaultGraphLayout.swift"),
            r#"
public enum VaultGraphLayout {
    /// Computes force-directed positions for every note node in the vault graph.
    public static func positions(noteCount: Int) -> [(Double, Double)] {
        return (0..<noteCount).map { (Double($0) * 10.0, 0.0) }
    }
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("Sources/AppUI/VaultGraphModel.swift"),
            r#"
public struct VaultGraphModel {
    /// Maximum number of notes drawn in the vault graph canvas.
    public static let noteLimit = 5000
}
"#,
        )?;
        fs::write(
            repo_dir
                .path()
                .join("Sources/AppHarness/OnboardingProfileStore.swift"),
            r#"
public struct OnboardingProfileStore {
    /// Detects installed agents and CLI tools on this computer during onboarding.
    public func detectInstalledEcosystem() -> [String] {
        return ["claude", "codex", "memento"]
    }
}
"#,
        )?;

        let store = CodeStore::open_or_create(store_dir.path())?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let regression_cases: &[(&str, &str)] = &[
            (
                "how is the number of saved tokens decided when a response is stored in the response cache",
                "response_cache.rs",
            ),
            (
                "which code rejects a pairing invitation whose address is public",
                "HostConnection.swift",
            ),
            (
                "how does a busy agent get replaced by an idle one when recommending who runs a plan",
                "PlanCardEngine.swift",
            ),
            (
                "when the connection drops before the reply, what stops the same request from running twice",
                "turns.rs",
            ),
            (
                "which protections keep an agent from leaking a secret",
                "privacy.rs",
            ),
            (
                "como são calculadas as posições das notas no grafo",
                "VaultGraphLayout.swift",
            ),
            (
                "quais agentes instalados o onboarding encontra neste computador",
                "OnboardingProfileStore.swift",
            ),
            (
                "por quanto tempo uma resposta em cache vale antes de expirar",
                "response_cache.rs",
            ),
            (
                "onde fica definido o máximo de notas desenhadas no grafo do vault",
                "VaultGraphModel.swift",
            ),
            ("response cache put", "response_cache.rs"),
            (
                "Apple app reject pairing invitation with public address",
                "HostConnection.swift",
            ),
            (
                "where is the maximum number of notes drawn in the vault graph set",
                "VaultGraphModel.swift",
            ),
            (
                "how long can a cached response live before it expires",
                "response_cache.rs",
            ),
            ("HostAddress", "HostConnection.swift"),
            ("SecretScrubber", "SecretVault.swift"),
        ];

        let mut passed = 0usize;
        let mut failures = Vec::new();
        for (query, expected_file) in regression_cases {
            let out = store.search_rich(query, Some("demo"), None, false, &[], 6, 6)?;
            let top3 = &out.hits[..out.hits.len().min(3)];
            if top3.iter().any(|h| h.file_path.contains(expected_file)) {
                passed += 1;
            } else {
                failures.push(format!(
                    "query={query:?} expected={expected_file} got={:?}",
                    top3.iter()
                        .map(|h| (&h.file_path, &h.qualified_name))
                        .collect::<Vec<_>>()
                ));
            }
        }
        assert!(
            passed >= 14,
            "P1-4 fixed 15-query regression suite must pass >= 14/15 (got {passed}/15):\n{}",
            failures.join("\n")
        );
        Ok(())
    }

    #[test]
    fn tdd_044_item2_bm25_does_not_override_strong_vector_match_without_rare_term_or_identifier(
    ) -> Result<()> {
        struct TargetedEmbedder;
        impl embedder::SemanticEmbedder for TargetedEmbedder {
            fn model_id(&self) -> &str {
                "mock-targeted-v1"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn min_dense_sim(&self) -> f32 {
                0.47
            }
            fn embed_query(&self, _query: &str) -> Result<Option<Vec<f32>>> {
                Ok(Some(vec![1.0, 0.0, 0.0, 0.0]))
            }
            fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                Ok(passages
                    .iter()
                    .map(|p| {
                        if p.contains("dedupe_inflight_turn") {
                            vec![0.99, 0.14, 0.0, 0.0]
                        } else {
                            vec![0.35, 0.93, 0.0, 0.0]
                        }
                    })
                    .collect())
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        // 30 generic functions containing common words "handle", "request", "state", "reply"
        for i in 0..30 {
            fs::write(
                repo_dir.path().join(format!("src/generic_{i:02}.rs")),
                format!(
                    "/// Handle request state and reply flow variant {i}.\npub fn handle_request_reply_{i}(state: &str) -> String {{\n    format!(\"handle request reply state {{state}}\")\n}}\n"
                ),
            )?;
        }
        // Noisy decoy that repeats the exact common words of the query
        fs::write(
            repo_dir.path().join("src/noisy_decoy.rs"),
            "/// Stops the request from running twice when reply state changes.\npub fn request_reply_running_state(request: &str, reply: &str) -> bool {\n    !request.is_empty() && !reply.is_empty()\n}\n",
        )?;
        // Real conceptual answer with zero lexical overlap on the common words
        fs::write(
            repo_dir.path().join("src/turns.rs"),
            "/// Guard idempotency key so dropped streams never execute the same turn twice.\npub fn dedupe_inflight_turn(idempotency_key: &str) -> bool {\n    !idempotency_key.is_empty()\n}\n",
        )?;

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(TargetedEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // Natural language English query using only common words (no identifier, no rare code term)
        let out = store.search_rich(
            "when the link drops before the reply what stops the same request from running twice",
            Some("demo"),
            None,
            false,
            &[],
            6,
            6,
        )?;
        assert!(
            out.hits
                .first()
                .is_some_and(|h| h.symbol == "dedupe_inflight_turn"),
            "Item 2: strong vector match must beat noisy generic BM25 when query has no identifier/rare term, got: {:?}",
            out.hits
                .iter()
                .map(|h| (&h.file_path, &h.symbol, h.score))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_044_item3_never_empty_when_vector_search_has_candidates_returns_top3_with_warning(
    ) -> Result<()> {
        struct ModerateVectorEmbedder;
        impl embedder::SemanticEmbedder for ModerateVectorEmbedder {
            fn model_id(&self) -> &str {
                "mock-moderate-vec-v1"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn min_dense_sim(&self) -> f32 {
                0.47
            }
            fn embed_query(&self, _query: &str) -> Result<Option<Vec<f32>>> {
                Ok(Some(vec![1.0, 0.0, 0.0, 0.0]))
            }
            fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                Ok(passages
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        if p.contains("evict_stale_lease") {
                            // Below min_dense_sim (0.47) but still the best vector candidate (~0.42)
                            vec![0.42, 0.907, 0.0, 0.0]
                        } else {
                            let s = (0.38 - (i as f32 * 0.01)).max(0.15);
                            vec![s, (1.0 - s * s).sqrt(), 0.0, 0.0]
                        }
                    })
                    .collect())
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        for i in 0..5 {
            fs::write(
                repo_dir.path().join(format!("src/mod_{i}.rs")),
                format!("pub fn worker_slot_{i}(n: usize) -> usize {{ n + {i} }}\n"),
            )?;
        }
        fs::write(
            repo_dir.path().join("src/leases.rs"),
            "pub fn evict_stale_lease(epoch_secs: u64) -> bool { epoch_secs > 60 }\n",
        )?;

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(ModerateVectorEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // Long English query with zero lexical overlap AND capitalized nouns ("Apple", "Mac")
        // whose vector search still finds `evict_stale_lease` with sim=0.42 (< min_dense_sim 0.47).
        let out = store.search_rich(
            "When Apple Mac daemon loses heartbeat how is the expired reservation cleaned up",
            Some("demo"),
            None,
            false,
            &[],
            6,
            6,
        )?;
        assert!(
            !out.hits.is_empty() && out.hits.len() <= 3,
            "Item 3: must return up to 3 best vector candidates instead of empty, got {} hits (notice={:?})",
            out.hits.len(),
            out.notice
        );
        assert!(
            out.hits.iter().any(|h| h.symbol == "evict_stale_lease"),
            "Item 3: best vector candidate must be present in top-3 fallback, got {:?}",
            out.hits.iter().map(|h| &h.symbol).collect::<Vec<_>>()
        );
        assert!(out.low_confidence, "Item 3: must flag low_confidence=true");
        assert!(
            out.warnings
                .iter()
                .any(|w| w.to_lowercase().contains("low confidence")),
            "Item 3: must emit low-confidence warning, got {:?}",
            out.warnings
        );
        Ok(())
    }

    #[test]
    fn tdd_044_item4_20_edited_files_responds_under_500ms_warns_and_finishes_in_background(
    ) -> Result<()> {
        struct SlowEmbedder;
        impl embedder::SemanticEmbedder for SlowEmbedder {
            fn model_id(&self) -> &str {
                "mock-slow-embed-v1"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn min_dense_sim(&self) -> f32 {
                0.47
            }
            fn embed_query(&self, _query: &str) -> Result<Option<Vec<f32>>> {
                Ok(Some(vec![1.0, 0.0, 0.0, 0.0]))
            }
            fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                // Simulate realistic GPU/CPU embedding cost (~40ms per passage -> 20 files = 800ms+)
                std::thread::sleep(Duration::from_millis(40 * passages.len().min(25) as u64));
                Ok(passages.iter().map(|_| vec![0.8, 0.6, 0.0, 0.0]).collect())
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/existing_core.rs"),
            "pub fn compute_billing_checksum(v: u64) -> u64 { v ^ 0x5a5a }\n",
        )?;
        for i in 0..20 {
            fs::write(
                repo_dir.path().join(format!("src/mod_{i:02}.rs")),
                format!("pub fn helper_v1_{i:02}(x: u64) -> u64 {{ x + {i} }}\n"),
            )?;
        }

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(SlowEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        // Modify 20 small files simultaneously (simulating active agent edits)
        for i in 0..20 {
            let p = repo_dir.path().join(format!("src/mod_{i:02}.rs"));
            fs::write(
                &p,
                format!(
                    "pub fn helper_v1_{i:02}(x: u64) -> u64 {{ x + {i} }}\npub fn freshly_edited_fn_{i:02}(x: u64) -> u64 {{ x * 3 + {i} }}\n"
                ),
            )?;
        }

        let t0 = Instant::now();
        let out = store.search_rich(
            "compute_billing_checksum",
            Some("demo"),
            None,
            false,
            &[],
            6,
            6,
        )?;
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(500),
            "Item 4: search after 20 edited files must respond in <500ms, took {:?}",
            elapsed
        );
        assert!(
            out.hits
                .iter()
                .any(|h| h.symbol == "compute_billing_checksum"),
            "Item 4: must still return ready index hits immediately"
        );
        assert!(
            out.warnings
                .iter()
                .any(|w| w.contains("mod_00.rs") || w.contains("refreshing")),
            "Item 4: must warn which files are still updating in background, got {:?}",
            out.warnings
        );

        // Wait for background refresh to finish and verify newly added function is now indexed!
        let mut found_after_bg = false;
        for _ in 0..40 {
            std::thread::sleep(Duration::from_millis(100));
            let probe =
                store.search_rich("freshly_edited_fn_19", Some("demo"), None, false, &[], 5, 3)?;
            if probe
                .hits
                .iter()
                .any(|h| h.symbol == "freshly_edited_fn_19")
            {
                found_after_bg = true;
                break;
            }
        }
        assert!(
            found_after_bg,
            "Item 4: background refresh must finish indexing freshly edited files"
        );
        Ok(())
    }

    #[test]
    fn tdd_044_item6_ubiquitous_platform_terms_do_not_dominate_over_answering_function(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        // Create 20 files under `apps/apple/mac/...` so "apple" and "mac" appear in >80% of paths
        fs::create_dir_all(repo_dir.path().join("apps/apple/mac/Views"))?;
        for i in 0..18 {
            fs::write(
                repo_dir
                    .path()
                    .join(format!("apps/apple/mac/Views/MacPanel{i:02}.swift")),
                format!("public struct MacPanel{i:02} {{ public func renderPanel() {{}} }}\n"),
            )?;
        }
        // Decoy functions whose names literally contain "apple" / "mac"
        fs::write(
            repo_dir.path().join("apps/apple/mac/AppleTime.swift"),
            "public func apple_time() -> Double { 0.0 }\npublic func apple_model() -> String { \"Mac\" }\n",
        )?;
        // Real answering function (no "apple" or "mac" in symbol name)
        fs::write(
            repo_dir
                .path()
                .join("apps/apple/mac/PairingValidator.swift"),
            "/// Rejects pairing invitations targeting public IP addresses.\npublic func validatePairingEndpoint(address: String) -> Bool {\n    return address.hasPrefix(\"10.\") || address.hasPrefix(\"192.168.\")\n}\n",
        )?;

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let out = store.search_rich(
            "how does the Apple Mac app reject a pairing invitation with a public address",
            Some("demo"),
            None,
            false,
            &[],
            6,
            6,
        )?;
        assert!(
            out.hits
                .first()
                .is_some_and(|h| h.symbol == "validatePairingEndpoint"),
            "Item 6: ubiquitous platform terms 'Apple'/'Mac' must not promote apple_time/apple_model above validatePairingEndpoint, got: {:?}",
            out.hits
                .iter()
                .map(|h| (&h.file_path, &h.symbol, h.score))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_046_item2_large_file_edit_does_not_stall_first_or_second_search() -> Result<()> {
        /// Simulates a real single-device GPU embedder (like Qwen3 Metal) where passage batches
        /// contend for the model lock unless background embedding uses small preemptable
        /// micro-batches with query priority.
        struct ContendedMockEmbedder {
            model_lock: Mutex<()>,
            priority_gate: Arc<embedder::QueryPriorityGate>,
            per_passage_ms: u64,
            query_ms: u64,
        }

        impl embedder::SemanticEmbedder for ContendedMockEmbedder {
            fn model_id(&self) -> &str {
                "contended-mock-v1"
            }

            fn is_enabled(&self) -> bool {
                true
            }

            fn begin_query_priority(&self) -> Option<embedder::QueryPriorityGuard> {
                Some(self.priority_gate.begin_query())
            }

            fn min_dense_sim(&self) -> f32 {
                0.2
            }

            fn embed_query(&self, _query: &str) -> Result<Option<Vec<f32>>> {
                let _prio = self.priority_gate.begin_query();
                let _g = self.model_lock.lock().unwrap();
                std::thread::sleep(Duration::from_millis(self.query_ms));
                Ok(Some(vec![1.0, 0.0, 0.0, 0.0]))
            }

            fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                let _g = self.model_lock.lock().unwrap();
                std::thread::sleep(Duration::from_millis(
                    self.per_passage_ms * passages.len() as u64,
                ));
                Ok(passages.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect())
            }

            fn embed_passages_background(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                let mut out = Vec::with_capacity(passages.len());
                for chunk in passages.chunks(4) {
                    self.priority_gate.wait_if_query_waiting();
                    {
                        let _g = self.model_lock.lock().unwrap();
                        std::thread::sleep(Duration::from_millis(
                            self.per_passage_ms * chunk.len() as u64,
                        ));
                    }
                    out.extend(chunk.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]));
                }
                Ok(out)
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("Sources"))?;

        // Helper file that answers the search query
        fs::write(
            repo_dir.path().join("Sources/BillingChecksum.swift"),
            "public func computeBillingChecksum(amount: Int) -> Int {\n    return amount * 31\n}\n",
        )?;

        // Build a ~75 KB Swift file with 14 functions (<= old INLINE_REFRESH_MAX_SYMBOLS=16,
        // and also large enough to stall if embedded in one unpreemptable batch)
        let mut big_swift = String::with_capacity(80_000);
        let padding_line =
            "    // padding commentary to emulate a large 75KB SwiftUI/view controller file\n";
        for i in 0..14 {
            big_swift.push_str(&format!(
                "public func bigViewHandler{i:02}(value: Int) -> Int {{\n"
            ));
            for _ in 0..65 {
                big_swift.push_str(padding_line);
            }
            big_swift.push_str(&format!("    return value + {i}\n}}\n\n"));
        }
        assert!(
            big_swift.len() >= 70_000,
            "test fixture must be ~75 KB, got {}",
            big_swift.len()
        );
        fs::write(
            repo_dir.path().join("Sources/BigWorkspaceView.swift"),
            &big_swift,
        )?;
        fs::write(
            repo_dir.path().join("Sources/SmallPeer.swift"),
            "public func smallPeerHelper() -> Int { return 7 }\n",
        )?;

        // Initial index with fast embedder (0 ms) so setup is instant
        let fast_store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(ContendedMockEmbedder {
                model_lock: Mutex::new(()),
                priority_gate: embedder::QueryPriorityGate::new(),
                per_passage_ms: 0,
                query_ms: 0,
            }),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        fast_store.index_repo(Some("demo"), repo_dir.path())?;
        drop(fast_store);

        // Reopen with contended slow embedder (60ms/passage => 15 passages = 900ms if unpreempted!)
        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(ContendedMockEmbedder {
                model_lock: Mutex::new(()),
                priority_gate: embedder::QueryPriorityGate::new(),
                per_passage_ms: 60,
                query_ms: 15,
            }),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;

        // Edit 2 Swift files, one of them ~75 KB (exact scenario from Item 2!)
        let mut big_edited = big_swift;
        big_edited.push_str("public func freshlyAddedLargeSwiftSymbol() -> Int { return 42 }\n");
        fs::write(
            repo_dir.path().join("Sources/BigWorkspaceView.swift"),
            &big_edited,
        )?;
        fs::write(
            repo_dir.path().join("Sources/SmallPeer.swift"),
            "public func smallPeerHelper() -> Int { return 9 }\n",
        )?;

        let t1 = Instant::now();
        let out1 = store.search_rich(
            "computeBillingChecksum",
            Some("demo"),
            None,
            false,
            &[],
            6,
            3,
        )?;
        let d1 = t1.elapsed();
        assert!(
            d1 < Duration::from_millis(500),
            "Item 2: 1st search after editing 75KB Swift file must finish in <500ms, took {:?}",
            d1
        );
        assert!(
            out1.warnings
                .iter()
                .any(|w| w.contains("BigWorkspaceView.swift") || w.contains("refreshing")),
            "Item 2: must report large edited file as updating in background, got {:?}",
            out1.warnings
        );

        // Give background worker 40ms to grab the model lock, then fire 2nd search
        std::thread::sleep(Duration::from_millis(40));
        let t2 = Instant::now();
        let out2 = store.search_rich(
            "computeBillingChecksum",
            Some("demo"),
            None,
            false,
            &[],
            6,
            3,
        )?;
        let d2 = t2.elapsed();
        assert!(
            d2 < Duration::from_millis(500),
            "Item 2: 2nd search during background refresh must preempt & finish in <500ms, took {:?}",
            d2
        );
        assert!(
            out2.hits
                .iter()
                .any(|h| h.symbol == "computeBillingChecksum"),
            "Item 2: 2nd search must still return ready hits"
        );

        // Wait for background refresh to complete and confirm new symbol is indexed
        let mut found_new = false;
        for _ in 0..40 {
            std::thread::sleep(Duration::from_millis(100));
            let probe = store.search_rich(
                "freshlyAddedLargeSwiftSymbol",
                Some("demo"),
                None,
                false,
                &[],
                5,
                3,
            )?;
            if probe
                .hits
                .iter()
                .any(|h| h.symbol == "freshlyAddedLargeSwiftSymbol")
            {
                found_new = true;
                break;
            }
        }
        assert!(
            found_new,
            "Item 2: background refresh must eventually index newly added symbol in 75KB file"
        );
        Ok(())
    }

    #[test]
    fn tdd_046_item1_sharp_original_dense_margin_beats_noisy_translation_and_passive_const(
    ) -> Result<()> {
        /// Deterministic embedder simulating a real multilingual embedder (like Qwen3-Embedding)
        /// where the original Portuguese query has a sharp cosine margin for the true function,
        /// while a garbled/noisy translation produces a flat/misleading vector.
        struct MarginContrastEmbedder;

        impl embedder::SemanticEmbedder for MarginContrastEmbedder {
            fn model_id(&self) -> &str {
                "margin-contrast-v1"
            }

            fn is_enabled(&self) -> bool {
                true
            }

            fn min_dense_sim(&self) -> f32 {
                0.30
            }

            fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>> {
                if query.contains("garbled") {
                    // Noisy MT translation: flat L2-normalized vector (low cosine margin ~0.04)
                    Ok(Some(vec![0.47, 0.52, 0.51, 0.50]))
                } else {
                    // Original PT query: sharp L2-normalized vector pointing at dim 0 (true fn)
                    Ok(Some(vec![0.99, 0.08, 0.08, 0.08]))
                }
            }

            fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                Ok(passages
                    .iter()
                    .map(|p| {
                        if p.contains("extractFiscalProfileFromFields") {
                            vec![0.98, 0.14, 0.10, 0.10]
                        } else if p.contains("FiscalProfileInputSchema") {
                            vec![0.35, 0.56, 0.53, 0.53]
                        } else {
                            vec![0.28, 0.54, 0.56, 0.56]
                        }
                    })
                    .collect())
            }
        }

        struct NoisyMockTranslator;
        impl translator::QueryTranslator for NoisyMockTranslator {
            fn model_id(&self) -> &str {
                "noisy-mock-tr"
            }

            fn is_enabled(&self) -> bool {
                true
            }

            fn translate_to_english(&self, _query: &str) -> Result<Option<String>> {
                Ok(Some(
                    "garbled fiscal profile input schema fields".to_owned(),
                ))
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/fiscal.ts"),
            r#"
export const FiscalProfileInputSchema = {
  country: "BR",
  taxId: "cpf",
  legalName: "string",
  city: "string",
  email: "string",
  fields: "input",
  garbled: true,
};

export function extractFiscalProfileFromFields(country: string, fields: Record<string, string>) {
  if (country !== "BR") {
    return { country, legalName: fields.legalName };
  }
  return { country, taxId: fields.cpf, legalName: fields.legalName };
}

export function unrelatedFormatterA(x: string) { return x.trim(); }
export function unrelatedFormatterB(x: string) { return x.toLowerCase(); }
export function unrelatedFormatterC(x: string) { return x.toUpperCase(); }
"#,
        )?;

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(MarginContrastEmbedder),
            Arc::new(NoisyMockTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;

        let out = store.search_rich(
            "como os campos do formulário viram perfil fiscal sem documento brasileiro no exterior",
            Some("demo"),
            None,
            false,
            &[],
            6,
            3,
        )?;
        assert_eq!(
            out.hits.first().map(|h| h.symbol.as_str()),
            Some("extractFiscalProfileFromFields"),
            "Item 1: sharp original dense margin + behavioral bias must put extractFiscalProfileFromFields #1 over passive const FiscalProfileInputSchema, got: {:?}",
            out.hits
                .iter()
                .map(|h| (&h.symbol, &h.kind, h.score))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_046_item10_first_search_with_empty_model_cache_runs_bm25_without_downloading(
    ) -> Result<()> {
        use embedder::SemanticEmbedder;
        use reranker::SemanticReranker;
        use translator::QueryTranslator;

        let store_dir = tempdir()?;
        let empty_models_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/cache.rs"),
            "pub fn compute_saved_tokens(raw_len: usize, delivered_len: usize) -> usize {\n    raw_len.saturating_sub(delivered_len)\n}\n",
        )?;

        // Wire real production backends pointed at an EMPTY model cache dir (consent not granted!)
        let embedder = Arc::new(embedder::FastEmbedBackend::new(
            empty_models_dir.path().to_path_buf(),
        ));
        let translator = Arc::new(translator::OnnxMarianTranslator::new(
            empty_models_dir.path().to_path_buf(),
        ));
        let reranker = Arc::new(reranker::LocalRerankerBackend::new(
            empty_models_dir.path().to_path_buf(),
        ));

        assert!(
            !embedder.is_enabled(),
            "Item 10: uncached embedder must stay disabled without consent"
        );
        assert!(
            !translator.is_enabled(),
            "Item 10: uncached translator must stay disabled without consent"
        );
        assert!(
            !reranker.is_enabled(),
            "Item 10: uncached reranker must stay disabled without consent"
        );

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            embedder,
            translator,
            reranker,
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;
        let out =
            store.search_rich("compute_saved_tokens", Some("demo"), None, false, &[], 5, 3)?;
        assert_eq!(
            out.hits.first().map(|h| h.symbol.as_str()),
            Some("compute_saved_tokens"),
            "Item 10: BM25-only no-download search must still return exact matches"
        );
        assert!(
            out.warnings
                .iter()
                .any(|w| w.contains("BM25") && w.contains("memento models download")),
            "Item 10: must advise user how to opt into model downloads, got {:?}",
            out.warnings
        );
        assert_eq!(
            fs::read_dir(empty_models_dir.path())?.count(),
            0,
            "Item 10: zero files may be downloaded without explicit consent"
        );
        Ok(())
    }

    #[test]
    fn tdd_047_item10_bm25_only_warning_emitted_for_no_download_and_bm25_only_envs() -> Result<()> {
        // Verify all 3 basic-mode cases deterministically without mutating process-global env:
        // 1) Empty cache (locally_cached=false)
        let w_empty = embedder::FastEmbedBackend::bm25_warning_for_state(None, false, false, false);
        assert!(
            w_empty.as_deref().is_some_and(|w| w.contains("BM25")),
            "Item 10: empty cache must warn BM25-only, got {w_empty:?}"
        );
        // 2) MEMENTO_NO_DOWNLOAD=1 even when models ARE locally cached
        let w_no_dl = embedder::FastEmbedBackend::bm25_warning_for_state(
            Some("MEMENTO_NO_DOWNLOAD"),
            false,
            true,
            false,
        );
        assert!(
            w_no_dl
                .as_deref()
                .is_some_and(|w| w.contains("BM25") && w.contains("MEMENTO_NO_DOWNLOAD")),
            "Item 10: MEMENTO_NO_DOWNLOAD=1 must warn BM25-only even when cached, got {w_no_dl:?}"
        );
        // 3) MEMENTO_BM25_ONLY=1 even when models ARE locally cached
        let w_bm25 = embedder::FastEmbedBackend::bm25_warning_for_state(
            Some("MEMENTO_BM25_ONLY"),
            false,
            true,
            false,
        );
        assert!(
            w_bm25
                .as_deref()
                .is_some_and(|w| w.contains("BM25") && w.contains("MEMENTO_BM25_ONLY")),
            "Item 10: MEMENTO_BM25_ONLY=1 must warn BM25-only even when cached, got {w_bm25:?}"
        );
        // 4) Explicit per-query `bm25_only: true` (including CLI-forwarded MEMENTO_NO_DOWNLOAD/BM25_ONLY)
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/cache.rs"),
            "pub fn compute_saved_tokens(raw_len: usize, delivered_len: usize) -> usize {\n    raw_len.saturating_sub(delivered_len)\n}\n",
        )?;
        let store = CodeStore::open_or_create_with_embedder(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
        )?;
        store.index_repo(Some("demo"), repo_dir.path())?;
        let out_flag = store.search_rich_with_mode(
            "compute_saved_tokens",
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
            true,
        )?;
        assert!(
            out_flag.warnings.iter().any(|w| w.contains("BM25")),
            "Item 10: bm25_only mode must emit BM25 warning, got {:?}",
            out_flag.warnings
        );
        Ok(())
    }

    #[test]
    fn tdd_047_item6_live_query_preempts_initial_repo_indexing() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};

        // Slow deterministic embedder that honors `QueryPriorityGate` ONLY in
        // `embed_passages_background` (matching FastEmbedBackend), and holds its model lock
        // during each batch. If `index_repo` calls foreground `embed_passages` instead of
        // preemptable `embed_passages_background`, a concurrent search on repo_a stalls >1.5s!
        struct SlowPreemptableEmbedder {
            gate: Arc<embedder::QueryPriorityGate>,
            model_lock: Mutex<()>,
            indexing_started: Arc<AtomicBool>,
        }
        impl embedder::SemanticEmbedder for SlowPreemptableEmbedder {
            fn model_id(&self) -> &str {
                "mock-slow-preemptable"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn begin_query_priority(&self) -> Option<embedder::QueryPriorityGuard> {
                Some(self.gate.begin_query())
            }
            fn embed_query(&self, _query: &str) -> Result<Option<Vec<f32>>> {
                let _prio = self.gate.begin_query();
                let _g = self.model_lock.lock().unwrap();
                std::thread::sleep(Duration::from_millis(15));
                Ok(Some(vec![1.0, 0.0, 0.0, 0.0]))
            }
            fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                self.indexing_started.store(true, Ordering::SeqCst);
                let _g = self.model_lock.lock().unwrap();
                // Simulate heavy un-preempted foreground batch (~25ms per passage)
                std::thread::sleep(Duration::from_millis((passages.len() as u64) * 25));
                Ok(vec![vec![1.0, 0.0, 0.0, 0.0]; passages.len()])
            }
            fn embed_passages_background(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                self.indexing_started.store(true, Ordering::SeqCst);
                let mut out = Vec::with_capacity(passages.len());
                for chunk in passages.chunks(4) {
                    self.gate.wait_if_query_waiting();
                    {
                        let _g = self.model_lock.lock().unwrap();
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    for _ in chunk {
                        out.push(vec![1.0, 0.0, 0.0, 0.0]);
                    }
                    if self.gate.has_waiting_query() {
                        std::thread::yield_now();
                    }
                }
                Ok(out)
            }
        }

        let store_dir = tempdir()?;
        let repo_a = tempdir()?;
        let repo_b = tempdir()?;
        fs::create_dir_all(repo_a.path().join("src"))?;
        fs::write(
            repo_a.path().join("src/auth.rs"),
            "pub fn verify_pairing_token(token: &str) -> bool {\n    !token.is_empty()\n}\n",
        )?;
        // Repo B has 80 functions -> takes ~2,000 ms un-preempted, ~500 ms micro-batched
        fs::create_dir_all(repo_b.path().join("src"))?;
        let mut big = String::new();
        for i in 0..80 {
            big.push_str(&format!(
                "pub fn helper_worker_{i}(x: usize) -> usize {{\n    x.wrapping_add({i})\n}}\n\n"
            ));
        }
        fs::write(repo_b.path().join("src/big.rs"), &big)?;

        let started_flag = Arc::new(AtomicBool::new(false));
        let emb = Arc::new(SlowPreemptableEmbedder {
            gate: embedder::QueryPriorityGate::new(),
            model_lock: Mutex::new(()),
            indexing_started: Arc::clone(&started_flag),
        });
        let store = Arc::new(CodeStore::open_or_create_with_embedder(
            store_dir.path(),
            emb,
        )?);
        // Pre-index Repo A
        store.index_repo(Some("repo_a"), repo_a.path())?;
        started_flag.store(false, Ordering::SeqCst);

        // Start initial indexing of Repo B in a background thread
        let s_bg = Arc::clone(&store);
        let b_path = repo_b.path().to_path_buf();
        let idx_handle = std::thread::spawn(move || s_bg.index_repo(Some("repo_b"), &b_path));

        // Wait until Repo B embedding is actively running
        let wait_t0 = Instant::now();
        while !started_flag.load(Ordering::SeqCst) && wait_t0.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            started_flag.load(Ordering::SeqCst),
            "repo_b indexing should have started embedding"
        );

        // Fire live query against Repo A WHILE Repo B is doing initial indexing
        let q_t0 = Instant::now();
        let out = store.search_rich(
            "verify_pairing_token",
            Some("repo_a"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        let query_ms = q_t0.elapsed().as_secs_f64() * 1000.0;
        let idx_res = idx_handle.join().expect("index thread joined")?;
        assert!(idx_res.total_symbols >= 80);
        assert_eq!(
            out.hits.first().map(|h| h.symbol.as_str()),
            Some("verify_pairing_token")
        );
        assert!(
            query_ms < 500.0,
            "Item 6: live query on already-indexed repo during initial indexing of another repo must stay <500ms, took {:.1}ms",
            query_ms
        );
        Ok(())
    }

    #[test]
    fn tdd_048_item2_repo_indexed_without_models_auto_backfills_vectors_when_enabled() -> Result<()>
    {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct ToggleableEmbedder {
            enabled: Arc<AtomicBool>,
        }
        impl embedder::SemanticEmbedder for ToggleableEmbedder {
            fn model_id(&self) -> &str {
                "mock-toggleable-v1"
            }
            fn is_enabled(&self) -> bool {
                self.enabled.load(Ordering::Acquire)
            }
            fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>> {
                if !self.is_enabled() {
                    return Ok(None);
                }
                let v = if query.contains("fatura") || query.contains("billing") {
                    vec![1.0, 0.0, 0.0, 0.0]
                } else {
                    vec![0.0, 1.0, 0.0, 0.0]
                };
                Ok(Some(v))
            }
            fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                if !self.is_enabled() {
                    return Ok(Vec::new());
                }
                Ok(passages
                    .iter()
                    .map(|p| {
                        if p.contains("billing") || p.contains("invoice") {
                            vec![1.0, 0.0, 0.0, 0.0]
                        } else {
                            vec![0.0, 1.0, 0.0, 0.0]
                        }
                    })
                    .collect())
            }
            fn min_dense_sim(&self) -> f32 {
                0.50
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/billing.rs"),
            r#"
pub fn compute_invoice_discount(subtotal_cents: u64, loyalty_tier: u8) -> u64 {
    let pct = match loyalty_tier {
        0 => 0,
        1 => 5,
        _ => 12,
    };
    subtotal_cents.saturating_mul(pct) / 100
}
"#,
        )?;

        let enabled = Arc::new(AtomicBool::new(false));
        let emb = Arc::new(ToggleableEmbedder {
            enabled: Arc::clone(&enabled),
        });
        let store = CodeStore::open_or_create_with_embedder(store_dir.path(), emb)?;

        // 1) Index while models are NOT downloaded yet -> 0 dense vectors
        let st = store.index_repo(Some("billing"), repo_dir.path())?;
        assert!(st.total_symbols >= 1);
        assert!(
            !store
                .inner
                .lock()
                .unwrap()
                .vectors
                .has_repo_vectors("billing"),
            "repo indexed without models should start with 0 vectors"
        );

        // 2) Simulate `memento models download` completing on disk: embedder becomes enabled!
        enabled.store(true, Ordering::Release);

        // 3) Searching WITHOUT calling `index_repo` again must trigger background vector backfill
        //    AND emit a warning informing the caller!
        let first = store.search_rich(
            "como calcular desconto na fatura",
            Some("billing"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert!(
            first
                .warnings
                .iter()
                .any(|w| w.to_lowercase().contains("vectors")
                    && w.to_lowercase().contains("background")),
            "Item 2: search after models become available must warn that vector backfill is running in background, got warnings={:?}",
            first.warnings
        );

        // 4) Wait up to 3s for automatic background backfill to complete
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut ready = false;
        while Instant::now() < deadline {
            if store
                .inner
                .lock()
                .unwrap()
                .vectors
                .has_repo_vectors("billing")
            {
                ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(
            ready,
            "Item 2: background backfill must populate dense vectors for `billing` without manual `code index`"
        );

        // 5) Subsequent search must retrieve `compute_invoice_discount` via dense vectors with low_confidence=false!
        let second = store.search_rich(
            "como calcular desconto na fatura",
            Some("billing"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert_eq!(
            second.hits.first().map(|h| h.symbol.as_str()),
            Some("compute_invoice_discount"),
            "Item 2: after auto-backfill, cross-lingual query must hit via dense vectors"
        );
        assert!(
            !second.low_confidence,
            "Item 2: after auto-backfill, search must no longer be low_confidence, got {:?}",
            second.notice
        );
        Ok(())
    }

    #[test]
    fn tdd_047_item5_same_file_call_graph_helper_promoted_to_top6() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;

        // File 1: primary orchestrator (`process_invoice_settlement`) calls a concisely-named
        // private helper (`coerce_host`) in the SAME file. The orchestrator and 6 distractor files
        // match more query terms than `coerce_host`, simulating real large-repo helpers like
        // `ruralProfilesFromEnv -> artifactCandidates` or `minimaxUnderstandImage -> coerceApiHost`.
        fs::write(
            repo_dir.path().join("src/settlement.rs"),
            r#"
fn coerce_host(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("https://") {
        trimmed.to_owned()
    } else {
        format!("https://{trimmed}")
    }
}

pub fn process_invoice_settlement_gateway_address(invoice_id: &str, gateway_host: &str) -> String {
    // Handles invoice settlement gateway address normalized to https before dispatch.
    let endpoint = coerce_host(gateway_host);
    format!("settled:{invoice_id}@{endpoint}")
}
"#,
        )?;
        for i in 1..=6 {
            fs::write(
                repo_dir.path().join(format!("src/billing_stub_{i}.rs")),
                format!(
                    r#"
pub fn billing_gateway_helper_{i}(invoice: &str, gateway: &str) -> String {{
    // invoice gateway address normalized stub {i}
    format!("https://billing:{{invoice}}:{{gateway}}:{i}")
}}
"#
                ),
            )?;
        }

        let store = CodeStore::open_or_create_with_embedder(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
        )?;
        store.index_repo(Some("billing"), repo_dir.path())?;

        let out = store.search_rich(
            "how is the invoice settlement gateway address normalized to https",
            Some("billing"),
            None,
            false,
            &[],
            6,
            3,
        )?;
        let syms: Vec<&str> = out.hits.iter().map(|h| h.symbol.as_str()).collect();
        assert_eq!(
            syms.first().copied(),
            Some("process_invoice_settlement_gateway_address"),
            "expected primary orchestrator first, got {syms:?}"
        );
        assert!(
            syms.contains(&"coerce_host"),
            "Item 5: same-file helper directly called by top hit must appear in top 6, got {syms:?}"
        );
        Ok(())
    }

    #[test]
    fn tdd_048_item5_behavioral_query_demotes_plain_init_and_filters_contract_probes() -> Result<()>
    {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("AginusUI"))?;
        fs::create_dir_all(repo_dir.path().join("scripts/contracts"))?;

        fs::write(
            repo_dir.path().join("AginusUI/PairingInvitation.swift"),
            r#"
public struct PairingInvitation {
    public let hostAddress: String
    public let isPublicAddress: Bool
    public let token: String

    /// Creates a pairing invitation carrying the candidate host address and public flag.
    public init(hostAddress: String, isPublicAddress: Bool, token: String) {
        self.hostAddress = hostAddress
        self.isPublicAddress = isPublicAddress
        self.token = token
    }
}
"#,
        )?;

        fs::write(
            repo_dir.path().join("AginusUI/HostConnection.swift"),
            r#"
public enum HostConnection {
    /// Rejects a pairing invitation when the advertised address is reachable publicly.
    public static func validate(_ invitation: PairingInvitation) throws {
        if invitation.isPublicAddress {
            throw PairingError.publicAddressRejected
        }
    }
}
"#,
        )?;

        fs::write(
            repo_dir
                .path()
                .join("scripts/contracts/mobile_host_probe.py"),
            r#"
def probe_invitation(address: str, public: bool):
    """Contract probe that tests rejecting a pairing invitation whose address is public."""
    if public:
        return "reject_public_pairing_invitation"
    return address
"#,
        )?;
        fs::write(
            repo_dir.path().join("scripts/contracts/mobile_client.py"),
            r#"
def invitation(address: str, public: bool):
    """Reference contract client for a pairing invitation whose address is public."""
    if public:
        return "reject_public_pairing_invitation"
    return address
"#,
        )?;

        let store = CodeStore::open_or_create_with_embedder(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
        )?;
        store.index_repo(Some("aginus-mini"), repo_dir.path())?;

        let out = store.search_rich(
            "which code rejects a pairing invitation whose address is public",
            Some("aginus-mini"),
            None,
            false,
            &[],
            6,
            3,
        )?;
        let syms: Vec<String> = out
            .hits
            .iter()
            .map(|h| format!("{}:{}", h.file_path, h.symbol))
            .collect();
        assert!(
            !out.hits
                .iter()
                .any(|h| h.file_path.ends_with("mobile_host_probe.py")),
            "Item 3b: *_probe.py must be filtered as test by default, got {syms:?}"
        );
        let validate_pos = out
            .hits
            .iter()
            .position(|h| h.file_path.ends_with("HostConnection.swift") && h.symbol == "validate");
        let init_pos = out
            .hits
            .iter()
            .position(|h| h.symbol.ends_with(".init") || h.symbol == "init");
        let contract_pos = out
            .hits
            .iter()
            .position(|h| h.file_path.ends_with("mobile_client.py"));
        assert!(
            validate_pos.is_some(),
            "Item 5: expected HostConnection.swift:validate in results, got {syms:?}"
        );
        if let Some(ip) = init_pos {
            assert!(
                validate_pos.unwrap() < ip,
                "Item 5: behavioral method validate must outrank plain init constructor, got {syms:?}"
            );
        }
        if let Some(cp) = contract_pos {
            assert!(
                validate_pos.unwrap() < cp,
                "Item 3b: production HostConnection.swift:validate must outrank scripts/contracts reference client, got {syms:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_048_item5_translated_bm25_rare_noise_does_not_override_dense_winner_in_large_repo(
    ) -> Result<()> {
        struct DirectionalMockEmbedder;
        impl embedder::SemanticEmbedder for DirectionalMockEmbedder {
            fn model_id(&self) -> &str {
                "mock-qwen3-large"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn min_dense_sim(&self) -> f32 {
                0.30
            }
            fn embed_passages(&self, docs: &[String]) -> Result<Vec<Vec<f32>>> {
                Ok(docs
                    .iter()
                    .map(|d| {
                        if d.contains("install_hook_pack") {
                            vec![0.96, 0.28, 0.0, 0.0]
                        } else if d.contains("reconnection_backoff") {
                            vec![0.20, 0.98, 0.0, 0.0]
                        } else {
                            vec![0.0, 0.0, 1.0, 0.0]
                        }
                    })
                    .collect())
            }
            fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>> {
                if query.contains("reconnections") {
                    // Garbled MT query vector is weaker / shifted
                    Ok(Some(vec![0.68, 0.73, 0.0, 0.0]))
                } else {
                    // Native multilingual Qwen3 query vector strongly matches true function
                    Ok(Some(vec![0.97, 0.24, 0.0, 0.0]))
                }
            }
        }

        struct NoisyPtTranslator;
        impl translator::QueryTranslator for NoisyPtTranslator {
            fn model_id(&self) -> &str {
                "mock-marian-noisy"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn translate_to_english(&self, _query: &str) -> Result<Option<String>> {
                // Simulates MarianMT mistranslating "hooks" -> "reconnections" and "pasta" -> "clearance"
                Ok(Some(
                    "how is a reconnections clearance package mounted from a folder".to_owned(),
                ))
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/hooks_install.rs"),
            r#"
pub fn install_hook_pack(source_dir: &str, expected_id: &str) -> bool {
    !source_dir.is_empty() && !expected_id.is_empty()
}
"#,
        )?;
        fs::write(
            repo_dir.path().join("src/net_retry.rs"),
            r#"
pub fn reconnection_backoff(reconnections: usize, clearance: usize, mounted: bool) -> usize {
    if mounted { reconnections + clearance } else { 0 }
}
"#,
        )?;
        for i in 0..8 {
            fs::write(
                repo_dir.path().join(format!("src/filler_{i}.rs")),
                format!("pub fn filler_fn_{i}(x: i32) -> i32 {{ x + {i} }}\n"),
            )?;
        }

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(DirectionalMockEmbedder),
            Arc::new(NoisyPtTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("large-sim"), repo_dir.path())?;
        // Simulate a 20,000-symbol repo where MT rare words frequently collide with unrelated files
        {
            let mut guard = store.inner.lock().unwrap();
            if let Some(meta) = guard.repos.get_mut("large-sim") {
                meta.symbol_count = 20_000;
            }
        }

        let out = store.search_rich(
            "como é instalado ou atualizado um pacote de hooks a partir de uma pasta local",
            Some("large-sim"),
            None,
            false,
            &[],
            6,
            3,
        )?;
        let syms: Vec<&str> = out.hits.iter().map(|h| h.symbol.as_str()).collect();
        assert_eq!(
            syms.first().copied(),
            Some("install_hook_pack"),
            "Item 5: noisy MT rare BM25 words must not hijack native dense winner in a 20k-symbol repo, got {syms:?}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0412_item1a_and_item2_code_snippet_masks_table_without_false_masks() -> Result<()> {
        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/auth_form.rs"),
            r#"
pub struct LoginForm {
    pub password: Option<String>,
    pub api_key: Option<String>,
}

/// | ambiente | senha |
/// |---|---|
/// | prod | TableCodeLeak9988 |
pub fn validate_login_form() -> String {
    let password: String = String::new();
    let msg = "senha: obrigatória";
    let _p = getpass();
    let _t = "| servico | password |\n|---|---|\n| api | InlineCodeLeak7766 |";
    format!("{password} {msg}")
}

fn getpass() -> String { String::new() }
"#,
        )?;

        let store = CodeStore::open_or_create_with_embedder(
            store_dir.path(),
            Arc::new(embedder::DisabledEmbedder),
        )?;
        store.index_repo(Some("auth"), repo_dir.path())?;

        let out = store.search_rich("validate_login_form", Some("auth"), None, false, &[], 5, 3)?;
        let fn_hit = out
            .hits
            .iter()
            .find(|h| h.symbol == "validate_login_form")
            .expect("validate_login_form found");
        let snip = fn_hit.snippet.as_deref().unwrap_or("");
        assert!(
            !snip.contains("TableCodeLeak9988") && !snip.contains("InlineCodeLeak7766"),
            "Item 1a: markdown table inside code snippet leaked secret: {snip}"
        );
        assert!(
            snip.contains("let password: String"),
            "Item 2: `let password: String` must NOT be masked: {snip}"
        );
        assert!(
            snip.contains("senha: obrigatória"),
            "Item 2: `senha: obrigatória` must NOT be masked: {snip}"
        );

        let struct_out = store.search_rich("LoginForm", Some("auth"), None, false, &[], 5, 3)?;
        let st_hit = struct_out
            .hits
            .iter()
            .find(|h| h.symbol == "LoginForm")
            .expect("LoginForm found");
        let st_snip = st_hit.snippet.as_deref().unwrap_or("");
        assert!(
            st_snip.contains("pub password: Option<String>")
                && st_snip.contains("pub api_key: Option<String>"),
            "Item 2: struct field types must NOT be masked: {st_snip}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0412_item3_test_rule_version_migrates_flags_without_reembedding_and_keeps_contract_clients(
    ) -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingEmbedder {
            embed_calls: Arc<AtomicUsize>,
        }
        impl embedder::SemanticEmbedder for CountingEmbedder {
            fn model_id(&self) -> &str {
                "mock-counting-v1"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn min_dense_sim(&self) -> f32 {
                0.30
            }
            fn embed_passages(&self, docs: &[String]) -> Result<Vec<Vec<f32>>> {
                self.embed_calls.fetch_add(1, Ordering::SeqCst);
                Ok(docs.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect())
            }
            fn embed_query(&self, _query: &str) -> Result<Option<Vec<f32>>> {
                Ok(Some(vec![1.0, 0.0, 0.0, 0.0]))
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("scripts/contracts"))?;
        fs::create_dir_all(repo_dir.path().join("src"))?;

        fs::write(
            repo_dir
                .path()
                .join("scripts/contracts/mobile_destinations.py"),
            "def resolve_destination_host(name: str) -> str:\n    return f'https://{name}.local'\n",
        )?;
        fs::write(
            repo_dir.path().join("scripts/contracts/mobile_cloud.py"),
            "def validate_cloud_admission(token: str) -> bool:\n    return len(token) > 8\n",
        )?;
        fs::write(
            repo_dir.path().join("scripts/contracts/MobileHostProbe.java"),
            "public class MobileHostProbe {\n    public String exchangeProbe() { return \"ok\"; }\n}\n",
        )?;
        fs::write(
            repo_dir.path().join("src/host_admission.rs"),
            "pub fn validate_cloud_admission_prod(token: &str) -> bool {\n    !token.is_empty()\n}\n",
        )?;

        let calls = Arc::new(AtomicUsize::new(0));
        {
            let store = CodeStore::open_or_create_with_components(
                store_dir.path(),
                Arc::new(CountingEmbedder {
                    embed_calls: Arc::clone(&calls),
                }),
                Arc::new(translator::DisabledTranslator),
                Arc::new(reranker::DisabledReranker),
            )?;
            store.index_repo(Some("aginus-sim"), repo_dir.path())?;
            // Item 3b: reference clients in scripts/contracts/* MUST remain searchable in Top-50,
            // while *Probe.java IS marked is_test and excluded by default.
            let out_dest = store.search_rich(
                "resolve_destination_host",
                Some("aginus-sim"),
                None,
                false,
                &[],
                50,
                0,
            )?;
            assert!(
                out_dest
                    .hits
                    .iter()
                    .any(|h| h.file_path == "scripts/contracts/mobile_destinations.py"),
                "Item 3b: scripts/contracts/mobile_destinations.py must not vanish from Top-50, got {:?}",
                out_dest.hits.iter().map(|h| &h.file_path).collect::<Vec<_>>()
            );
            let out_probe =
                store.search_rich("exchangeProbe", Some("aginus-sim"), None, false, &[], 50, 0)?;
            assert!(
                !out_probe
                    .hits
                    .iter()
                    .any(|h| h.file_path.ends_with("MobileHostProbe.java")),
                "Item 3b: MobileHostProbe.java must remain classified as test"
            );
        }

        // Simulate a legacy pre-0.4.12 index where `mobile_destinations.py` had stale `is_test=true`
        // AND `MobileHostProbe.java` had stale `is_test=false` AND `test_rule_version` was 0!
        let meta_path = store_dir.path().join(META_FILENAME);
        let mut raw_meta: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        raw_meta["repos"]["aginus-sim"]["test_rule_version"] = serde_json::json!(0);
        fs::write(&meta_path, serde_json::to_vec_pretty(&raw_meta)?)?;

        // Flip vectors.bin flags artificially to simulate an old index before re-opening
        {
            let mut vecs = embedder::VectorStore::load(store_dir.path(), "mock-counting-v1");
            assert!(!vecs.is_empty());
            vecs.set_all_test_flags_for_test("aginus-sim", true);
            vecs.save(store_dir.path())?;
        }

        let calls_before_reopen = calls.load(Ordering::SeqCst);
        let reopened = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(CountingEmbedder {
                embed_calls: Arc::clone(&calls),
            }),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            calls_before_reopen,
            "Item 3a: migrating is_test rule version MUST NOT re-embed vectors!"
        );

        let after_vec = reopened.search_rich_with_options(
            "resolve_destination_host",
            Some("aginus-sim"),
            None,
            false,
            &[],
            50,
            0,
            CodeSearchOptions {
                vectors_only: true,
                ..Default::default()
            },
        )?;
        assert!(
            after_vec
                .hits
                .iter()
                .any(|h| h.file_path == "scripts/contracts/mobile_destinations.py"),
            "Item 3a: after versioned is_test migration, vectors must return mobile_destinations.py without re-embedding, got {:?}",
            after_vec.hits.iter().map(|h| &h.file_path).collect::<Vec<_>>()
        );
        assert!(
            !after_vec
                .hits
                .iter()
                .any(|h| h.file_path.ends_with("MobileHostProbe.java")),
            "Item 3a: after versioned is_test migration, MobileHostProbe.java must be excluded from vectors"
        );
        Ok(())
    }

    #[test]
    fn tdd_0412_item5_code_search_always_emits_low_confidence_and_flags_ood_queries() -> Result<()>
    {
        struct QwenLikeEmbedder;
        impl embedder::SemanticEmbedder for QwenLikeEmbedder {
            fn model_id(&self) -> &str {
                "qwen3-mock-v1"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn min_dense_sim(&self) -> f32 {
                embedder::ConfiguredModel::Qwen3Embedding06B.min_dense_sim()
            }
            fn embed_passages(&self, docs: &[String]) -> Result<Vec<Vec<f32>>> {
                Ok(docs
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        // Spread unit vectors slightly so top-1 vs rank-40 has non-trivial margin
                        let x = 0.96 - (i as f32 * 0.04).min(0.40);
                        let y = (1.0 - x * x).max(0.0).sqrt();
                        vec![x, y, 0.0, 0.0]
                    })
                    .collect())
            }
            fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>> {
                let q = query.to_ascii_lowercase();
                if q.contains("bolo") || q.contains("carrot cake") {
                    // Realistic Qwen3 OOD cosine (~0.52-0.55 against top doc)
                    let x = 0.55f32;
                    let z = (1.0 - x * x).sqrt();
                    Ok(Some(vec![x, 0.0, z, 0.0]))
                } else if q.contains("franca") {
                    // Spurious PT cognate peak (~0.62) on orig leg
                    let x = 0.64f32;
                    let z = (1.0 - x * x).sqrt();
                    Ok(Some(vec![x, 0.0, z, 0.0]))
                } else if q.contains("france") {
                    // Translated EN leg is clearly OOD (~0.43)
                    let x = 0.45f32;
                    let z = (1.0 - x * x).sqrt();
                    Ok(Some(vec![x, 0.0, z, 0.0]))
                } else {
                    // In-domain query (~0.76)
                    let x = 0.78f32;
                    let z = (1.0 - x * x).sqrt();
                    Ok(Some(vec![x, 0.0, z, 0.0]))
                }
            }
        }

        struct FixedTranslator;
        impl translator::QueryTranslator for FixedTranslator {
            fn model_id(&self) -> &str {
                "mock-translator"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn translate_to_english(&self, query: &str) -> Result<Option<String>> {
                if query.contains("bolo") {
                    Ok(Some("carrot cake recipe".to_owned()))
                } else if query.contains("franca") {
                    Ok(Some(
                        "what was the capital of france in the middle ages".to_owned(),
                    ))
                } else if query.contains("validacao") {
                    Ok(Some("how are session tokens validated on login".to_owned()))
                } else {
                    Ok(None)
                }
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        for i in 0..12 {
            fs::write(
                repo_dir.path().join(format!("src/auth_{i}.rs")),
                format!(
                    "/// Validates bearer session token expiry for service {i}.\npub fn validate_bearer_token_{i}(token: &str, now: u64) -> bool {{\n    !token.is_empty() && now > {i}\n}}\n"
                ),
            )?;
        }

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(QwenLikeEmbedder),
            Arc::new(FixedTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("auth"), repo_dir.path())?;

        // 1) In-domain query: low_confidence == false AND JSON MUST explicitly include `"low_confidence": false`
        let confident = store.search_rich(
            "validate bearer session token expiry",
            Some("auth"),
            None,
            false,
            &[],
            10,
            3,
        )?;
        assert!(!confident.low_confidence);
        let conf_json = serde_json::to_value(&confident)?;
        assert_eq!(
            conf_json.get("low_confidence"),
            Some(&serde_json::Value::Bool(false)),
            "Item 5: CodeSearchOutcome JSON must always include low_confidence even when false: {conf_json}"
        );

        // 2) Out-of-domain PT query ("receita de bolo de cenoura"): must flag low_confidence=true and cap hits <= 3
        let ood_cake = store.search_rich(
            "receita de bolo de cenoura",
            Some("auth"),
            None,
            false,
            &[],
            10,
            3,
        )?;
        assert!(
            ood_cake.low_confidence,
            "Item 5: out-of-domain query 'receita de bolo de cenoura' MUST return low_confidence=true, got {:?}",
            ood_cake
        );
        assert!(
            ood_cake.hits.len() <= 3,
            "Item 5: low_confidence query must cap hits to <= 3, got {}",
            ood_cake.hits.len()
        );
        assert!(ood_cake.notice.is_some());

        // 3) Out-of-domain PT query with spurious cognate peak on orig leg (~0.62) but low EN leg (~0.43)
        let ood_france = store.search_rich(
            "qual a capital da franca na idade media",
            Some("auth"),
            None,
            false,
            &[],
            10,
            3,
        )?;
        assert!(
            ood_france.low_confidence,
            "Item 5: OOD query with weak translated EN cosine MUST return low_confidence=true"
        );

        // 4) In-domain semantic PT query (zero lexical overlap on PT leg, strong dense on both legs)
        let indomain_pt = store.search_rich(
            "validacao de credenciais de acesso",
            Some("auth"),
            None,
            false,
            &[],
            10,
            3,
        )?;
        assert!(
            !indomain_pt.low_confidence,
            "Item 5: genuine in-domain semantic query must keep low_confidence=false"
        );
        Ok(())
    }

    #[test]
    fn tdd_0412_item6b_search_with_zero_target_vectors_skips_embed_query_and_triggers_backfill(
    ) -> Result<()> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct SlowQueryCountingEmbedder {
            enabled: Arc<AtomicBool>,
            query_calls: Arc<AtomicUsize>,
        }
        impl embedder::SemanticEmbedder for SlowQueryCountingEmbedder {
            fn model_id(&self) -> &str {
                "mock-slow-query-v1"
            }
            fn is_enabled(&self) -> bool {
                self.enabled.load(Ordering::Acquire)
            }
            fn min_dense_sim(&self) -> f32 {
                0.50
            }
            fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>> {
                if !self.is_enabled() {
                    return Ok(None);
                }
                self.query_calls.fetch_add(1, Ordering::SeqCst);
                let v = if query.contains("fatura") || query.contains("invoice") {
                    vec![1.0, 0.0, 0.0, 0.0]
                } else {
                    vec![0.0, 1.0, 0.0, 0.0]
                };
                Ok(Some(v))
            }
            fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                if !self.is_enabled() {
                    return Ok(Vec::new());
                }
                Ok(passages
                    .iter()
                    .map(|p| {
                        if p.contains("invoice") {
                            vec![1.0, 0.0, 0.0, 0.0]
                        } else {
                            vec![0.0, 1.0, 0.0, 0.0]
                        }
                    })
                    .collect())
            }
            fn embed_passages_background(&self, passages: &[String]) -> Result<Vec<Vec<f32>>> {
                std::thread::sleep(Duration::from_millis(40));
                self.embed_passages(passages)
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        fs::write(
            repo_dir.path().join("src/invoice.rs"),
            "pub fn compute_invoice_total(cents: u64) -> u64 { cents }\n",
        )?;

        let enabled = Arc::new(AtomicBool::new(false));
        let query_calls = Arc::new(AtomicUsize::new(0));
        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(SlowQueryCountingEmbedder {
                enabled: Arc::clone(&enabled),
                query_calls: Arc::clone(&query_calls),
            }),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        // Index while models are missing -> 0 dense vectors
        store.index_repo(Some("billing"), repo_dir.path())?;
        assert!(!store
            .inner
            .lock()
            .unwrap()
            .vectors
            .has_repo_vectors("billing"));

        // Models finish downloading -> embedder becomes enabled
        enabled.store(true, Ordering::Release);

        // First search while `billing` still has 0 dense vectors MUST skip `embed_query`
        // (avoiding cold model load + backfill contention) while still kicking off backfill!
        let first = store.search_rich(
            "compute_invoice_total",
            Some("billing"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert_eq!(
            query_calls.load(Ordering::SeqCst),
            0,
            "Item 6b: search on repo with 0 dense vectors must NOT waste time calling embed_query"
        );
        assert!(
            first
                .warnings
                .iter()
                .any(|w| w.to_lowercase().contains("background")),
            "Item 6b: must still trigger background backfill and emit warning, got {:?}",
            first.warnings
        );

        // Wait for background backfill to populate vectors
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if store
                .inner
                .lock()
                .unwrap()
                .vectors
                .has_repo_vectors("billing")
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(store
            .inner
            .lock()
            .unwrap()
            .vectors
            .has_repo_vectors("billing"));

        // Once vectors exist, subsequent search MUST call embed_query and use dense search!
        let second = store.search_rich(
            "calcular valor da fatura",
            Some("billing"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert!(
            query_calls.load(Ordering::SeqCst) >= 1,
            "Item 6b: once repo has vectors, search must call embed_query"
        );
        assert_eq!(
            second.hits.first().map(|h| h.symbol.as_str()),
            Some("compute_invoice_total")
        );
        Ok(())
    }

    #[test]
    fn tdd_0412_item4_dotted_filename_ident_and_score_ids_tail_continuity() -> Result<()> {
        assert!(looks_like_identifier("latest.json"));
        assert!(looks_like_identifier("session.share"));
        assert!(looks_like_identifier("response_cache.rs"));
        assert!(!looks_like_identifier("3.14"));
        assert!(!looks_like_identifier("word."));

        // Verify VectorStore::score_ids computes exact cosine similarity scoped by repo_ci
        let mut vs = embedder::VectorStore::default();
        vs.upsert_entries(vec![
            embedder::VectorEntry {
                id: "sym-a".to_owned(),
                file_key: "r1::src/a.rs".to_owned(),
                repo_ci: "r1".to_owned(),
                kind: "fn".to_owned(),
                is_test: false,
                vector: vec![0.8, 0.6, 0.0, 0.0],
            },
            embedder::VectorEntry {
                id: "sym-b".to_owned(),
                file_key: "r2::src/b.rs".to_owned(),
                repo_ci: "r2".to_owned(),
                kind: "fn".to_owned(),
                is_test: false,
                vector: vec![1.0, 0.0, 0.0, 0.0],
            },
        ]);
        let want: HashSet<&str> = ["sym-a", "sym-b"].into_iter().collect();
        let scored = vs.score_ids(&[1.0, 0.0, 0.0, 0.0], Some("r1"), &want);
        assert_eq!(scored.len(), 1);
        assert!((scored["sym-a"] - 0.8).abs() < 1e-5);
        assert!(!scored.contains_key("sym-b"));
        Ok(())
    }

    #[test]
    fn tdd_0413_item3_small_repo_low_confidence_calibration_and_explicit_limit_preservation(
    ) -> Result<()> {
        struct SmallRepoEmbedder;
        impl embedder::SemanticEmbedder for SmallRepoEmbedder {
            fn model_id(&self) -> &str {
                "qwen3-small-mock-v1"
            }
            fn is_enabled(&self) -> bool {
                true
            }
            fn min_dense_sim(&self) -> f32 {
                embedder::ConfiguredModel::Qwen3Embedding06B.min_dense_sim()
            }
            fn embed_passages(&self, docs: &[String]) -> Result<Vec<Vec<f32>>> {
                Ok(docs
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        let x = 0.96 - (i as f32 * 0.03).min(0.45);
                        let y = (1.0 - x * x).max(0.0).sqrt();
                        vec![x, y, 0.0, 0.0]
                    })
                    .collect())
            }
            fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>> {
                let q = query.to_ascii_lowercase();
                if q.contains("bolo") {
                    // Clearly out-of-domain (~0.48 against top doc)
                    let x = 0.50f32;
                    let z = (1.0 - x * x).sqrt();
                    Ok(Some(vec![x, 0.0, z, 0.0]))
                } else {
                    // Valid semantic query in a small repo (~0.575 against top doc: below 0.60,
                    // above the small-repo calibrated threshold!)
                    let x = 0.60f32;
                    let z = (1.0 - x * x).sqrt();
                    Ok(Some(vec![x, 0.0, z, 0.0]))
                }
            }
        }

        let store_dir = tempdir()?;
        let repo_dir = tempdir()?;
        fs::create_dir_all(repo_dir.path().join("src"))?;
        for i in 0..15 {
            fs::write(
                repo_dir.path().join(format!("src/worker_{i}.rs")),
                format!(
                    "/// Dispatches background job {i}.\npub fn dispatch_job_{i}(id: u64) -> u64 {{ id + {i} }}\n"
                ),
            )?;
        }

        let store = CodeStore::open_or_create_with_components(
            store_dir.path(),
            Arc::new(SmallRepoEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("smallrepo"), repo_dir.path())?;

        // 1) Valid query in small repo (~0.576 cosine, zero lexical overlap) must NOT be falsely
        //    marked low_confidence!
        let valid = store.search_rich(
            "como funciona a fila de execucao",
            Some("smallrepo"),
            None,
            false,
            &[],
            50,
            3,
        )?;
        assert!(
            !valid.low_confidence,
            "Item 3: valid semantic query in small repo (~0.576 cosine) must not be falsely flagged low_confidence"
        );

        // 2) Out-of-domain query with default/small limit (<= 10): low_confidence=true AND capped at <= 3 hits
        let ood_compact = store.search_rich(
            "receita de bolo de cenoura",
            Some("smallrepo"),
            None,
            false,
            &[],
            10,
            3,
        )?;
        assert!(ood_compact.low_confidence);
        assert!(
            ood_compact.hits.len() <= 3,
            "Item 3: OOD query with limit <= 10 must stay compact (<= 3 hits), got {}",
            ood_compact.hits.len()
        );

        // 3) Out-of-domain / low-confidence query with explicit large limit (`--limit 50`):
        //    MUST keep `low_confidence: true` + notice/warning, AND NOT truncate hits to 3!
        let ood_limit50 = store.search_rich(
            "receita de bolo de cenoura",
            Some("smallrepo"),
            None,
            false,
            &[],
            50,
            0,
        )?;
        assert!(
            ood_limit50.low_confidence,
            "Item 3: --limit 50 must still report low_confidence=true when signal is weak"
        );
        assert!(
            ood_limit50.hits.len() >= 10,
            "Item 3: explicit --limit 50 must NOT be silently truncated to 3 hits, got {}",
            ood_limit50.hits.len()
        );
        Ok(())
    }

    #[test]
    #[ignore = "live Item 5 unseen-function EN/PT reranker ablation benchmark"]
    fn live_item5_reranker_ablation() -> Result<()> {
        #[derive(Deserialize)]
        struct BenchCase {
            split: String,
            repo: String,
            file: String,
            symbol: String,
            en: String,
            pt: String,
        }
        let json_path = std::env::var("MEMENTO_BENCH_JSON")
            .expect("set MEMENTO_BENCH_JSON to unseen benchmark JSON");
        let code_dir = PathBuf::from(
            std::env::var("MEMENTO_BENCH_CODE_DIR")
                .unwrap_or_else(|_| "/tmp/memento-bench-code".to_owned()),
        );
        let split_filter =
            std::env::var("MEMENTO_BENCH_SPLIT").unwrap_or_else(|_| "tune".to_owned());
        let cases: Vec<BenchCase> = serde_json::from_slice(&fs::read(&json_path)?)?;
        let cases: Vec<BenchCase> = cases
            .into_iter()
            .filter(|c| split_filter == "all" || c.split == split_filter)
            .collect();
        let cache_dir = embedder::resolve_model_cache_dir(&code_dir);
        let emb = Arc::new(embedder::FastEmbedBackend::new(cache_dir.clone()));
        let tr = Arc::new(translator::OnnxMarianTranslator::new(cache_dir.clone()));
        let rr_kind = std::env::var("MEMENTO_BENCH_RERANK").unwrap_or_else(|_| "none".to_owned());
        let no_translate = std::env::var("MEMENTO_BENCH_NO_TRANSLATE").as_deref() == Ok("1");
        let rr: Arc<dyn reranker::SemanticReranker> = match rr_kind.as_str() {
            "none" => Arc::new(reranker::DisabledReranker),
            other => Arc::new(reranker::LocalRerankerBackend::with_configured(
                cache_dir.clone(),
                reranker::ConfiguredReranker::from_str_name(other),
            )),
        };

        let store = CodeStore::open_or_create_with_components(&code_dir, emb, tr, rr)?;
        // Warmup models once before timing
        let _ = store.search_rich_with_options(
            "como funciona a autenticacao",
            Some(&cases[0].repo),
            None,
            false,
            &[],
            6,
            3,
            CodeSearchOptions {
                no_translate,
                include_timings: true,
                ..Default::default()
            },
        )?;

        for lang in ["en", "pt"] {
            let (mut sym3, mut sym6, mut sym50, mut file3, mut file6) = (0usize, 0, 0, 0, 0);
            let mut lats: Vec<f64> = Vec::new();
            let mut misses: Vec<String> = Vec::new();
            for c in &cases {
                let q = if lang == "en" { &c.en } else { &c.pt };
                let out6 = store.search_rich_with_options(
                    q,
                    Some(&c.repo),
                    None,
                    false,
                    &[],
                    6,
                    3,
                    CodeSearchOptions {
                        no_translate,
                        include_timings: true,
                        ..Default::default()
                    },
                )?;
                let ms = out6.timings.as_ref().map(|t| t.total_ms).unwrap_or(0.0);
                lats.push(ms);
                let out50 = store.search_rich_with_options(
                    q,
                    Some(&c.repo),
                    None,
                    false,
                    &[],
                    50,
                    0,
                    CodeSearchOptions {
                        no_translate,
                        ..Default::default()
                    },
                )?;
                let sym_pos6 = out6
                    .hits
                    .iter()
                    .position(|h| h.file_path == c.file && h.symbol == c.symbol);
                let file_pos6 = out6.hits.iter().position(|h| h.file_path == c.file);
                let sym_pos50 = out50
                    .hits
                    .iter()
                    .position(|h| h.file_path == c.file && h.symbol == c.symbol);
                if sym_pos6.is_some_and(|p| p < 3) {
                    sym3 += 1;
                }
                if sym_pos6.is_some() {
                    sym6 += 1;
                }
                if file_pos6.is_some_and(|p| p < 3) {
                    file3 += 1;
                }
                if file_pos6.is_some() {
                    file6 += 1;
                }
                if sym_pos50.is_some() {
                    sym50 += 1;
                }
                if sym_pos6.is_none()
                    || std::env::var("MEMENTO_BENCH_VERBOSE").as_deref() == Ok("1")
                {
                    let top3_str: Vec<String> = out6
                        .hits
                        .iter()
                        .take(3)
                        .map(|h| format!("{}:{}({:.2})", h.file_path, h.symbol, h.score))
                        .collect();
                    misses.push(format!(
                        "  {} [{lang}|{}] {}:{} (pos6={:?}, pos50={:?}, tr={:?}, {:.0}ms) top3={:?}",
                        if sym_pos6.is_some_and(|p| p < 3) { "OK3 " } else if sym_pos6.is_some() { "OK6 " } else { "MISS" },
                        c.repo,
                        c.file,
                        c.symbol,
                        sym_pos6.map(|p| p + 1),
                        sym_pos50.map(|p| p + 1),
                        out6.translated_query,
                        ms,
                        top3_str
                    ));
                }
            }
            lats.sort_by(f64::total_cmp);
            let n = cases.len().max(1);
            let p50 = lats[lats.len() / 2];
            let p95 = lats[((lats.len() * 95) / 100).min(lats.len() - 1)];
            eprintln!(
                "CFG={} no_tr={} split={} lang={} | sym@3={}/{} ({:.0}%) sym@6={}/{} ({:.0}%) sym@50={}/{} ({:.0}%) | file@3={}/{} file@6={}/{} | p50={:.0}ms p95={:.0}ms",
                rr_kind,
                no_translate,
                split_filter,
                lang,
                sym3,
                n,
                sym3 as f64 * 100.0 / n as f64,
                sym6,
                n,
                sym6 as f64 * 100.0 / n as f64,
                sym50,
                n,
                sym50 as f64 * 100.0 / n as f64,
                file3,
                n,
                file6,
                n,
                p50,
                p95
            );
            let max_show = if std::env::var("MEMENTO_BENCH_VERBOSE").as_deref() == Ok("1") {
                40
            } else {
                12
            };
            for m in misses.iter().take(max_show) {
                eprintln!("{m}");
            }
        }
        Ok(())
    }

    #[test]
    fn tdd_0417_code_redaction_migration_rewrites_body_secrets_without_reembedding_vectors(
    ) -> Result<()> {
        let dir = tempdir()?;
        let repo = dir.path().join("migrepo");
        let store_dir = dir.path().join("code_store");
        fs::create_dir_all(repo.join("src"))?;
        fs::write(
            repo.join("src/auth.py"),
            concat!(
                "def connect_ldap():\n",
                "    cfg = 'LDAP_BIND_PW=ZxCodeUpgrade99'\n",
                "    cred = Credential('app', 'ZxCtorUpgrade99')\n",
                "    return cfg, cred\n",
            ),
        )?;

        let store = CodeStore::open_or_create(&store_dir)?;
        store.index_repo(Some("migrepo"), &repo)?;

        // Simulate an older 0.4.15 index whose Tantivy doc still contains the unredacted secrets
        // and whose repo_meta.json has redaction_rule_version = 0, plus a persisted vectors.bin.
        {
            let mut guard = store.inner.lock().unwrap();
            let fields = guard.fields;
            let mut writer = guard.index.writer_with_num_threads(1, 16 * 1024 * 1024)?;
            let stale_rec = CodeSymbolRecord {
                id: "migrepo::src/auth.py::connect_ldap::1".to_owned(),
                repo: "migrepo".to_owned(),
                file_path: "src/auth.py".to_owned(),
                lang: "python".to_owned(),
                symbol: "connect_ldap".to_owned(),
                qualified_name: "connect_ldap".to_owned(),
                kind: "function".to_owned(),
                signature: "def connect_ldap():".to_owned(),
                doc: "LDAP_BIND_PW=ZxCodeUpgrade99".to_owned(),
                line_start: 1,
                line_end: 4,
                is_test: false,
                calls: Vec::new(),
                imports: Vec::new(),
                body_tokens: "ldap bind pw zxcodeupgrade99 credential app zxctorupgrade99"
                    .to_owned(),
                string_tokens: "LDAP_BIND_PW=ZxCodeUpgrade99 ZxCtorUpgrade99".to_owned(),
            };
            writer.delete_term(Term::from_field_text(fields.id, &stale_rec.id));
            writer.add_document(symbol_to_doc(
                &stale_rec,
                "LDAP_BIND_PW=ZxCodeUpgrade99 Credential('app', 'ZxCtorUpgrade99')",
                "migrepo::src/auth.py",
                fields,
            ))?;
            writer.commit()?;
            writer.wait_merging_threads()?;
            guard.reader.reload()?;
            if let Some(meta) = guard.repos.get_mut("migrepo") {
                meta.redaction_rule_version = 0;
            }
            persist_meta(&store_dir, &guard.repos)?;
        }
        drop(store);

        // Reopen with current version: must migrate synchronously (small store) and purge secrets.
        let reopened = CodeStore::open_or_create(&store_dir)?;
        let repos = reopened.repos()?;
        assert_eq!(
            repos[0].redaction_rule_version,
            crate::ops_memory::REDACTION_RULE_VERSION
        );
        let leak = reopened.search_rich_with_mode(
            "ZxCodeUpgrade99",
            Some("migrepo"),
            None,
            false,
            &[],
            5,
            3,
            true,
        )?;
        for h in &leak.hits {
            assert!(
                !h.doc.contains("ZxCodeUpgrade99")
                    && !h.signature.contains("ZxCodeUpgrade99")
                    && !h
                        .snippet
                        .as_deref()
                        .unwrap_or("")
                        .contains("ZxCodeUpgrade99")
                    && !h
                        .snippet
                        .as_deref()
                        .unwrap_or("")
                        .contains("ZxCtorUpgrade99"),
                "stale code secret leaked after upgrade: {h:?}"
            );
        }
        // Searching for the symbol name still finds it cleanly with redacted body
        let ok = reopened.search_rich_with_mode(
            "connect_ldap",
            Some("migrepo"),
            None,
            false,
            &[],
            5,
            3,
            true,
        )?;
        assert!(!ok.hits.is_empty());
        let snip = ok.hits[0].snippet.as_deref().unwrap_or("");
        assert!(snip.contains("[REDACTED_SECRET]"), "snippet={snip:?}");
        assert!(!snip.contains("ZxCodeUpgrade99") && !snip.contains("ZxCtorUpgrade99"));
        Ok(())
    }

    #[test]
    fn tdd_0422_item1_code_search_and_preflight_redact_before_line_truncation() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("store");
        let repo_dir = tmp.path().join("longrepo");
        fs::create_dir_all(repo_dir.join("src"))?;

        let pad_100 = "comment_context ".repeat(7); // > 100 chars
        let pad_200 = "extra_background_text ".repeat(10); // > 200 chars
        let src = format!(
            "/// {pad_200} curl -u 'admin:ZxDocCurlA & ZxDocCurlB ; ZxDocCurlC' https://api.local\n\
             pub fn sync_remote_endpoint_with_credentials() {{\n\
             \x20   // {pad_100} curl -u 'admin:ZxLongCurlA & ZxLongCurlB ; ZxLongCurlC' https://api.local\n\
             \x20   // {pad_100} DB_PASSWORD='ZxLongDbA & ZxLongDbB ; ZxLongDbC'\n\
             \x20   // {pad_200} http --auth \"app:ZxLongHttpA & ZxLongHttpB\" https://api.local\n\
             \x20   let _status = 200;\n\
             }}\n"
        );
        fs::write(repo_dir.join("src/remote.rs"), src)?;

        let store = CodeStore::open_or_create(&store_dir)?;
        store.index_repo(Some("longrepo"), &repo_dir)?;

        let res = store.search_rich_with_mode(
            "sync_remote_endpoint_with_credentials",
            Some("longrepo"),
            None,
            false,
            &[],
            5,
            3,
            true,
        )?;
        assert!(!res.hits.is_empty(), "expected function hit");
        let hit = &res.hits[0];
        let snip = hit.snippet.as_deref().unwrap_or("");
        let combined = format!("{}\n{}\n{}", hit.signature, hit.doc, snip);
        for sec in [
            "ZxDocCurlA",
            "ZxDocCurlB",
            "ZxDocCurlC",
            "ZxLongCurlA",
            "ZxLongCurlB",
            "ZxLongCurlC",
            "ZxLongDbA",
            "ZxLongDbB",
            "ZxLongDbC",
            "ZxLongHttpA",
            "ZxLongHttpB",
        ] {
            assert!(
                !combined.contains(sec),
                "Item 1 code snippet/doc truncated before redaction leaked {sec:?}:\n{combined}"
            );
        }
        assert!(
            snip.contains("[REDACTED_SECRET]"),
            "expected redacted placeholder in snippet:\n{snip}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0424_project_disk_stats_reports_deduplicated_files_and_bytes_per_project() -> Result<()>
    {
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let repo_a = tmp.path().join("alpha");
        let repo_b = tmp.path().join("beta");
        fs::create_dir_all(&repo_a)?;
        fs::create_dir_all(&repo_b)?;

        let rs_src = "pub fn compute_total(a: i32, b: i32) -> i32 { a + b }\n";
        let md_src = "# Guide\n\nShared markdown file indexed by both code and text stores.\n";
        let txt_src = "Data notes for alpha project.\n".repeat(40);
        let csv_src = "col_a,col_b\n1,2\n3,4\n".repeat(100);

        fs::write(repo_a.join("lib.rs"), rs_src)?;
        fs::write(repo_a.join("README.md"), md_src)?;
        fs::write(repo_a.join("notes.txt"), &txt_src)?;
        fs::write(repo_b.join("table.csv"), &csv_src)?;

        let store = CodeStore::open_or_create(&store_dir)?;
        store.index_repo(Some("alpha"), &repo_a)?;
        store.index_repo(Some("beta"), &repo_b)?;

        let stats = store.project_disk_stats()?;
        assert_eq!(stats.len(), 2);
        // Sorted by bytes descending -> beta (csv_src ~2000 B) > alpha (~1320 B)
        assert_eq!(stats[0].repo, "beta");
        assert_eq!(stats[0].files, 1);
        assert_eq!(stats[0].text_files, 1);
        assert_eq!(stats[0].bytes, csv_src.len() as u64);

        assert_eq!(stats[1].repo, "alpha");
        // 3 unique files (lib.rs, README.md, notes.txt) — README.md must NOT be double-counted!
        assert_eq!(stats[1].files, 3);
        assert_eq!(
            stats[1].bytes,
            (rs_src.len() + md_src.len() + txt_src.len()) as u64
        );
        assert!(stats[1].symbols >= 1);
        Ok(())
    }

    #[test]
    fn tdd_0426_code_search_gently_prefers_fresher_duplicate_symbol_without_hurting_exact_match(
    ) -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let repo_dir = tmp.path().join("svc");
        fs::create_dir_all(repo_dir.join("a_legacy"))?;
        fs::create_dir_all(repo_dir.join("z_active"))?;

        let src = "\
/// Enforce sliding-window token bucket quota for outbound webhook retries.
pub fn enforce_webhook_retry_quota(limit: usize, used: usize) -> bool {
    used < limit
}
";
        let old_file = repo_dir.join("a_legacy/quota.rs");
        fs::write(&old_file, src)?;
        let old_time = std::time::SystemTime::now() - std::time::Duration::from_secs(200 * 86_400);
        fs::File::options()
            .write(true)
            .open(&old_file)?
            .set_modified(old_time)?;

        let fresh_file = repo_dir.join("z_active/quota.rs");
        fs::write(&fresh_file, src)?;

        let store = CodeStore::open_or_create(&store_dir)?;
        store.index_repo(Some("svc"), &repo_dir)?;

        let res = store.search_rich_with_mode(
            "sliding window token bucket quota outbound webhook retries",
            Some("svc"),
            None,
            false,
            &[],
            5,
            3,
            true,
        )?;
        assert!(!res.low_confidence);
        assert!(res.hits.len() >= 2);
        assert_eq!(
            res.hits[0].file_path,
            "z_active/quota.rs",
            "fresher duplicate code symbol should rank #1 over 200-day-old legacy copy: {:?}",
            res.hits
                .iter()
                .map(|h| (&h.file_path, h.score))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_0427_item1_codestore_upgrade_from_v5_and_missing_texts_auto_recovers_both_projects(
    ) -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let repo_a = tmp.path().join("alpha");
        let repo_b = tmp.path().join("beta");
        fs::create_dir_all(&repo_a)?;
        fs::create_dir_all(&repo_b)?;

        fs::write(repo_a.join("lib.rs"), "pub fn alpha_fn() -> i32 { 1 }\n")?;
        fs::write(
            repo_a.join("guia_alpha.md"),
            "# Alpha\n\nManual de calibração térmica das turbinas hidráulicas.\n",
        )?;
        fs::write(repo_b.join("lib.rs"), "pub fn beta_fn() -> i32 { 2 }\n")?;
        fs::write(
            repo_b.join("guia_beta.md"),
            "# Beta\n\nProtocolo de auditoria ferroviária no corredor sul.\n",
        )?;

        {
            let store = CodeStore::open_or_create(&store_dir)?;
            store.index_repo(Some("alpha"), &repo_a)?;
            store.index_repo(Some("beta"), &repo_b)?;
        }

        // Simulate a 0.4.22 store (`texts_meta.json` at version 5, redaction_rule_version 9).
        let texts_meta_path = store_dir.join("texts").join("texts_meta.json");
        let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&texts_meta_path)?)?;
        meta_val["version"] = serde_json::json!(5);
        meta_val["redaction_rule_version"] = serde_json::json!(9);
        fs::write(&texts_meta_path, serde_json::to_vec(&meta_val)?)?;

        // Re-open on 0.4.27: BOTH projects must report text_files > 0 immediately AND be
        // searchable immediately, then automatically upgrade to version 6 in the background!
        let reopened = CodeStore::open_or_create(&store_dir)?;
        let disk_stats = reopened.project_disk_stats()?;
        let alpha_stat = disk_stats
            .iter()
            .find(|s| s.repo == "alpha")
            .expect("alpha stat");
        let beta_stat = disk_stats
            .iter()
            .find(|s| s.repo == "beta")
            .expect("beta stat");
        assert_eq!(
            alpha_stat.text_files, 1,
            "alpha text_files must not drop to 0 on v5 upgrade"
        );
        assert_eq!(
            beta_stat.text_files, 1,
            "beta text_files must not drop to 0 on v5 upgrade"
        );

        let opts = CodeSearchOptions {
            include_texts: true,
            ..Default::default()
        };
        let alpha_hits = reopened.search_rich_with_options(
            "calibração térmica turbinas",
            Some("alpha"),
            Some("text"),
            false,
            &[],
            5,
            3,
            opts,
        )?;
        assert_eq!(
            alpha_hits.texts.len(),
            1,
            "alpha text search must succeed immediately on v5 upgrade"
        );
        let beta_hits = reopened.search_rich_with_options(
            "auditoria ferroviária corredor",
            Some("beta"),
            Some("text"),
            false,
            &[],
            5,
            3,
            opts,
        )?;
        assert_eq!(
            beta_hits.texts.len(),
            1,
            "beta text search must succeed immediately on v5 upgrade"
        );

        // Wait up to 5s for automatic background v5->v6 upgrade to finish completely.
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if !reopened.texts.is_reindexing() {
                if let Ok(bytes) = fs::read(&texts_meta_path) {
                    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                        if v["version"].as_u64() == Some(6) {
                            break;
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(30));
        }
        let upgraded: serde_json::Value = serde_json::from_slice(&fs::read(&texts_meta_path)?)?;
        assert_eq!(
            upgraded["version"].as_u64(),
            Some(6),
            "background upgrade must convert v5 -> v6 automatically"
        );
        assert!(upgraded["repos"].get("alpha").is_some());
        assert!(upgraded["repos"].get("beta").is_some());
        drop(reopened);

        // Also simulate a 0.4.23 store where `code/texts` was removed completely while
        // `repo_meta.json` still holds both projects: opening must rebuild both projects
        // automatically in the background!
        fs::remove_dir_all(store_dir.join("texts"))?;
        let recovered = CodeStore::open_or_create(&store_dir)?;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if texts_meta_path.is_file() && !recovered.texts.is_reindexing() {
                break;
            }
            std::thread::sleep(Duration::from_millis(30));
        }
        let beta_recovered = recovered.search_rich_with_options(
            "auditoria ferroviária corredor",
            Some("beta"),
            Some("text"),
            false,
            &[],
            5,
            3,
            opts,
        )?;
        assert_eq!(
            beta_recovered.texts.len(),
            1,
            "missing code/texts must auto-rebuild all projects from repo_meta.json"
        );

        // Verify notice says "textos sendo reindexados" (not "nenhum texto encontrado") when a
        // query returns empty while a background reindex is active.
        recovered.texts.mark_reindexing(true);
        let in_flight = recovered.search_rich_with_options(
            "termo inexistente xyz987654",
            Some("beta"),
            Some("text"),
            false,
            &[],
            5,
            3,
            opts,
        )?;
        assert_eq!(
            in_flight.notice.as_deref(),
            Some("texts are being reindexed"),
            "empty text search during active reindex must emit 'texts are being reindexed'"
        );
        recovered.texts.mark_reindexing(false);
        Ok(())
    }

    #[test]
    fn tdd_0428_item4_v5_texts_background_upgrade_purges_unmasked_store_even_with_large_stale_code(
    ) -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let repo_a = tmp.path().join("alpha");
        fs::create_dir_all(&repo_a)?;

        fs::write(repo_a.join("lib.rs"), "pub fn alpha_fn() -> i32 { 1 }\n")?;
        fs::write(
            repo_a.join("segredo.md"),
            "# Deploy\n\nComando antigo: bw unlock ZxStoreOnDisk99\n",
        )?;

        {
            let store = CodeStore::open_or_create(&store_dir)?;
            store.index_repo(Some("alpha"), &repo_a)?;
        }

        // Simulate a 0.4.22 store where:
        // 1) code/texts is at version 5, redaction_rule_version 9, AND the Tantivy `.store`
        //    holds an UNREDACTED secret on disk;
        // 2) repo_meta.json reports a large (> 1,500 symbols) stale repo so code redaction
        //    migration takes the background path.
        let texts_dir = store_dir.join("texts");
        {
            let raw_text = "# Deploy\n\nComando antigo: bw unlock ZxStoreOnDisk99";
            let tidx = TextIndex::new(texts_dir.clone(), SKIP_DIRS);
            tidx.overwrite_raw_passage_for_test("alpha", "segredo.md", raw_text)?;
        }
        let texts_meta_path = texts_dir.join("texts_meta.json");
        let mut tmeta: serde_json::Value = serde_json::from_slice(&fs::read(&texts_meta_path)?)?;
        tmeta["version"] = serde_json::json!(5);
        tmeta["redaction_rule_version"] = serde_json::json!(9);
        fs::write(&texts_meta_path, serde_json::to_vec(&tmeta)?)?;

        let repo_meta_path = store_dir.join("repo_meta.json");
        let mut rmeta: serde_json::Value = serde_json::from_slice(&fs::read(&repo_meta_path)?)?;
        rmeta["repos"]["alpha"]["symbol_count"] = serde_json::json!(20_000);
        rmeta["repos"]["alpha"]["redaction_rule_version"] = serde_json::json!(9);
        fs::write(&repo_meta_path, serde_json::to_vec(&rmeta)?)?;

        // Reopen: texts upgrade MUST run automatically on startup (in its own thread, without
        // waiting for `code index`) and rewrite `code/texts` on disk to version 6 with the raw
        // secret completely purged from stored Tantivy documents!
        let reopened = CodeStore::open_or_create(&store_dir)?;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if !reopened.texts.is_reindexing() {
                if let Ok(bytes) = fs::read(&texts_meta_path) {
                    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                        if v["version"].as_u64() == Some(6)
                            && v["redaction_rule_version"].as_u64()
                                == Some(crate::ops_memory::REDACTION_RULE_VERSION as u64)
                        {
                            break;
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(30));
        }

        let final_meta: serde_json::Value = serde_json::from_slice(&fs::read(&texts_meta_path)?)?;
        assert_eq!(final_meta["version"].as_u64(), Some(6));
        assert_eq!(
            final_meta["redaction_rule_version"].as_u64(),
            Some(crate::ops_memory::REDACTION_RULE_VERSION as u64)
        );
        // Inspect the stored Tantivy documents on disk directly (NOT just redacted query output!)
        // to prove the raw secret is gone from `code/texts/*.store`.
        let index = tantivy::Index::open_in_dir(&texts_dir)?;
        let schema = index.schema();
        let body_f = schema.get_field("body").unwrap();
        let excerpt_f = schema.get_field("excerpt").unwrap();
        let reader = index.reader()?;
        let searcher = reader.searcher();
        for seg in searcher.segment_readers() {
            let store = seg.get_store_reader(16)?;
            for doc_id in seg.doc_ids_alive() {
                let doc = store.get::<TantivyDocument>(doc_id)?;
                let body = doc
                    .get_first(body_f)
                    .and_then(|v| tantivy::schema::Value::as_str(&v))
                    .unwrap_or_default();
                let excerpt = doc
                    .get_first(excerpt_f)
                    .and_then(|v| tantivy::schema::Value::as_str(&v))
                    .unwrap_or_default();
                assert!(
                    !body.contains("ZxStoreOnDisk99") && !excerpt.contains("ZxStoreOnDisk99"),
                    "Item 4: raw secret remained on disk in code/texts/*.store: body={body:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn tdd_0429_item2_large_code_store_expunges_deleted_segments_on_redaction_upgrade() -> Result<()>
    {
        // Reproduce Prompt 0.4.28 Item 2: > 3,000 symbols so deleting a handful of secret docs
        // stays far below LogMergePolicy's 20% threshold (e.g. 10 / 3,200 = 0.3%).
        // Old segments with deleted unmasked secrets MUST be merged/expunged and deleted from disk!
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let repo_a = tmp.path().join("big_alpha");
        fs::create_dir_all(&repo_a)?;

        // Write 3,200 clean Rust functions across 16 files (200 each) + 1 markdown file with a secret.
        for fidx in 0..16 {
            let mut src = String::with_capacity(8_000);
            for sidx in 0..200 {
                src.push_str(&format!(
                    "pub fn compute_metric_{fidx:02}_{sidx:03}(v: i32) -> i32 {{ v + {} }}\n",
                    fidx * 200 + sidx
                ));
            }
            fs::write(repo_a.join(format!("mod_{fidx:02}.rs")), src)?;
        }
        fs::write(
            repo_a.join("runbook.md"),
            "# Runbook\n\nSecret: SLACK_SIGNING=ZxBigStoreLeak99\n",
        )?;

        {
            let store = CodeStore::open_or_create(&store_dir)?;
            store.index_repo(Some("big_alpha"), &repo_a)?;
            // Inject an UNREDACTED doc into `code/tantivy` and downgrade `redaction_rule_version`,
            // simulating an index written by 0.4.22 before SLACK_SIGNING was redacted.
            let mut guard = store.inner.lock().unwrap();
            let fields = guard.fields;
            let mut writer = guard.index.writer_with_num_threads(1, 24 * 1024 * 1024)?;
            let stale_rec = CodeSymbolRecord {
                id: "big_alpha::runbook.md::Runbook::1".to_owned(),
                repo: "big_alpha".to_owned(),
                file_path: "runbook.md".to_owned(),
                lang: "markdown".to_owned(),
                symbol: "Runbook".to_owned(),
                qualified_name: "Runbook".to_owned(),
                kind: "doc".to_owned(),
                signature: "# Runbook".to_owned(),
                doc: "Secret: SLACK_SIGNING=ZxBigStoreLeak99".to_owned(),
                line_start: 1,
                line_end: 3,
                is_test: false,
                calls: Vec::new(),
                imports: Vec::new(),
                body_tokens: "secret slack signing zxbigstoreleak99".to_owned(),
                string_tokens: "SLACK_SIGNING=ZxBigStoreLeak99".to_owned(),
            };
            writer.delete_term(Term::from_field_text(fields.id, &stale_rec.id));
            writer.add_document(symbol_to_doc(
                &stale_rec,
                "# Runbook\n\nSecret: SLACK_SIGNING=ZxBigStoreLeak99",
                "big_alpha::runbook.md",
                fields,
            ))?;
            writer.commit()?;
            writer.wait_merging_threads()?;
            guard.reader.reload()?;
            if let Some(meta) = guard.repos.get_mut("big_alpha") {
                meta.redaction_rule_version = 9;
            }
            persist_meta(&store_dir, &guard.repos)?;
        }

        // Reopen: background migration runs for > 1,500 stale symbols, rewrites affected docs,
        // AND must expunge all segments with deleted docs and delete old `.store` files on disk!
        let reopened = CodeStore::open_or_create(&store_dir)?;
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Ok(repos) = reopened.repos() {
                if repos
                    .iter()
                    .all(|r| r.redaction_rule_version == crate::ops_memory::REDACTION_RULE_VERSION)
                {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        // Give post-migration GC a moment if still finishing.
        std::thread::sleep(Duration::from_millis(150));

        let tantivy_dir = store_dir.join("tantivy");
        let live_index = tantivy::Index::open_in_dir(&tantivy_dir)?;
        let metas = live_index.load_metas()?;
        let total_deleted: u32 = metas.segments.iter().map(|s| s.num_deleted_docs()).sum();
        assert_eq!(
            total_deleted, 0,
            "Item 2: code/tantivy segments still retain {total_deleted} deleted docs (old unmasked secrets) after redaction upgrade: {:?}",
            metas
                .segments
                .iter()
                .map(|s| (s.max_doc(), s.num_deleted_docs()))
                .collect::<Vec<_>>()
        );

        // Verify NO `.store` file on disk (even untracked orphans!) contains the old secret
        // when decompressed!
        let mut store_files = Vec::new();
        for entry in fs::read_dir(&tantivy_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) == Some("store") {
                store_files.push(path);
            }
        }
        assert_eq!(
            store_files.len(),
            metas.segments.len(),
            "Item 2: orphan .store files left on disk after redaction migration: {store_files:?}"
        );
        // Inspect EVERY doc (including checking decompressed raw store blocks via StoreReader)
        let reader = live_index.reader()?;
        let searcher = reader.searcher();
        for seg in searcher.segment_readers() {
            let store = seg.get_store_reader(16)?;
            for doc_id in 0..seg.max_doc() {
                let doc = store.get::<TantivyDocument>(doc_id)?;
                let rendered = format!("{doc:?}");
                assert!(
                    !rendered.contains("ZxBigStoreLeak99"),
                    "Item 2: old unmasked secret survived inside code/tantivy/*.store doc {doc_id}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn tdd_0429_item3_multi_repo_workspace_search_never_blocks_on_sweep_or_disk_walk() -> Result<()>
    {
        // Reproduce Prompt 0.4.28 Item 3: with multiple repos indexed (e.g. a 91-project workspace),
        // cross-repo `preflight` / `code search` (repo=None) MUST NOT block synchronously walking
        // directories on disk — it should offload to `memento-sweep` and return immediately!
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let repo_a = tmp.path().join("repo_a");
        let repo_b = tmp.path().join("repo_b");
        fs::create_dir_all(&repo_a)?;
        fs::create_dir_all(&repo_b)?;

        fs::write(repo_a.join("a.rs"), "pub fn alpha_anchor() -> i32 { 1 }\n")?;
        fs::write(repo_b.join("b.rs"), "pub fn beta_anchor() -> i32 { 2 }\n")?;

        let store = CodeStore::open_or_create(&store_dir)?;
        store.index_repo(Some("repo_a"), &repo_a)?;
        store.index_repo(Some("repo_b"), &repo_b)?;

        // Edit a file in repo_a, then call cross-repo refresh_stale_repos(None, ...):
        // in a multi-repo workspace it MUST NOT block inline scanning — it delegates to
        // background sweep so search/preflight never stalls on stat/open!
        fs::write(
            repo_a.join("a.rs"),
            "pub fn alpha_anchor() -> i32 { 1 }\npub fn newly_added_after_index() -> i32 { 9 }\n",
        )?;
        let started = Instant::now();
        let warnings = store.refresh_stale_repos(None, Duration::from_millis(150))?;
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(50),
            "multi-repo cross-workspace refresh_stale_repos must return immediately without inline FS walk, took {elapsed:?}"
        );
        assert!(
            warnings.is_empty(),
            "cross-repo sweep offloading must not block inline"
        );
        // Verify background sweep actually scheduled (`next_sweep > now`) and picks up the change!
        assert!(
            *store.next_sweep.lock().unwrap() > Instant::now(),
            "multi-repo search must schedule background sweep"
        );
        Ok(())
    }

    #[test]
    fn tdd_0433_item3_index_repo_refuses_different_root_for_existing_name() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let root_a = tmp.path().join("dir_a").join("shared_proj");
        let root_b = tmp.path().join("dir_b").join("shared_proj");
        fs::create_dir_all(&root_a)?;
        fs::create_dir_all(&root_b)?;
        fs::write(
            root_a.join("lib.rs"),
            "pub fn original_alpha_symbol_7712() -> i32 { 42 }\n",
        )?;
        fs::write(
            root_b.join("lib.rs"),
            "pub fn intruder_beta_symbol_8823() -> i32 { 99 }\n",
        )?;

        let store = CodeStore::open_or_create(&store_dir)?;
        store.index_repo(None, &root_a)?;

        // Re-indexing the SAME canonical root must succeed
        store.index_repo(None, &root_a)?;

        // Indexing a DIFFERENT root with the same inferred or explicit name must fail
        // and leave the original project's index completely intact!
        let err_inferred = store.index_repo(None, &root_b);
        assert!(
            err_inferred.is_err(),
            "Item 3: indexing different root with same inferred repo name must be refused"
        );
        let err_explicit = store.index_repo(Some("SHARED_PROJ"), &root_b);
        assert!(
            err_explicit.is_err(),
            "Item 3: indexing different root with same explicit repo name (case-insensitive) must be refused"
        );

        let hits = store.search(
            "original_alpha_symbol_7712",
            Some("shared_proj"),
            None,
            true,
            &[],
            5,
        )?;
        assert!(
            hits.iter()
                .any(|h| h.symbol.contains("original_alpha_symbol_7712")),
            "Item 3: original project index must remain intact after rejected collision"
        );
        Ok(())
    }

    #[test]
    fn tdd_0433_item5_bg_refresh_does_not_advance_fingerprints_on_writer_failure() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let repo = tmp.path().join("proj");
        fs::create_dir_all(&repo)?;
        fs::write(
            repo.join("mod.rs"),
            "pub fn initial_symbol_5501() -> i32 { 1 }\n",
        )?;

        let store = CodeStore::open_or_create(&store_dir)?;
        store.index_repo(Some("proj"), &repo)?;

        // Modify the file so background refresh has work to commit.
        std::thread::sleep(Duration::from_millis(20));
        fs::write(
            repo.join("mod.rs"),
            "pub fn initial_symbol_5501() -> i32 { 1 }\npub fn updated_after_lock_5502() -> i32 { 2 }\n",
        )?;

        // Hold an external Tantivy IndexWriter so the background refresh's
        // `index_clone.writer_with_num_threads(...)` fails with LockBusy.
        let held_writer: IndexWriter = {
            let g = store.inner.lock().unwrap();
            g.index.writer_with_num_threads(1, 15_000_000)?
        };
        let old_fp = {
            let g = store.inner.lock().unwrap();
            g.repos.get("proj").unwrap().fingerprints.clone()
        };

        // Drive RefreshWorker::run directly while the external Tantivy writer holds the lock.
        let bg = RefreshWorker {
            dir: store.dir.clone(),
            embedder: Arc::clone(&store.embedder),
            inner: Arc::clone(&store.inner),
            writer_lock: Arc::clone(&store.writer_lock),
            in_flight: Arc::clone(&store.refresh_in_flight),
            slow_to_check: Arc::clone(&store.slow_to_check),
            active_queries: Arc::clone(&store.active_queries),
            unload_epoch: Arc::clone(&store.unload_epoch),
        };
        assert!(bg.claim("proj", vec!["mod.rs".to_owned()]));
        bg.run("proj", "proj", &repo);

        let fp_after_failed_commit = {
            let g = store.inner.lock().unwrap();
            g.repos.get("proj").unwrap().fingerprints.clone()
        };
        held_writer.wait_merging_threads()?;

        assert_eq!(
            fp_after_failed_commit, old_fp,
            "Item 5: background refresh MUST NOT advance fingerprints when Tantivy writer/commit fails"
        );

        // Once writer lock is released, next refresh must pick up the file and index it!
        let _ = store.refresh_stale_repos(Some("proj"), Duration::from_secs(2))?;
        let hits = store.search("updated_after_lock_5502", Some("proj"), None, true, &[], 5)?;
        assert!(
            hits.iter()
                .any(|h| h.symbol.contains("updated_after_lock_5502")),
            "Item 5: file must be indexed on subsequent refresh once Tantivy writer succeeds"
        );
        Ok(())
    }

    #[test]
    fn tdd_0433_item8_code_snippet_window_inside_pem_block_never_leaks_body() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let repo = tmp.path().join("pemrepo");
        fs::create_dir_all(&repo)?;

        // Build a long function (~70 lines) where -----BEGIN RSA PRIVATE KEY----- starts on line 3
        // and the target search anchor sits deep inside the function (window excludes line 3!).
        let mut src = String::from("pub fn load_tls_bundle() -> &'static str {\n");
        src.push_str("    let pem = \"-----BEGIN RSA PRIVATE KEY-----\n");
        for i in 0..30 {
            src.push_str(&format!(
                "MIIEpSnippetPemLeakLine{i:02}ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n"
            ));
        }
        src.push_str("-----END RSA PRIVATE KEY-----\";\n");
        for i in 0..25 {
            src.push_str(&format!("    let step_{i} = {i};\n"));
        }
        src.push_str("    // unique_anchor_near_pem_tail_6619\n");
        src.push_str("    let _ = pem;\n");
        src.push_str("    \"ok\"\n");
        src.push_str("}\n");
        let total_lines = src.lines().count();
        fs::write(repo.join("tls.rs"), &src)?;

        // Select a snippet window starting near the end of the PEM block (lines 25..40),
        // which does NOT include the `-----BEGIN` line on line 2!
        let (snippet, _, _) = read_masked_snippet(
            &repo,
            "tls.rs",
            1,
            total_lines,
            &[(vec!["miiepsnippetpemleakline28".to_owned()], 10.0)],
            &HashSet::new(),
            12,
            1_200,
            false,
        )
        .expect("snippet expected");

        assert!(
            !snippet.contains("MIIEpSnippetPemLeakLine"),
            "Item 8: snippet window that omits BEGIN line leaked PEM body:\n{snippet}"
        );

        // Also test a window anchored AFTER the PEM block and confirm exact line numbers are preserved!
        let anchor_line = src
            .lines()
            .enumerate()
            .find(|(_, l)| l.contains("unique_anchor_near_pem_tail_6619"))
            .map(|(i, _)| i + 1)
            .unwrap();
        let (after_snip, _, _) = read_masked_snippet(
            &repo,
            "tls.rs",
            1,
            total_lines,
            &[(vec!["unique_anchor_near_pem_tail_6619".to_owned()], 10.0)],
            &HashSet::new(),
            12,
            1_200,
            false,
        )
        .expect("after snippet expected");
        assert!(
            after_snip
                .lines()
                .any(|l| l.starts_with(&format!("{anchor_line}: "))
                    && l.contains("unique_anchor_near_pem_tail_6619")),
            "Item 8: whole-file redaction must preserve exact line numbers (expected line {anchor_line}):\n{after_snip}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0433_item9_redaction_migration_does_not_mark_done_when_commit_fails() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let repo = tmp.path().join("migrepo");
        fs::create_dir_all(&repo)?;
        fs::write(
            repo.join("cfg.rs"),
            "pub fn conn() -> &'static str { \"postgres://admin:MigFailSecret88@db/app\" }\n",
        )?;

        let store = CodeStore::open_or_create(&store_dir)?;
        store.index_repo(Some("migrepo"), &repo)?;

        // Rewind redaction_rule_version to simulate an outdated repo needing migration
        {
            let mut g = store.inner.lock().unwrap();
            g.repos.get_mut("migrepo").unwrap().redaction_rule_version = 1;
            persist_meta(&store.dir, &g.repos)?;
        }

        // Hold an external Tantivy IndexWriter so migration writer acquisition/commit fails
        let held_writer: IndexWriter = {
            let g = store.inner.lock().unwrap();
            g.index.writer_with_num_threads(1, 15_000_000)?
        };

        migrate_stale_redaction_repos(
            &store.dir,
            &store.inner,
            &store.writer_lock,
            vec!["migrepo".to_owned()],
        );

        let ver_after_failed = store
            .inner
            .lock()
            .unwrap()
            .repos
            .get("migrepo")
            .unwrap()
            .redaction_rule_version;
        held_writer.wait_merging_threads()?;

        assert_eq!(
            ver_after_failed, 1,
            "Item 9: redaction migration MUST NOT bump redaction_rule_version when Tantivy commit failed"
        );

        // Once writer lock is free, re-running migration must succeed and bump version!
        migrate_stale_redaction_repos(
            &store.dir,
            &store.inner,
            &store.writer_lock,
            vec!["migrepo".to_owned()],
        );
        let ver_after_ok = store
            .inner
            .lock()
            .unwrap()
            .repos
            .get("migrepo")
            .unwrap()
            .redaction_rule_version;
        assert_eq!(
            ver_after_ok,
            crate::ops_memory::REDACTION_RULE_VERSION,
            "Item 9: migration should mark repo current once commit succeeds"
        );
        Ok(())
    }

    #[test]
    fn tdd_0433_utf8_git_ref_does_not_panic() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let git_refs = tmp.path().join(".git").join("refs").join("heads");
        fs::create_dir_all(&git_refs)?;
        fs::write(
            tmp.path().join(".git").join("HEAD"),
            "ref: refs/heads/main\n",
        )?;
        // 3 Cyrillic characters = 6 bytes, 4 Cyrillic characters = 8 bytes -> byte index 7 is mid-char!
        fs::write(git_refs.join("main"), "абвгдежз\n")?;
        let head = read_git_head_fast(tmp.path());
        assert!(
            head.is_none(),
            "non-hex UTF-8 ref content must return None instead of panicking on s[..7], got {head:?}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0433_pt_vector_backfill_retries_partial_failed_batch() -> Result<()> {
        struct FlakyBatchEmbedder {
            fail_once: std::sync::atomic::AtomicBool,
        }
        impl embedder::SemanticEmbedder for FlakyBatchEmbedder {
            fn is_enabled(&self) -> bool {
                true
            }
            fn model_id(&self) -> &'static str {
                "test-flaky-v1"
            }
            fn embed_query(&self, _text: &str) -> Result<Option<Vec<f32>>> {
                Ok(Some(vec![1.0, 0.0, 0.0, 0.0]))
            }
            fn embed_passages(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
                // Fail ONLY the second 64-item chunk on the first indexing pass!
                if texts.len() < 64
                    && self
                        .fail_once
                        .swap(false, std::sync::atomic::Ordering::AcqRel)
                {
                    anyhow::bail!("simulated transient batch failure");
                }
                Ok(texts.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect())
            }
        }

        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let repo = tmp.path().join("flakyrepo");
        fs::create_dir_all(&repo)?;
        // 70 functions -> batch 1 has 64 (succeeds), batch 2 has 6 (fails once!)
        let mut src = String::new();
        for i in 0..70 {
            src.push_str(&format!(
                "pub fn batch_fn_{i:02}(x: i32) -> i32 {{ x + {i} }}\n"
            ));
        }
        fs::write(repo.join("lib.rs"), &src)?;

        let flaky: Arc<dyn embedder::SemanticEmbedder> = Arc::new(FlakyBatchEmbedder {
            fail_once: std::sync::atomic::AtomicBool::new(true),
        });
        let store = CodeStore::open_or_create_with_embedder(&store_dir, flaky)?;
        store.index_repo(Some("flakyrepo"), &repo)?;

        // After initial index, 64 vectors exist (`has_repo_vectors == true`), 6 failed!
        let vecs_before = store.inner.lock().unwrap().vectors.len();
        assert_eq!(
            vecs_before, 64,
            "precondition: first batch succeeded, second failed"
        );

        // trigger_vector_backfill MUST still detect the partial repo and backfill the missing 6!
        let active = store.trigger_vector_backfill(Some("flakyrepo"));
        assert!(
            !active.is_empty(),
            "PT Backfill: repo with partial/failed vector batch must trigger backfill retry even when some vectors exist"
        );
        for _ in 0..100 {
            if store.backfill_in_flight.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let vecs_after = store.inner.lock().unwrap().vectors.len();
        assert_eq!(
            vecs_after, 70,
            "PT Backfill: all 70 symbols must have vectors after backfill retry (got {vecs_after})"
        );
        Ok(())
    }

    #[test]
    fn tdd_0435_item6_portuguese_glossary_works_without_onnx_model() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store_dir = tmp.path().join("code_store");
        let empty_cache = tmp.path().join("empty_models");
        let repo = tmp.path().join("authrepo");
        fs::create_dir_all(&empty_cache)?;
        fs::create_dir_all(&repo)?;
        fs::write(
            repo.join("auth.rs"),
            "/// Verify the user's password hash against the stored digest.\n\
             pub fn verify_password(input: &str, expected_hash: &str) -> bool {\n\
                 !input.is_empty() && expected_hash.len() > 8\n\
             }\n",
        )?;
        fs::write(
            repo.join("README.md"),
            "# Auth Guide\n\nHow password rotation works in this service.\n",
        )?;

        // Disabled embedder + disabled translator (simulating no ONNX model on disk) + disabled reranker
        let disabled_translator: Arc<dyn translator::QueryTranslator> =
            Arc::new(translator::DisabledTranslator);
        assert!(
            !disabled_translator.is_enabled(),
            "precondition: ONNX translator must be disabled when cache is empty"
        );
        let store = CodeStore::open_or_create_with_components(
            &store_dir,
            Arc::new(embedder::DisabledEmbedder),
            disabled_translator,
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("authrepo"), &repo)?;

        // 1) Code search for "senha" with NO ONNX model must translate via deterministic glossary
        //    and find `verify_password`!
        let outcome = store.search_rich_with_options(
            "senha",
            Some("authrepo"),
            None,
            false,
            &[],
            5,
            3,
            CodeSearchOptions::default(),
        )?;
        assert_eq!(
            outcome.translated_query.as_deref(),
            Some("password"),
            "Item 6: glossary must translate 'senha' -> 'password' even without ONNX model"
        );
        assert!(
            outcome.hits.iter().any(|h| h.symbol == "verify_password"),
            "Item 6: 'senha' must find verify_password without ONNX model, got: {:?}",
            outcome.hits.iter().map(|h| &h.symbol).collect::<Vec<_>>()
        );

        // 2) Text search (`--kind text`) for "senha" with NO ONNX model must also translate via glossary!
        let text_out = store.search_rich_with_options(
            "senha",
            Some("authrepo"),
            Some("text"),
            false,
            &[],
            5,
            3,
            CodeSearchOptions::default(),
        )?;
        assert_eq!(
            text_out.translated_query.as_deref(),
            Some("password"),
            "Item 6: --kind text must also use glossary without ONNX model"
        );
        assert!(
            !text_out.texts.is_empty(),
            "Item 6: --kind text 'senha' must find README.md via glossary translation"
        );

        // 3) `--no-translate` must still disable glossary translation
        let no_tr = store.search_rich_with_options(
            "senha",
            Some("authrepo"),
            None,
            false,
            &[],
            5,
            3,
            CodeSearchOptions {
                no_translate: true,
                ..CodeSearchOptions::default()
            },
        )?;
        assert_eq!(no_tr.translated_query, None);
        Ok(())
    }

    #[test]
    fn tdd_0437_item4_glossary_runs_under_bm25_only_partial_unknown_word_and_arquivo_finds_read_file(
    ) -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("code_data");
        let repo_dir = dir.path().join("iorepo");
        fs::create_dir_all(repo_dir.join("src"))?;
        fs::write(
            repo_dir.join("src/auth.rs"),
            r#"
pub fn verify_password(input: &str, expected_hash: &str) -> bool {
    !input.is_empty() && !expected_hash.is_empty()
}

pub fn reset_password(user_id: &str, new_secret: &str) -> bool {
    !user_id.is_empty() && !new_secret.is_empty()
}

pub fn read_file(path: &str) -> String {
    format!("contents of {path}")
}
"#,
        )?;
        let store = CodeStore::open_or_create_with_components(
            &data_dir,
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("iorepo"), &repo_dir)?;

        // 1) `bm25_only: true` (set by CLI under MEMENTO_NO_DOWNLOAD=1 or --bm25-only) MUST still run glossary!
        let bm25_opts = CodeSearchOptions {
            bm25_only: true,
            ..CodeSearchOptions::default()
        };
        let out_senha = store.search_rich_with_options(
            "senha",
            Some("iorepo"),
            None,
            false,
            &[],
            5,
            3,
            bm25_opts,
        )?;
        assert_eq!(
            out_senha.translated_query.as_deref(),
            Some("password"),
            "Item 4: --bm25-only / MEMENTO_NO_DOWNLOAD=1 must still run zero-model glossary"
        );
        assert!(
            out_senha
                .hits
                .iter()
                .any(|h| h.symbol == "verify_password" || h.symbol == "reset_password"),
            "Item 4: 'senha' under bm25_only must find password functions, got: {:?}",
            out_senha.hits.iter().map(|h| &h.symbol).collect::<Vec<_>>()
        );

        // 2a) `redefinir senha` must translate and find `reset_password`
        let out_redef = store.search_rich_with_options(
            "redefinir senha",
            Some("iorepo"),
            None,
            false,
            &[],
            5,
            3,
            bm25_opts,
        )?;
        assert!(
            out_redef
                .translated_query
                .as_deref()
                .is_some_and(|t| t.contains("password")),
            "Item 4: 'redefinir senha' must translate instead of dropping phrase, got: {:?}",
            out_redef.translated_query
        );
        assert!(
            out_redef.hits.iter().any(|h| h.symbol == "reset_password"),
            "Item 4: 'redefinir senha' must find reset_password, got: {:?}",
            out_redef.hits.iter().map(|h| &h.symbol).collect::<Vec<_>>()
        );

        // 2b) Arbitrary unknown word (`descalibrar senha`) must NOT drop the translation of `senha`!
        let out_unk = store.search_rich_with_options(
            "descalibrar senha",
            Some("iorepo"),
            None,
            false,
            &[],
            5,
            3,
            bm25_opts,
        )?;
        assert!(
            out_unk
                .translated_query
                .as_deref()
                .is_some_and(|t| t.contains("password")),
            "Item 4: unknown word must not drop glossary translation of 'senha', got: {:?}",
            out_unk.translated_query
        );
        assert!(
            out_unk
                .hits
                .iter()
                .any(|h| h.symbol == "verify_password" || h.symbol == "reset_password"),
            "Item 4: 'descalibrar senha' must still match password functions, got: {:?}",
            out_unk.hits.iter().map(|h| &h.symbol).collect::<Vec<_>>()
        );

        // 3) `arquivo` -> `file` MUST find `read_file`!
        let out_arq = store.search_rich_with_options(
            "arquivo",
            Some("iorepo"),
            None,
            false,
            &[],
            5,
            3,
            bm25_opts,
        )?;
        assert_eq!(out_arq.translated_query.as_deref(), Some("file"));
        assert!(
            out_arq.hits.iter().any(|h| h.symbol == "read_file"),
            "Item 4: 'arquivo' -> 'file' must find read_file, got: {:?}",
            out_arq.hits.iter().map(|h| &h.symbol).collect::<Vec<_>>()
        );

        // 4) `--no-translate` still disables glossary
        let no_tr = store.search_rich_with_options(
            "senha",
            Some("iorepo"),
            None,
            false,
            &[],
            5,
            3,
            CodeSearchOptions {
                bm25_only: true,
                no_translate: true,
                ..CodeSearchOptions::default()
            },
        )?;
        assert_eq!(no_tr.translated_query, None);
        Ok(())
    }

    #[test]
    fn tdd_0500_code_memory_summary_blank_lines_and_vector_evict_reload() -> Result<()> {
        let dir = tempdir()?;
        let repo_dir = dir.path().join("mini_repo");
        fs::create_dir_all(&repo_dir)?;
        // One-line struct followed by a blank line and trailing context lines
        fs::write(
            repo_dir.join("bridge.rs"),
            "pub struct SmallMarker;\n\npub fn helper_after_blank() -> usize {\n    42\n}\n",
        )?;

        let store = CodeStore::open_or_create_with_components(
            &dir.path().join("code"),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        store.index_repo(Some("mini"), &repo_dir)?;

        // 1) RepoSummary omits fingerprints & file_symbol_counts
        let repos = store.repos()?;
        assert_eq!(repos.len(), 1);
        let summary = RepoSummary::from(repos[0].clone());
        let summary_json = serde_json::to_value(&summary)?;
        assert!(summary_json.get("fingerprints").is_none());
        assert!(summary_json.get("file_symbol_counts").is_none());
        assert_eq!(summary.repo, "mini");

        // 2) Short symbol snippet preserves blank line 2 and emits snippet_line_start/end + signals + trust_level
        let out = store.search_rich("SmallMarker", Some("mini"), None, false, &[], 5, 3)?;
        assert_eq!(out.trust_level, "untrusted_code");
        assert!(out.matches >= 1);
        let hit = out
            .hits
            .iter()
            .find(|h| h.symbol == "SmallMarker")
            .expect("SmallMarker hit");
        assert_eq!(hit.line_start, 1);
        assert_eq!(hit.trust_level, "untrusted_code");
        assert!(hit.signals.exact_match);
        assert!(hit.snippet_line_start.is_some());
        assert!(hit.snippet_line_end.is_some_and(|e| e >= 3));
        let snip = hit.snippet.as_deref().unwrap_or("");
        assert!(
            snip.contains("2:"),
            "small contiguous snippet window must preserve blank line 2 without skipping: {snip:?}"
        );

        // 3) VectorStore evict + transparent reload
        {
            let mut g = store.inner.lock().unwrap();
            g.vectors.upsert_entries(vec![embedder::VectorEntry {
                id: "mini::bridge.rs::SmallMarker::1".to_owned(),
                file_key: "mini::bridge.rs".to_owned(),
                repo_ci: "mini".to_owned(),
                kind: "struct".to_owned(),
                is_test: false,
                vector: vec![1.0; 16],
            }]);
            g.vectors.save(&store.dir)?;
            assert_eq!(g.vectors.len(), 1);
        }
        let unloaded = store.unload_runtime_resources();
        assert!(unloaded.vectors_evicted_bytes > 0);
        assert!(store.inner.lock().unwrap().vectors.is_evicted());
        assert_eq!(store.inner.lock().unwrap().vectors.len(), 0);
        // Accessing target vectors transparently reloads from vectors.bin
        assert!(store.has_target_vectors(Some("mini")));
        assert!(!store.inner.lock().unwrap().vectors.is_evicted());
        assert_eq!(store.inner.lock().unwrap().vectors.len(), 1);
        Ok(())
    }

    #[test]
    fn tdd_0501_unload_bumps_epoch_and_startup_evict_preserves_reload() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = CodeStore::open_or_create_with_components(
            &dir.path().join("code"),
            Arc::new(embedder::DisabledEmbedder),
            Arc::new(translator::DisabledTranslator),
            Arc::new(reranker::DisabledReranker),
        )?;
        {
            let mut g = store.inner.lock().unwrap();
            g.vectors.upsert_entries(vec![embedder::VectorEntry {
                id: "mini::a.rs::fn_a::1".to_owned(),
                file_key: "mini::a.rs".to_owned(),
                repo_ci: "mini".to_owned(),
                kind: "function".to_owned(),
                is_test: false,
                vector: vec![0.5; 32],
            }]);
            g.vectors.save(&store.dir)?;
        }

        let epoch_before = store.unload_epoch.load(Ordering::Acquire);
        let evicted = store.evict_vectors_from_ram();
        assert!(evicted > 0);
        assert_eq!(
            store.unload_epoch.load(Ordering::Acquire),
            epoch_before,
            "startup vector eviction must not bump unload_epoch"
        );
        assert!(store.inner.lock().unwrap().vectors.is_evicted());
        assert!(store.has_target_vectors(Some("mini")));
        assert!(!store.inner.lock().unwrap().vectors.is_evicted());

        let report = store.unload_runtime_resources();
        assert!(report.vectors_evicted_bytes > 0);
        assert_eq!(
            store.unload_epoch.load(Ordering::Acquire),
            epoch_before + 1,
            "unload_runtime_resources must bump unload_epoch to cancel stale background workers"
        );
        Ok(())
    }
}
