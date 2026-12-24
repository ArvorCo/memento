//! Structural Code Memory backed by Tree-sitter + multi-language AST extractors
//! (Rust, TypeScript/TSX, JavaScript/JSX, Python, Swift, Kotlin, Go, Java, C/C++, Ruby,
//! C#, PHP, SQL, Shell, Markdown), zero-RAM mmap Tantivy whole-word BM25, and local
//! multilingual ONNX embeddings (`fastembed`) fused via Reciprocal Rank Fusion (RRF),
//! with automatic mtime/size staleness refresh and semantic/lexical masked snippets.

pub mod embedder;
pub mod extra_langs;
pub mod parser;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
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

const TOKENIZER_NAME: &str = "code_folded";
const META_FILENAME: &str = "repo_meta.json";
const MAX_SOURCE_FILE_BYTES: u64 = 512 * 1024;
const RANK1_SNIPPET_LINES: usize = 42;
const RANK1_SNIPPET_CHARS: usize = 1_650;
const RANK2_SNIPPET_LINES: usize = 15;
const RANK2_SNIPPET_CHARS: usize = 700;
const RANK3_SNIPPET_LINES: usize = 12;
const RANK3_SNIPPET_CHARS: usize = 520;
const AUTO_REFRESH_BUDGET_MS: u64 = 1_800;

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
    /// Compact deduplicated body tokens (stored in Zstd Tantivy payload for exact
    /// Stage-2 rare-term coverage reranking; never sent directly to agents).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub body_tokens: String,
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
    pub repos: Vec<CodeIndexStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub is_test: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub callers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub related_tests: Vec<String>,
    pub score: f64,
    /// Masked source code snippet (up to ~40 lines) populated for top 1–3 hits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CodeSearchOutcome {
    pub hits: Vec<CodeHit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub low_confidence: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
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
    path_text: Field,
    calls_text: Field,
    imports_text: Field,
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

pub struct CodeStore {
    dir: PathBuf,
    embedder: Arc<dyn embedder::SemanticEmbedder>,
    inner: Mutex<CodeStoreInner>,
}

struct PendingFile {
    abs: PathBuf,
    rel: String,
    lang: CodeLang,
    stamp: String,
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
        Self::open_or_create_with_embedder(dir, embedder)
    }

    pub fn open_or_create_with_embedder(
        dir: &Path,
        embedder: Arc<dyn embedder::SemanticEmbedder>,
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

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        Ok(Self {
            dir: dir.to_path_buf(),
            embedder,
            inner: Mutex::new(CodeStoreInner {
                repos: persisted.repos,
                index,
                reader,
                fields,
                vectors,
            }),
        })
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

    /// Return concise 1-line coverage/staleness warnings for the requested repo (or all repos).
    pub fn repo_warnings(&self, repo: Option<&str>) -> Vec<String> {
        let Ok(guard) = self.inner.lock() else {
            return Vec::new();
        };
        collect_repo_warnings(&guard.repos, repo)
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

        let mut results = self.index_repo_batch(vec![(repo, canon)])?;
        Ok(results.pop().unwrap_or_default())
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
        let repo_stats = self.index_repo_batch(children)?;
        let mut ws = WorkspaceIndexStats {
            root: canon.display().to_string(),
            repos_scanned,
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

        type PrevRepoMap = HashMap<String, (HashMap<String, String>, HashMap<String, usize>, bool)>;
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
                    let has_vecs =
                        !embed_enabled || m.symbol_count == 0 || guard.vectors.has_repo_vectors(k);
                    (
                        k.clone(),
                        (
                            m.fingerprints.clone(),
                            m.file_symbol_counts.clone(),
                            has_vecs,
                        ),
                    )
                })
                .collect()
        };

        let mut scanned: Vec<ScannedRepo> = Vec::with_capacity(targets.len());
        let mut work_items: Vec<(usize, PendingFile)> = Vec::new();
        for (repo, root) in targets {
            let repo_key = repo.to_lowercase();
            let (mut prev_fp, mut prev_counts, has_vecs) =
                prev_map.get(&repo_key).cloned().unwrap_or_default();
            if !has_vecs {
                // Backfill semantic vectors cleanly when upgrading an existing Tantivy-only index.
                prev_fp.clear();
                prev_counts.clear();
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
        if self.embedder.is_enabled() {
            let mut pending_meta: Vec<(String, String, String, String, bool)> = Vec::new();
            let mut pending_passages: Vec<String> = Vec::new();
            for (repo_idx, files) in parsed_per_repo.iter().enumerate() {
                let repo_key = &scanned[repo_idx].repo_key;
                for (rel, _stamp, recs) in files {
                    let fk = format!("{repo_key}::{rel}");
                    for (rec, full_body) in recs {
                        if rec.kind.eq_ignore_ascii_case("doc") {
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
                for (chunk_meta, chunk_passages) in
                    pending_meta.chunks(256).zip(pending_passages.chunks(256))
                {
                    if let Ok(vecs) = self.embedder.embed_passages(chunk_passages) {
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
                }
            }
        }

        // Single batched Tantivy + VectorStore commit.
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        let fields = guard.fields;
        let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 32_000_000)?;
        let mut out_stats = Vec::with_capacity(scanned.len());
        let mut deleted_vector_keys: HashSet<String> = HashSet::new();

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
            if s.files_scanned > 0 || !s.unindexed_ext_counts.is_empty() {
                guard.repos.insert(
                    s.repo_key.clone(),
                    RepoMeta {
                        repo: s.repo.clone(),
                        root: s.root.display().to_string(),
                        git_head: s.git_head.clone(),
                        fingerprints: s.next_fingerprints,
                        file_symbol_counts,
                        symbol_count: total_symbols,
                        file_count: s.files_scanned,
                        unindexed_ext_counts: s.unindexed_ext_counts.clone(),
                        indexed_at: now_ts,
                    },
                );
            } else {
                guard.vectors.delete_repo(&s.repo_key);
                guard.repos.remove(&s.repo_key);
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
            });
        }

        writer.commit()?;
        drop(writer);
        guard.reader.reload()?;
        if !deleted_vector_keys.is_empty() || !vector_entries_to_upsert.is_empty() {
            guard.vectors.delete_file_keys(&deleted_vector_keys);
            guard.vectors.upsert_entries(vector_entries_to_upsert);
            let _ = guard.vectors.save(&self.dir);
        }
        persist_meta(&self.dir, &guard.repos)?;

        Ok(out_stats)
    }

    /// P0-3: Before answering a search/graph query, inspect `(mtime, size)` of indexed repo(s),
    /// immediately remove deleted files, and incrementally re-index changed/added files within
    /// `budget`. If more files changed than fit inside `budget`, return `"índice desatualizado: N arquivos"`.
    fn refresh_stale_repos(
        &self,
        repo_filter: Option<&str>,
        budget: Duration,
    ) -> Result<Vec<String>> {
        let started = Instant::now();
        let wanted = repo_filter
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);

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

        let mut stale_warnings: Vec<String> = Vec::new();
        let mut any_commit = false;
        let mut deleted_keys: HashSet<String> = HashSet::new();
        let mut pending_docs: Vec<PendingDoc> = Vec::new();
        let mut updated_metas: Vec<UpdatedMeta> = Vec::new();

        for (repo, repo_key, root, prev_fp, mut sym_counts) in targets {
            let scanned = scan_repo_files(
                repo.clone(),
                repo_key.clone(),
                root.clone(),
                prev_fp,
                sym_counts.clone(),
            );
            if scanned.pending.is_empty() && scanned.deleted_files.is_empty() {
                continue;
            }
            any_commit = true;
            let mut next_fp = scanned.next_fingerprints;
            for del_rel in &scanned.deleted_files {
                deleted_keys.insert(format!("{repo_key}::{del_rel}"));
                sym_counts.remove(del_rel);
            }

            let mut remaining_unindexed = 0usize;
            for pf in scanned.pending {
                if started.elapsed() >= budget && !pending_docs.is_empty() {
                    remaining_unindexed += 1;
                    continue;
                }
                if let Ok(bytes) = fs::read(&pf.abs) {
                    let source = String::from_utf8_lossy(&bytes);
                    if let Ok(syms) = extract_file_symbols(pf.lang, &pf.rel, &source) {
                        let recs = to_records(&repo, &pf.rel, pf.lang, syms);
                        sym_counts.insert(pf.rel.clone(), recs.len());
                        next_fp.insert(pf.rel.clone(), pf.stamp.clone());
                        deleted_keys.insert(format!("{repo_key}::{}", pf.rel));
                        pending_docs.push((repo_key.clone(), pf.rel, pf.stamp, recs));
                    }
                }
            }
            if remaining_unindexed > 0 {
                stale_warnings.push(format!(
                    "índice desatualizado: {remaining_unindexed} arquivos"
                ));
            }
            updated_metas.push((
                repo_key,
                next_fp,
                sym_counts,
                scanned.files_scanned,
                scanned.git_head,
            ));
        }

        if !any_commit {
            return Ok(stale_warnings);
        }

        // Embed newly parsed symbols (outside store lock) if embedder is active and within budget
        let mut new_vectors: Vec<embedder::VectorEntry> = Vec::new();
        if self.embedder.is_enabled() && !pending_docs.is_empty() {
            let mut metas = Vec::new();
            let mut passages = Vec::new();
            for (repo_key, rel, _stamp, recs) in &pending_docs {
                let fk = format!("{repo_key}::{rel}");
                for (rec, full_body) in recs {
                    if rec.kind.eq_ignore_ascii_case("doc") {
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

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        let fields = guard.fields;
        let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 20_000_000)?;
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
        drop(writer);
        guard.reader.reload()?;

        guard.vectors.delete_file_keys(&deleted_keys);
        if !new_vectors.is_empty() {
            guard.vectors.upsert_entries(new_vectors);
        }
        let _ = guard.vectors.save(&self.dir);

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
        Ok(stale_warnings)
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

    /// Rich code search with optional `bm25_only` ablation mode (disables dense vector
    /// retrieval & semantic windowing for this query so pure-BM25 baselines can be measured).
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
        let limit = limit.clamp(1, 50);

        // P0-3: Auto-refresh stale/added/deleted files before answering!
        let mut stale_warnings = self
            .refresh_stale_repos(repo, Duration::from_millis(AUTO_REFRESH_BUDGET_MS))
            .unwrap_or_default();

        // Embed raw query once (outside store mutex) for both RRF dense retrieval and
        // multilingual semantic snippet windowing.
        let query_vec: Option<Vec<f32>> = if !bm25_only && self.embedder.is_enabled() {
            self.embedder.embed_query(query).ok().flatten()
        } else {
            None
        };

        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        let mut warnings = collect_repo_warnings(&guard.repos, repo);
        for sw in stale_warnings.drain(..) {
            if !warnings.contains(&sw) {
                warnings.push(sw);
            }
        }
        if guard.repos.is_empty() {
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }

        let analyzed = analyze_code_query(query, kind);
        if analyzed.groups.is_empty() && query_vec.is_none() {
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }

        let fields = guard.fields;
        let searcher = guard.reader.searcher();
        let repo_ci_filter = repo
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let kind_ci_filter = kind
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);

        let mut musts: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        if let Some(ref r) = repo_ci_filter {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.repo_ci, r),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        if let Some(ref k) = kind_ci_filter {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.kind, k),
                    IndexRecordOption::Basic,
                )),
            ));
        } else if !analyzed.wants_docs {
            // P1-6: In `search_code`, exclude Markdown docs unless explicitly requested.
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

        // Track 1: Whole-word BM25 (exact identifiers, camelCase/snake_case subwords, phrase slop=2)
        let mut token_shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        let mut query_token_set: HashSet<String> = HashSet::new();

        for g in &analyzed.groups {
            query_token_set.insert(g.primary.clone());
            if g.is_identifier {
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
            } else {
                token_shoulds.push((
                    Occur::Should,
                    multi_field_code_term(fields, &g.primary, false, false),
                ));
            }

            // Regular English inflection variants only (zero manual glossary!)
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

        let bm25_top = if !token_shoulds.is_empty() {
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
            let recall_k = limit.saturating_mul(24).clamp(240, 360);
            searcher.search(&q, &TopDocs::with_limit(recall_k).order_by_score())?
        } else {
            Vec::new()
        };

        // Track 2: Exact cosine search over local multilingual ONNX function embeddings
        let dense_top: Vec<(String, f32)> = if let Some(ref qv) = query_vec {
            let include_docs = analyzed.wants_docs || kind_ci_filter.as_deref() == Some("doc");
            guard.vectors.search(
                qv,
                repo_ci_filter.as_deref(),
                kind_ci_filter.as_deref(),
                include_tests,
                include_docs,
                140,
            )
        } else {
            Vec::new()
        };
        let dense_active = !dense_top.is_empty();
        let dense_rank_map: HashMap<String, (usize, f32)> = dense_top
            .iter()
            .enumerate()
            .map(|(idx, (id, sim))| (id.clone(), (idx + 1, *sim)))
            .collect();

        if bm25_top.is_empty() && dense_top.is_empty() {
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }

        // Corpus IDF for whole-word BM25 lexical scoring
        let total_docs = (searcher.num_docs() as f64).max(1.0);
        let term_df = |t: &str| -> u64 {
            searcher
                .doc_freq(&Term::from_field_text(fields.body_text, t))
                .unwrap_or(0)
                + searcher
                    .doc_freq(&Term::from_field_text(fields.symbol_text, t))
                    .unwrap_or(0)
        };
        let group_primary_dfs: Vec<u64> = analyzed
            .groups
            .iter()
            .map(|g| term_df(&g.primary))
            .collect();
        let group_idfs: Vec<f64> = analyzed
            .groups
            .iter()
            .enumerate()
            .map(|(gi, g)| {
                let primary_df = group_primary_dfs[gi];
                let morph_df = g.variants.iter().map(|v| term_df(v)).max().unwrap_or(0);
                let df = primary_df.max(morph_df);
                let base_idf = ((total_docs + 1.0) / (df as f64 + 1.0)).ln() + 1.0;
                if g.is_identifier {
                    base_idf * 1.45
                } else {
                    base_idf
                }
            })
            .collect();
        let total_idf: f64 = group_idfs.iter().sum::<f64>().max(1e-6);

        struct Candidate {
            rec: CodeSymbolRecord,
            bm25: f64,
            bm25_rank: usize,
            dense_rank: usize,
            dense_sim: f32,
            matched_mask: Vec<bool>,
            weighted_cov: f64,
            path_cov: f64,
            phrase_cov: f64,
            content_matches: usize,
            matched_count: usize,
            exact_ident_match: bool,
            exact_symbol_name_match: bool,
            lexical_score: f64,
            final_score: f64,
        }

        let max_bm25 = bm25_top
            .first()
            .map(|(s, _)| *s as f64)
            .unwrap_or(1.0)
            .max(1e-6);

        // Collect unique records from Track 1 (BM25) + Track 2 (Dense top-140)
        let mut raw_records: Vec<(CodeSymbolRecord, f32)> =
            Vec::with_capacity(bm25_top.len() + dense_top.len());
        let mut seen_ids: HashSet<String> = HashSet::new();

        for (raw_bm25, addr) in bm25_top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(rec) = doc_to_record(&doc, fields) else {
                continue;
            };
            // P0-3 safety net: never return a file that no longer exists on disk
            if let Some(meta) = guard.repos.get(&rec.repo.to_lowercase()) {
                if !Path::new(&meta.root).join(&rec.file_path).exists() {
                    continue;
                }
            }
            if seen_ids.insert(rec.id.clone()) {
                raw_records.push((rec, raw_bm25));
            }
        }

        // Bring in Dense-only candidates (crucial for cross-lingual Portuguese queries with 0 English overlap!)
        for (sym_id, _) in &dense_top {
            if seen_ids.contains(sym_id) {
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
                            if seen_ids.insert(rec.id.clone()) {
                                raw_records.push((rec, 0.0));
                            }
                        }
                    }
                }
            }
        }

        let mut cands: Vec<Candidate> = Vec::with_capacity(raw_records.len());
        let mut file_union_mask: HashMap<(String, String), Vec<bool>> = HashMap::new();

        for (rec, raw_bm25) in raw_records {
            let (dense_rank, dense_sim) = dense_rank_map.get(&rec.id).copied().unwrap_or((0, 0.0));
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
            let calls_tokens = token_set_for_text(&rec.calls.join(" "));
            let phrase_cov = compute_phrase_proximity_cov(
                &phrase_words,
                &format!(
                    "{} {} {} {} {}",
                    rec.file_path, rec.qualified_name, rec.signature, rec.doc, rec.body_tokens
                ),
                2,
            );

            let sym_lower = rec.symbol.to_lowercase();
            let qual_lower = rec.qualified_name.to_lowercase();

            let mut matched_mask = vec![false; analyzed.groups.len()];
            let mut matched_idf = 0.0f64;
            let mut path_matched_idf = 0.0f64;
            let mut content_matches = 0usize;
            let mut matched_count = 0usize;
            let mut exact_ident_match = false;
            let mut exact_symbol_name_match = false;

            for (gi, g) in analyzed.groups.iter().enumerate() {
                let mut field_w = 0.0f64;
                let mut hit = false;
                let mut content_hit = false;
                let mut stem_hit = false;
                let mut dir_hit = false;

                if g.is_identifier
                    && (sym_lower == g.primary
                        || qual_lower == g.primary
                        || qual_lower.ends_with(&format!("::{}", g.primary))
                        || qual_lower.ends_with(&format!(".{}", g.primary)))
                {
                    exact_ident_match = true;
                    field_w = 1.65;
                    hit = true;
                    content_hit = true;
                } else if !g.is_identifier && sym_lower == g.primary && g.primary.len() >= 3 {
                    exact_symbol_name_match = true;
                }

                for term in std::iter::once(&g.primary).chain(g.variants.iter()) {
                    let is_primary = term == &g.primary;
                    let mult = if is_primary { 1.0 } else { 0.80 };
                    if sym_tokens.contains(term) || qual_tokens.contains(term) {
                        let w = if g.is_identifier { 1.45 } else { 1.15 } * mult;
                        field_w = field_w.max(w);
                        hit = true;
                        content_hit = true;
                    }
                    if stem_tokens.contains(term) {
                        let stem_mult = if is_primary { 1.0 } else { 0.70 };
                        field_w = field_w.max(1.30 * stem_mult);
                        hit = true;
                        if is_primary {
                            stem_hit = true;
                        } else {
                            dir_hit = true;
                        }
                    } else if path_tokens.contains(term) {
                        field_w = field_w.max(1.10 * mult);
                        hit = true;
                        dir_hit = true;
                    }
                    if sig_tokens.contains(term) {
                        if g.is_identifier && is_primary {
                            exact_ident_match = true;
                        }
                        field_w = field_w.max(1.22 * mult);
                        hit = true;
                        content_hit = true;
                    }
                    if doc_tokens.contains(term) {
                        field_w = field_w.max(1.15 * mult);
                        hit = true;
                        content_hit = true;
                    }
                    if body_tokens.contains(term) {
                        if g.is_identifier && is_primary && g.primary.contains('_') {
                            exact_ident_match = true;
                        }
                        field_w = field_w.max(1.08 * mult);
                        hit = true;
                        content_hit = true;
                    }
                    if calls_tokens.contains(term) {
                        field_w = field_w.max(0.88 * mult);
                        hit = true;
                        content_hit = true;
                    }
                }

                if hit {
                    matched_mask[gi] = true;
                    matched_count += 1;
                    if content_hit {
                        content_matches += 1;
                    }
                    matched_idf += group_idfs[gi] * field_w;
                    if stem_hit {
                        path_matched_idf += group_idfs[gi];
                    } else if dir_hit {
                        path_matched_idf += group_idfs[gi] * 0.35;
                    }
                }
            }

            // Keep candidate if it matched lexically OR via dense semantic embeddings
            if matched_count == 0 && dense_rank == 0 {
                continue;
            }

            let fk = (rec.repo.to_lowercase(), rec.file_path.clone());
            let entry = file_union_mask
                .entry(fk)
                .or_insert_with(|| vec![false; analyzed.groups.len()]);
            for (gi, &m) in matched_mask.iter().enumerate() {
                if m {
                    entry[gi] = true;
                }
            }

            cands.push(Candidate {
                rec,
                bm25: (raw_bm25 as f64 / max_bm25).clamp(0.0, 1.0),
                bm25_rank: 0,
                dense_rank,
                dense_sim,
                matched_mask,
                weighted_cov: (matched_idf / total_idf).clamp(0.0, 1.6),
                path_cov: (path_matched_idf / total_idf).clamp(0.0, 1.0),
                phrase_cov,
                content_matches,
                matched_count,
                exact_ident_match,
                exact_symbol_name_match,
                lexical_score: 0.0,
                final_score: 0.0,
            });
        }

        if cands.is_empty() {
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }

        // Cross-file-only 1-hop call-graph bridge for distinctive callees (`symbol_exact` df <= 3)
        let mut cross_file_caller_cov: HashMap<String, (f64, String)> = HashMap::new();
        for c in &cands {
            if c.weighted_cov >= 0.30 && !c.rec.calls.is_empty() {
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
                    if c.weighted_cov > entry.0 {
                        *entry = (c.weighted_cov, c.rec.file_path.clone());
                    }
                }
            }
        }

        let query_group_count = analyzed.groups.len().max(1);

        // Compute Track 1 (BM25 + lexical coverage) score first so we can assign clean BM25 ranks for RRF.
        for c in &mut cands {
            if c.matched_count == 0 {
                c.lexical_score = 0.0;
                continue;
            }
            let fk = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
            let mut file_extra_idf = 0.0f64;
            if let Some(fmask) = file_union_mask.get(&fk) {
                for (gi, &fm) in fmask.iter().enumerate() {
                    if fm && !c.matched_mask[gi] {
                        file_extra_idf += group_idfs[gi];
                    }
                }
            }
            let distinct_ratio = c.matched_count as f64 / query_group_count as f64;
            let file_cohesion =
                (file_extra_idf / total_idf).clamp(0.0, 1.0) * distinct_ratio.sqrt();
            let exact_bonus = if c.exact_ident_match {
                0.55
            } else if c.exact_symbol_name_match && query_group_count <= 4 {
                0.22
            } else {
                0.0
            };
            let call_bridge = cross_file_caller_cov
                .get(&c.rec.symbol.to_lowercase())
                .filter(|(_, caller_path)| caller_path != &c.rec.file_path)
                .map(|(cov, _)| (*cov * 0.24).min(0.20))
                .unwrap_or(0.0);
            let const_bonus =
                if analyzed.wants_const && c.rec.kind == "const" && c.content_matches >= 1 {
                    0.22
                } else {
                    0.0
                };
            let span_lines = c.rec.line_end.saturating_sub(c.rec.line_start) + 1;
            let span_norm = if span_lines > 140 && !c.exact_ident_match {
                1.0 / (1.0 + 0.55 * ((span_lines - 140) as f64 / 140.0))
            } else {
                1.0
            };

            let mut lex = 0.54 * c.weighted_cov * span_norm
                + 0.18 * distinct_ratio
                + 0.10 * file_cohesion
                + 0.20 * c.path_cov
                + 0.18 * c.phrase_cov
                + 0.08 * c.bm25
                + call_bridge
                + exact_bonus
                + const_bonus;

            if query_group_count >= 3
                && span_lines <= 4
                && c.content_matches <= 1
                && !c.exact_ident_match
                && matches!(c.rec.kind.as_str(), "fn" | "method")
            {
                lex *= 0.72;
            }
            if query_group_count >= 4
                && span_lines <= 2
                && !analyzed.wants_const
                && !c.exact_ident_match
                && matches!(c.rec.kind.as_str(), "const" | "field" | "property")
            {
                lex *= 0.74;
            }
            if query_group_count >= 4
                && c.matched_count == 1
                && !c.exact_ident_match
                && !c.exact_symbol_name_match
                && call_bridge < 0.05
            {
                lex *= 0.42;
            }
            let path_lower = c.rec.file_path.to_ascii_lowercase();
            if path_lower.starts_with("scripts/")
                || path_lower.starts_with("examples/")
                || path_lower.starts_with("benchmarks/")
            {
                lex *= 0.72;
            }
            c.lexical_score = lex;
        }

        // Assign BM25 ranks (1..=N) strictly over lexically-matched candidates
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

        let best_lex_cov = lex_order
            .first()
            .map(|&i| cands[i].weighted_cov)
            .unwrap_or(0.0);
        let top_dense_sim = dense_top.first().map(|(_, s)| *s).unwrap_or(0.0);
        let dense_baseline_sim = dense_top
            .get(40)
            .or_else(|| dense_top.last())
            .map(|(_, s)| *s)
            .unwrap_or(0.0);
        let dense_margin = (top_dense_sim - dense_baseline_sim).max(0.0);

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

        // Reciprocal Rank Fusion (RRF, k = 16) combining whole-word BM25 + multilingual Dense
        // embeddings. `lex_quality` requires BOTH IDF coverage and query-term fraction
        // (`best_distinct_ratio`) so a non-English query containing 1-2 English technical
        // loanwords (e.g. "SQLite", "LoRA", "URL") never lets BM25 drown out multilingual
        // embeddings, while full-match English queries keep strong lexical precision.
        const RRF_K: f64 = 16.0;
        let max_lex_score = lex_order
            .first()
            .map(|&i| cands[i].lexical_score)
            .unwrap_or(1.0)
            .max(1e-6);
        let best_distinct_ratio = lex_order
            .first()
            .map(|&i| cands[i].matched_count as f64 / query_group_count as f64)
            .unwrap_or(0.0);
        let term_factor =
            (0.45 + 0.55 * (best_distinct_ratio / 0.40).clamp(0.0, 1.0)).clamp(0.45, 1.0);
        let lex_quality = ((best_lex_cov / 0.65).clamp(0.0, 1.0) * term_factor).clamp(0.0, 1.0);
        let w_bm25 = if dense_active {
            0.35 + 1.25 * lex_quality
        } else {
            1.0
        };
        let w_dense = if dense_active {
            1.20 - 0.15 * lex_quality
        } else {
            0.0
        };
        let rrf_norm = (w_bm25 + w_dense) / (RRF_K + 1.0);

        for (ci, c) in cands.iter_mut().enumerate() {
            let span_lines = c.rec.line_end.saturating_sub(c.rec.line_start) + 1;
            let mut score = if dense_active {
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
                // Normalize RRF into ~[0.0, 1.0] + symmetric lexical/dense margin tie-breakers
                let mut fused = (rrf_bm25 + rrf_dense) / rrf_norm.max(1e-6);
                if c.lexical_score > 0.0 {
                    let lex_rel = (c.lexical_score / max_lex_score).clamp(0.0, 1.0);
                    fused += 0.28 * lex_rel * lex_quality;
                }
                if c.exact_ident_match {
                    fused += 0.35;
                } else if c.exact_symbol_name_match && query_group_count <= 4 {
                    fused += 0.18;
                }
                if analyzed.wants_const
                    && c.rec.kind == "const"
                    && (c.content_matches >= 1 || c.dense_rank <= 15)
                {
                    fused += 0.14;
                }
                if c.dense_sim > 0.0 {
                    fused += ((c.dense_sim - dense_baseline_sim).max(0.0) as f64 * 1.1).min(0.16);
                }
                fused
            } else {
                c.lexical_score
            };

            // P1-5: On behavioral questions ("how", "when", "what happens", "como", "quando",
            // "o que acontece"), strongly prefer functions/methods over passive field-only types
            // and short constants/fields even when their name appears in the question.
            if analyzed.wants_behavior && !analyzed.wants_const {
                if matches!(c.rec.kind.as_str(), "fn" | "method") {
                    score *= 1.18;
                } else if is_container_kind(&c.rec.kind) && !container_has_child_fn.contains(&ci) {
                    score *= 0.60;
                } else if !c.exact_ident_match
                    && matches!(c.rec.kind.as_str(), "const" | "field" | "property" | "type")
                {
                    score *= if span_lines <= 3 { 0.62 } else { 0.78 };
                }
            } else if !analyzed.wants_const
                && !c.exact_ident_match
                && query_group_count >= 4
                && span_lines <= 2
                && matches!(c.rec.kind.as_str(), "const" | "field" | "property")
            {
                score *= 0.60;
            }

            // Never let markdown docs outrank source code when not explicitly requested
            if !analyzed.wants_docs && c.rec.kind == "doc" {
                score *= 0.25;
            }

            c.final_score = score;
        }

        // P0-2: Prefer a specific child method/fn/const over its enclosing container type
        // (`class`/`struct`/`actor`/`enum`/`extension`) on multi-term queries.
        if query_group_count >= 2 {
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
                    if parent_span < 32
                        && (child.rec.symbol == "init"
                            || child.rec.qualified_name.ends_with(".init")
                            || (child.rec.kind == "const" && !analyzed.wants_const))
                    {
                        continue;
                    }
                    if child.content_matches >= 1
                        || child.matched_count >= 2
                        || (child.dense_rank > 0 && child.dense_rank <= 30)
                    {
                        let effective = child.final_score
                            + if child.rec.kind == "const" && analyzed.wants_const {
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
        let best_file_matches = file_union_mask
            .get(&(best.rec.repo.to_lowercase(), best.rec.file_path.clone()))
            .map(|m| m.iter().filter(|&&x| x).count())
            .unwrap_or(best.matched_count);
        let lex_ok = if query_group_count >= 3 {
            best_file_matches >= 2
                || best.exact_ident_match
                || best.exact_symbol_name_match
                || best.weighted_cov >= 0.28
        } else {
            best.matched_count > 0
                && (best.exact_ident_match
                    || best.exact_symbol_name_match
                    || best.weighted_cov >= 0.22)
        };
        let raw_word_count = query.split_whitespace().count();
        let is_identifier_only_query = !analyzed.groups.is_empty()
            && (raw_word_count <= 2 || analyzed.groups.len() <= 2)
            && analyzed.groups.iter().all(|g| g.is_identifier)
            && !analyzed.wants_behavior;
        let dense_ok = dense_active
            && !is_identifier_only_query
            && top_dense_sim >= 0.790
            && (dense_top.len() < 2 || dense_margin >= 0.014);

        if !lex_ok && !dense_ok {
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }

        // File + cross-language diversity selection:
        // Keep the top symbol per file in `unique_file_cands`, and also keep strong non-overlapping
        // secondary symbols from the same file in `same_file_secondaries` (P0-1: allow >1 symbol
        // per file when both are genuinely relevant, e.g. `DEFAULT_TTL_SECONDS` + `ResponseCache::put`).
        let mut unique_file_cands: Vec<Candidate> = Vec::new();
        let mut overflow: Vec<Candidate> = Vec::new();
        let mut file_first_span: HashMap<(String, String), (usize, usize, f64)> = HashMap::new();
        let max_final = best.final_score.max(1e-6);

        for c in cands {
            if !unique_file_cands.is_empty()
                && c.final_score < max_final * 0.28
                && !c.exact_ident_match
            {
                continue;
            }
            let fk = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
            if let Some(&(s1, e1, best_sc)) = file_first_span.get(&fk) {
                let overlaps = c.rec.line_start <= e1 && c.rec.line_end >= s1;
                if !overlaps && c.final_score >= best_sc * 0.80 {
                    overflow.push(c);
                }
            } else {
                file_first_span.insert(fk, (c.rec.line_start, c.rec.line_end, c.final_score));
                unique_file_cands.push(c);
            }
        }

        // P0-3b: If hit #1 or #2 directly calls a distinctive cross-file symbol (`df <= 3`, e.g.
        // `PairingInvitation` calling `HostAddress`) that is already in `unique_file_cands[3..12]`
        // and covers complementary rare query terms, promote that callee into slot #3 so BOTH
        // caller and decisive callee appear in the top 3 WITH snippets!
        let mut promoted_callee = false;
        if unique_file_cands.len() > 3 && query_group_count >= 3 {
            let mut top_callees: Vec<(String, String, Vec<bool>, bool, bool)> = Vec::new();
            for (rank, top_c) in unique_file_cands.iter().take(3).enumerate() {
                let span = top_c.rec.line_end.saturating_sub(top_c.rec.line_start) + 1;
                let is_thin_wrapper = span <= 18;
                if rank == 2 && !is_thin_wrapper {
                    continue;
                }
                for callee in &top_c.rec.calls {
                    let k = callee.to_lowercase();
                    if k.len() < 5 {
                        continue;
                    }
                    let sym_df = searcher
                        .doc_freq(&Term::from_field_text(fields.symbol_exact, &k))
                        .unwrap_or(0);
                    if sym_df > 0 && sym_df <= 3 {
                        top_callees.push((
                            k,
                            top_c.rec.file_path.clone(),
                            top_c.matched_mask.clone(),
                            rank == 2 && is_thin_wrapper,
                            is_thin_wrapper,
                        ));
                    }
                }
            }
            if !top_callees.is_empty() {
                let rank3_score = unique_file_cands[2].final_score;
                let matches_callee = |cand_sym: &str, callee_k: &str| {
                    cand_sym == callee_k
                        || cand_sym
                            .strip_suffix(".init")
                            .is_some_and(|base| base == callee_k)
                };
                let already_in_top3 = |callee_k: &str| {
                    unique_file_cands[..3]
                        .iter()
                        .any(|c| matches_callee(&c.rec.symbol.to_lowercase(), callee_k))
                };
                if let Some((callee_idx, caller_at_slot2)) = unique_file_cands
                    .iter()
                    .enumerate()
                    .skip(3)
                    .take(10)
                    .find_map(|(i, cand)| {
                        let cand_sym = cand.rec.symbol.to_lowercase();
                        if cand.final_score < rank3_score * 0.65 {
                            return None;
                        }
                        top_callees.iter().find_map(
                            |(callee_k, caller_path, caller_mask, at_slot2, is_thin_wrapper)| {
                                if !already_in_top3(callee_k)
                                    && matches_callee(&cand_sym, callee_k)
                                    && caller_path != &cand.rec.file_path
                                    && (*is_thin_wrapper
                                        || cand.matched_mask.iter().enumerate().any(|(gi, &m)| {
                                            m && !caller_mask.get(gi).copied().unwrap_or(false)
                                        }))
                                {
                                    Some((i, *at_slot2))
                                } else {
                                    None
                                }
                            },
                        )
                    })
                {
                    // Never evict the caller itself out of top-3: if the caller was at slot #2,
                    // replace slot #1 (moving the displaced non-caller to slot #3) so BOTH caller
                    // and decisive callee stay in top-3 with snippets!
                    if caller_at_slot2 {
                        let promoted = unique_file_cands.remove(callee_idx);
                        let displaced = unique_file_cands.remove(1);
                        unique_file_cands.insert(1, promoted);
                        unique_file_cands.insert(3, displaced);
                    } else {
                        let promoted = unique_file_cands.remove(callee_idx);
                        unique_file_cands.insert(2, promoted);
                    }
                    promoted_callee = true;
                }
            }
        }

        // Promote the strongest alternate-language code hit into slot 3 if top 3 are mono-language
        // and no decisive callee was already promoted into slot 3.
        if !promoted_callee && unique_file_cands.len() > 3 && query_group_count >= 4 {
            let first_lang = unique_file_cands[0].rec.lang.clone();
            let top3_mono = unique_file_cands[..3]
                .iter()
                .all(|c| c.rec.lang == first_lang && c.rec.kind != "doc");
            if top3_mono {
                let rank3_score = unique_file_cands[2].final_score;
                if let Some(alt_idx) = unique_file_cands
                    .iter()
                    .enumerate()
                    .skip(3)
                    .find(|(_, c)| {
                        c.rec.lang != first_lang
                            && c.rec.kind != "doc"
                            && c.final_score >= max_final * 0.55
                            && c.final_score >= rank3_score * 0.90
                    })
                    .map(|(i, _)| i)
                {
                    let promoted = unique_file_cands.remove(alt_idx);
                    unique_file_cands.insert(2, promoted);
                }
            }
        }

        let mut selected: Vec<Candidate> = unique_file_cands.into_iter().take(limit).collect();
        // P0-1: Allow a second non-overlapping symbol from the #1 file into Top-3 when both are
        // genuinely relevant (preferring direct same-file call links to #1, or a strong score
        // >= 0.96 * rank3, or requested const/exact match). Only promote for #1 so slot #2 never
        // steals slot #3 from a third relevant file.
        let mut per_file_extra: HashMap<(String, String), usize> = HashMap::new();
        let mut promoted_same_file_top3 = false;
        if !promoted_callee && selected.len() >= 3 {
            let top0_fk = (
                selected[0].rec.repo.to_lowercase(),
                selected[0].rec.file_path.clone(),
            );
            let top0_sym = selected[0].rec.symbol.to_lowercase();
            let top0_calls = selected[0].rec.calls.clone();
            let rank3_score = selected[2].final_score;

            // Prefer direct same-file call-linked sibling of #1 first, then strong same-file fn/const
            let promo_idx = overflow
                .iter()
                .enumerate()
                .find(|(_, c)| {
                    c.rec.repo.to_lowercase() == top0_fk.0
                        && c.rec.file_path == top0_fk.1
                        && c.final_score >= rank3_score * 0.82
                        && (top0_calls
                            .iter()
                            .any(|x| x.eq_ignore_ascii_case(&c.rec.symbol))
                            || c.rec
                                .calls
                                .iter()
                                .any(|x| x.eq_ignore_ascii_case(&top0_sym)))
                })
                .or_else(|| {
                    overflow.iter().enumerate().find(|(_, c)| {
                        c.rec.repo.to_lowercase() == top0_fk.0
                            && c.rec.file_path == top0_fk.1
                            && ((c.final_score >= rank3_score * 0.96
                                && matches!(c.rec.kind.as_str(), "fn" | "method"))
                                || (c.final_score >= rank3_score * 0.95
                                    && (c.rec.kind == "const" && analyzed.wants_const
                                        || c.exact_symbol_name_match)))
                    })
                })
                .map(|(i, _)| i);

            if let Some(idx) = promo_idx {
                let promo = overflow.remove(idx);
                *per_file_extra.entry(top0_fk).or_default() += 1;
                promoted_same_file_top3 = true;
                selected.insert(2, promo);
                selected.truncate(limit);
            }
        }
        let _ = promoted_same_file_top3;
        for c in overflow {
            let fk = (c.rec.repo.to_lowercase(), c.rec.file_path.clone());
            let cnt = per_file_extra.entry(fk).or_default();
            if *cnt >= 1 {
                continue;
            }
            if selected.len() < limit && (c.final_score >= max_final * 0.45 || c.exact_ident_match)
            {
                *cnt += 1;
                selected.push(c);
            }
        }

        if selected.is_empty() {
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }

        // Gather IDF-squared grouped query terms for whole-word sliding-window snippet centering
        // (one group per query concept so variants never double-count and rare terms dominate).
        let snippet_groups: Vec<(Vec<String>, f64)> = analyzed
            .groups
            .iter()
            .enumerate()
            .map(|(gi, g)| {
                let mut terms = vec![g.primary.clone()];
                for v in &g.variants {
                    if !terms.contains(v) {
                        terms.push(v.clone());
                    }
                }
                let idf = group_idfs[gi];
                (terms, idf * idf)
            })
            .collect();

        let mut hits = Vec::with_capacity(selected.len());
        let embedder_ref = self.embedder.as_ref();
        for (rank, c) in selected.into_iter().enumerate() {
            let norm_score = (c.final_score / (c.final_score + 0.55)).clamp(0.05, 0.99);

            // P1-4: Rank #1 gets up to 42 lines (so functions <= ~40 lines appear 100% complete
            // without middle skips!), while ranks #2 and #3 tighten to keep total tokens compact.
            let (max_lines, max_chars) = match rank {
                0 => (RANK1_SNIPPET_LINES, RANK1_SNIPPET_CHARS),
                1 => (RANK2_SNIPPET_LINES, RANK2_SNIPPET_CHARS),
                _ => (RANK3_SNIPPET_LINES, RANK3_SNIPPET_CHARS),
            };

            let (snippet, callers, related_tests, signature, doc) = if rank < snippet_top_k {
                let (callers, related_tests) = query_symbol_neighbors(&searcher, fields, &c.rec);
                let sym_name_tokens = token_set_for_text(&c.rec.qualified_name);
                let snip = guard
                    .repos
                    .get(&c.rec.repo.to_lowercase())
                    .and_then(|meta| {
                        read_masked_snippet(
                            Path::new(&meta.root),
                            &c.rec.file_path,
                            c.rec.line_start,
                            c.rec.line_end,
                            &snippet_groups,
                            &sym_name_tokens,
                            max_lines,
                            max_chars,
                            query_vec.as_deref(),
                            if embedder_ref.is_enabled() {
                                Some(embedder_ref)
                            } else {
                                None
                            },
                        )
                    });
                let (sig, doc) = if snip.is_some() {
                    (String::new(), String::new())
                } else {
                    (c.rec.signature, c.rec.doc)
                };
                (snip, callers, related_tests, sig, doc)
            } else {
                (None, Vec::new(), Vec::new(), String::new(), String::new())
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
                is_test: c.rec.is_test,
                callers,
                related_tests,
                score: norm_score,
                snippet,
            });
        }

        Ok(CodeSearchOutcome {
            hits,
            warnings,
            low_confidence: false,
            notice: None,
        })
    }

    /// Resolve definitions, callers, callees, and related tests for a symbol in < 2 ms
    /// directly from mmap Tantivy inverted indexes (zero symbols held in RAM).
    pub fn graph(&self, symbol: &str, repo: Option<&str>) -> Result<CodeGraphResult> {
        let _ = self.refresh_stale_repos(repo, Duration::from_millis(AUTO_REFRESH_BUDGET_MS));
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
            .map(str::to_lowercase);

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
    query_vec: Option<&[f32]>,
    embedder: Option<&dyn embedder::SemanticEmbedder>,
) -> Option<String> {
    let full_path = repo_root.join(rel_path);
    let bytes = fs::read(&full_path).ok()?;
    let content = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = content.lines().collect();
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
    // For tiny 1–4 line declarations (e.g. `const`, `static let`), include up to 2 leading
    // doc/comment or sibling constant lines and up to 5 trailing lines (showing sibling constants).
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
        end0 = (end0 + 5).min(lines.len().saturating_sub(1));
    }

    let span_len = end0 - start0 + 1;
    let mut selected_lines: Vec<usize> = Vec::new();
    if span_len <= max_lines {
        selected_lines.extend(start0..=end0);
    } else {
        // Locate the true end of the function signature (`{` or `:` for Python) up to 10 lines
        // down so parameter declarations are never mistaken for the answering body lines, while
        // still keeping the rendered header compact (<= 3 lines).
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
        let head_end = sig_end.min(start0 + 2);
        selected_lines.extend(start0..=head_end);

        let remaining = max_lines.saturating_sub(selected_lines.len());
        if remaining > 0 && sig_end < end0 {
            let body_start = sig_end + 1;
            let body_len = end0 - body_start + 1;
            // Pre-compute effective per-group weight (discount terms already in the symbol name
            // so novel decision terms like `idle`, `busy`, `div_ceil`, `budget` anchor the window).
            let eff_groups: Vec<(&[String], f64)> = snippet_groups
                .iter()
                .map(|(terms, w)| {
                    let in_sym = terms.iter().any(|t| sym_name_tokens.contains(t));
                    (terms.as_slice(), if in_sym { *w * 0.30 } else { *w })
                })
                .collect();

            // Pre-tokenize each body line into whole words (splitting camelCase & snake_case,
            // including comments and string literals — never substring matching!).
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
                    // Prefer decision / computation / control-flow / explanatory comment lines over
                    // passive struct-literal field initializers or SQL column/upsert lists.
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

            // Hybrid lexical + multilingual semantic sliding window for functions larger than
            // `max_lines`: lexical IDF² + decision-line density combined with multilingual cosine
            // similarity over candidate windows so Portuguese or conceptual queries center on the
            // exact answering lines even with 0 lexical overlap!
            let win_size = remaining.min(28).min(body_len);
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

            let max_w0 = body_len.saturating_sub(win_size);
            let mut lex_win_scores: Vec<f64> = Vec::with_capacity(max_w0 + 1);
            let mut max_lex_win = 0.0f64;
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
                let decision_density: f64 =
                    line_scores[w0..w0 + win_size].iter().sum::<f64>() * 0.55;
                let total = distinct_score + decision_density;
                if total > max_lex_win {
                    max_lex_win = total;
                }
                lex_win_scores.push(total);
            }

            // Semantic window scoring (batched in one ONNX call over <= 10 strided windows)
            let mut sem_chosen: Option<usize> = None;
            if let (Some(qv), Some(emb)) = (query_vec, embedder) {
                if max_w0 > 0 {
                    let stride = (win_size / 2).max(5);
                    let mut cand_starts: Vec<usize> = Vec::new();
                    let mut s = 0usize;
                    while s < max_w0 && cand_starts.len() < 9 {
                        cand_starts.push(s);
                        s += stride;
                    }
                    if cand_starts.last().copied() != Some(max_w0) {
                        cand_starts.push(max_w0);
                    }
                    let passages: Vec<String> = cand_starts
                        .iter()
                        .map(|&w0| {
                            let abs0 = body_start + w0;
                            let abs1 = (abs0 + win_size - 1).min(end0);
                            lines[abs0..=abs1].join("\n")
                        })
                        .collect();
                    if let Ok(vecs) = emb.embed_passages(&passages) {
                        if vecs.len() == cand_starts.len() {
                            let sims: Vec<f64> = vecs
                                .iter()
                                .map(|v| embedder::dot_product(qv, v) as f64)
                                .collect();
                            let min_s = sims.iter().copied().fold(f64::INFINITY, f64::min);
                            let max_s = sims.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let span_s = max_s - min_s;
                            // Only let semantic contrast outweigh strong lexical evidence when
                            // the embedding model actually separates the windows (avoid amplifying
                            // tiny cosine jitter into a 0..1 score).
                            let sem_conf = (span_s / 0.035).clamp(0.0, 1.0);
                            let safe_span = span_s.max(1e-6);

                            let mut best_hybrid = -1.0f64;
                            let mut best_w = 0usize;
                            for (&w0, &sim) in cand_starts.iter().zip(sims.iter()) {
                                let sem_norm = (sim - min_s) / safe_span;
                                let lex_norm = if max_lex_win > 0.0 {
                                    lex_win_scores[w0] / max_lex_win
                                } else {
                                    0.0
                                };
                                let hybrid = if max_lex_win > 0.0 {
                                    let w_sem = 0.45 * sem_conf;
                                    (1.0 - w_sem) * lex_norm + w_sem * sem_norm
                                } else {
                                    sem_norm
                                };
                                if hybrid > best_hybrid {
                                    best_hybrid = hybrid;
                                    best_w = w0;
                                }
                            }
                            if max_lex_win <= 0.0 || sem_conf >= 0.30 {
                                sem_chosen = Some(best_w);
                            }
                        }
                    }
                }
            }

            let chosen_start = if let Some(sw) = sem_chosen {
                sw
            } else {
                for (w0, &total) in lex_win_scores.iter().enumerate() {
                    if total > best_win_score {
                        best_win_score = total;
                        best_win_start = w0;
                    }
                }
                if best_win_score > 0.0 {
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
                }
            };
            let abs_start = body_start + chosen_start;
            let abs_end = (abs_start + win_size - 1).min(end0);
            selected_lines.extend(abs_start..=abs_end);
        }
    }

    let mut out = String::new();
    let mut prev_idx: Option<usize> = None;
    for idx in selected_lines {
        if let Some(prev) = prev_idx {
            if idx > prev + 1 {
                out.push_str("  ...\n");
            }
        }
        let line_text = lines[idx];
        let trimmed_line = if line_text.chars().count() > 140 {
            let mut cut: String = line_text.chars().take(139).collect();
            cut.push('…');
            cut
        } else {
            line_text.to_owned()
        };
        let formatted = format!("{}: {}\n", idx + 1, trimmed_line);
        if out.len() + formatted.len() > max_chars && !out.is_empty() {
            out.push_str("  ...\n");
            break;
        }
        out.push_str(&formatted);
        prev_idx = Some(idx);
    }
    let (redacted, _) = crate::ops_memory::redact_secrets(&out);
    Some(redacted.trim_end().to_owned())
}

fn collect_repo_warnings(repos: &HashMap<String, RepoMeta>, repo: Option<&str>) -> Vec<String> {
    let mut warnings = Vec::new();
    if let Some(wanted) = repo.map(str::trim).filter(|s| !s.is_empty()) {
        let key = wanted.to_lowercase();
        let Some(meta) = repos.get(&key) else {
            warnings.push(format!(
                "repo '{wanted}' não indexado (rode memento code index <caminho>)"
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
                    "índice desatualizado: {} (HEAD {} -> {}, rode memento code index)",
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
            let word = if count == 1 { "arquivo" } else { "arquivos" };
            format!("{count} {word} .{ext}")
        })
        .collect();
    Some(format!("não indexado: {}", parts.join(", ")))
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
    mut prev_fingerprints: HashMap<String, String>,
    prev_symbol_counts: HashMap<String, usize>,
) -> ScannedRepo {
    let git_head = read_git_head_fast(&root).or_else(|| read_git_head_cmd(&root));
    let mut next_fingerprints = HashMap::new();
    let mut pending = Vec::new();
    let mut unindexed_ext_counts: HashMap<String, usize> = HashMap::new();
    let mut files_scanned = 0usize;
    let mut files_unchanged = 0usize;

    for entry in walkdir::WalkDir::new(&root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            let Some(name) = e.file_name().to_str() else {
                return true;
            };
            if name.starts_with('.') || SKIP_DIRS.contains(&name) || name.ends_with(".egg-info") {
                return false;
            }
            if e.file_type().is_dir() && e.path().join("pyvenv.cfg").is_file() {
                return false;
            }
            true
        })
    {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let Some(lang) = CodeLang::from_path(path) else {
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let lower = ext.to_ascii_lowercase();
                if !lower.is_empty() && KNOWN_UNINDEXED_SOURCE_EXTS.contains(&lower.as_str()) {
                    *unindexed_ext_counts.entry(lower).or_default() += 1;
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
        let Ok(rel_path) = path.strip_prefix(&root) else {
            continue;
        };
        let rel = rel_path
            .components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/");
        files_scanned += 1;
        let stamp = file_fingerprint(&meta);
        if prev_fingerprints.remove(&rel).as_deref() == Some(stamp.as_str()) {
            files_unchanged += 1;
            next_fingerprints.insert(rel, stamp);
            continue;
        }
        pending.push(PendingFile {
            abs: path.to_path_buf(),
            rel,
            lang,
            stamp,
        });
    }

    let deleted_files: Vec<String> = prev_fingerprints.into_keys().collect();

    ScannedRepo {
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
    }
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
        callers.into_iter().take(4).collect(),
        tests.into_iter().take(4).collect(),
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

fn to_records(
    repo: &str,
    rel_path: &str,
    lang: CodeLang,
    syms: Vec<parser::ExtractedSymbol>,
) -> Vec<(CodeSymbolRecord, String)> {
    syms.into_iter()
        .map(|s| {
            let body_tokens = extract_unique_body_tokens(&s.body, 3_600);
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
        doc.add_text(f.body_text, split_identifier_words(full_body));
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
            if s.len() >= 7 {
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
}

fn is_container_kind(kind: &str) -> bool {
    matches!(
        kind,
        "class" | "struct" | "actor" | "enum" | "trait" | "protocol" | "extension" | "interface"
    )
}

fn looks_like_identifier(raw: &str) -> bool {
    if raw.contains('_') || raw.contains("::") {
        return true;
    }
    let has_upper = raw.chars().any(|c| c.is_uppercase());
    let has_lower = raw.chars().any(|c| c.is_lowercase());
    // PascalCase / camelCase (internal uppercase after lowercase, or capitalized multi-part name)
    let has_camel = raw
        .chars()
        .zip(raw.chars().skip(1))
        .any(|(a, b)| a.is_lowercase() && b.is_uppercase());
    if has_camel {
        return true;
    }
    // Single PascalCase word (e.g. `HostAddress`, `SecretVault`)
    has_upper && has_lower && raw.chars().next().is_some_and(|c| c.is_uppercase())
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

    let asks_type = lowered_raw.iter().any(|w| {
        matches!(
            w.as_str(),
            "struct" | "schema" | "fields" | "columns" | "campos" | "colunas" | "tabela" | "table"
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
    let wants_behavior = !asks_type
        && !asks_quantity_or_duration
        && lowered_raw.iter().any(|w| {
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
    let explicit_const_word = lowered_raw.iter().any(|w| {
        matches!(
            w.as_str(),
            "const" | "constant" | "constante" | "constantes" | "ttl"
        )
    });
    let wants_const = kind.is_some_and(|k| k.eq_ignore_ascii_case("const"))
        || explicit_const_word
        || (!wants_behavior
            && (asks_quantity_or_duration
                || lowered_raw.iter().any(|w| {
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
                })));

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

    AnalyzedQuery {
        groups,
        wants_docs,
        wants_const,
        wants_behavior,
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
                .any(|w| w.contains("não indexado: 40 arquivos .zig")),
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

        let junk = store.search_rich(
            "quantum banana giraffe xylophone",
            Some("demo"),
            None,
            false,
            &[],
            5,
            3,
        )?;
        assert!(
            junk.hits.is_empty(),
            "low-confidence query must not pad junk"
        );
        assert!(junk.low_confidence);
        assert_eq!(junk.notice.as_deref(), Some("nada confiável encontrado"));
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

        let store = CodeStore::open_or_create(store_dir.path())?;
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

        let store = CodeStore::open_or_create(store_dir.path())?;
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
            out.warnings.is_empty(),
            "must NOT warn on .f32, .icns, or .jinja, got {:?}",
            out.warnings
        );
        assert!(out.hits.is_empty());
        assert_eq!(out.notice.as_deref(), Some("nada confiável encontrado"));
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
        let store = CodeStore::open_or_create(store_dir.path())?;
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
}
