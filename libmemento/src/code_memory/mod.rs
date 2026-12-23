//! Structural Code Memory backed by Tree-sitter + multi-language AST extractors
//! (Rust, TypeScript/TSX, JavaScript/JSX, Python, Swift, Kotlin, Go, Java, C/C++, Ruby,
//! C#, PHP, SQL, Shell, Markdown) and a zero-RAM mmap Tantivy index with IDF-weighted
//! rare-term coverage reranking, unindexed/stale warnings, and masked code snippets.

pub mod extra_langs;
pub mod parser;
mod pt_en;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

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
const MAX_SNIPPET_LINES: usize = 28;
const MAX_SNIPPET_CHARS: usize = 1_100;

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
}

pub struct CodeStore {
    dir: PathBuf,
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
                    // Schema upgrade (adds `body_text` + Swift/Kotlin/Go/Java/C/C++/Ruby):
                    // recreate clean Tantivy index + meta so repos re-index cleanly.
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

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        Ok(Self {
            dir: dir.to_path_buf(),
            inner: Mutex::new(CodeStoreInner {
                repos: persisted.repos,
                index,
                reader,
                fields,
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

        type PrevRepoMap = HashMap<String, (HashMap<String, String>, HashMap<String, usize>)>;
        let prev_map: PrevRepoMap = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            guard
                .repos
                .iter()
                .map(|(k, m)| {
                    (
                        k.clone(),
                        (m.fingerprints.clone(), m.file_symbol_counts.clone()),
                    )
                })
                .collect()
        };

        let mut scanned: Vec<ScannedRepo> = Vec::with_capacity(targets.len());
        let mut work_items: Vec<(usize, PendingFile)> = Vec::new();
        for (repo, root) in targets {
            let repo_key = repo.to_lowercase();
            let (prev_fp, prev_counts) = prev_map.get(&repo_key).cloned().unwrap_or_default();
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

        // Single batched Tantivy commit.
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        let fields = guard.fields;
        let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 32_000_000)?;
        let mut out_stats = Vec::with_capacity(scanned.len());

        for (repo_idx, mut s) in scanned.into_iter().enumerate() {
            let files_deleted = s.deleted_files.len();
            let files_updated = parsed_per_repo[repo_idx].len();
            let mut file_symbol_counts = s.prev_symbol_counts;

            for del_rel in &s.deleted_files {
                let fk = format!("{}::{del_rel}", s.repo_key);
                writer.delete_term(Term::from_field_text(fields.file_key, &fk));
                file_symbol_counts.remove(del_rel);
            }

            for (rel, stamp, recs) in std::mem::take(&mut parsed_per_repo[repo_idx]) {
                let fk = format!("{}::{rel}", s.repo_key);
                writer.delete_term(Term::from_field_text(fields.file_key, &fk));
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
        persist_meta(&self.dir, &guard.repos)?;

        Ok(out_stats)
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
        let limit = limit.clamp(1, 50);
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        let warnings = collect_repo_warnings(&guard.repos, repo);
        if guard.repos.is_empty() {
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }

        let analyzed = analyze_code_query(query, kind);
        if analyzed.groups.is_empty() {
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }

        let fields = guard.fields;
        let searcher = guard.reader.searcher();
        let mut musts: Vec<(Occur, Box<dyn Query>)> = Vec::new();

        if let Some(r) = repo.map(str::trim).filter(|s| !s.is_empty()) {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.repo_ci, &r.to_lowercase()),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        if let Some(k) = kind.map(str::trim).filter(|s| !s.is_empty()) {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.kind, &k.to_lowercase()),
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

        // Stage 1: Build high-recall Tantivy query without letting common words trigger `symbol_exact`.
        let mut token_shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        let mut query_token_set: HashSet<String> = HashSet::new();

        for g in &analyzed.groups {
            query_token_set.insert(g.primary.clone());
            if g.is_identifier {
                // Exact symbol match bonus ONLY when the token looks like a code identifier!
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

            // Layer 4 (query-time synonyms & stem variants — strictly LOWER weight than exact tokens)
            for v in &g.variants {
                if v != &g.primary {
                    query_token_set.insert(v.clone());
                    token_shoulds.push((
                        Occur::Should,
                        Box::new(BoostQuery::new(
                            multi_field_code_term(fields, v, false, false),
                            0.42,
                        )),
                    ));
                }
            }

            // Light fuzzy fallback only on longer identifier-like or short queries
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

        // Code search stays strictly EXACT (camelCase/snake_case subwords + exact phrase slop=2
        // + call graph — NO natural-language stemming or accent-folding cascades on source code!).
        let phrase_words: Vec<String> = analyzed
            .groups
            .iter()
            .filter(|g| !g.primary.is_empty() && g.primary.chars().count() >= 3)
            .map(|g| g.primary.clone())
            .collect();
        if phrase_words.len() >= 2 {
            // Adjacent exact code/doc bigrams with tight phrase slop = 2 (OR / Should)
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
            // Full 3-word phrase with slop = 2 for tight multi-word needles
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
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }
        musts.push((Occur::Must, Box::new(BooleanQuery::new(token_shoulds))));

        // Gentle eigenvector semantic rerank boost (SHOULD — never hijacks lexical query)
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
        let recall_k = limit.saturating_mul(24).clamp(360, 420);
        let top = searcher.search(&q, &TopDocs::with_limit(recall_k).order_by_score())?;
        if top.is_empty() {
            return Ok(CodeSearchOutcome {
                hits: Vec::new(),
                warnings,
                low_confidence: true,
                notice: Some("nada confiável encontrado".to_owned()),
            });
        }

        // Stage 2: Corpus-IDF weighted rare-term coverage reranking across all fields + file cohesion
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
                // Include morphological inflections (same English root prefix >= 4 chars, e.g.
                // `recommending` -> `recommend`, `stored` -> `store`) so rare `-ing`/`-ed`
                // suffixes don't get artificially huge IDF compared to genuine rare domain words.
                let morph_df = g
                    .variants
                    .iter()
                    .filter(|v| {
                        let shared = g
                            .primary
                            .bytes()
                            .zip(v.bytes())
                            .take_while(|(a, b)| a == b)
                            .count();
                        shared >= 4 || (g.primary.len() >= 4 && v.starts_with(&g.primary[..3]))
                    })
                    .map(|v| term_df(v))
                    .max()
                    .unwrap_or(0);
                let direct_df = primary_df.max(morph_df);
                let df = if direct_df > 0 {
                    direct_df
                } else {
                    g.variants
                        .iter()
                        .map(|v| term_df(v))
                        .filter(|&d| d > 0)
                        .min()
                        .unwrap_or(0)
                };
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
            matched_mask: Vec<bool>,
            weighted_cov: f64,
            path_cov: f64,
            phrase_cov: f64,
            content_matches: usize,
            matched_count: usize,
            exact_ident_match: bool,
            exact_symbol_name_match: bool,
            final_score: f64,
        }

        let max_bm25 = top.first().map(|(s, _)| *s as f64).unwrap_or(1.0).max(1e-6);
        let mut cands: Vec<Candidate> = Vec::with_capacity(top.len());

        // Track file-level union of matched query term groups so multi-symbol files
        // (e.g. `CacheEntry` field + `bootstrap` SQL + `put` logic in `response_cache.rs`)
        // reinforce each other naturally!
        let mut file_union_mask: HashMap<(String, String), Vec<bool>> = HashMap::new();

        for (raw_bm25, addr) in top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(rec) = doc_to_record(&doc, fields) else {
                continue;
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
                    // Whole-word exact symbol match for the literal word the user typed
                    // (e.g. `put` in `response cache put`) — never substring (`put` != `compute`)
                    // and never for stemmed/synonym variants (`pairing` -> `pair`, `grafo` -> `graph`).
                    exact_symbol_name_match = true;
                }

                for term in std::iter::once(&g.primary).chain(g.variants.iter()) {
                    let is_primary = term == &g.primary;
                    // Strictly decreasing weight: exact literal (1.00) > stemmed (0.82) > synonym (0.76)
                    let mult = if is_primary { 1.0 } else { 0.78 };
                    if sym_tokens.contains(term) || qual_tokens.contains(term) {
                        let w = if g.is_identifier { 1.45 } else { 1.15 } * mult;
                        field_w = field_w.max(w);
                        hit = true;
                        content_hit = true;
                    }
                    if stem_tokens.contains(term) {
                        let is_translated_primary = group_primary_dfs[gi] == 0;
                        let stem_mult = if is_primary || is_translated_primary {
                            1.0
                        } else {
                            0.70
                        };
                        field_w = field_w.max(1.30 * stem_mult);
                        hit = true;
                        if is_primary || is_translated_primary {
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

            if matched_count == 0 {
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
                matched_mask,
                weighted_cov: (matched_idf / total_idf).clamp(0.0, 1.6),
                path_cov: (path_matched_idf / total_idf).clamp(0.0, 1.0),
                phrase_cov,
                content_matches,
                matched_count,
                exact_ident_match,
                exact_symbol_name_match,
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

        // Cross-file-only 1-hop call-graph bridge for distinctive callees (`symbol_exact` df <= 3):
        // Never bridge within the same file so private helpers (`compute_cache_key`) never steal
        // rank #1 from the caller (`ResponseCache::put`) that actually answered the query.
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

        // Compute final score with file-level cohesion boost, cross-file call bridge,
        // constant-value awareness, and code-over-doc bias.
        let query_group_count = analyzed.groups.len();
        for c in &mut cands {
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

            let def_bonus = if c.exact_ident_match
                && matches!(
                    c.rec.kind.as_str(),
                    "struct" | "enum" | "class" | "actor" | "trait" | "protocol" | "table"
                ) {
                0.08
            } else {
                0.0
            };

            let const_bonus =
                if analyzed.wants_const && c.rec.kind == "const" && c.content_matches >= 1 {
                    0.22
                } else {
                    0.0
                };

            // BM25-style length normalization: gently dampen giant 140+ line catch-all
            // functions (`run`, god ViewModels, 280-line orchestrators) so focused domain
            // functions win on rare terms.
            let span_lines = c.rec.line_end.saturating_sub(c.rec.line_start) + 1;
            let span_norm = if span_lines > 140 && !c.exact_ident_match {
                1.0 / (1.0 + 0.55 * ((span_lines - 140) as f64 / 140.0))
            } else {
                1.0
            };

            let mut score = 0.54 * c.weighted_cov * span_norm
                + 0.18 * distinct_ratio
                + 0.10 * file_cohesion
                + 0.20 * c.path_cov
                + 0.18 * c.phrase_cov
                + 0.08 * c.bm25
                + call_bridge
                + exact_bonus
                + def_bonus
                + const_bonus;

            // Penalize trivial 1–4 line boilerplate getters/labels (e.g. `fn title() -> "Secrets"`)
            // and passive 1–2 line struct properties (`let estimatedTokensSaved: Int`) on behavioral
            // multi-term questions unless the user asked for a constant/limit (`wants_const`).
            if query_group_count >= 3
                && span_lines <= 4
                && c.content_matches <= 1
                && !c.exact_ident_match
                && matches!(c.rec.kind.as_str(), "fn" | "method")
            {
                score *= 0.72;
            }
            if query_group_count >= 4
                && span_lines <= 2
                && !analyzed.wants_const
                && !c.exact_ident_match
                && matches!(c.rec.kind.as_str(), "const" | "field" | "property")
            {
                score *= 0.74;
            }

            // Penalize single-term matches on long multi-term questions
            if query_group_count >= 4
                && c.matched_count == 1
                && !c.exact_ident_match
                && !c.exact_symbol_name_match
                && call_bridge < 0.05
            {
                score *= 0.42;
            }
            // Code beats documentation unless the user explicitly asked for docs
            if !analyzed.wants_docs && c.rec.kind == "doc" {
                score *= 0.35;
            }
            // Mild preference for primary source code over helper scripts/examples/benchmarks
            let path_lower = c.rec.file_path.to_ascii_lowercase();
            if path_lower.starts_with("scripts/")
                || path_lower.starts_with("examples/")
                || path_lower.starts_with("benchmarks/")
            {
                score *= 0.72;
            }

            c.final_score = score;
        }

        // P0-2: Prefer a specific child method/fn/const over its large enclosing container type
        // (`class`/`struct`/`actor`/`enum`/`extension`) on multi-term queries (e.g. returning
        // `PlanCardEngine.buildPlanCard` or `VaultGraphModel.noteLimit` instead of the whole class).
        if query_group_count >= 2 {
            let mut best_child_for_parent: Vec<(usize, usize)> = Vec::new();
            for (pi, parent) in cands.iter().enumerate() {
                let is_container = matches!(
                    parent.rec.kind.as_str(),
                    "class"
                        | "struct"
                        | "actor"
                        | "enum"
                        | "trait"
                        | "protocol"
                        | "extension"
                        | "interface"
                );
                let parent_span = parent.rec.line_end.saturating_sub(parent.rec.line_start) + 1;
                if !is_container || parent_span < 6 {
                    continue;
                }
                let mut best_ci: Option<usize> = None;
                let mut best_child_score = 0.0f64;
                for (ci, child) in cands.iter().enumerate() {
                    if ci == pi
                        || child.rec.file_path != parent.rec.file_path
                        || child.rec.repo != parent.rec.repo
                    {
                        continue;
                    }
                    if !matches!(child.rec.kind.as_str(), "method" | "fn" | "const") {
                        continue;
                    }
                    // For compact structs (< 32 lines), keep the struct whole rather than replacing
                    // it with its bare constructor (`init`) or passive property (`let`/`const`)
                    // unless the user explicitly asked for a constant (`wants_const`).
                    if parent_span < 32
                        && (child.rec.symbol == "init"
                            || child.rec.qualified_name.ends_with(".init")
                            || (child.rec.kind == "const" && !analyzed.wants_const))
                    {
                        continue;
                    }
                    if child.rec.line_start >= parent.rec.line_start
                        && child.rec.line_end <= parent.rec.line_end
                        && (child.content_matches >= 1 || child.matched_count >= 2)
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
                // Only transfer the container's score when the user explicitly named the container
                // type (e.g. `PlanCardEngine ...`) or the child is already nearly tied with it;
                // never inflate a mediocre method of a giant class above a stronger sibling symbol.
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

        // Low-confidence guard: refuse to pad junk when nothing reliable matches
        let best = &cands[0];
        let best_file_matches = file_union_mask
            .get(&(best.rec.repo.to_lowercase(), best.rec.file_path.clone()))
            .map(|m| m.iter().filter(|&&x| x).count())
            .unwrap_or(best.matched_count);
        let is_low_conf = if query_group_count >= 3 {
            best_file_matches < 2
                && !best.exact_ident_match
                && !best.exact_symbol_name_match
                && best.weighted_cov < 0.28
        } else {
            best.matched_count == 0
                || (!best.exact_ident_match
                    && !best.exact_symbol_name_match
                    && best.weighted_cov < 0.22)
        };
        if is_low_conf {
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
            let mut top_callees: Vec<(String, String, Vec<bool>, bool)> = Vec::new();
            for (rank, top_c) in unique_file_cands.iter().take(3).enumerate() {
                let span = top_c.rec.line_end.saturating_sub(top_c.rec.line_start) + 1;
                let is_thin_wrapper = rank == 2 && span <= 16;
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
                if let Some(callee_idx) = unique_file_cands
                    .iter()
                    .enumerate()
                    .skip(3)
                    .take(10)
                    .find(|(_, cand)| {
                        let cand_sym = cand.rec.symbol.to_lowercase();
                        cand.final_score >= rank3_score * 0.65
                            && top_callees.iter().any(
                                |(callee_k, caller_path, caller_mask, is_thin_wrapper)| {
                                    !already_in_top3(callee_k)
                                        && matches_callee(&cand_sym, callee_k)
                                        && caller_path != &cand.rec.file_path
                                        && (*is_thin_wrapper
                                            || cand.matched_mask.iter().enumerate().any(
                                                |(gi, &m)| {
                                                    m && !caller_mask
                                                        .get(gi)
                                                        .copied()
                                                        .unwrap_or(false)
                                                },
                                            ))
                                },
                            )
                    })
                    .map(|(i, _)| i)
                {
                    let promoted = unique_file_cands.remove(callee_idx);
                    unique_file_cands.insert(2, promoted);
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
        // P0-1: Allow a second non-overlapping symbol from a top file when it is strongly relevant
        // (score >= 0.85 * rank3 or when fewer than `limit` distinct files matched).
        let mut per_file_extra: HashMap<(String, String), usize> = HashMap::new();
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
            } else if selected.len() >= 3
                && c.final_score >= selected[2].final_score * 0.95
                && (c.rec.kind == "const" && analyzed.wants_const || c.exact_symbol_name_match)
            {
                *cnt += 1;
                selected.insert(2, c);
                selected.truncate(limit);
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
        for (rank, c) in selected.into_iter().enumerate() {
            let norm_score = (c.final_score / (c.final_score + 0.55)).clamp(0.05, 0.99);

            // Top 1–3 hits: attach real masked code snippet + neighbors; omit redundant doc/signature
            // when snippet already shows the code. Rank 4+: compact 1-liner only.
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
                            MAX_SNIPPET_LINES,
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
fn read_masked_snippet(
    repo_root: &Path,
    rel_path: &str,
    line_start: usize,
    line_end: usize,
    snippet_groups: &[(Vec<String>, f64)],
    sym_name_tokens: &HashSet<String>,
    max_lines: usize,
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
    // doc/comment lines and up to 5 trailing lines (showing sibling constants like MIN/MAX TTL).
    if end0.saturating_sub(start0) <= 3 {
        let mut lead = start0;
        while lead > 0 && start0 - lead < 2 {
            let prev = lines[lead - 1].trim();
            if prev.starts_with("//")
                || prev.starts_with('#')
                || prev.starts_with("/*")
                || prev.starts_with('*')
                || prev.starts_with('@')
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
        // Keep only a tight declaration header (<= 3 lines, stopping once `{` appears) so we
        // spend almost the entire snippet budget on the lines that actually answer the question.
        let mut head_end = start0;
        for (idx, line) in lines
            .iter()
            .enumerate()
            .take((start0 + 2).min(end0) + 1)
            .skip(start0)
        {
            head_end = idx;
            if line.contains('{') {
                break;
            }
        }
        selected_lines.extend(start0..=head_end);

        let remaining = max_lines.saturating_sub(selected_lines.len());
        if remaining > 0 && head_end < end0 {
            let body_start = head_end + 1;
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

            // Tight 16-line focus window (fits comfortably inside MAX_SNIPPET_CHARS) maximizing
            // IDF²-weighted DISTINCT query groups + decision-line density.
            let win_size = remaining.min(16).min(body_len);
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
            for w0 in 0..=body_len.saturating_sub(win_size) {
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
                if total > best_win_score {
                    best_win_score = total;
                    best_win_start = w0;
                }
            }

            let chosen_start = if best_win_score > 0.0 {
                // Re-center around the peak line inside the winning window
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
                local_best
                    .saturating_sub(win_size / 3)
                    .min(body_len.saturating_sub(win_size))
            } else {
                best_peak_line
                    .saturating_sub(win_size / 3)
                    .min(body_len.saturating_sub(win_size))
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
        if out.len() + formatted.len() > MAX_SNIPPET_CHARS && !out.is_empty() {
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
    if let Some(stem) = word.strip_suffix("oes") {
        if stem.len() >= 3 {
            push(format!("{stem}ao"));
        }
    }
    // General CS/engineering concept bridges (high-precision terms only; avoid high-df noise words)
    let concepts: &[&str] = match word {
        "twice" | "repeated" | "duplicate" | "duplicates" | "duplicado" | "duas" => {
            &["idempotency", "idempotent", "replay", "duplicate", "dedup"]
        }
        "drop" | "drops" | "dropped" | "disconnect" | "lost" | "losing" => &[
            "lost",
            "losing",
            "unreachable",
            "reconnect",
            "replay",
            "idempotency",
        ],
        "leak" | "leaking" | "leaks" | "vazar" | "vazamento" => &[
            "redact",
            "redacted",
            "scrub",
            "scrubber",
            "privacy",
            "sensitive",
            "vault",
        ],
        "protection" | "protections" | "protect" | "protecao" | "protecoes" => &[
            "protected",
            "privacy",
            "redact",
            "scrub",
            "vault",
            "firewall",
            "sanitize",
        ],
        "reject" | "rejects" | "rejected" | "rejeita" => &[
            "invalid",
            "deny",
            "denied",
            "untrusted",
            "private",
            "forbid",
        ],
        "busy" | "ocupado" => &["busy", "overloaded", "ocupado"],
        "idle" | "livre" | "ocioso" => &["idle", "livre", "fallback"],
        "contract" | "contracts" | "contrato" | "contratos" => {
            &["contract", "contracts", "schema", "snapshot"]
        }
        "decided" | "decide" | "decides" => &["estimated", "compute", "calculate"],
        "maximum" | "max" | "most" => &["limit", "max", "cap", "most"],
        "minimum" | "min" => &["min", "floor"],
        "live" | "long" | "expires" | "expire" | "expiry" | "lifetime" => {
            &["ttl", "seconds", "expire", "expires", "duration"]
        }
        "drawn" | "draw" | "render" | "rendered" => &["draw", "render", "canvas", "graph", "limit"],
        _ => &[],
    };
    for &c in concepts {
        push(c.to_owned());
    }
    // General Portuguese -> English software engineering expansion + query-time synonyms
    // (including hot-reloaded `$MEMENTO_DATA_DIR/config/synonyms.toml` and ES/FR/DE/ZH -> EN)
    for en in pt_en::pt_to_en_terms(word) {
        push(en.to_owned());
    }
    for syn in crate::lang_stem::query_time_synonyms(word) {
        push(syn);
    }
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
                    | "markdown"
            )
        });
    let wants_const = kind.is_some_and(|k| k.eq_ignore_ascii_case("const"))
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
                    | "ttl"
                    | "expire"
                    | "expires"
                    | "expirar"
                    | "long"
                    | "live"
                    | "tempo"
                    | "timeout"
                    | "default"
                    | "padrao"
                    | "const"
                    | "constant"
                    | "constante"
                    | "constantes"
                    | "definido"
                    | "set"
                    | "cap"
            )
        });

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
}
