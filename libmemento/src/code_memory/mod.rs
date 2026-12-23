//! Structural Code Memory backed by Tree-sitter AST extraction and a zero-RAM
//! mmap Tantivy index (Zstd-compressed stored payloads + exact inverted fields for
//! `< 2 ms` Call & Test Graph traversal without holding symbols in heap RAM).

pub mod parser;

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
use tantivy::query::{BooleanQuery, BoostQuery, FuzzyTermQuery, Occur, Query, TermQuery};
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
    pub signature: String,
    pub doc: String,
    pub line_start: usize,
    pub line_end: usize,
    pub is_test: bool,
    pub callers: Vec<String>,
    pub related_tests: Vec<String>,
    pub score: f64,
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
}

impl CodeStore {
    pub fn open_or_create(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
        }

        // Remove legacy v1 giant JSON file if present to reclaim disk space.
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

        let index_dir = dir.join("tantivy");
        let (index, fields) = if index_dir.join("meta.json").is_file() {
            match Index::open_in_dir(&index_dir).ok().and_then(|idx| {
                let fields = fields_from_schema(&idx.schema()).ok()?;
                Some((idx, fields))
            }) {
                Some((idx, fields)) => {
                    register_tokenizer(&idx);
                    (idx, fields)
                }
                None => {
                    // Schema upgrade from v1 -> v2: recreate clean Tantivy index + meta.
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
        let mut out: Vec<RepoMeta> = guard
            .repos
            .values()
            .cloned()
            .map(|mut m| {
                // Keep HTTP/CLI response compact by not dumping thousands of file fingerprints
                m.fingerprints.clear();
                m.file_symbol_counts.clear();
                m
            })
            .collect();
        out.sort_by(|a, b| a.repo.cmp(&b.repo));
        Ok(out)
    }

    /// Incrementally index a local repository using Tree-sitter AST parsing.
    /// Unchanged files (same mtime + size) are skipped completely.
    pub fn index_repo(&self, repo_name: Option<&str>, root: &Path) -> Result<CodeIndexStats> {
        let root = root.canonicalize().context("resolve repository root")?;
        if !root.is_dir() {
            bail!("repository root is not a directory: {}", root.display());
        }
        let repo = repo_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| root.file_name().and_then(|s| s.to_str()).map(str::to_owned))
            .unwrap_or_else(|| "repo".to_owned());
        let repo_key = repo.to_lowercase();

        let (prev_fp, prev_counts) = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            guard
                .repos
                .get(&repo_key)
                .map(|m| (m.fingerprints.clone(), m.file_symbol_counts.clone()))
                .unwrap_or_default()
        };

        let scanned = scan_repo_files(repo, repo_key, root, prev_fp, prev_counts);
        let mut results = self.apply_scanned_repos(vec![scanned])?;
        Ok(results.pop().unwrap_or_default())
    }

    /// Incrementally index every child project directory inside a workspace root
    /// (e.g., `~/arvor`) in ONE batched Tantivy commit with zero heap symbol bloat.
    pub fn index_workspace(&self, workspace_root: &Path) -> Result<WorkspaceIndexStats> {
        let root = workspace_root
            .canonicalize()
            .context("resolve workspace root")?;
        if !root.is_dir() {
            bail!("workspace root is not a directory: {}", root.display());
        }

        let mut children: Vec<(String, PathBuf)> = Vec::new();
        for entry in fs::read_dir(&root)? {
            let Ok(entry) = entry else { continue };
            let Ok(ft) = entry.file_type() else { continue };
            if !ft.is_dir() || ft.is_symlink() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if name.starts_with('.')
                || SKIP_WORKSPACE_CHILDREN.contains(&name.as_str())
                || name.ends_with(".egg-info")
            {
                continue;
            }
            let path = entry.path();
            if path.join("pyvenv.cfg").is_file() {
                continue;
            }
            children.push((name, path));
        }
        children.sort_by(|a, b| a.0.cmp(&b.0));

        let prev_map: HashMap<String, (HashMap<String, String>, HashMap<String, usize>)> = {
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

        let repos_scanned = children.len();
        let mut scanned_repos = Vec::new();
        for (name, path) in children {
            let Ok(canon) = path.canonicalize() else {
                continue;
            };
            let key = name.to_lowercase();
            let (prev_fp, prev_counts) = prev_map.get(&key).cloned().unwrap_or_default();
            let scanned = scan_repo_files(name, key, canon, prev_fp, prev_counts);
            if scanned.files_scanned > 0 || !scanned.deleted_files.is_empty() {
                scanned_repos.push(scanned);
            }
        }

        let repo_stats = self.apply_scanned_repos(scanned_repos)?;
        let mut out = WorkspaceIndexStats {
            root: root.display().to_string(),
            repos_scanned,
            ..Default::default()
        };
        for st in repo_stats {
            if st.files_scanned == 0 && st.files_deleted == 0 {
                continue;
            }
            out.repos_indexed += 1;
            out.files_scanned += st.files_scanned;
            out.files_updated += st.files_updated;
            out.files_unchanged += st.files_unchanged;
            out.files_deleted += st.files_deleted;
            out.total_symbols += st.total_symbols;
            out.repos.push(st);
        }
        Ok(out)
    }

    fn apply_scanned_repos(&self, scanned_list: Vec<ScannedRepo>) -> Result<Vec<CodeIndexStats>> {
        // Fast path: check if anything changed across all scanned repos.
        let total_pending: usize = scanned_list.iter().map(|s| s.pending.len()).sum();
        let total_deleted: usize = scanned_list.iter().map(|s| s.deleted_files.len()).sum();

        if total_pending == 0 && total_deleted == 0 {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
            let out = scanned_list
                .into_iter()
                .map(|s| {
                    let total_symbols = guard
                        .repos
                        .get(&s.repo_key)
                        .map(|m| m.symbol_count)
                        .unwrap_or(0);
                    CodeIndexStats {
                        repo: s.repo,
                        root: s.root.display().to_string(),
                        git_head: s.git_head,
                        files_scanned: s.files_scanned,
                        files_updated: 0,
                        files_unchanged: s.files_unchanged,
                        files_deleted: 0,
                        total_symbols,
                    }
                })
                .collect();
            return Ok(out);
        }

        // Parse all pending files across all repos in parallel (zero mutex contention!).
        let mut work_items: Vec<(usize, PendingFile)> = Vec::with_capacity(total_pending);
        for (repo_idx, s) in scanned_list.iter().enumerate() {
            for pf in &s.pending {
                work_items.push((
                    repo_idx,
                    PendingFile {
                        abs: pf.abs.clone(),
                        rel: pf.rel.clone(),
                        lang: pf.lang,
                        stamp: pf.stamp.clone(),
                    },
                ));
            }
        }

        let worker_count = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 6))
            .unwrap_or(2)
            .min(work_items.len().max(1));

        let repo_names: Vec<String> = scanned_list.iter().map(|s| s.repo.clone()).collect();
        let mut parsed_per_repo: Vec<Vec<(String, String, Vec<CodeSymbolRecord>)>> =
            (0..scanned_list.len()).map(|_| Vec::new()).collect();

        if worker_count <= 1 || work_items.len() < 16 {
            for (repo_idx, pf) in work_items {
                if let Ok(source) = fs::read_to_string(&pf.abs) {
                    if let Ok(syms) = extract_file_symbols(pf.lang, &pf.rel, &source) {
                        let recs = to_records(&repo_names[repo_idx], &pf.rel, pf.lang, syms);
                        parsed_per_repo[repo_idx].push((pf.rel, pf.stamp, recs));
                    }
                }
            }
        } else {
            let chunk_size = work_items.len().div_ceil(worker_count);
            let batches: Vec<Vec<(usize, String, String, Vec<CodeSymbolRecord>)>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for chunk in work_items.chunks(chunk_size) {
                        let names = &repo_names;
                        handles.push(scope.spawn(move || {
                            let mut local = Vec::with_capacity(chunk.len());
                            for (repo_idx, pf) in chunk {
                                if let Ok(source) = fs::read_to_string(&pf.abs) {
                                    if let Ok(syms) =
                                        extract_file_symbols(pf.lang, &pf.rel, &source)
                                    {
                                        let recs =
                                            to_records(&names[*repo_idx], &pf.rel, pf.lang, syms);
                                        local.push((
                                            *repo_idx,
                                            pf.rel.clone(),
                                            pf.stamp.clone(),
                                            recs,
                                        ));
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

        // Apply all deletions and insertions in ONE single Tantivy commit!
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        let fields = guard.fields;
        let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 32_000_000)?;
        let mut out_stats = Vec::with_capacity(scanned_list.len());

        for (repo_idx, mut s) in scanned_list.into_iter().enumerate() {
            let files_updated = s.pending.len();
            let files_deleted = s.deleted_files.len();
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
                for rec in recs {
                    writer.add_document(symbol_to_doc(&rec, &fk, fields))?;
                }
                s.next_fingerprints.insert(rel.clone(), stamp);
                file_symbol_counts.insert(rel, count);
            }

            let total_symbols: usize = file_symbol_counts.values().sum();
            if s.files_scanned > 0 {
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
            });
        }

        writer.commit()?;
        drop(writer);
        guard.reader.reload()?;
        persist_meta(&self.dir, &guard.repos)?;

        Ok(out_stats)
    }

    /// Search code symbols by natural language, identifier, signature, or eigenvector terms.
    /// Returns compact signature + line range + callers + related tests (never raw full files!).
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
        let limit = limit.clamp(1, 50);
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("code store lock poisoned"))?;
        if guard.repos.is_empty() {
            return Ok(Vec::new());
        }

        let fields = guard.fields;
        let searcher = guard.reader.searcher();
        let mut musts: Vec<(Occur, Box<dyn Query>)> = Vec::new();

        if let Some(repo) = repo.map(str::trim).filter(|s| !s.is_empty()) {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.repo_ci, &repo.to_lowercase()),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        if let Some(kind) = kind.map(str::trim).filter(|s| !s.is_empty()) {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.kind, &kind.to_lowercase()),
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

        let tokens = tokenize_code_query(query);
        let mut shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        for tok in &tokens {
            shoulds.push((
                Occur::Should,
                Box::new(BoostQuery::new(
                    Box::new(TermQuery::new(
                        Term::from_field_text(fields.symbol_exact, tok),
                        IndexRecordOption::Basic,
                    )),
                    16.0,
                )),
            ));
            shoulds.push((Occur::Should, multi_field_code_term(fields, tok, false)));
            if tok.chars().count() >= 5 {
                shoulds.push((
                    Occur::Should,
                    Box::new(BoostQuery::new(
                        multi_field_code_term(fields, tok, true),
                        0.30,
                    )),
                ));
            }
        }
        let token_set: HashSet<&str> = tokens.iter().map(String::as_str).collect();
        for (sem, w) in semantic_terms.iter().take(10) {
            let folded = fold_text(sem);
            if *w > 0.0 && folded.chars().count() >= 3 && !token_set.contains(folded.as_str()) {
                let boost = (*w as f32 * 1.5).clamp(0.2, 2.2);
                shoulds.push((
                    Occur::Should,
                    Box::new(BoostQuery::new(
                        multi_field_code_term(fields, &folded, false),
                        boost,
                    )),
                ));
            }
        }

        if shoulds.is_empty() {
            return Ok(Vec::new());
        }
        musts.push((Occur::Must, Box::new(BooleanQuery::new(shoulds))));
        let q = BooleanQuery::new(musts);
        let top = searcher.search(
            &q,
            &TopDocs::with_limit(limit.saturating_mul(2).max(16)).order_by_score(),
        )?;
        let max_raw = top.first().map(|(s, _)| *s as f64).unwrap_or(1.0).max(1e-6);

        let mut hits = Vec::with_capacity(limit.min(top.len()));
        for (raw, addr) in top.into_iter().take(limit) {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(rec) = doc_to_record(&doc, fields) else {
                continue;
            };
            let (callers, related_tests) = query_symbol_neighbors(&searcher, fields, &rec);
            let rel = (raw as f64 / max_raw).clamp(0.0, 1.0);
            let abs = (raw as f64 / (raw as f64 + 8.0)).clamp(0.0, 1.0);
            let score = (0.55 * rel + 0.45 * abs).clamp(0.0, 1.0);
            hits.push(CodeHit {
                repo: rec.repo,
                file_path: rec.file_path,
                lang: rec.lang,
                symbol: rec.symbol,
                qualified_name: rec.qualified_name,
                kind: rec.kind,
                signature: rec.signature,
                doc: rec.doc,
                line_start: rec.line_start,
                line_end: rec.line_end,
                is_test: rec.is_test,
                callers,
                related_tests,
                score,
            });
        }
        Ok(hits)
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

        // Scope callers/callees per repo where a definition exists (or requested repo).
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

        // Resolve callees defined inside the same repo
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

fn create_fresh_index(index_dir: &Path) -> Result<(Index, CodeFields)> {
    fs::create_dir_all(index_dir)?;
    let (schema, fields) = build_schema();
    let mut settings = IndexSettings::default();
    settings.docstore_compression = Compressor::Zstd(ZstdCompressor::default());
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
    let git_head = read_git_head(&root);
    let mut next_fingerprints = HashMap::new();
    let mut pending = Vec::new();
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
        callers.into_iter().take(6).collect(),
        tests.into_iter().take(4).collect(),
    )
}

fn doc_to_record(doc: &TantivyDocument, f: CodeFields) -> Option<CodeSymbolRecord> {
    let raw = doc.get_first(f.payload).and_then(|v| v.as_str())?;
    serde_json::from_str(raw).ok()
}

fn to_records(
    repo: &str,
    rel_path: &str,
    lang: CodeLang,
    syms: Vec<parser::ExtractedSymbol>,
) -> Vec<CodeSymbolRecord> {
    syms.into_iter()
        .map(|s| CodeSymbolRecord {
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
        })
        .collect()
}

fn symbol_to_doc(rec: &CodeSymbolRecord, file_key: &str, f: CodeFields) -> TantivyDocument {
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

    // Store compact payload without duplicating file-level imports on every symbol.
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
        doc.add_text(f.doc_text, &rec.doc);
    }
    doc.add_text(f.path_text, split_identifier_words(&rec.file_path));
    if !rec.calls.is_empty() {
        doc.add_text(f.calls_text, split_identifier_words(&rec.calls.join(" ")));
    }
    if !rec.imports.is_empty() {
        doc.add_text(f.imports_text, &rec.imports.join(" "));
    }
    doc
}

fn multi_field_code_term(f: CodeFields, folded: &str, fuzzy: bool) -> Box<dyn Query> {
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
    Box::new(BooleanQuery::union(vec![
        make(f.symbol_text, 12.0),
        make(f.qualified_text, 10.0),
        make(f.signature_text, 6.0),
        make(f.doc_text, 5.0),
        make(f.path_text, 4.0),
        make(f.calls_text, 2.0),
        make(f.imports_text, 1.5),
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

fn read_git_head(root: &Path) -> Option<String> {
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
    text.nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .flat_map(char::to_lowercase)
        .collect()
}

fn tokenize_code_query(text: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "by", "com", "como", "da", "das", "de", "do",
        "dos", "e", "em", "for", "from", "how", "in", "is", "it", "na", "no", "o", "of", "on",
        "or", "os", "para", "por", "que", "se", "the", "to", "um", "uma", "where", "with", "onde",
    ];
    let expanded = split_identifier_words(text);
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in expanded.split(|ch: char| !ch.is_alphanumeric() && !is_combining_mark(ch)) {
        let f = fold_text(raw);
        if f.chars().count() < 2 || STOP.contains(&f.as_str()) {
            continue;
        }
        if seen.insert(f.clone()) {
            out.push(f);
        }
        if out.len() >= 20 {
            break;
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

        // Second pass skips unchanged files
        let stats2 = store.index_repo(Some("demo"), repo_dir.path())?;
        assert_eq!(stats2.files_unchanged, 1);
        assert_eq!(stats2.files_updated, 0);

        let hits = store.search("reciprocal rank fusion", Some("demo"), None, false, &[], 5)?;
        assert!(!hits.is_empty());
        assert_eq!(hits[0].symbol, "fuse_rrf_rankings");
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
}
