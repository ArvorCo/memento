//! High-speed Lucene-class local document index powered by Tantivy (mmap + Block-Max WAND
//! + Levenshtein FST fuzzy + columnar fast fields), integrated with Memento's eigenvectors.

pub mod doc_extract;
mod notes;
mod passages;
mod query;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tantivy::collector::{Collector, Count, SegmentCollector, TopDocs};
use tantivy::columnar::{Column, StrColumn};
use tantivy::index::IndexSettings;
use tantivy::query::{
    AllQuery, BooleanQuery, BoostQuery, FuzzyTermQuery, Occur, PhraseQuery, Query, RangeQuery,
    TermQuery, TermSetQuery,
};
use tantivy::schema::{
    Field, IndexRecordOption, Schema, TantivyDocument, Term, TextFieldIndexing, TextOptions, Value,
    FAST, INDEXED, STORED, STRING,
};
use tantivy::snippet::SnippetGenerator;
use tantivy::store::{Compressor, ZstdCompressor};
use tantivy::tokenizer::{
    AsciiFoldingFilter, Language, LowerCaser, RemoveLongFilter, SimpleTokenizer, TextAnalyzer,
    WhitespaceTokenizer,
};
use tantivy::{
    DocAddress, DocId, Index, IndexReader, Order, ReloadPolicy, Score, Searcher, SegmentReader,
};

use crate::lang_stem::DetectedLang;
use crate::ops_memory::{redact_secrets, REDACTION_RULE_VERSION};

#[cfg(feature = "code-memory")]
pub(crate) use notes::fingerprint_size_bytes;
pub use notes::RefreshOptions;
pub use passages::{TextHit, TextIndex, TextMigrationProgress, TextStats, MAX_TEXT_BYTES};

/// Maximum tracked note count for synchronous in-place vault upgrades on open.
/// Larger vaults open immediately (redacting returned hits on read) and defer the
/// full rebuild to background indexing so `memento search` never stalls on upgrades.
pub const SYNC_UPGRADE_NOTE_LIMIT: usize = 500;
const TOKENIZER_NAME: &str = "folded";
const UNFOLDED_TOKENIZER_NAME: &str = "unfolded";
const STEM_TOKENIZER_NAME: &str = "vault_stemmed_ws";
const META_FILENAME: &str = "vault_meta.json";
const ROOT_FILENAME: &str = "vault_root.txt";
const MAX_PREFIX_EXPANSIONS: usize = 64;
/// Raise it when the index schema/layout changes, so that every note is read again.
const NOTES_VERSION: u32 = 7;

#[derive(Debug, Default, Serialize)]
pub struct Refresh {
    pub added: usize,
    pub updated: usize,
    pub deleted: usize,
    pub unchanged: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct VaultMeta {
    root: String,
    #[serde(default)]
    version: u32,
    #[serde(default)]
    redaction_rule_version: u32,
    #[serde(default)]
    smart: bool,
    fingerprints: HashMap<String, String>,
}

#[derive(Clone, Copy)]
struct VaultFields {
    path_exact: Field,
    path_ci: Field,
    title: Field,
    title_ci: Field,
    body: Field,
    path_text: Field,
    tags_text: Field,
    dir_ci: Field,
    dir_exact: Field,
    subdir_ci: Field,
    subdir_exact: Field,
    ext_ci: Field,
    tags_ci: Field,
    tags_exact: Field,
    links_target_ci: Field,
    links: Field,
    mtime: Field,
    /// Optional explicit frontmatter document date (`date:`, `updated:`, `created:`, etc.)
    /// stored on vault notes so freshness scoring honors Obsidian frontmatter dates without
    /// altering raw filesystem `mtime` sorting.
    doc_date: Option<Field>,
    links_count: Field,
    size: Field,
    excerpt: Field,
    /// Accent-preserving (NO AsciiFoldingFilter, NFC lowercase, non-ASCII tokens only,
    /// `WithFreqs` — zero `.pos` overhead) `copyField` queried at HIGHER weight than ASCII-folded
    /// fields so exact accented matches (`ação`, `configuración`) rank strictly above unaccented
    /// folded matches (`acao`, `configuracion`) without duplicating ASCII postings or positions.
    unfolded_copy: Option<Field>,
    /// Language-detected Snowball-stemmed + CJK-bigram `copyField` queried at lower weight
    /// than primary exact/folded fields (`Option` for seamless backwards-compat on existing indexes).
    stemmed_copy: Option<Field>,
    /// Present only when documents are passages of a larger, possibly multilingual, text file.
    passage: Option<PassageFields>,
}

#[derive(Clone, Copy)]
struct PassageFields {
    lang: Field,
    line_start: Field,
    line_end: Field,
}

/// Languages tried for every query word against passages, besides the one detected in the query.
/// A short query says little about its own language, and the texts it looks for may use another.
const PASSAGE_QUERY_LANGS: [(Language, f32); 6] = [
    (Language::Portuguese, 2.0),
    (Language::Spanish, 2.0),
    (Language::English, 2.0),
    (Language::French, 1.0),
    (Language::Italian, 1.0),
    (Language::German, 1.0),
];

/// Create an empty index in `dir`; `passages` adds the language and line range of each document.
/// Whether every file in the folder of an index belongs to it, so that the folder may be replaced.
fn holds_only_an_index(dir: &Path) -> Result<bool> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let segment = name
            .split('.')
            .next()
            .is_some_and(|id| id.len() == 32 && id.chars().all(|ch| ch.is_ascii_hexdigit()));
        let known = segment
            || name.starts_with(".tmp")
            || name.starts_with(".tantivy-")
            || matches!(
                name.as_ref(),
                "meta.json" | ".managed.json" | META_FILENAME | ROOT_FILENAME
            );
        if !known || !entry.file_type()?.is_file() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn create_index(dir: &Path, passages: bool) -> Result<(Index, VaultFields)> {
    let (schema, fields) = build_schema(passages);
    let settings = IndexSettings {
        docstore_compression: Compressor::Zstd(ZstdCompressor::default()),
        ..IndexSettings::default()
    };
    let index = Index::builder()
        .schema(schema)
        .settings(settings)
        .create_in_dir(dir)?;
    register_tokenizers(&index);
    Ok((index, fields))
}

fn build_schema(passages: bool) -> (Schema, VaultFields) {
    let mut builder = Schema::builder();
    let text_indexing = TextFieldIndexing::default()
        .set_tokenizer(TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let text_stored = TextOptions::default()
        .set_indexing_options(text_indexing.clone())
        .set_stored();
    let text_only = TextOptions::default().set_indexing_options(text_indexing);
    let tags_indexing = TextFieldIndexing::default()
        .set_tokenizer(TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqs);
    let tags_only = TextOptions::default().set_indexing_options(tags_indexing);
    let unfolded_indexing = TextFieldIndexing::default()
        .set_tokenizer(UNFOLDED_TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqs);
    let unfolded_only = TextOptions::default().set_indexing_options(unfolded_indexing);
    let stem_indexing = TextFieldIndexing::default()
        .set_tokenizer(STEM_TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let stem_only = TextOptions::default().set_indexing_options(stem_indexing);

    let path_exact = builder.add_text_field("path_exact", STRING | STORED);
    let path_ci = builder.add_text_field("path_ci", STRING | FAST);
    let title = builder.add_text_field("title", text_stored.clone());
    let title_ci = builder.add_text_field("title_ci", STRING);
    let body = builder.add_text_field("body", text_stored);
    let path_text = builder.add_text_field("path_text", text_only);
    let tags_text = builder.add_text_field("tags_text", tags_only);
    let dir_ci = builder.add_text_field("dir_ci", STRING | FAST);
    let dir_exact = builder.add_text_field("dir_exact", STRING | FAST | STORED);
    let subdir_ci = builder.add_text_field("subdir_ci", STRING | FAST);
    let subdir_exact = builder.add_text_field("subdir_exact", STORED);
    let ext_ci = builder.add_text_field("ext_ci", STRING | FAST);
    let tags_ci = builder.add_text_field("tags_ci", STRING | FAST);
    let tags_exact = builder.add_text_field("tags_exact", STRING | FAST | STORED);
    let links_target_ci = builder.add_text_field("links_target_ci", STRING);
    let links = builder.add_text_field("links", STORED);
    let mtime = builder.add_i64_field("mtime", INDEXED | FAST | STORED);
    let doc_date = (!passages).then(|| builder.add_i64_field("doc_date", STORED));
    let links_count = builder.add_i64_field("links_count", INDEXED | FAST | STORED);
    let size = builder.add_i64_field("size", INDEXED | FAST | STORED);
    let excerpt = builder.add_text_field("excerpt", STORED);
    let unfolded_copy = Some(builder.add_text_field("unfolded_copy", unfolded_only));
    let stemmed_copy = Some(builder.add_text_field("stemmed_copy", stem_only));
    let passage = passages.then(|| PassageFields {
        lang: builder.add_text_field("lang", STRING | STORED),
        line_start: builder.add_i64_field("line_start", STORED),
        line_end: builder.add_i64_field("line_end", STORED),
    });

    let schema = builder.build();
    let fields = VaultFields {
        path_exact,
        path_ci,
        title,
        title_ci,
        body,
        path_text,
        tags_text,
        dir_ci,
        dir_exact,
        subdir_ci,
        subdir_exact,
        ext_ci,
        tags_ci,
        tags_exact,
        links_target_ci,
        links,
        mtime,
        doc_date,
        links_count,
        size,
        excerpt,
        unfolded_copy,
        stemmed_copy,
        passage,
    };
    (schema, fields)
}

fn fields_from_schema(schema: &Schema) -> Result<VaultFields> {
    let f = |name: &str| {
        schema
            .get_field(name)
            .with_context(|| format!("vault index schema missing field `{name}`"))
    };
    Ok(VaultFields {
        path_exact: f("path_exact")?,
        path_ci: f("path_ci")?,
        title: f("title")?,
        title_ci: f("title_ci")?,
        body: f("body")?,
        path_text: f("path_text")?,
        tags_text: f("tags_text")?,
        dir_ci: f("dir_ci")?,
        dir_exact: f("dir_exact")?,
        subdir_ci: f("subdir_ci")?,
        subdir_exact: f("subdir_exact")?,
        ext_ci: f("ext_ci")?,
        tags_ci: f("tags_ci")?,
        tags_exact: f("tags_exact")?,
        links_target_ci: f("links_target_ci")?,
        links: f("links")?,
        mtime: f("mtime")?,
        doc_date: schema.get_field("doc_date").ok(),
        links_count: f("links_count")?,
        size: f("size")?,
        excerpt: f("excerpt")?,
        unfolded_copy: schema.get_field("unfolded_copy").ok(),
        stemmed_copy: schema.get_field("stemmed_copy").ok(),
        passage: match (
            schema.get_field("lang"),
            schema.get_field("line_start"),
            schema.get_field("line_end"),
        ) {
            (Ok(lang), Ok(line_start), Ok(line_end)) => Some(PassageFields {
                lang,
                line_start,
                line_end,
            }),
            _ => None,
        },
    })
}

fn register_tokenizers(index: &Index) {
    let analyzer = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(64))
        .filter(LowerCaser)
        .filter(AsciiFoldingFilter)
        .build();
    index.tokenizers().register(TOKENIZER_NAME, analyzer);

    let unfolded_analyzer = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(64))
        .filter(LowerCaser)
        .build();
    index
        .tokenizers()
        .register(UNFOLDED_TOKENIZER_NAME, unfolded_analyzer);

    let stem_analyzer = TextAnalyzer::builder(WhitespaceTokenizer::default())
        .filter(RemoveLongFilter::limit(64))
        .build();
    index
        .tokenizers()
        .register(STEM_TOKENIZER_NAME, stem_analyzer);
}

pub struct VaultIndex {
    dir: PathBuf,
    index: Index,
    reader: IndexReader,
    fields: VaultFields,
}

#[derive(Debug)]
pub struct Note {
    pub path: String,
    pub title: String,
    pub dir: String,
    pub subdir: String,
    pub tags: Vec<String>,
    pub links: Vec<String>,
    pub mtime: i64,
    doc_date: Option<i64>,
    pub size: i64,
    pub excerpt: String,
    pub title_match: Option<String>,
    pub body_match: Option<String>,
    pub match_count: Option<usize>,
    pub score: Option<f64>,
    /// Language and first and last line of a passage; empty and zero for whole notes.
    lang: String,
    lines: (usize, usize),
    doc_address: Option<DocAddress>,
    highlight_query: Option<Arc<dyn Query>>,
}

#[derive(Debug)]
pub struct PagedSearch {
    pub total: usize,
    pub notes: Vec<Note>,
    pub dir_counts: Option<BTreeMap<String, usize>>,
    pub tag_counts: Option<BTreeMap<String, usize>>,
}

#[derive(Debug, Default)]
pub struct Filters<'a> {
    pub dir: Option<&'a str>,
    pub subdir: Option<&'a str>,
    pub tag: Option<&'a str>,
    pub ext: Option<&'a str>,
    pub since: Option<i64>,
    pub until: Option<i64>,
    pub has_links: Option<bool>,
    pub min_links: Option<i64>,
    pub max_links: Option<i64>,
}

#[derive(Debug, Clone, Copy)]
pub enum SortField {
    Mtime,
    LinksCount,
    Size,
}

#[derive(Debug, Clone, Copy)]
pub struct Sort(pub SortField, pub bool);

struct ChangedFile {
    file: PathBuf,
    path: String,
    stamp: String,
    mtime: i64,
    size: u64,
    existed: bool,
}

/// Fast columnar collector counting exact `dir` and `tags` values directly from Tantivy fast fields.
struct FacetCollector {
    dir_field: String,
    tags_field: String,
}

#[derive(Default)]
struct FacetCounts {
    dirs: BTreeMap<String, usize>,
    tags: BTreeMap<String, usize>,
}

struct FacetSegmentCollector {
    dir_col: Option<Column<u64>>,
    tags_col: Option<Column<u64>>,
    dir_dict: Option<StrColumn>,
    tags_dict: Option<StrColumn>,
    dir_ord_counts: HashMap<u64, usize>,
    tag_ord_counts: HashMap<u64, usize>,
}

impl Collector for FacetCollector {
    type Fruit = FacetCounts;
    type Child = FacetSegmentCollector;

    fn for_segment(
        &self,
        _segment_local_id: u32,
        segment: &SegmentReader,
    ) -> tantivy::Result<Self::Child> {
        let dir_dict = segment.fast_fields().str(&self.dir_field)?;
        let tags_dict = segment.fast_fields().str(&self.tags_field)?;
        let dir_col = dir_dict.as_ref().map(|s| s.ords().clone());
        let tags_col = tags_dict.as_ref().map(|s| s.ords().clone());
        Ok(FacetSegmentCollector {
            dir_col,
            tags_col,
            dir_dict,
            tags_dict,
            dir_ord_counts: HashMap::new(),
            tag_ord_counts: HashMap::new(),
        })
    }

    fn requires_scoring(&self) -> bool {
        false
    }

    fn merge_fruits(&self, segment_fruits: Vec<FacetCounts>) -> tantivy::Result<FacetCounts> {
        let mut merged = FacetCounts::default();
        for part in segment_fruits {
            for (k, v) in part.dirs {
                *merged.dirs.entry(k).or_default() += v;
            }
            for (k, v) in part.tags {
                *merged.tags.entry(k).or_default() += v;
            }
        }
        Ok(merged)
    }
}

impl SegmentCollector for FacetSegmentCollector {
    type Fruit = FacetCounts;

    fn collect(&mut self, doc: DocId, _score: Score) {
        if let Some(col) = &self.dir_col {
            for ord in col.values_for_doc(doc) {
                *self.dir_ord_counts.entry(ord).or_default() += 1;
            }
        }
        if let Some(col) = &self.tags_col {
            for ord in col.values_for_doc(doc) {
                *self.tag_ord_counts.entry(ord).or_default() += 1;
            }
        }
    }

    fn harvest(self) -> FacetCounts {
        let mut out = FacetCounts::default();
        if let Some(dict) = self.dir_dict {
            let mut buf = String::new();
            for (ord, count) in self.dir_ord_counts {
                buf.clear();
                if dict.ord_to_str(ord, &mut buf).is_ok() {
                    *out.dirs.entry(buf.clone()).or_default() += count;
                }
            }
        }
        if let Some(dict) = self.tags_dict {
            let mut buf = String::new();
            for (ord, count) in self.tag_ord_counts {
                buf.clear();
                if dict.ord_to_str(ord, &mut buf).is_ok() {
                    *out.tags.entry(buf.clone()).or_default() += count;
                }
            }
        }
        out
    }
}

/// Collector gathering all matching DocAddresses (for `--all` / `stats` / `facets`).
struct AllDocsCollector;

struct AllDocsSegmentCollector {
    segment_ord: u32,
    docs: Vec<(Score, DocAddress)>,
}

impl Collector for AllDocsCollector {
    type Fruit = Vec<(Score, DocAddress)>;
    type Child = AllDocsSegmentCollector;

    fn for_segment(
        &self,
        segment_local_id: u32,
        _segment: &SegmentReader,
    ) -> tantivy::Result<Self::Child> {
        Ok(AllDocsSegmentCollector {
            segment_ord: segment_local_id,
            docs: Vec::new(),
        })
    }

    fn requires_scoring(&self) -> bool {
        true
    }

    fn merge_fruits(
        &self,
        segment_fruits: Vec<Vec<(Score, DocAddress)>>,
    ) -> tantivy::Result<Vec<(Score, DocAddress)>> {
        let total: usize = segment_fruits.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for part in segment_fruits {
            out.extend(part);
        }
        Ok(out)
    }
}

impl SegmentCollector for AllDocsSegmentCollector {
    type Fruit = Vec<(Score, DocAddress)>;

    fn collect(&mut self, doc: DocId, score: Score) {
        self.docs
            .push((score, DocAddress::new(self.segment_ord, doc)));
    }

    fn harvest(self) -> Vec<(Score, DocAddress)> {
        self.docs
    }
}

impl VaultIndex {
    /// Refresh exactly one vault snapshot; missing paths are removed at commit.
    /// Use a separate index directory for each vault. No files are written under root.
    pub fn refresh(database: &Path, root: &Path) -> Result<Refresh> {
        Self::refresh_with_options(database, root, &RefreshOptions::default())
    }

    /// Refresh one vault snapshot with configurable ignore/privacy/generated filtering
    /// and multi-threaded Tantivy indexing.
    pub fn refresh_with_options(
        database: &Path,
        root: &Path,
        options: &RefreshOptions,
    ) -> Result<Refresh> {
        let root = root.canonicalize().context("resolve vault root")?;
        if !root.is_dir() {
            bail!("vault root is not a directory: {}", root.display());
        }
        let root_text = root.to_str().context("vault root is not UTF-8")?.to_owned();

        // If `database` previously existed as a legacy file (e.g. SQLite), fail cleanly if it belongs
        // to another format or replace only if empty; normally it is a Tantivy index directory.
        if database.is_file() {
            bail!(
                "index path {} is a regular file (legacy SQLite); remove it or pick a directory path for Tantivy",
                database.display()
            );
        }
        if !database.exists() {
            fs::create_dir_all(database)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(database, fs::Permissions::from_mode(0o700));
            }
        }

        let meta_path = database.join(META_FILENAME);
        let root_path = database.join(ROOT_FILENAME);
        let (index, fields, mut meta) =
            if meta_path.is_file() && database.join("meta.json").is_file() {
                let existing: VaultMeta = serde_json::from_slice(&fs::read(&meta_path)?)?;
                if existing.root != root_text {
                    bail!("database belongs to a different vault; select another --db");
                }
                if !root_path.is_file() {
                    let _ = fs::write(&root_path, &existing.root);
                }
                let index = Index::open_in_dir(database)?;
                register_tokenizers(&index);
                let fields = fields_from_schema(&index.schema())?;
                (index, fields, existing)
            } else {
                let (index, fields) = create_index(database, false)?;
                let fresh = VaultMeta {
                    root: root_text,
                    version: NOTES_VERSION,
                    redaction_rule_version: REDACTION_RULE_VERSION,
                    smart: options.exclude_private || options.exclude_generated,
                    fingerprints: HashMap::new(),
                };
                (index, fields, fresh)
            };

        let outdated =
            meta.version != NOTES_VERSION || meta.redaction_rule_version != REDACTION_RULE_VERSION;
        if outdated && index.schema() != build_schema(false).0 {
            if let Some(counts) = Self::replace_older_layout(&index, database, &root, options)? {
                return Ok(counts);
            }
        }
        let filter = notes::VaultFilter::from_root(&root, options)?;
        let mut previous = std::mem::take(&mut meta.fingerprints);
        if outdated {
            previous.clear();
        }
        let mut next_fingerprints = HashMap::with_capacity(previous.len());
        let mut counts = Refresh::default();
        let mut changed_files = Vec::new();

        for entry in walkdir::WalkDir::new(&root)
            .follow_links(false)
            .into_iter()
            .filter_entry(|entry| filter.allow_entry(&root, entry))
        {
            let entry = entry.context("scan vault (index left unchanged)")?;
            let file = entry.path();
            if !entry.file_type().is_file()
                || !file
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
            {
                continue;
            }
            let path = notes::relative(&root, file)?;
            let meta_fs = entry.metadata()?;
            let stamp = notes::fingerprint(&meta_fs)?;
            let old = previous.remove(&path);
            if old.as_deref() == Some(stamp.as_str()) {
                counts.unchanged += 1;
                next_fingerprints.insert(path, stamp);
                continue;
            }
            changed_files.push(ChangedFile {
                file: file.to_path_buf(),
                path,
                stamp,
                mtime: notes::mtime(&meta_fs)?,
                size: meta_fs.len(),
                existed: old.is_some(),
            });
        }

        // Fast path: nothing changed and meta already exists on disk.
        // Still run lightweight orphan GC (<0.1 ms when clean) so no-op refreshes
        // reclaim dead segments left behind by earlier restarts or reloads.
        if changed_files.is_empty() && previous.is_empty() && !outdated && meta_path.is_file() {
            let _ = crate::ops_memory::gc_tantivy_index_dir(
                database,
                &index,
                std::time::Duration::from_secs(60),
            );
            return Ok(counts);
        }

        // Acquire Tantivy's exclusive writer lock BEFORE spawning parallel worker threads to
        // read and redact every changed note. When another `memento search index` or daemon
        // upgrade is already in progress, this fails immediately with `LockBusy` instead of
        // burning 400%+ CPU parsing thousands of files only to discard the work.
        let (threads, heap_budget) = if changed_files.len() > 500 {
            let t = std::thread::available_parallelism()
                .map(|n| n.get().min(6))
                .unwrap_or(2);
            (t, t * 32 * 1024 * 1024)
        } else {
            (1, 20 * 1024 * 1024)
        };
        let mut writer = index.writer_with_num_threads(threads, heap_budget)?;
        writer.set_merge_policy(crate::ops_memory::compact_merge_policy());

        // Read & parse changed files in parallel across available CPU cores.
        let parsed_batch: Vec<(ChangedFile, Option<notes::ParsedNoteOwned>)> = if changed_files
            .len()
            > 32
        {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(4);
            let chunk_size = changed_files.len().div_ceil(workers);
            let mut chunks: Vec<Vec<ChangedFile>> = Vec::with_capacity(workers);
            let mut iter = changed_files.into_iter();
            loop {
                let batch: Vec<_> = iter.by_ref().take(chunk_size).collect();
                if batch.is_empty() {
                    break;
                }
                chunks.push(batch);
            }
            let mut outputs = Vec::new();
            std::thread::scope(|scope| -> Result<()> {
                let handles: Vec<_> = chunks
                        .into_iter()
                        .map(|batch| {
                            let filter_ref = &filter;
                            scope.spawn(
                                move || -> Result<Vec<(ChangedFile, Option<notes::ParsedNoteOwned>)>> {
                                    let mut local = Vec::with_capacity(batch.len());
                                    for item in batch {
                                        let parsed = read_and_parse_file(&item, filter_ref)?;
                                        local.push((item, parsed));
                                    }
                                    Ok(local)
                                },
                            )
                        })
                        .collect();
                for handle in handles {
                    let part = handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("vault indexer worker panicked"))??;
                    outputs.extend(part);
                }
                Ok(())
            })?;
            outputs
        } else {
            let mut outputs = Vec::with_capacity(changed_files.len());
            for item in changed_files {
                let parsed = read_and_parse_file(&item, &filter)?;
                outputs.push((item, parsed));
            }
            outputs
        };

        if outdated {
            // Searches keep the old notes until the commit below replaces them all at once.
            writer.delete_all_documents()?;
        }

        for (item, maybe_parsed) in parsed_batch {
            if item.existed {
                writer.delete_term(Term::from_field_text(fields.path_exact, &item.path));
            }
            let Some(parsed) = maybe_parsed else {
                if item.existed {
                    counts.deleted += 1;
                }
                continue;
            };
            let tags: Vec<String> = serde_json::from_str(&parsed.tags_json)?;
            let links: Vec<String> = serde_json::from_str(&parsed.links_json)?;

            let mut doc = TantivyDocument::new();
            doc.add_text(fields.path_exact, &parsed.path);
            doc.add_text(fields.path_ci, parsed.path.to_lowercase());
            doc.add_text(fields.title, &parsed.title);
            doc.add_text(fields.title_ci, parsed.title.to_lowercase());
            doc.add_text(fields.body, &parsed.body);
            doc.add_text(fields.path_text, &parsed.path);
            doc.add_text(fields.tags_text, &parsed.tags_text);
            doc.add_text(fields.dir_ci, parsed.dir.to_lowercase());
            doc.add_text(fields.dir_exact, &parsed.dir);
            doc.add_text(fields.subdir_ci, parsed.subdir.to_lowercase());
            doc.add_text(fields.subdir_exact, &parsed.subdir);
            doc.add_text(fields.ext_ci, "md");
            for tag in &tags {
                doc.add_text(fields.tags_ci, tag.to_lowercase());
                doc.add_text(fields.tags_exact, tag);
            }
            let mut link_targets = HashSet::new();
            for link in &links {
                doc.add_text(fields.links, link);
                notes::link_candidates(link, &mut link_targets);
            }
            for target in link_targets {
                doc.add_text(fields.links_target_ci, target.to_lowercase());
            }
            doc.add_i64(fields.mtime, parsed.mtime);
            if let (Some(field), Some(ts)) = (fields.doc_date, parsed.doc_date) {
                doc.add_i64(field, ts);
            }
            doc.add_i64(fields.links_count, parsed.links_count as i64);
            doc.add_i64(fields.size, parsed.size as i64);
            doc.add_text(fields.excerpt, &parsed.excerpt);
            if fields.unfolded_copy.is_some() || fields.stemmed_copy.is_some() {
                let copy_src = format!("{}\n{}", parsed.title, parsed.body);
                if let Some(unfolded_field) = fields.unfolded_copy {
                    let unfolded = extract_accented_tokens(&copy_src);
                    if !unfolded.is_empty() {
                        doc.add_text(unfolded_field, unfolded);
                    }
                }
                if let Some(stem_field) = fields.stemmed_copy {
                    let stemmed =
                        crate::lang_stem::build_stemmed_copy_field(&copy_src, None, false, 1024);
                    if !stemmed.is_empty() {
                        doc.add_text(stem_field, stemmed);
                    }
                }
            }

            writer.add_document(doc)?;
            next_fingerprints.insert(parsed.path, parsed.stamp);
            if item.existed {
                counts.updated += 1;
            } else {
                counts.added += 1;
            }
        }

        for (removed_path, _) in previous {
            writer.delete_term(Term::from_field_text(fields.path_exact, &removed_path));
            counts.deleted += 1;
        }

        writer.commit()?;
        if outdated {
            crate::ops_memory::expunge_deleted_segments(&index, &mut writer);
            let _ = writer.wait_merging_threads();
        } else if counts.added + counts.updated > 500 {
            let _ = writer.wait_merging_threads();
        } else {
            drop(writer);
        }
        let gc_age = if outdated {
            std::time::Duration::ZERO
        } else {
            std::time::Duration::from_secs(60)
        };
        let _ = crate::ops_memory::gc_tantivy_index_dir(database, &index, gc_age);

        meta.version = NOTES_VERSION;
        meta.redaction_rule_version = REDACTION_RULE_VERSION;
        meta.smart = options.exclude_private || options.exclude_generated;
        meta.fingerprints = next_fingerprints;
        let tmp_root = database.join(".vault_root.txt.tmp");
        fs::write(&tmp_root, &meta.root)?;
        fs::rename(&tmp_root, &root_path)?;
        let tmp_meta = database.join(".vault_meta.json.tmp");
        fs::write(&tmp_meta, serde_json::to_vec(&meta)?)?;
        fs::rename(&tmp_meta, &meta_path)?;
        if outdated || counts.added + counts.updated > 500 {
            crate::ops_memory::release_os_memory();
        }
        Ok(counts)
    }

    /// Make the index anew when its layout lacks fields that searches use now. Searches keep the
    /// old index until the new one takes its place. Returns nothing if the old one must stay: it
    /// shares its folder with other files, or Windows cannot move it while a daemon has it open.
    fn replace_older_layout(
        index: &Index,
        database: &Path,
        root: &Path,
        options: &RefreshOptions,
    ) -> Result<Option<Refresh>> {
        if !holds_only_an_index(database)? {
            return Ok(None);
        }
        // Holding the writer keeps another refresh from doing the same at the same time.
        let writer: tantivy::IndexWriter = index.writer_with_num_threads(1, 20 * 1024 * 1024)?;
        let database = database.canonicalize()?;
        let name = database.file_name().context("vault index has no name")?;
        let beside = |suffix: &str| {
            let mut name = name.to_owned();
            name.push(suffix);
            database.with_file_name(name)
        };
        let (fresh, old) = (beside(".memento-rebuild"), beside(".memento-replaced"));
        for leftover in [&fresh, &old] {
            if leftover.exists() {
                fs::remove_dir_all(leftover)?;
            }
        }
        let counts = Self::refresh_with_options(&fresh, root, options)?;
        drop(writer);
        if fs::rename(&database, &old).is_err() {
            fs::remove_dir_all(&fresh)?;
            return Ok(None);
        }
        if let Err(error) = fs::rename(&fresh, &database) {
            fs::rename(&old, &database)?;
            return Err(error).context("put the new vault index in place");
        }
        fs::remove_dir_all(&old)?;
        Ok(Some(counts))
    }

    /// Open a vault index in read-only mode without refreshing it on disk.
    pub fn open(database: &Path) -> Result<Self> {
        let index = Index::open_in_dir(database).with_context(|| {
            format!(
                "open vault index {}; run 'memento search index' first",
                database.display()
            )
        })?;
        register_tokenizers(&index);
        let fields = fields_from_schema(&index.schema())?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        Ok(Self {
            dir: database.to_path_buf(),
            index,
            reader,
            fields,
        })
    }

    /// Returns `(root, options, tracked_note_count)` when `database` has a persisted
    /// `vault_meta.json` whose `NOTES_VERSION` or `REDACTION_RULE_VERSION` is outdated and
    /// whose root directory exists on disk.
    pub fn outdated_refresh_plan(database: &Path) -> Option<(PathBuf, RefreshOptions, usize)> {
        let meta_path = database.join(META_FILENAME);
        let meta = fs::read(&meta_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<VaultMeta>(&bytes).ok())?;
        let outdated =
            meta.version != NOTES_VERSION || meta.redaction_rule_version != REDACTION_RULE_VERSION;
        let root = PathBuf::from(&meta.root);
        if !outdated || !root.is_dir() {
            return None;
        }
        let opts = if meta.smart {
            RefreshOptions::smart_vault()
        } else {
            RefreshOptions::default()
        };
        Some((root, opts, meta.fingerprints.len()))
    }

    /// Open a vault index, automatically refreshing small vaults (`<= SYNC_UPGRADE_NOTE_LIMIT`)
    /// in-place when their persisted `NOTES_VERSION` or `REDACTION_RULE_VERSION` is older than
    /// the current binary. Large vaults open immediately without blocking CLI searches; returned
    /// hits are redacted on read (`search_paged`, `search_hybrid_question`, `get`, `excerpts`)
    /// while background indexing completes the on-disk upgrade.
    pub fn open_up_to_date(database: &Path) -> Result<Self> {
        if let Some((root, opts, tracked_notes)) = Self::outdated_refresh_plan(database) {
            if tracked_notes <= SYNC_UPGRADE_NOTE_LIMIT {
                let _ = Self::refresh_with_options(database, &root, &opts);
            }
        }
        Self::open(database)
    }

    /// Returns `true` when the persisted `vault_meta.json` belongs to an older notes layout
    /// or `REDACTION_RULE_VERSION`.
    pub fn is_outdated(&self) -> bool {
        let meta_path = self.dir.join(META_FILENAME);
        let Ok(bytes) = fs::read(&meta_path) else {
            return false;
        };
        let Ok(meta) = serde_json::from_slice::<VaultMeta>(&bytes) else {
            return false;
        };
        meta.version != NOTES_VERSION || meta.redaction_rule_version != REDACTION_RULE_VERSION
    }

    /// Reload index reader to pick up newly committed segments without reopening mmap handles.
    /// Fails when the index was made anew with other fields; it must be opened again then.
    pub fn reload(&self) -> Result<()> {
        if self.index.load_metas()?.schema != self.index.schema() {
            bail!("vault index has a new layout");
        }
        self.reader.reload()?;
        Ok(())
    }

    pub fn garbage_collect_files(&self) -> Result<()> {
        let _ = crate::ops_memory::gc_tantivy_index_dir(
            &self.dir,
            &self.index,
            std::time::Duration::ZERO,
        );
        Ok(())
    }

    pub fn garbage_collect_stale_files(&self, min_untracked_age: std::time::Duration) -> usize {
        crate::ops_memory::gc_tantivy_index_dir(&self.dir, &self.index, min_untracked_age)
    }

    /// Hold a stable read snapshot (no-op guard: Tantivy readers are MVCC snapshots per Searcher).
    pub fn snapshot(&self) -> Result<impl Drop + '_> {
        struct SnapshotGuard<'a>(std::marker::PhantomData<&'a VaultIndex>);
        impl Drop for SnapshotGuard<'_> {
            fn drop(&mut self) {}
        }
        Ok(SnapshotGuard(std::marker::PhantomData))
    }

    pub fn root(&self) -> Result<PathBuf> {
        let root_path = self.dir.join(ROOT_FILENAME);
        if let Ok(text) = fs::read_to_string(&root_path) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed));
            }
        }
        let meta_path = self.dir.join(META_FILENAME);
        let meta: VaultMeta = serde_json::from_slice(&fs::read(&meta_path)?)?;
        Ok(PathBuf::from(meta.root))
    }

    pub fn total_docs(&self) -> Result<usize> {
        let searcher = self.reader.searcher();
        Ok(searcher.num_docs() as usize)
    }

    fn refresh_stale_page_from_disk(&self, notes: &mut [Note]) {
        if notes.is_empty() || notes.len() > 100 {
            return;
        }
        if let Some((root, _, _)) = Self::outdated_refresh_plan(&self.dir) {
            for note in notes.iter_mut() {
                let _ = Self::refresh_stale_note_from_disk(&root, note);
            }
        }
    }

    fn refresh_stale_note_from_disk(root: &Path, note: &mut Note) -> Option<String> {
        let disk_path = root.join(&note.path);
        let meta = fs::metadata(&disk_path).ok()?;
        if !meta.is_file() || meta.len() > 512 * 1024 {
            return None;
        }
        let raw = fs::read(&disk_path).ok()?;
        let text = String::from_utf8_lossy(&raw);
        let parsed = notes::parse_owned(
            note.path.clone(),
            &redact_secrets(&text).0,
            note.mtime,
            String::new(),
            meta.len(),
        )
        .ok()?;
        note.title = parsed.title;
        note.excerpt = parsed.excerpt;
        note.doc_date = parsed.doc_date;
        Some(parsed.body)
    }

    pub fn get(&self, path: &str) -> Result<Option<Note>> {
        let searcher = self.reader.searcher();
        let outdated_root = Self::outdated_refresh_plan(&self.dir).map(|(r, _, _)| r);
        // Prefer exact path match first, then case-insensitive match sorted by path.
        let exact_q = TermQuery::new(
            Term::from_field_text(self.fields.path_exact, path),
            IndexRecordOption::Basic,
        );
        let exact_hits = searcher.search(&exact_q, &TopDocs::with_limit(1).order_by_score())?;
        if let Some((_, addr)) = exact_hits.first() {
            let mut note = self.doc_to_note(&searcher, *addr, None, None)?;
            if let Some(ref root) = outdated_root {
                let _ = Self::refresh_stale_note_from_disk(root, &mut note);
            }
            return Ok(Some(note));
        }
        let ci_q = TermQuery::new(
            Term::from_field_text(self.fields.path_ci, &path.to_lowercase()),
            IndexRecordOption::Basic,
        );
        let ci_hits = searcher.search(&ci_q, &TopDocs::with_limit(16).order_by_score())?;
        let mut notes = Vec::with_capacity(ci_hits.len());
        for (_, addr) in ci_hits {
            notes.push(self.doc_to_note(&searcher, addr, None, None)?);
        }
        notes.sort_by(|a, b| a.path.cmp(&b.path));
        let mut chosen = notes.into_iter().next();
        if let (Some(ref root), Some(ref mut note)) = (&outdated_root, &mut chosen) {
            let _ = Self::refresh_stale_note_from_disk(root, note);
        }
        Ok(chosen)
    }

    /// Retrieve an ordered snapshot of all matching notes. Pass a blank query for browsing.
    pub fn search(
        &self,
        query: &str,
        filters: &Filters<'_>,
        sort: Option<Sort>,
        backlink: Option<&str>,
    ) -> Result<Vec<Note>> {
        let paged = self.search_paged(query, filters, sort, backlink, 0, None, false)?;
        Ok(paged.notes)
    }

    /// Fast Block-Max WAND paged search with columnar fast-field sorting & facets.
    #[allow(clippy::too_many_arguments)]
    pub fn search_paged(
        &self,
        raw_query: &str,
        filters: &Filters<'_>,
        sort: Option<Sort>,
        backlink: Option<&str>,
        offset: usize,
        limit: Option<usize>,
        include_facets: bool,
    ) -> Result<PagedSearch> {
        let searcher = self.reader.searcher();
        let filter_clauses = self.build_filter_clauses(&searcher, filters, backlink)?;

        if raw_query.trim().is_empty() {
            let mut paged = self.execute_query_paged(
                &searcher,
                None,
                &filter_clauses,
                sort,
                offset,
                limit,
                include_facets,
            )?;
            self.refresh_stale_page_from_disk(&mut paged.notes);
            return Ok(paged);
        }

        let terms = query::Terms::parse(raw_query);
        if terms.is_empty() {
            return Ok(PagedSearch {
                total: 0,
                notes: Vec::new(),
                dir_counts: include_facets.then(BTreeMap::new),
                tag_counts: include_facets.then(BTreeMap::new),
            });
        }

        // Strip stopwords up front for 4+ word unquoted natural-language queries.
        let primary_terms = if terms.0.len() >= 4 && !terms.0.iter().any(|t| t.phrase) {
            terms
                .without_stopwords()
                .filter(|stripped| stripped.0.len() >= 2)
                .unwrap_or_else(|| terms.clone())
        } else {
            terms.clone()
        };

        let primary_q = self.build_terms_query(&searcher, &primary_terms, false);
        let rerank_limit = if sort.is_none() && offset == 0 {
            limit.map(|l| {
                if l > 0 {
                    l.saturating_mul(3).clamp(24, 96)
                } else {
                    0
                }
            })
        } else {
            limit
        };
        let mut page = self.execute_query_paged(
            &searcher,
            Some(primary_q),
            &filter_clauses,
            sort,
            offset,
            rerank_limit,
            include_facets,
        )?;
        if page.total > 0 {
            if sort.is_none() && offset == 0 && !page.notes.is_empty() {
                rerank_interactive_page(&mut page.notes, raw_query, &primary_terms);
                if let Some(lim) = limit {
                    page.notes.truncate(lim);
                }
            }
            self.refresh_stale_page_from_disk(&mut page.notes);
            return Ok(page);
        }

        // If 3-word query with stopwords missed, try stopword-stripped before relaxing.
        if let Some(stripped) = terms.without_stopwords() {
            let stripped_q = self.build_terms_query(&searcher, &stripped, false);
            let mut stripped_page = self.execute_query_paged(
                &searcher,
                Some(stripped_q),
                &filter_clauses,
                sort,
                offset,
                rerank_limit,
                include_facets,
            )?;
            if stripped_page.total > 0 {
                if sort.is_none() && offset == 0 && !stripped_page.notes.is_empty() {
                    rerank_interactive_page(&mut stripped_page.notes, raw_query, &stripped);
                    if let Some(lim) = limit {
                        stripped_page.notes.truncate(lim);
                    }
                }
                self.refresh_stale_page_from_disk(&mut stripped_page.notes);
                return Ok(stripped_page);
            }
        }

        // Native Levenshtein FST fuzzy + right-to-left relaxation ladder (exact before fuzzy at each length).
        for (idx, relaxed) in terms.relaxations().enumerate() {
            if idx > 0 {
                let strict_q = self.build_terms_query(&searcher, &relaxed, false);
                let mut hits = self.execute_query_paged(
                    &searcher,
                    Some(strict_q),
                    &filter_clauses,
                    sort,
                    offset,
                    limit,
                    include_facets,
                )?;
                if hits.total > 0 {
                    self.refresh_stale_page_from_disk(&mut hits.notes);
                    return Ok(hits);
                }
            }
            if relaxed.0.iter().any(|t| query::edit_budget(t) > 0) {
                let fuzzy_q = self.build_terms_query(&searcher, &relaxed, true);
                let mut hits = self.execute_query_paged(
                    &searcher,
                    Some(fuzzy_q),
                    &filter_clauses,
                    sort,
                    offset,
                    limit,
                    include_facets,
                )?;
                if hits.total > 0 {
                    self.refresh_stale_page_from_disk(&mut hits.notes);
                    return Ok(hits);
                }
            }
        }

        Ok(PagedSearch {
            total: 0,
            notes: Vec::new(),
            dir_counts: include_facets.then(BTreeMap::new),
            tag_counts: include_facets.then(BTreeMap::new),
        })
    }

    /// Lightweight count-only query (zero docstore reads).
    pub fn count(
        &self,
        raw_query: &str,
        filters: &Filters<'_>,
        backlink: Option<&str>,
    ) -> Result<usize> {
        let paged = self.search_paged(raw_query, filters, None, backlink, 0, Some(0), false)?;
        Ok(paged.total)
    }

    /// Bounded search for agent questions.
    pub fn search_question(&self, question: &str, limit: usize) -> Result<Vec<Note>> {
        self.search_hybrid_question(question, &[], limit)
    }

    /// Single-pass Block-Max WAND hybrid question retrieval combining:
    /// 1. Conjunctive (AND) inflectional concept match (boosted)
    /// 2. Phrase proximity with slop=10 on title & body (boosted)
    /// 3. Disjunctive BM25F (title=10, tags=6, path=4, body=1)
    /// 4. Learned Eigenvector / spectral semantic expansion terms weighted directly in WAND!
    pub fn search_hybrid_question(
        &self,
        question: &str,
        semantic_terms: &[(String, f64)],
        limit: usize,
    ) -> Result<Vec<Note>> {
        let limit = limit.clamp(1, 64);
        let plan = query::question_plan(question);
        if plan.term_groups.is_empty() && plan.phrases.is_empty() && semantic_terms.is_empty() {
            return Ok(Vec::new());
        }

        let searcher = self.reader.searcher();
        let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();

        // 1. Disjunctive BM25F across all content concept groups & exact phrases.
        let mut conj_parts: Vec<Box<dyn Query>> = Vec::new();
        for phrase_words in &plan.phrases {
            let pq = self.multi_field_phrase(phrase_words, 0);
            clauses.push((
                Occur::Should,
                Box::new(BoostQuery::new(pq.box_clone(), 4.0)),
            ));
            conj_parts.push(pq);
        }
        for group in &plan.term_groups {
            let group_subs: Vec<Box<dyn Query>> = group
                .iter()
                .map(|variant| self.multi_field_exact_term(variant))
                .collect();
            let group_q: Box<dyn Query> = if group_subs.len() == 1 {
                group_subs.into_iter().next().unwrap()
            } else {
                Box::new(BooleanQuery::union(group_subs))
            };
            clauses.push((Occur::Should, group_q.box_clone()));
            conj_parts.push(group_q);
        }

        // 2. Conjunctive consensus boost (rewards documents matching ALL concepts).
        if conj_parts.len() >= 2 {
            clauses.push((
                Occur::Should,
                Box::new(BoostQuery::new(
                    Box::new(BooleanQuery::intersection(conj_parts)),
                    4.5,
                )),
            ));
        }

        // 3. Phrase proximity boost (slop=10) when 2..=6 terms.
        if (2..=6).contains(&plan.content_terms.len()) && plan.phrases.is_empty() {
            let prox = self.multi_field_phrase(&plan.content_terms, 10);
            clauses.push((Occur::Should, Box::new(BoostQuery::new(prox, 3.5))));
        }

        // 4. Eigenvector / spectral semantic expansion injected directly into the SAME Block-Max WAND query!
        let mut seen_sem = HashSet::new();
        for (raw_term, weight) in semantic_terms.iter().take(12) {
            if *weight <= 0.0 {
                continue;
            }
            let folded = query::fold_lowercase(raw_term);
            if folded.chars().count() < 3
                || query::is_stopword(&folded)
                || !seen_sem.insert(folded.clone())
            {
                continue;
            }
            let boost = (*weight as f32 * 2.4).clamp(0.25, 3.0);
            let q = self.multi_field_exact_term(&folded);
            clauses.push((Occur::Should, Box::new(BoostQuery::new(q, boost))));
        }

        if clauses.is_empty() {
            return Ok(Vec::new());
        }

        let hybrid_query: Arc<dyn Query> = Arc::new(BooleanQuery::new(clauses));
        let pool = (limit * 3).clamp(16, 64);
        let top_docs = searcher.search(
            hybrid_query.as_ref(),
            &TopDocs::with_limit(pool).order_by_score(),
        )?;

        if top_docs.is_empty() {
            let fallback = self.search_paged(
                question,
                &Filters::default(),
                None,
                None,
                0,
                Some(limit),
                false,
            )?;
            return Ok(fallback.notes);
        }

        let max_bm25 = top_docs
            .first()
            .map(|(s, _)| *s as f64)
            .unwrap_or(1.0)
            .max(1e-6);
        let folded_query = query::fold_lowercase(question.trim());

        let now_secs = crate::freshness::now_unix_secs();
        let mut ranked: Vec<(f64, Note)> = Vec::with_capacity(top_docs.len());
        for (raw_score, addr) in top_docs {
            let mut note = self.doc_to_note(
                &searcher,
                addr,
                Some(raw_score as f64),
                Some(Arc::clone(&hybrid_query)),
            )?;
            let rel_bm25 = (raw_score as f64 / max_bm25).clamp(0.0, 1.0);
            let abs_bm25 = (raw_score as f64 / (raw_score as f64 + 12.0)).clamp(0.0, 1.0);
            let coverage = note_term_coverage(&note, &plan.content_terms);
            let title_folded = query::fold_lowercase(&note.title);
            let stem_folded = Path::new(&note.path)
                .file_stem()
                .and_then(|s| s.to_str())
                .map(query::fold_lowercase)
                .unwrap_or_default();
            let exact_bonus = if !folded_query.is_empty()
                && (title_folded == folded_query || stem_folded == folded_query)
            {
                0.20
            } else if !plan.content_terms.is_empty()
                && plan
                    .content_terms
                    .iter()
                    .all(|t| title_folded.contains(t) || stem_folded.contains(t))
            {
                0.10
            } else {
                0.0
            };
            let link_bonus = if note.links.len() >= 3 && coverage >= 0.5 {
                0.02 * (note.links.len().min(20) as f64 / 20.0)
            } else {
                0.0
            };
            let base_score = ((0.50 * rel_bm25 + 0.30 * abs_bm25) * (0.55 + 0.45 * coverage)
                + exact_bonus
                + link_bonus)
                .clamp(0.0, 1.0);
            let eff_ts = crate::freshness::effective_document_timestamp_at(
                &note.path,
                Some(&note.title),
                note.doc_date,
                note.mtime,
                now_secs,
            );
            let final_score = crate::freshness::blend_freshness(
                base_score,
                eff_ts,
                now_secs,
                crate::freshness::VAULT_HALF_LIFE_DAYS,
                crate::freshness::VAULT_FRESHNESS_WEIGHT,
            )
            .clamp(0.0, 1.0);
            note.score = Some(final_score);
            ranked.push((final_score, note));
        }

        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.path.cmp(&b.1.path)));
        let mut out: Vec<Note> = ranked.into_iter().take(limit).map(|(_, n)| n).collect();
        if let Some((root, _, _)) = Self::outdated_refresh_plan(&self.dir) {
            for note in &mut out {
                let _ = Self::refresh_stale_note_from_disk(&root, note);
            }
        }
        Ok(out)
    }

    /// Populate highlighted title/body snippets directly from Tantivy's SnippetGenerator.
    pub fn excerpts(&self, page: &mut [Note]) -> Result<()> {
        self.excerpts_with_redaction(page, false)
    }

    pub(crate) fn excerpts_with_redaction(
        &self,
        page: &mut [Note],
        force_redact_body: bool,
    ) -> Result<()> {
        if page.is_empty() {
            return Ok(());
        }
        let searcher = self.reader.searcher();
        let outdated_root = Self::outdated_refresh_plan(&self.dir).map(|(r, _, _)| r);
        let outdated = force_redact_body || outdated_root.is_some() || self.is_outdated();
        // Cache generators by query pointer since all notes on a page share one query.
        let mut cached_ptr: Option<*const dyn Query> = None;
        let mut title_gen: Option<SnippetGenerator> = None;
        let mut body_gen: Option<SnippetGenerator> = None;

        for note in page.iter_mut() {
            let fresh_body = outdated_root
                .as_ref()
                .and_then(|root| Self::refresh_stale_note_from_disk(root, note));
            let (Some(addr), Some(query_arc)) = (note.doc_address, note.highlight_query.as_ref())
            else {
                continue;
            };
            let ptr = Arc::as_ptr(query_arc);
            if cached_ptr != Some(ptr) {
                let mut tg =
                    SnippetGenerator::create(&searcher, query_arc.as_ref(), self.fields.title)?;
                tg.set_max_num_chars(240);
                let mut bg =
                    SnippetGenerator::create(&searcher, query_arc.as_ref(), self.fields.body)?;
                bg.set_max_num_chars(340);
                title_gen = Some(tg);
                body_gen = Some(bg);
                cached_ptr = Some(ptr);
            }
            let doc: TantivyDocument = searcher.doc(addr)?;
            let mut count = 0usize;
            if let Some(tg) = title_gen.as_ref() {
                // Always redact full title BEFORE Tantivy slices fragments or injects \u{f}/\u{e}
                // highlight markers, so stale pre-upgrade indexes can never leak secrets in
                // `highlights.title` when a query matches inside a secret expression.
                let clean_title = if fresh_body.is_some() {
                    note.title.clone()
                } else {
                    let raw_title = doc
                        .get_first(self.fields.title)
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    redact_secrets(raw_title).0
                };
                let snip = tg.snippet(&clean_title);
                if !snip.highlighted().is_empty() {
                    count += snip.highlighted().len();
                    note.title_match = Some(format_snippet_markers(&snip));
                }
            }
            if let Some(bg) = body_gen.as_ref() {
                let snip = if let Some(ref disk_body) = fresh_body {
                    bg.snippet(disk_body)
                } else if outdated {
                    let raw_body = doc
                        .get_first(self.fields.body)
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    let clean_body = redact_secrets(raw_body).0;
                    bg.snippet(&clean_body)
                } else {
                    bg.snippet_from_doc(&doc)
                };
                if !snip.highlighted().is_empty() {
                    count += snip.highlighted().len();
                    let (clean_frag, did_redact) = redact_secrets(snip.fragment());
                    note.body_match = Some(if did_redact {
                        clean_frag
                    } else {
                        format_snippet_markers(&snip)
                    });
                }
            }
            // If matched only in path or tags, still report at least 1 match.
            note.match_count = Some(count.max(1));
        }
        Ok(())
    }

    fn multi_field_exact_term(&self, folded: &str) -> Box<dyn Query> {
        let q_title = BoostQuery::new(
            Box::new(TermQuery::new(
                Term::from_field_text(self.fields.title, folded),
                IndexRecordOption::WithFreqs,
            )),
            10.0,
        );
        let q_tags = BoostQuery::new(
            Box::new(TermQuery::new(
                Term::from_field_text(self.fields.tags_text, folded),
                IndexRecordOption::WithFreqs,
            )),
            6.0,
        );
        let q_path = BoostQuery::new(
            Box::new(TermQuery::new(
                Term::from_field_text(self.fields.path_text, folded),
                IndexRecordOption::WithFreqs,
            )),
            4.0,
        );
        let q_body = TermQuery::new(
            Term::from_field_text(self.fields.body, folded),
            IndexRecordOption::WithFreqs,
        );
        Box::new(BooleanQuery::union(vec![
            Box::new(q_title),
            Box::new(q_tags),
            Box::new(q_path),
            Box::new(q_body),
        ]))
    }

    fn multi_field_phrase(&self, words: &[String], slop: u32) -> Box<dyn Query> {
        if words.len() == 1 {
            return self.multi_field_exact_term(&words[0]);
        }
        let make = |field: Field, boost: f32| -> Box<dyn Query> {
            let terms: Vec<(usize, Term)> = words
                .iter()
                .enumerate()
                .map(|(i, w)| (i, Term::from_field_text(field, w)))
                .collect();
            let pq = PhraseQuery::new_with_offset_and_slop(terms, slop);
            Box::new(BoostQuery::new(Box::new(pq), boost))
        };
        Box::new(BooleanQuery::union(vec![
            make(self.fields.title, 4.0),
            make(self.fields.path_text, 2.0),
            make(self.fields.body, 1.0),
        ]))
    }

    /// Accent-preserving phrase match built by intersecting the folded positional phrase on
    /// primary fields (`title`/`path_text`/`body`) with `WithFreqs` exact accented term matches
    /// in `unfolded_copy`. Preserves exact-accent > folded-phrase ranking with zero `.pos` bytes
    /// stored on `unfolded_copy`.
    fn accented_phrase_boost(
        &self,
        folded_words: &[String],
        raw_unfolded_words: &[String],
        slop: u32,
    ) -> Option<Box<dyn Query>> {
        let unfolded_field = self.fields.unfolded_copy?;
        if folded_words.len() < 2 {
            return None;
        }
        let mut accented_terms: Vec<Box<dyn Query>> = Vec::new();
        let mut seen = HashSet::new();
        for w in raw_unfolded_words {
            if !w.is_empty() && !w.is_ascii() && seen.insert(w.as_str()) {
                accented_terms.push(Box::new(TermQuery::new(
                    Term::from_field_text(unfolded_field, w),
                    IndexRecordOption::WithFreqs,
                )));
            }
        }
        if accented_terms.is_empty() {
            return None;
        }
        let mut parts: Vec<Box<dyn Query>> = Vec::with_capacity(1 + accented_terms.len());
        parts.push(self.multi_field_phrase(folded_words, slop));
        parts.extend(accented_terms);
        Some(Box::new(BooleanQuery::intersection(parts)))
    }

    fn multi_field_prefix(&self, searcher: &Searcher, prefix: &str) -> Box<dyn Query> {
        let mut clauses: Vec<Box<dyn Query>> = Vec::new();
        for (field, boost) in [
            (self.fields.title, 10.0_f32),
            (self.fields.tags_text, 6.0_f32),
            (self.fields.path_text, 4.0_f32),
            (self.fields.body, 1.0_f32),
        ] {
            let terms = expand_fst_prefix(searcher, field, prefix, MAX_PREFIX_EXPANSIONS);
            if terms.is_empty() {
                continue;
            }
            let sub: Box<dyn Query> = if terms.len() == 1 {
                Box::new(TermQuery::new(
                    terms.into_iter().next().unwrap(),
                    IndexRecordOption::WithFreqs,
                ))
            } else {
                Box::new(BooleanQuery::new_multiterms_query(terms))
            };
            clauses.push(Box::new(BoostQuery::new(sub, boost)));
        }
        if clauses.is_empty() {
            // Fall back to exact term query (will match 0 docs cleanly).
            self.multi_field_exact_term(prefix)
        } else {
            Box::new(BooleanQuery::union(clauses))
        }
    }

    fn multi_field_fuzzy(
        &self,
        searcher: &Searcher,
        folded: &str,
        distance: u8,
        prefix: bool,
    ) -> Box<dyn Query> {
        let mut clauses: Vec<Box<dyn Query>> = Vec::new();
        for (field, boost) in [
            (self.fields.title, 10.0_f32),
            (self.fields.tags_text, 6.0_f32),
            (self.fields.path_text, 4.0_f32),
            (self.fields.body, 1.0_f32),
        ] {
            let term = Term::from_field_text(field, folded);
            let fq = if prefix {
                FuzzyTermQuery::new_prefix(term, distance, true)
            } else {
                FuzzyTermQuery::new(term, distance, true)
            };
            let expanded = expand_fst_fuzzy(searcher, field, &fq, 32);
            if expanded.is_empty() {
                continue;
            }
            let sub: Box<dyn Query> = if expanded.len() == 1 {
                Box::new(TermQuery::new(
                    expanded.into_iter().next().unwrap(),
                    IndexRecordOption::WithFreqs,
                ))
            } else {
                Box::new(BooleanQuery::new_multiterms_query(expanded))
            };
            clauses.push(Box::new(BoostQuery::new(sub, boost)));
        }
        if clauses.is_empty() {
            self.multi_field_exact_term(folded)
        } else {
            Box::new(BooleanQuery::union(clauses))
        }
    }

    fn build_terms_query(
        &self,
        searcher: &Searcher,
        terms: &query::Terms,
        fuzzy: bool,
    ) -> Arc<dyn Query> {
        Arc::new(BooleanQuery::new(
            self.build_terms_clauses(searcher, terms, fuzzy),
        ))
    }

    /// Like [`Self::build_terms_query`], but satisfied by `required` of the terms.
    fn build_query_requiring(
        &self,
        searcher: &Searcher,
        terms: &query::Terms,
        fuzzy: bool,
        required: usize,
    ) -> Arc<dyn Query> {
        let clauses = self.build_terms_clauses(searcher, terms, fuzzy);
        let (needed, mut optional): (Vec<_>, Vec<_>) = clauses
            .into_iter()
            .partition(|(occur, _)| *occur == Occur::Must);
        let required = required.min(needed.len());
        let needed = needed.into_iter().map(|(_, clause)| clause).collect();
        optional.push((
            Occur::Must,
            Box::new(BooleanQuery::union_with_minimum_required_clauses(
                needed, required,
            )),
        ));
        Arc::new(BooleanQuery::new(optional))
    }

    /// Snowball stemmers to try for a query word, with the boost of a match.
    fn stem_languages(&self, detected: DetectedLang, boost: f32) -> Vec<(DetectedLang, f32)> {
        let mut langs = vec![(detected, boost)];
        if self.fields.passage.is_some() {
            langs.extend(
                PASSAGE_QUERY_LANGS
                    .iter()
                    .map(|&(lang, boost)| (DetectedLang::Snowball(lang), boost))
                    .filter(|(lang, _)| *lang != detected),
            );
        }
        langs
    }

    fn build_terms_clauses(
        &self,
        searcher: &Searcher,
        terms: &query::Terms,
        fuzzy: bool,
    ) -> Vec<(Occur, Box<dyn Query>)> {
        let len = terms.0.len();
        let full_raw: String = terms
            .0
            .iter()
            .map(|t| t.raw.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let detected_lang = crate::lang_stem::detect_language(&full_raw);
        let use_accent_tiers = detected_lang.uses_accent_tiers() || !full_raw.is_ascii();
        let is_cjk = detected_lang == crate::lang_stem::DetectedLang::Cjk;

        // Language-aware Fibonacci relevance cascade (1 -> 2 -> 3 -> 5 -> 8 -> 13 -> 21 -> 34 -> 55),
        // highest is ALWAYS the most exact, all combined via OR / SHOULD:
        //   - Accented languages (PT, ES, FR, DE, IT, etc.) or non-ASCII queries:
        //       ^55 Exact phrase WITH stopwords, NO accent folding (`unfolded_copy`, slop=0)
        //       ^34 Exact phrase WITH stopwords, WITH accent folding (primary fields, slop=0)
        //       ^21 Stopword-stripped phrase, NO accent folding, `slop=2` (`unfolded_copy`, NIAH)
        //       ^13 Stopword-stripped phrase, WITH accent folding, `slop=2` (primary fields, NIAH)
        //       ^8  Stemmed phrase (`stemmed_copy`, Snowball, `slop=2`, e.g. `"model adv"~2`)
        //       ^5  Exact token WITHOUT accent folding (`unfolded_copy`)
        //       ^3  Exact token WITH accent folding (primary fields)
        //       ^2  Token stemmed (`stemmed_copy`, Snowball por idioma detectado)
        //       ^1  Query-time synonyms (`config/synonyms.toml` + multilingual)
        //   - English (ASCII): skips redundant `unfolded_copy` accent tiers, keeping
        //       ^34 full phrase > ^13 content phrase~2 > ^8 stemmed phrase~2 > ^3 exact > ^2 stem > ^1 syn
        //   - Asian / CJK: skips accent folding & Snowball word stems, using positional CJK bigrams
        //       ^34 exact CJK bigram phrase (slop=0) > ^13 CJK proximity (slop=2) > ^3 bigram > ^1 syn
        let has_content_term = terms
            .0
            .iter()
            .any(|t| t.phrase || !query::is_stopword(&t.folded));
        let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(len + 18);
        for (idx, item) in terms.0.iter().enumerate() {
            // Stopwords still participate in the ^55 / ^34 full-phrase clauses below,
            // while staying optional individually so `"modelo advia"` (^13) and `"model adv"` (^8)
            // still rank cleanly below `"modelo da advia"` (^34) and `"modelo da ádvia"` (^55).
            if !item.phrase && has_content_term && query::is_stopword(&item.folded) {
                continue;
            }
            let is_last_prefix = idx + 1 == len && !item.phrase;
            let primary_q: Box<dyn Query> = if item.phrase {
                let words: Vec<String> =
                    item.folded.split_whitespace().map(str::to_owned).collect();
                self.multi_field_phrase(&words, 0)
            } else if fuzzy {
                let budget = query::edit_budget(item);
                if budget > 0 {
                    self.multi_field_fuzzy(searcher, &item.folded, budget, is_last_prefix)
                } else if is_last_prefix {
                    self.multi_field_prefix(searcher, &item.folded)
                } else {
                    self.multi_field_exact_term(&item.folded)
                }
            } else if is_last_prefix {
                self.multi_field_prefix(searcher, &item.folded)
            } else {
                self.multi_field_exact_term(&item.folded)
            };

            if item.phrase {
                clauses.push((Occur::Must, Box::new(BoostQuery::new(primary_q, 34.0))));
                if use_accent_tiers {
                    let folded_words: Vec<String> =
                        item.folded.split_whitespace().map(str::to_owned).collect();
                    let raw_words: Vec<String> = crate::lang_stem::normalize_unfolded(&item.raw)
                        .split_whitespace()
                        .map(str::to_owned)
                        .collect();
                    if let Some(aq) = self.accented_phrase_boost(&folded_words, &raw_words, 0) {
                        clauses.push((Occur::Should, Box::new(BoostQuery::new(aq, 55.0))));
                    }
                }
                continue;
            }

            // Tier ^3: Exact token WITH accent folding (primary fields)
            let mut term_or: Vec<Box<dyn Query>> = vec![Box::new(BoostQuery::new(primary_q, 3.0))];

            // Tier ^5: Exact token WITHOUT accent folding (`unfolded_copy` — non-ASCII tokens only)
            if use_accent_tiers {
                if let Some(unfolded_field) = self.fields.unfolded_copy {
                    let unfolded_tok = crate::lang_stem::normalize_unfolded(&item.raw);
                    if !unfolded_tok.is_empty() && !unfolded_tok.is_ascii() {
                        term_or.push(Box::new(BoostQuery::new(
                            Box::new(TermQuery::new(
                                Term::from_field_text(unfolded_field, &unfolded_tok),
                                IndexRecordOption::WithFreqs,
                            )),
                            5.0,
                        )));
                    }
                }
            }

            // Tier ^2 (Snowball) or ^3 (CJK bigrams): `stemmed_copy`
            if let Some(stem_field) = self.fields.stemmed_copy {
                let stem_boost = if is_cjk { 3.0 } else { 2.0 };
                let mut tried = HashSet::new();
                for (lang, boost) in self.stem_languages(detected_lang, stem_boost) {
                    let stems = crate::lang_stem::build_stemmed_copy_tokens(
                        &item.raw,
                        Some(lang),
                        false,
                        8,
                    );
                    for st in stems {
                        if !tried.insert(st.clone()) {
                            continue;
                        }
                        term_or.push(Box::new(BoostQuery::new(
                            Box::new(TermQuery::new(
                                Term::from_field_text(stem_field, &st),
                                IndexRecordOption::WithFreqs,
                            )),
                            boost,
                        )));
                    }
                }
            }

            // Plurals that Snowball stems apart ("prisão" and "prisões") still find each other.
            if self.fields.passage.is_some() {
                for variant in query::inflectional_variants(&item.raw) {
                    if variant != item.folded {
                        term_or.push(Box::new(BoostQuery::new(
                            self.multi_field_exact_term(&variant),
                            2.0,
                        )));
                    }
                }
            }

            // Tier ^1: Query-time synonyms (`config/synonyms.toml` + multilingual)
            for syn in crate::lang_stem::query_time_synonyms(&item.folded) {
                term_or.push(Box::new(BoostQuery::new(
                    self.multi_field_exact_term(&syn),
                    1.0,
                )));
            }

            let combined = if term_or.len() == 1 {
                term_or.pop().unwrap()
            } else {
                Box::new(BooleanQuery::union(term_or))
            };
            clauses.push((Occur::Must, combined));
        }

        // Phrase proximity tiers combined via OR (`Should`) alongside token queries:
        if !fuzzy && !terms.0.iter().any(|t| t.phrase) {
            if is_cjk {
                // CJK path: positional bigram phrases (`slop=0` ^34 > `slop=2` ^13)
                if let Some(stem_field) = self.fields.stemmed_copy {
                    let cjk_seq =
                        crate::lang_stem::build_stemmed_sequence(&full_raw, Some(detected_lang), 8);
                    if (2..=6).contains(&cjk_seq.len()) {
                        let exact_terms: Vec<(usize, Term)> = cjk_seq
                            .iter()
                            .enumerate()
                            .map(|(i, w)| (i, Term::from_field_text(stem_field, w)))
                            .collect();
                        clauses.push((
                            Occur::Should,
                            Box::new(BoostQuery::new(
                                Box::new(PhraseQuery::new_with_offset_and_slop(
                                    exact_terms.clone(),
                                    0,
                                )),
                                34.0,
                            )),
                        ));
                        clauses.push((
                            Occur::Should,
                            Box::new(BoostQuery::new(
                                Box::new(PhraseQuery::new_with_offset_and_slop(exact_terms, 2)),
                                13.0,
                            )),
                        ));
                    }
                }
            } else {
                let raw_unfolded: Vec<String> = terms
                    .0
                    .iter()
                    .map(|t| crate::lang_stem::normalize_unfolded(&t.raw))
                    .filter(|s| !s.is_empty())
                    .collect();
                let raw_folded: Vec<String> = terms
                    .0
                    .iter()
                    .map(|t| t.folded.clone())
                    .filter(|s| !s.is_empty())
                    .collect();
                let content_raw: Vec<&str> = terms
                    .0
                    .iter()
                    .filter(|t| !query::is_stopword(&t.folded))
                    .map(|t| t.raw.as_str())
                    .collect();
                let content_folded: Vec<String> = terms
                    .0
                    .iter()
                    .filter(|t| !query::is_stopword(&t.folded))
                    .map(|t| t.folded.clone())
                    .collect();
                let content_unfolded: Vec<String> = content_raw
                    .iter()
                    .map(|r| crate::lang_stem::normalize_unfolded(r))
                    .filter(|s| !s.is_empty())
                    .collect();

                // ^55: Full phrase WITH stopwords, NO accent folding (slop=0 — accented langs)
                if use_accent_tiers && (2..=6).contains(&raw_folded.len()) {
                    if let Some(aq) = self.accented_phrase_boost(&raw_folded, &raw_unfolded, 0) {
                        clauses.push((Occur::Should, Box::new(BoostQuery::new(aq, 55.0))));
                    }
                }
                // ^34: Full phrase WITH stopwords, WITH accent folding (slop=0)
                if (2..=6).contains(&raw_folded.len()) {
                    clauses.push((
                        Occur::Should,
                        Box::new(BoostQuery::new(
                            self.multi_field_phrase(&raw_folded, 0),
                            34.0,
                        )),
                    ));
                }

                // ^21: Stopword-stripped phrase, NO accent folding (`slop = 2` — accented langs)
                if use_accent_tiers {
                    if (2..=4).contains(&content_folded.len()) {
                        if let Some(aq) =
                            self.accented_phrase_boost(&content_folded, &content_unfolded, 2)
                        {
                            clauses.push((Occur::Should, Box::new(BoostQuery::new(aq, 21.0))));
                        }
                    }
                    if content_folded.len() >= 3 && content_folded.len() == content_unfolded.len() {
                        for (folded_pair, raw_pair) in content_folded
                            .windows(2)
                            .zip(content_unfolded.windows(2))
                            .take(6)
                        {
                            if let Some(aq) = self.accented_phrase_boost(folded_pair, raw_pair, 2) {
                                clauses.push((Occur::Should, Box::new(BoostQuery::new(aq, 13.0))));
                            }
                        }
                    }
                }

                // ^13: Stopword-stripped phrase, WITH accent folding (`slop = 2`)
                if (2..=4).contains(&content_folded.len()) {
                    clauses.push((
                        Occur::Should,
                        Box::new(BoostQuery::new(
                            self.multi_field_phrase(&content_folded, 2),
                            13.0,
                        )),
                    ));
                }
                if content_folded.len() >= 3 {
                    for pair in content_folded.windows(2).take(6) {
                        clauses.push((
                            Occur::Should,
                            Box::new(BoostQuery::new(self.multi_field_phrase(pair, 2), 8.0)),
                        ));
                    }
                }

                // ^8: Stemmed phrase (`stemmed_copy`, `slop = 2`, e.g. `"model adv"~2`)
                if let Some(stem_field) = self.fields.stemmed_copy {
                    let stemmed_seq = crate::lang_stem::build_stemmed_sequence(
                        &content_raw.join(" "),
                        Some(detected_lang),
                        8,
                    );
                    if (2..=4).contains(&stemmed_seq.len()) {
                        let pterms: Vec<(usize, Term)> = stemmed_seq
                            .iter()
                            .enumerate()
                            .map(|(i, w)| (i, Term::from_field_text(stem_field, w)))
                            .collect();
                        let pq = PhraseQuery::new_with_offset_and_slop(pterms, 2);
                        clauses.push((Occur::Should, Box::new(BoostQuery::new(Box::new(pq), 8.0))));
                    }
                    if stemmed_seq.len() >= 3 {
                        for pair in stemmed_seq.windows(2).take(6) {
                            let pterms = vec![
                                (0, Term::from_field_text(stem_field, &pair[0])),
                                (1, Term::from_field_text(stem_field, &pair[1])),
                            ];
                            let pq = PhraseQuery::new_with_offset_and_slop(pterms, 2);
                            clauses.push((
                                Occur::Should,
                                Box::new(BoostQuery::new(Box::new(pq), 5.0)),
                            ));
                        }
                    }
                }
            }
        }

        clauses
    }

    fn build_filter_clauses(
        &self,
        searcher: &Searcher,
        filters: &Filters<'_>,
        backlink: Option<&str>,
    ) -> Result<Vec<(Occur, Box<dyn Query>)>> {
        let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        if let Some(dir) = filters.dir {
            clauses.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.fields.dir_ci, &dir.to_lowercase()),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        if let Some(subdir) = filters.subdir {
            clauses.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.fields.subdir_ci, &subdir.to_lowercase()),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        if let Some(ext) = filters.ext {
            clauses.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.fields.ext_ci, &ext.to_lowercase()),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        if let Some(tag) = filters.tag {
            clauses.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.fields.tags_ci, &tag.to_lowercase()),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        if filters.since.is_some() || filters.until.is_some() {
            let lower = match filters.since {
                Some(v) => Bound::Included(Term::from_field_i64(self.fields.mtime, v)),
                None => Bound::Unbounded,
            };
            let upper = match filters.until {
                Some(v) => Bound::Excluded(Term::from_field_i64(self.fields.mtime, v)),
                None => Bound::Unbounded,
            };
            clauses.push((Occur::Must, Box::new(RangeQuery::new(lower, upper))));
        }

        // Combine has_links, min_links, max_links into one tight range on links_count.
        let mut min_l = filters.min_links;
        let mut max_l = filters.max_links;
        if let Some(has_links) = filters.has_links {
            if has_links {
                min_l = Some(min_l.map_or(1, |v| v.max(1)));
            } else {
                min_l = Some(min_l.map_or(0, |v| v.max(0)));
                max_l = Some(max_l.map_or(0, |v| v.min(0)));
            }
        }
        if min_l.is_some() || max_l.is_some() {
            let lower = match min_l {
                Some(v) => Bound::Included(Term::from_field_i64(self.fields.links_count, v)),
                None => Bound::Unbounded,
            };
            let upper = match max_l {
                Some(v) => Bound::Included(Term::from_field_i64(self.fields.links_count, v)),
                None => Bound::Unbounded,
            };
            clauses.push((Occur::Must, Box::new(RangeQuery::new(lower, upper))));
        }

        if let Some(target) = backlink {
            let mut candidates = HashSet::new();
            notes::link_candidates(target, &mut candidates);
            if !target.contains('/') && !target.to_ascii_lowercase().ends_with(".md") {
                let title_q = TermQuery::new(
                    Term::from_field_text(self.fields.title_ci, &target.trim().to_lowercase()),
                    IndexRecordOption::Basic,
                );
                let exact_hits =
                    searcher.search(&title_q, &TopDocs::with_limit(8).order_by_score())?;
                let resolved = if !exact_hits.is_empty() {
                    let mut list = Vec::with_capacity(exact_hits.len());
                    for (_, addr) in exact_hits {
                        let n = self.doc_to_note(searcher, addr, None, None)?;
                        list.push((n.path, n.title));
                    }
                    list.sort_by(|a, b| a.0.cmp(&b.0));
                    list.into_iter().next()
                } else {
                    let parsed = query::Terms::parse(target);
                    if parsed.is_empty() {
                        None
                    } else {
                        let q = self.build_terms_query(searcher, &parsed, false);
                        let top = searcher
                            .search(q.as_ref(), &TopDocs::with_limit(1).order_by_score())?;
                        match top.first() {
                            Some((_, addr)) => {
                                let n = self.doc_to_note(searcher, *addr, None, None)?;
                                Some((n.path, n.title))
                            }
                            None => None,
                        }
                    }
                };
                if let Some((path, title)) = resolved {
                    notes::link_candidates(&path, &mut candidates);
                    notes::link_candidates(&title, &mut candidates);
                }
            }
            let terms: Vec<Term> = candidates
                .into_iter()
                .map(|c| Term::from_field_text(self.fields.links_target_ci, &c.to_lowercase()))
                .collect();
            clauses.push((Occur::Must, Box::new(TermSetQuery::new(terms))));
        }

        Ok(clauses)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_query_paged(
        &self,
        searcher: &Searcher,
        text_query: Option<Arc<dyn Query>>,
        filter_clauses: &[(Occur, Box<dyn Query>)],
        sort: Option<Sort>,
        offset: usize,
        limit: Option<usize>,
        include_facets: bool,
    ) -> Result<PagedSearch> {
        let combined: Box<dyn Query> = match (&text_query, filter_clauses.is_empty()) {
            (None, true) => Box::new(AllQuery),
            (Some(tq), true) => tq.box_clone(),
            (None, false) => {
                let subs: Vec<(Occur, Box<dyn Query>)> = filter_clauses
                    .iter()
                    .map(|(o, q)| (*o, q.box_clone()))
                    .collect();
                Box::new(BooleanQuery::new(subs))
            }
            (Some(tq), false) => {
                let mut subs: Vec<(Occur, Box<dyn Query>)> =
                    Vec::with_capacity(filter_clauses.len() + 1);
                subs.push((Occur::Must, tq.box_clone()));
                for (o, q) in filter_clauses {
                    subs.push((*o, q.box_clone()));
                }
                Box::new(BooleanQuery::new(subs))
            }
        };

        let facet_collector = FacetCollector {
            dir_field: "dir_exact".to_owned(),
            tags_field: "tags_exact".to_owned(),
        };

        // Limit == Some(0): count/facets only, zero docstore reads!
        if limit == Some(0) {
            return if include_facets {
                let (total, fc) = searcher.search(combined.as_ref(), &(Count, facet_collector))?;
                Ok(PagedSearch {
                    total,
                    notes: Vec::new(),
                    dir_counts: Some(fc.dirs),
                    tag_counts: Some(fc.tags),
                })
            } else {
                let total = searcher.search(combined.as_ref(), &Count)?;
                Ok(PagedSearch {
                    total,
                    notes: Vec::new(),
                    dir_counts: None,
                    tag_counts: None,
                })
            };
        }

        // Unbounded (`--all`, `stats`, `facets`): collect all matches and sort deterministically.
        let Some(page_limit) = limit else {
            let (raw_docs, fc_opt) = if include_facets {
                let (docs, fc) =
                    searcher.search(combined.as_ref(), &(AllDocsCollector, facet_collector))?;
                (docs, Some(fc))
            } else {
                let docs = searcher.search(combined.as_ref(), &AllDocsCollector)?;
                (docs, None)
            };
            let total = raw_docs.len();
            let mut notes = Vec::with_capacity(total);
            for (score, addr) in raw_docs {
                let norm = text_query.as_ref().map(|_| normalize_bm25_score(score));
                notes.push(self.doc_to_note(searcher, addr, norm, text_query.clone())?);
            }
            sort_notes_deterministic(&mut notes, sort, text_query.is_some());
            if offset > 0 {
                if offset >= notes.len() {
                    notes.clear();
                } else {
                    notes.drain(..offset);
                }
            }
            let (dir_counts, tag_counts) = match fc_opt {
                Some(fc) => (Some(fc.dirs), Some(fc.tags)),
                None => (None, None),
            };
            return Ok(PagedSearch {
                total,
                notes,
                dir_counts,
                tag_counts,
            });
        };

        // Fast bounded Block-Max WAND / columnar fast-field paged execution!
        let fetch_n = offset.saturating_add(page_limit);
        type SearchBatchResult = (usize, Vec<(Option<f64>, DocAddress)>, Option<FacetCounts>);
        let (total, scored_addrs, fc_opt): SearchBatchResult =
            if let Some(Sort(field, descending)) = sort {
                let field_name = match field {
                    SortField::Mtime => "mtime",
                    SortField::LinksCount => "links_count",
                    SortField::Size => "size",
                };
                let order = if descending { Order::Desc } else { Order::Asc };
                // Over-fetch slightly around page boundary so ties sort identically by path.
                let window = fetch_n.saturating_add(64);
                let collector =
                    TopDocs::with_limit(window).order_by_fast_field::<i64>(field_name, order);
                if include_facets {
                    let (count, (rows, fc)) = searcher
                        .search(combined.as_ref(), &(Count, (collector, facet_collector)))?;
                    (
                        count,
                        rows.into_iter().map(|(_, addr)| (None, addr)).collect(),
                        Some(fc),
                    )
                } else {
                    let (count, rows) = searcher.search(combined.as_ref(), &(Count, collector))?;
                    (
                        count,
                        rows.into_iter().map(|(_, addr)| (None, addr)).collect(),
                        None,
                    )
                }
            } else if text_query.is_none() {
                // Blank browse with no explicit sort -> deterministic path ascending via string fast field!
                let collector = TopDocs::with_limit(page_limit)
                    .and_offset(offset)
                    .order_by_string_fast_field("path_ci", Order::Asc);
                if include_facets {
                    let (count, (rows, fc)) = searcher
                        .search(combined.as_ref(), &(Count, (collector, facet_collector)))?;
                    (
                        count,
                        rows.into_iter().map(|(_, addr)| (None, addr)).collect(),
                        Some(fc),
                    )
                } else {
                    let (count, rows) = searcher.search(combined.as_ref(), &(Count, collector))?;
                    (
                        count,
                        rows.into_iter().map(|(_, addr)| (None, addr)).collect(),
                        None,
                    )
                }
            } else {
                // Relevance-ranked search via Block-Max WAND!
                let collector = TopDocs::with_limit(page_limit)
                    .and_offset(offset)
                    .order_by_score();
                if include_facets {
                    let (count, (rows, fc)) = searcher
                        .search(combined.as_ref(), &(Count, (collector, facet_collector)))?;
                    (
                        count,
                        rows.into_iter()
                            .map(|(s, addr)| (Some(normalize_bm25_score(s)), addr))
                            .collect(),
                        Some(fc),
                    )
                } else {
                    let (count, rows) = searcher.search(combined.as_ref(), &(Count, collector))?;
                    (
                        count,
                        rows.into_iter()
                            .map(|(s, addr)| (Some(normalize_bm25_score(s)), addr))
                            .collect(),
                        None,
                    )
                }
            };

        let mut notes = Vec::with_capacity(scored_addrs.len());
        for (score, addr) in scored_addrs {
            notes.push(self.doc_to_note(searcher, addr, score, text_query.clone())?);
        }

        // Apply deterministic tie-breaking + exact offset/limit slice when sort over-fetched.
        if sort.is_some() {
            sort_notes_deterministic(&mut notes, sort, text_query.is_some());
            if offset >= notes.len() {
                notes.clear();
            } else {
                notes = notes.into_iter().skip(offset).take(page_limit).collect();
            }
        }

        let (dir_counts, tag_counts) = match fc_opt {
            Some(fc) => (Some(fc.dirs), Some(fc.tags)),
            None => (None, None),
        };
        Ok(PagedSearch {
            total,
            notes,
            dir_counts,
            tag_counts,
        })
    }

    fn doc_to_note(
        &self,
        searcher: &Searcher,
        addr: DocAddress,
        score: Option<f64>,
        highlight_query: Option<Arc<dyn Query>>,
    ) -> Result<Note> {
        let doc: TantivyDocument = searcher.doc(addr)?;
        let first_str = |f: Field| -> String {
            doc.get_first(f)
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_owned()
        };
        let all_str = |f: Field| -> Vec<String> {
            doc.get_all(f)
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        };
        let first_i64 =
            |f: Field| -> i64 { doc.get_first(f).and_then(|v| v.as_i64()).unwrap_or(0) };

        Ok(Note {
            path: first_str(self.fields.path_exact),
            title: redact_secrets(&first_str(self.fields.title)).0,
            dir: first_str(self.fields.dir_exact),
            subdir: first_str(self.fields.subdir_exact),
            tags: all_str(self.fields.tags_exact),
            links: all_str(self.fields.links),
            mtime: first_i64(self.fields.mtime),
            doc_date: self
                .fields
                .doc_date
                .and_then(|f| doc.get_first(f).and_then(|v| v.as_i64()))
                .filter(|&ts| ts > 0),
            size: first_i64(self.fields.size),
            excerpt: redact_secrets(&first_str(self.fields.excerpt)).0,
            title_match: None,
            body_match: None,
            match_count: None,
            score,
            lang: self
                .fields
                .passage
                .map(|passage| first_str(passage.lang))
                .unwrap_or_default(),
            lines: self.fields.passage.map_or((0, 0), |passage| {
                let line = |field| usize::try_from(first_i64(field)).unwrap_or(0);
                (line(passage.line_start), line(passage.line_end))
            }),
            doc_address: Some(addr),
            highlight_query,
        })
    }
}

fn normalize_bm25_score(raw: f32) -> f64 {
    let s = (raw as f64).max(0.0);
    (s / (s + 4.0)).clamp(0.0, 1.0)
}

fn expand_fst_prefix(
    searcher: &Searcher,
    field: Field,
    prefix: &str,
    max_terms: usize,
) -> Vec<Term> {
    let mut freq_by_term: HashMap<String, u32> = HashMap::new();
    let upper = query::next_prefix(prefix);
    for segment_reader in searcher.segment_readers() {
        let Ok(inv) = segment_reader.inverted_index(field) else {
            continue;
        };
        let dict = inv.terms();
        let mut range = dict.range().ge(prefix.as_bytes());
        if let Some(ref high) = upper {
            range = range.lt(high.as_bytes());
        }
        let Ok(mut stream) = range.into_stream() else {
            continue;
        };
        while stream.advance() {
            if let Ok(term_str) = std::str::from_utf8(stream.key()) {
                let df = stream.value().doc_freq;
                *freq_by_term.entry(term_str.to_owned()).or_default() += df;
            }
            if freq_by_term.len() >= max_terms * 4 {
                break;
            }
        }
    }
    let mut ranked: Vec<(u32, String)> = freq_by_term.into_iter().map(|(t, df)| (df, t)).collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(max_terms)
        .map(|(_, t)| Term::from_field_text(field, &t))
        .collect()
}

fn expand_fst_fuzzy(
    searcher: &Searcher,
    field: Field,
    fuzzy: &FuzzyTermQuery,
    max_terms: usize,
) -> Vec<Term> {
    let Ok(dfa) = fuzzy.automaton() else {
        return Vec::new();
    };
    let mut freq_by_term: HashMap<String, u32> = HashMap::new();
    for segment_reader in searcher.segment_readers() {
        let Ok(inv) = segment_reader.inverted_index(field) else {
            continue;
        };
        let Ok(mut stream) = inv.terms().search(&dfa).into_stream() else {
            continue;
        };
        while stream.advance() {
            if let Ok(term_str) = std::str::from_utf8(stream.key()) {
                let df = stream.value().doc_freq;
                *freq_by_term.entry(term_str.to_owned()).or_default() += df;
            }
            if freq_by_term.len() >= max_terms * 4 {
                break;
            }
        }
    }
    let mut ranked: Vec<(u32, String)> = freq_by_term.into_iter().map(|(t, df)| (df, t)).collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(max_terms)
        .map(|(_, t)| Term::from_field_text(field, &t))
        .collect()
}

fn format_snippet_markers(snippet: &tantivy::snippet::Snippet) -> String {
    let frag = snippet.fragment();
    let mut out = String::with_capacity(frag.len() + snippet.highlighted().len() * 2);
    let mut pos = 0usize;
    for range in snippet.highlighted() {
        if range.start > pos && range.start <= frag.len() {
            out.push_str(&frag[pos..range.start]);
        }
        if range.start < range.end && range.end <= frag.len() {
            out.push('\u{f}');
            out.push_str(&frag[range.start..range.end]);
            out.push('\u{e}');
            pos = range.end;
        }
    }
    if pos < frag.len() {
        out.push_str(&frag[pos..]);
    }
    out
}

fn sort_notes_deterministic(notes: &mut [Note], sort: Option<Sort>, has_score: bool) {
    notes.sort_by(|a, b| {
        if let Some(Sort(field, descending)) = sort {
            let ord = match field {
                SortField::Mtime => a.mtime.cmp(&b.mtime),
                SortField::LinksCount => a.links.len().cmp(&b.links.len()),
                SortField::Size => a.size.cmp(&b.size),
            };
            let ord = if descending { ord.reverse() } else { ord };
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        if has_score {
            let ord = b.score.unwrap_or(0.0).total_cmp(&a.score.unwrap_or(0.0));
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        a.path.cmp(&b.path)
    });
}

fn rerank_interactive_page(notes: &mut [Note], raw_query: &str, terms: &query::Terms) {
    if notes.len() <= 1 {
        return;
    }
    let now_secs = crate::freshness::now_unix_secs();
    let folded_query = query::fold_lowercase(raw_query.trim().trim_matches('"'));
    let content_terms: Vec<&str> = terms.0.iter().map(|t| t.folded.as_str()).collect();
    for note in notes.iter_mut() {
        let base = note.score.unwrap_or(0.0);
        let title_folded = query::fold_lowercase(&note.title);
        let stem_folded = Path::new(&note.path)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(query::fold_lowercase)
            .unwrap_or_default();
        let mut bonus = 0.0;
        if !folded_query.is_empty() {
            if title_folded == folded_query || stem_folded == folded_query {
                bonus += 0.25;
            } else if title_folded.contains(&folded_query) || stem_folded.contains(&folded_query) {
                bonus += 0.12;
            }
        }
        if content_terms.len() >= 2 {
            let meta = format!("{title_folded} {}", query::fold_lowercase(&note.path));
            let matched = content_terms.iter().filter(|t| meta.contains(*t)).count();
            bonus += 0.08 * (matched as f64 / content_terms.len() as f64);
        }
        // Avoid clamping at 1.0 before freshness blending so stronger exact/accented matches
        // never tie-saturate with weaker folded matches across 1-second mtime boundaries.
        let boosted = (base + bonus) / 1.33;
        let eff_ts = crate::freshness::effective_document_timestamp_at(
            &note.path,
            Some(&note.title),
            note.doc_date,
            note.mtime,
            now_secs,
        );
        let scored = crate::freshness::blend_freshness(
            boosted,
            eff_ts,
            now_secs,
            crate::freshness::VAULT_HALF_LIFE_DAYS,
            crate::freshness::VAULT_FRESHNESS_WEIGHT,
        )
        .clamp(0.0, 1.0);
        note.score = Some(scored);
    }
    notes.sort_by(|a, b| {
        b.score
            .unwrap_or(0.0)
            .total_cmp(&a.score.unwrap_or(0.0))
            .then_with(|| a.path.cmp(&b.path))
    });
}

/// Extract only non-ASCII alphanumeric tokens (NFC lowercase) for `unfolded_copy`.
/// Pure-ASCII tokens are already indexed identically (with positions) in `body`/`title`, so
/// omitting them from `unfolded_copy` eliminates ~95% of `unfolded_copy` disk usage while
/// preserving exact-accent ranking for Portuguese, Spanish, French, German, etc.
pub(super) fn extract_accented_tokens(text: &str) -> String {
    if text.is_ascii() {
        return String::new();
    }
    let unfolded = crate::lang_stem::normalize_unfolded(text);
    let mut out = String::new();
    for tok in unfolded.split(|ch: char| !ch.is_alphanumeric()) {
        if !tok.is_empty() && !tok.is_ascii() {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(tok);
        }
    }
    out
}

fn read_and_parse_file(
    item: &ChangedFile,
    filter: &notes::VaultFilter,
) -> Result<Option<notes::ParsedNoteOwned>> {
    let content = fs::read(&item.file).with_context(|| format!("read {}", item.path))?;
    if notes::fingerprint(&fs::metadata(&item.file)?)? != item.stamp {
        bail!("{} changed during indexing; retry refresh", item.path);
    }
    let content = String::from_utf8_lossy(&content);
    if filter.is_private_content(&content) || content.trim().is_empty() {
        return Ok(None);
    }
    // Masked here and not when shown: an excerpt may hold a value without the name before it.
    Ok(Some(notes::parse_owned(
        item.path.clone(),
        &redact_secrets(&content).0,
        item.mtime,
        item.stamp.clone(),
        item.size,
    )?))
}

fn note_term_coverage(note: &Note, terms: &[String]) -> f64 {
    if terms.is_empty() {
        return 1.0;
    }
    let hay = query::fold_lowercase(&format!(
        "{} {} {} {}",
        note.title,
        note.path,
        note.tags.join(" "),
        note.excerpt
    ));
    let matched = terms
        .iter()
        .filter(|term| {
            hay.contains(term.as_ref() as &str)
                || query::inflectional_variants(term)
                    .iter()
                    .any(|v| hay.contains(v.as_ref() as &str))
        })
        .count();
    matched as f64 / terms.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn hybrid_question_recovers_zero_overlap_note_via_eigenvector_expansion() -> Result<()> {
        let dir = tempdir()?;
        let root = dir.path().join("vault");
        fs::create_dir_all(root.join("projects"))?;
        fs::write(
            root.join("projects/auth.md"),
            "# Middleware\n\nJWT token validation and OAuth session signing for local daemon.\n",
        )?;
        fs::write(
            root.join("projects/other.md"),
            "# Cooking\n\nPasta sauce recipe with basil and tomatoes.\n",
        )?;
        let db = dir.path().join("vault.tantivy");
        VaultIndex::refresh(&db, &root)?;

        let index = VaultIndex::open(&db)?;
        let lexical_only = index.search_hybrid_question("seguranca login acesso", &[], 5)?;
        assert!(lexical_only.is_empty());

        let semantic_terms = vec![
            ("jwt".to_string(), 0.92),
            ("oauth".to_string(), 0.85),
            ("token".to_string(), 0.78),
        ];
        let hybrid = index.search_hybrid_question("seguranca login acesso", &semantic_terms, 5)?;
        assert_eq!(hybrid.len(), 1);
        assert_eq!(hybrid[0].path, "projects/auth.md");
        Ok(())
    }

    #[test]
    fn notes_enter_the_index_without_their_credentials() -> Result<()> {
        const SECRET: &str = "abacaxi2026";
        let dir = tempdir()?;
        let root = dir.path().join("vault");
        fs::create_dir_all(&root)?;
        fs::write(
            root.join("acessos.md"),
            format!(
                "# Acessos\n\nServidor da loja. {}\n\nsenha: {SECRET}\n",
                "x ".repeat(400)
            ),
        )?;
        let root = root.canonicalize()?;

        // Indexes written before the notes were masked, which hold the file as it is now. The
        // others are so old that they lack the fields for the inflection of words, and the last
        // one is in a folder with a file of its owner, which must stay.
        let current = build_schema(false).0;
        let mut older = serde_json::to_value(&current)?;
        older
            .as_array_mut()
            .expect("list of fields")
            .retain(|field| {
                !field["name"]
                    .as_str()
                    .unwrap_or_default()
                    .ends_with("_copy")
            });
        for (name, schema) in [
            ("current.tantivy", current.clone()),
            ("older.tantivy", serde_json::from_value(older.clone())?),
            ("shared.tantivy", serde_json::from_value(older)?),
        ] {
            let shared = name == "shared.tantivy";
            let db = dir.path().join(name);
            fs::create_dir_all(&db)?;
            let old = Index::create_in_dir(&db, schema)?;
            register_tokenizers(&old);
            let fields = fields_from_schema(&old.schema())?;
            let mut writer: tantivy::IndexWriter =
                old.writer_with_num_threads(1, 20 * 1024 * 1024)?;
            let mut doc = TantivyDocument::new();
            doc.add_text(fields.path_exact, "acessos.md");
            doc.add_text(fields.body, format!("senha: {SECRET}"));
            writer.add_document(doc)?;
            writer.commit()?;
            drop(writer);
            drop(old);
            let stamp = notes::fingerprint(&fs::metadata(root.join("acessos.md"))?)?;
            fs::write(
                db.join(META_FILENAME),
                serde_json::to_vec(&serde_json::json!({
                    "root": root,
                    "fingerprints": { "acessos.md": stamp },
                }))?,
            )?;

            if shared {
                fs::write(db.join("mine.txt"), "keep")?;
            }

            // Windows cannot replace an index that is open.
            #[cfg(unix)]
            let reader = VaultIndex::open(&db)?;
            assert_eq!(VaultIndex::refresh(&db, &root)?.added, 1);
            assert_eq!(VaultIndex::refresh(&db, &root)?.unchanged, 1);
            #[cfg(unix)]
            assert_eq!(reader.reload().is_ok(), name != "older.tantivy");
            let index = VaultIndex::open(&db)?;
            assert_eq!(index.index.schema() == current, !shared);
            assert_eq!(db.join("mine.txt").exists(), shared);
            assert_eq!(index.total_docs()?, 1);
            assert!(index.search_hybrid_question(SECRET, &[], 5)?.is_empty());
            let mut found = index.search_hybrid_question("senha", &[], 5)?;
            index.excerpts(&mut found)?;
            let shown = found[0].body_match.as_deref().expect("matched text");
            assert!(shown.contains("REDACTED"), "{shown}");
            for file in fs::read_dir(&db)? {
                let path = file?.path();
                let bytes = fs::read(&path)?;
                let held = bytes
                    .windows(SECRET.len())
                    .any(|part| part == SECRET.as_bytes());
                assert!(!held, "{} still holds the password", path.display());
            }
        }
        let left = fs::read_dir(dir.path())?.count();
        assert_eq!(left, 4, "the vault and its three indexes");
        Ok(())
    }

    #[test]
    fn smart_vault_refresh_skips_private_and_generated_files() -> Result<()> {
        let dir = tempdir()?;
        let root = dir.path().join("vault");
        fs::create_dir_all(root.join("notes"))?;
        fs::create_dir_all(root.join("private"))?;
        fs::create_dir_all(root.join("target"))?;
        fs::write(root.join("notes/public.md"), "# Public\n\nVisible note.\n")?;
        fs::write(
            root.join("notes/secret.md"),
            "---\nprivate: true\n---\n# Secret\n\nHidden frontmatter.\n",
        )?;
        fs::write(root.join("private/diary.md"), "# Diary\n\nHidden dir.\n")?;
        fs::write(root.join("target/gen.md"), "# Gen\n\nBuild artifact.\n")?;

        let db = dir.path().join("vault.tantivy");
        let stats = VaultIndex::refresh_with_options(&db, &root, &RefreshOptions::smart_vault())?;
        assert_eq!(stats.added, 1);
        let index = VaultIndex::open(&db)?;
        assert_eq!(index.total_docs()?, 1);
        assert!(index.get("notes/public.md")?.is_some());
        Ok(())
    }

    #[test]
    fn niah_phrase_slop2_and_lang_detected_copyfield_preserve_exact_gt_stem_gt_synonym(
    ) -> Result<()> {
        let dir = tempdir()?;
        let root = dir.path().join("vault");
        fs::create_dir_all(root.join("notes"))?;

        // 1. NIAH phrase proximity test: exact/close phrase (slop <= 2) must beat scattered words
        fs::write(
            root.join("notes/scattered.md"),
            "# Log\n\nThe indigo marker appeared early. After forty words of unrelated filler about servers, disks, networks, cables, timers, monitors, charts, metrics, queues, batches, frames, blocks, and routers, the falcon arrived.\n",
        )?;
        fs::write(
            root.join("notes/needle.md"),
            "# Field Note\n\nSecret passkey: indigo lunar falcon verified.\n",
        )?;
        // 2. Multilingual Spanish accented note + unaccented folded twin + inflected stem + Chinese note
        fs::write(
            root.join("notes/chile_exact.md"),
            "# Guía de Configuración\n\nConfiguración de caché para clientes en Chile.\n",
        )?;
        fs::write(
            root.join("notes/chile_unaccented.md"),
            "# Guia de Configuracion\n\nConfiguracion de cache para clientes en Chile.\n",
        )?;
        fs::write(
            root.join("notes/chile_inflected.md"),
            "# Notas Técnicas\n\nTodas las configuraciones del sistema se guardan localmente.\n",
        )?;
        fs::write(
            root.join("notes/china_cache.md"),
            "# 缓存设计\n\n本地响应缓存过期时间默认二十四小时。\n",
        )?;

        let db = dir.path().join("vault.tantivy");
        VaultIndex::refresh(&db, &root)?;
        let index = VaultIndex::open(&db)?;

        // Phrase slop=2 puts `needle.md` (#1) decisively ahead of `scattered.md`!
        let niah = index.search("indigo falcon", &Filters::default(), None, None)?;
        assert_eq!(
            niah.first().map(|n| n.path.as_str()),
            Some("notes/needle.md")
        );

        // Decreasing relevance hierarchy:
        //   1. Exact WITHOUT accent folding (`configuración` in `chile_exact.md`)
        //   2. Exact WITH accent folding (`configuracion` in `chile_unaccented.md`)
        //   3. Snowball `stemmed_copy` (`configuraciones` in `chile_inflected.md`)
        let es = index.search("configuración", &Filters::default(), None, None)?;
        let es_paths: Vec<&str> = es.iter().map(|n| n.path.as_str()).collect();
        assert_eq!(
            es_paths.first().copied(),
            Some("notes/chile_exact.md"),
            "accent-exact unfolded_copy must beat accent-folded match: {es_paths:?}"
        );
        assert_eq!(
            es_paths.get(1).copied(),
            Some("notes/chile_unaccented.md"),
            "accent-folded match must rank #2 above stemmed_copy match: {es_paths:?}"
        );
        assert!(
            es_paths.contains(&"notes/chile_inflected.md"),
            "Spanish Snowball stemmed_copy must also recall inflected `configuraciones`: {es_paths:?}"
        );

        // Chinese CJK query matches Chinese note via CJK bigrams in `stemmed_copy`!
        let zh = index.search("缓存过期", &Filters::default(), None, None)?;
        assert!(
            zh.iter().any(|n| n.path == "notes/china_cache.md"),
            "Chinese CJK query must match via CJK bigrams in stemmed_copy"
        );
        Ok(())
    }

    #[test]
    fn fibonacci_cascade_orders_exact_phrase_over_folded_phrase_over_slop2_over_tokens_over_stems(
    ) -> Result<()> {
        let dir = tempdir()?;
        let root = dir.path().join("vault");
        fs::create_dir_all(root.join("notes"))?;

        // 7-tier Fibonacci cascade test (`modelo da ádvia`) inside a realistic mini-vault
        // (background notes ensure natural BM25 IDF instead of 100%-corpus df distortion):
        //   1. "modelo da ádvia"        (^55 exact unfolded phrase + all lower tiers)
        //   2. "modelo da advia"        (^34 exact folded phrase + lower tiers)
        //   3. "modelo advia"           (^13 folded slop=2 + ^8 stemmed slop=2 + tokens)
        //   4. "modelos da advia"       (^8 stemmed phrase "model adv"~2 + tokens)
        //   5. "modelo ... ádvia"       (^5 scattered tokens with exact accent)
        //   6. "modelo ... advia"       (^3 scattered tokens accent-folded)
        //   7. "modelos ... advia"      (^2 scattered Snowball stems)
        let filler = "registro tecnico sobre servidores discos redes filas lotes metricas alertas paineis sensores graficos relatorios backups indices tabelas colunas rotas";
        for i in 0..20 {
            fs::write(
                root.join(format!("notes/bg_{i:02}.md")),
                format!("# Nota {i}\n\n{filler} documento de controle numero {i}.\n"),
            )?;
        }
        fs::write(
            root.join("notes/t1_exact_phrase.md"),
            format!("# Doc\n\nO modelo da ádvia resolve o problema. {filler}\n"),
        )?;
        fs::write(
            root.join("notes/t2_folded_phrase.md"),
            format!("# Doc\n\nO modelo da advia resolve o problema. {filler}\n"),
        )?;
        fs::write(
            root.join("notes/t3_slop2_phrase.md"),
            format!("# Doc\n\nO modelo advia resolve o problema. {filler}\n"),
        )?;
        fs::write(
            root.join("notes/t4_stemmed_phrase.md"),
            format!("# Doc\n\nOs modelos da advia resolvem o problema. {filler}\n"),
        )?;
        fs::write(
            root.join("notes/t5_scattered_accent.md"),
            format!(
                "# Doc\n\nO modelo aparece no inicio. {filler} Depois a ádvia aparece no final.\n"
            ),
        )?;
        fs::write(
            root.join("notes/t6_scattered_folded.md"),
            format!(
                "# Doc\n\nO modelo aparece no inicio. {filler} Depois a advia aparece no final.\n"
            ),
        )?;
        fs::write(
            root.join("notes/t7_scattered_stemmed.md"),
            format!(
                "# Doc\n\nVarios modelos aparecem no inicio. {filler} Depois a advia aparece no final.\n"
            ),
        )?;

        let db = dir.path().join("vault.tantivy");
        VaultIndex::refresh(&db, &root)?;
        let index = VaultIndex::open(&db)?;

        let hits = index.search("modelo da ádvia", &Filters::default(), None, None)?;
        let ranked: Vec<&str> = hits.iter().map(|n| n.path.as_str()).collect();
        assert_eq!(
            ranked,
            vec![
                "notes/t1_exact_phrase.md",
                "notes/t2_folded_phrase.md",
                "notes/t3_slop2_phrase.md",
                "notes/t4_stemmed_phrase.md",
                "notes/t5_scattered_accent.md",
                "notes/t6_scattered_folded.md",
                "notes/t7_scattered_stemmed.md",
            ],
            "expected strict 7-tier Fibonacci relevance order, got {ranked:?}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0416_item1b_vault_index_open_auto_refreshes_outdated_redaction_version() -> Result<()> {
        let dir = tempdir()?;
        let root = dir.path().join("vault");
        fs::create_dir_all(&root)?;
        fs::write(
            root.join("redis_note.md"),
            "# Cache redis://:ZxStaleSearch88@cache\n\nConexao principal do cache.\n",
        )?;

        let db = dir.path().join("vault.tantivy");
        VaultIndex::refresh(&db, &root)?;

        // Simulate an older 0.4.14 vault index where `vault_meta.json` has an older version
        // and the stored Tantivy doc still contains the unredacted secret in title/body.
        let meta_path = db.join(META_FILENAME);
        let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        meta_val["version"] = serde_json::json!(4);
        meta_val
            .as_object_mut()
            .unwrap()
            .remove("redaction_rule_version");
        fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;

        {
            let index = Index::open_in_dir(&db)?;
            register_tokenizers(&index);
            let fields = fields_from_schema(&index.schema())?;
            let mut writer: tantivy::IndexWriter = index.writer_with_num_threads(1, 20_000_000)?;
            writer.delete_all_documents()?;
            let mut doc = TantivyDocument::new();
            doc.add_text(fields.path_exact, "redis_note.md");
            doc.add_text(fields.path_ci, "redis_note.md");
            doc.add_text(fields.path_text, "redis_note.md");
            doc.add_text(fields.title, "Cache redis://:ZxStaleSearch88@cache");
            doc.add_text(fields.dir_exact, "");
            doc.add_text(fields.subdir_exact, "");
            doc.add_text(fields.excerpt, "Cache redis://:ZxStaleSearch88@cache");
            doc.add_text(
                fields.body,
                "Cache redis://:ZxStaleSearch88@cache Conexao principal",
            );
            doc.add_i64(fields.mtime, 1);
            doc.add_i64(fields.size, 64);
            writer.add_document(doc)?;
            writer.commit()?;
        }

        // Opening the index with `open_up_to_date` (used by `memento search` and `mementod`)
        // WITHOUT manually running `search index` must automatically refresh the outdated
        // redaction version AND never return the leaked secret!
        let opened = VaultIndex::open_up_to_date(&db)?;
        let mut hits = opened.search("Conexao principal", &Filters::default(), None, None)?;
        opened.excerpts(&mut hits)?;
        assert!(!hits.is_empty(), "expected note hit after auto-refresh");
        for n in &hits {
            assert!(
                !n.title.contains("ZxStaleSearch88")
                    && !n.excerpt.contains("ZxStaleSearch88")
                    && !n.body_match.as_deref().unwrap_or("").contains("ZxStaleSearch88")
                    && !n.title_match.as_deref().unwrap_or("").contains("ZxStaleSearch88"),
                "Item 1b: outdated vault index leaked secret: title={:?} excerpt={:?} body_match={:?}",
                n.title,
                n.excerpt,
                n.body_match
            );
        }
        // Searching for the old raw secret string must ALSO find 0 matches because the index
        // was refreshed on open!
        let leak_hits = opened.search("ZxStaleSearch88", &Filters::default(), None, None)?;
        assert!(
            leak_hits.is_empty(),
            "Item 1b: raw secret must be purged from index on version upgrade, got {} hits",
            leak_hits.len()
        );
        Ok(())
    }

    #[test]
    fn tdd_0419_item2b_stale_vault_title_and_highlights_redacted_on_read() -> Result<()> {
        let dir = tempdir()?;
        let root = dir.path().join("vault");
        let db = dir.path().join("vault.tantivy");
        fs::create_dir_all(&root)?;
        fs::write(
            root.join("cred_title.md"),
            "# c = Credential(\"app\", \"ZxTitleLeak99\")\n\nDetalhes da credencial.\n",
        )?;

        // Build an index, then overwrite the Tantivy document to simulate a stale 0.4.15
        // index being read while a background upgrade holds the writer lock on a 5k-note vault.
        VaultIndex::refresh(&db, &root)?;
        {
            let idx = Index::open_in_dir(&db)?;
            register_tokenizers(&idx);
            let fields = fields_from_schema(&idx.schema())?;
            let mut writer: tantivy::IndexWriter =
                idx.writer_with_num_threads(1, 20 * 1024 * 1024)?;
            writer.delete_all_documents()?;
            let mut doc = TantivyDocument::new();
            doc.add_text(fields.path_exact, "cred_title.md");
            doc.add_text(fields.path_ci, "cred_title.md");
            doc.add_text(fields.path_text, "cred_title.md");
            doc.add_text(fields.title, r#"c = Credential("app", "ZxTitleLeak99")"#);
            doc.add_text(fields.dir_exact, "");
            doc.add_text(fields.subdir_exact, "");
            doc.add_text(
                fields.excerpt,
                r#"c = Credential("app", "ZxTitleLeak99") Detalhes da credencial."#,
            );
            doc.add_text(
                fields.body,
                r#"c = Credential("app", "ZxTitleLeak99") Detalhes da credencial."#,
            );
            doc.add_i64(fields.mtime, 1);
            doc.add_i64(fields.size, 64);
            writer.add_document(doc)?;
            writer.commit()?;
            let meta_path = db.join(META_FILENAME);
            let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
            meta_val
                .as_object_mut()
                .unwrap()
                .remove("redaction_rule_version");
            fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;
        }

        // Open read-only (simulating the 0.7s window before background refresh finishes) and
        // query terms that highlight right inside the title (`Credential`, `app`, `ZxTitleLeak99`).
        let opened = VaultIndex::open(&db)?;
        for q in ["Credential", "app", "ZxTitleLeak99", "Detalhes"] {
            let mut hits = opened.search(q, &Filters::default(), None, None)?;
            opened.excerpts(&mut hits)?;
            for n in &hits {
                assert!(
                    !n.title.contains("ZxTitleLeak99")
                        && !n.excerpt.contains("ZxTitleLeak99")
                        && !n.title_match.as_deref().unwrap_or("").contains("ZxTitleLeak99")
                        && !n.body_match.as_deref().unwrap_or("").contains("ZxTitleLeak99"),
                    "Item 2b: stale vault read leaked secret for query={q:?}: title={:?} title_match={:?} body_match={:?} excerpt={:?}",
                    n.title,
                    n.title_match,
                    n.body_match,
                    n.excerpt
                );
            }
        }
        Ok(())
    }

    #[test]
    fn tdd_0423_tantivy_gc_reclaims_orphaned_segments_after_reload() -> Result<()> {
        let dir = tempdir()?;
        let vault = dir.path().join("vault");
        let db = dir.path().join("vault.tantivy");
        fs::create_dir_all(&vault)?;
        for i in 0..20 {
            fs::write(
                vault.join(format!("note_{i:02}.md")),
                format!("# Note {i}\n\nInitial searchable content {i}.\n"),
            )?;
        }
        VaultIndex::refresh(&db, &vault)?;
        // Hold an open reader (just like `mementod`) while a full refresh replaces all segments.
        let live_reader = VaultIndex::open(&db)?;
        for i in 0..20 {
            fs::write(
                vault.join(format!("note_{i:02}.md")),
                format!("# Note {i}\n\nUpdated searchable content {i} v2.\n"),
            )?;
        }
        VaultIndex::refresh(&db, &vault)?;
        // 1) Simulate an untracked orphaned segment file left after an abrupt restart.
        let orphan_file = db.join("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.store");
        fs::write(&orphan_file, b"stale orphaned segment bytes")?;
        // While another IndexWriter holds the writer lock (LockBusy), GC must NOT touch anything.
        {
            let active_idx = Index::open_in_dir(&db)?;
            let _active_writer: tantivy::IndexWriter =
                active_idx.writer_with_num_threads(1, 15_000_000)?;
            assert_eq!(
                live_reader.garbage_collect_stale_files(std::time::Duration::ZERO),
                0,
                "GC must bail out safely on LockBusy"
            );
            assert!(
                orphan_file.exists(),
                "GC touched files while another writer held the lock"
            );
        }
        // 2) Reload releases old segments held by the reader; garbage collection removes orphans.
        live_reader.reload()?;
        live_reader.garbage_collect_files()?;
        assert!(
            !orphan_file.exists(),
            "untracked orphan segment not removed"
        );

        // 3) No-op refresh (0 added, 0 updated) also runs GC on aged orphan files.
        let noop_orphan = db.join("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.pos");
        fs::write(&noop_orphan, b"aged orphan")?;
        let old_time = std::time::SystemTime::now() - std::time::Duration::from_secs(120);
        fs::File::options()
            .write(true)
            .open(&noop_orphan)?
            .set_modified(old_time)?;
        let noop_stats = VaultIndex::refresh(&db, &vault)?;
        assert_eq!(noop_stats.added, 0);
        assert_eq!(noop_stats.updated, 0);
        assert!(
            !noop_orphan.exists(),
            "no-op refresh failed to GC aged orphan segment"
        );

        let meta_val: serde_json::Value = serde_json::from_slice(&fs::read(db.join("meta.json"))?)?;
        let live_ids: std::collections::HashSet<String> = meta_val["segments"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|s| s["segment_id"].as_str().map(|id| id.replace('-', "")))
            .collect();
        let mut orphans = Vec::new();
        for entry in fs::read_dir(&db)? {
            let entry = entry?;
            let fname = entry.file_name().to_string_lossy().into_owned();
            if let Some((prefix, _)) = fname.split_once('.') {
                if prefix.len() == 32
                    && prefix.bytes().all(|b| b.is_ascii_hexdigit())
                    && !live_ids.contains(prefix)
                {
                    orphans.push(fname);
                }
            }
        }
        assert!(
            orphans.is_empty(),
            "Tantivy GC left orphaned segment files behind: {orphans:?}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0424_unfolded_copy_has_zero_positions_and_skips_ascii_duplication() -> Result<()> {
        let dir = tempdir()?;
        let vault = dir.path().join("vault");
        let db = dir.path().join("vault.tantivy");
        fs::create_dir_all(&vault)?;
        fs::write(
            vault.join("ascii_only.md"),
            "# Server Config\n\nPlain English ASCII configuration notes for testing.\n".repeat(20),
        )?;
        fs::write(
            vault.join("accented.md"),
            "# Configuração\n\nO modelo da ádvia resolve a autenticação com precisão.\n".repeat(10),
        )?;
        VaultIndex::refresh(&db, &vault)?;
        let index = VaultIndex::open(&db)?;
        let searcher = index.reader.searcher();
        let usage = searcher.space_usage()?;
        let unfolded_pos: u64 = usage
            .segments()
            .iter()
            .flat_map(|seg| seg.positions().fields())
            .filter(|f| f.field_name() == "unfolded_copy")
            .map(|f| f.total().get_bytes())
            .sum();
        assert_eq!(
            unfolded_pos, 0,
            "unfolded_copy must store WithFreqs only (0 position bytes)"
        );
        // Verify accented term still hits accented.md while pure ASCII doc is not polluted.
        let hits = index.search("configuração", &Filters::default(), None, None)?;
        assert_eq!(hits.first().map(|n| n.path.as_str()), Some("accented.md"));
        let ascii_hits = index.search("plain english", &Filters::default(), None, None)?;
        assert_eq!(
            ascii_hits.first().map(|n| n.path.as_str()),
            Some("ascii_only.md")
        );
        Ok(())
    }

    #[test]
    fn tdd_0426_vault_search_and_hybrid_boost_fresher_notes_over_older_equals() -> Result<()> {
        let dir = tempdir()?;
        let vault = dir.path().join("vault");
        let db = dir.path().join("vault.tantivy");
        fs::create_dir_all(vault.join("archive"))?;
        fs::create_dir_all(vault.join("notes"))?;

        let body = "# Cluster Rollout\n\nPrimary failover runbook for Kubernetes ingress migration and canary probes.\n";
        // Alphabetically FIRST, old filesystem mtime (180 days ago)
        let old_file = vault.join("notes/a_old_rollout.md");
        fs::write(&old_file, body)?;
        let old_time = std::time::SystemTime::now() - std::time::Duration::from_secs(180 * 86_400);
        fs::File::options()
            .write(true)
            .open(&old_file)?
            .set_modified(old_time)?;

        // Alphabetically SECOND, explicit 2020 path date BUT touched today (simulating bulk sync!)
        let sync_touched_archive = vault.join("archive/2020-01-10-rollout.md");
        fs::write(&sync_touched_archive, body)?;

        // Alphabetically LAST, recent mtime (today)
        let fresh_file = vault.join("notes/z_recent_rollout.md");
        fs::write(&fresh_file, body)?;

        // Unrelated note from today must NEVER outrank an exact match
        let unrelated_fresh = vault.join("notes/zz_unrelated_today.md");
        fs::write(
            &unrelated_fresh,
            "# Coffee Log\n\nEspresso grind settings and water temperature notes.\n",
        )?;

        VaultIndex::refresh(&db, &vault)?;
        let index = VaultIndex::open(&db)?;

        // 1. Interactive `search` (`search_paged`) must rank today's `z_recent_rollout.md` #1
        // ahead of both `a_old_rollout.md` (180d old) and `archive/2020-01-10-rollout.md`
        // (whose explicit 2020 path date overrides sync-touched mtime).
        let hits = index.search(
            "kubernetes ingress failover",
            &Filters::default(),
            None,
            None,
        )?;
        let paths: Vec<&str> = hits.iter().map(|n| n.path.as_str()).collect();
        assert_eq!(
            paths.first().copied(),
            Some("notes/z_recent_rollout.md"),
            "interactive vault search must rank fresher note #1 ahead of older/archive equals: {paths:?}"
        );
        assert!(
            !paths.contains(&"notes/zz_unrelated_today.md"),
            "unrelated recent note must not pollute results: {paths:?}"
        );

        // 2. Hybrid question search (`search_hybrid_question`) must also rank fresher note #1.
        let hybrid = index.search_hybrid_question("kubernetes ingress failover", &[], 5)?;
        let hpaths: Vec<&str> = hybrid.iter().map(|n| n.path.as_str()).collect();
        assert_eq!(
            hpaths.first().copied(),
            Some("notes/z_recent_rollout.md"),
            "hybrid vault search must rank fresher note #1: {hpaths:?}"
        );
        assert!(
            hybrid[0].score.unwrap_or(0.0) > hybrid[1].score.unwrap_or(0.0),
            "fresher note must have strictly higher hybrid score than older equal"
        );
        Ok(())
    }

    #[test]
    fn tdd_0427_item3_indexed_vault_uses_frontmatter_date_and_ignores_future_date() -> Result<()> {
        let dir = tempdir()?;
        let vault = dir.path().join("vault");
        let db = dir.path().join("db");
        fs::create_dir_all(vault.join("notes"))?;

        let body = "Procedimento operacional de contingência para falha de replicação primária.";

        // Alphabetically FIRST, Obsidian frontmatter `date: 2023-05-17`, touched TODAY by sync!
        fs::write(
            vault.join("notes/a_frontmatter_2023.md"),
            format!(
                "---\ntitle: Contingência\ndate: 2023-05-17\n---\n\n# Contingência\n\n{body}\n"
            ),
        )?;

        // Alphabetically SECOND, compact YYYYMMDD filename touched today by sync!
        fs::write(
            vault.join("notes/20230517 nota.md"),
            format!("# Contingência\n\n{body}\n"),
        )?;

        // Alphabetically THIRD, 900d old file with future date `2099-01-01` in title!
        let future_path = vault.join("notes/c_futuro.md");
        fs::write(
            &future_path,
            format!("# Contingência 2099-01-01\n\n{body}\n"),
        )?;
        let old_900d = std::time::SystemTime::now() - std::time::Duration::from_secs(900 * 86_400);
        fs::File::options()
            .write(true)
            .open(&future_path)?
            .set_modified(old_900d)?;

        // Alphabetically LAST, 5 days old (real recent note) — MUST beat all three above!
        let recent_path = vault.join("notes/z_recente.md");
        fs::write(&recent_path, format!("# Contingência\n\n{body}\n"))?;
        let old_5d = std::time::SystemTime::now() - std::time::Duration::from_secs(5 * 86_400);
        fs::File::options()
            .write(true)
            .open(&recent_path)?
            .set_modified(old_5d)?;

        VaultIndex::refresh(&db, &vault)?;
        let index = VaultIndex::open(&db)?;

        let page = index.search_paged(
            "contingência falha replicação primária",
            &Filters::default(),
            None,
            None,
            0,
            Some(10),
            false,
        )?;
        let paths: Vec<&str> = page.notes.iter().map(|n| n.path.as_str()).collect();
        assert_eq!(
            paths.first().copied(),
            Some("notes/z_recente.md"),
            "indexed vault search must beat sync-touched frontmatter 2023-05-17, YYYYMMDD, and future-dated notes: {paths:?}"
        );
        let hybrid =
            index.search_hybrid_question("contingência falha replicação primária", &[], 10)?;
        let hpaths: Vec<&str> = hybrid.iter().map(|n| n.path.as_str()).collect();
        assert_eq!(
            hpaths.first().copied(),
            Some("notes/z_recente.md"),
            "hybrid vault search must beat sync-touched frontmatter 2023-05-17, YYYYMMDD, and future-dated notes: {hpaths:?}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0431_open_up_to_date_skips_inline_rebuild_for_large_outdated_vault_without_leaking(
    ) -> Result<()> {
        let dir = tempdir()?;
        let vault = dir.path().join("vault");
        let db = dir.path().join("vault.tantivy");
        fs::create_dir_all(&vault)?;
        fs::write(
            vault.join("secret_note.md"),
            "# Cache redis://:ZxLargeVault88@cache\n\nConexao principal do cache.\n",
        )?;
        VaultIndex::refresh(&db, &vault)?;

        // Simulate a large (>500 notes) vault whose persisted redaction_rule_version is stale
        // and whose Tantivy doc still holds an unredacted secret (like a 23k-note vault right
        // after upgrading while the background indexer hasn't committed yet).
        {
            let idx = Index::open_in_dir(&db)?;
            register_tokenizers(&idx);
            let fields = fields_from_schema(&idx.schema())?;
            let mut writer: tantivy::IndexWriter =
                idx.writer_with_num_threads(1, 20 * 1024 * 1024)?;
            writer.delete_all_documents()?;
            let mut doc = TantivyDocument::new();
            doc.add_text(fields.path_exact, "secret_note.md");
            doc.add_text(fields.path_ci, "secret_note.md");
            doc.add_text(fields.path_text, "secret_note.md");
            doc.add_text(fields.title, "Cache redis://:ZxLargeVault88@cache");
            doc.add_text(fields.dir_exact, "");
            doc.add_text(fields.subdir_exact, "");
            doc.add_text(
                fields.excerpt,
                "Cache redis://:ZxLargeVault88@cache Conexao principal",
            );
            doc.add_text(
                fields.body,
                "Cache redis://:ZxLargeVault88@cache Conexao principal",
            );
            doc.add_i64(fields.mtime, 1);
            doc.add_i64(fields.size, 64);
            writer.add_document(doc)?;
            writer.commit()?;
        }

        let meta_path = db.join(META_FILENAME);
        let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        meta_val["redaction_rule_version"] = serde_json::json!(REDACTION_RULE_VERSION - 1);
        let fps = meta_val["fingerprints"].as_object_mut().unwrap();
        for i in 0..550 {
            fps.insert(format!("dummy_{i:04}.md"), serde_json::json!("1:1"));
        }
        fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;

        // Opening with `open_up_to_date` MUST NOT trigger a synchronous full-vault rebuild
        // when tracked_notes > SYNC_UPGRADE_NOTE_LIMIT (500): it must stay outdated on disk
        // (leaving rebuild to background indexer) while returning 100% redacted hits immediately!
        let opened = VaultIndex::open_up_to_date(&db)?;
        assert!(
            opened.is_outdated(),
            "large outdated vault (>500 tracked notes) must NOT run synchronous inline rebuild in open_up_to_date"
        );
        let mut paged = opened.search_paged(
            "Conexao principal",
            &Filters::default(),
            None,
            None,
            0,
            Some(10),
            false,
        )?;
        assert!(!paged.notes.is_empty());
        for n in &paged.notes {
            assert!(
                !n.title.contains("ZxLargeVault88") && !n.excerpt.contains("ZxLargeVault88"),
                "search_paged leaked stale secret before excerpts: title={:?} excerpt={:?}",
                n.title,
                n.excerpt
            );
        }
        opened.excerpts(&mut paged.notes)?;
        for n in &paged.notes {
            assert!(
                !n.title.contains("ZxLargeVault88")
                    && !n.excerpt.contains("ZxLargeVault88")
                    && !n
                        .title_match
                        .as_deref()
                        .unwrap_or("")
                        .contains("ZxLargeVault88")
                    && !n
                        .body_match
                        .as_deref()
                        .unwrap_or("")
                        .contains("ZxLargeVault88"),
                "excerpts leaked stale secret: title={:?} title_match={:?} body_match={:?}",
                n.title,
                n.title_match,
                n.body_match
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_0431_refresh_fails_fast_on_busy_writer_lock_without_reading_vault() -> Result<()> {
        let dir = tempdir()?;
        let vault = dir.path().join("vault");
        let db = dir.path().join("vault.tantivy");
        fs::create_dir_all(&vault)?;
        for i in 0..80 {
            fs::write(
                vault.join(format!("note_{i:03}.md")),
                format!("# Note {i}\n\nConteudo de teste {i}.\n"),
            )?;
        }
        VaultIndex::refresh(&db, &vault)?;
        // Mark outdated so refresh wants to rebuild every file, and on Unix make one note
        // unreadable (`0o000`) so that if `refresh` attempted to read vault files BEFORE
        // acquiring Tantivy's exclusive writer lock, it would fail with PermissionDenied
        // instead of LockBusy!
        let meta_path = db.join(META_FILENAME);
        let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        meta_val["redaction_rule_version"] = serde_json::json!(REDACTION_RULE_VERSION - 1);
        fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;

        #[cfg(unix)]
        let unreadable = vault.join("note_000.md");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000))?;
        }

        let idx = Index::open_in_dir(&db)?;
        let _busy_writer: tantivy::IndexWriter =
            idx.writer_with_num_threads(1, 20 * 1024 * 1024)?;

        let started = std::time::Instant::now();
        let res = VaultIndex::refresh(&db, &vault);
        let elapsed = started.elapsed();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o644));
        }

        assert!(
            res.is_err(),
            "refresh must fail when another writer holds Tantivy lock"
        );
        let err_msg = format!("{:#}", res.unwrap_err());
        assert!(
            err_msg.contains("Lock") || err_msg.contains("lock") || err_msg.contains("busy"),
            "expected lock error (before reading files), got: {err_msg}"
        );
        assert!(
            elapsed < std::time::Duration::from_millis(250),
            "refresh did not fail fast when writer lock was busy: {elapsed:?}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "diagnostic audit helper invoked with MEMENTO_AUDIT_INDEX_DIR"]
    fn audit_tantivy_space_usage() -> Result<()> {
        let dir = PathBuf::from(
            std::env::var("MEMENTO_AUDIT_INDEX_DIR")
                .context("set MEMENTO_AUDIT_INDEX_DIR to inspect an index")?,
        );
        let index = Index::open_in_dir(&dir)?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        let searcher = reader.searcher();
        let usage = searcher.space_usage()?;
        let mut pos_by_field: BTreeMap<String, u64> = BTreeMap::new();
        let mut idx_by_field: BTreeMap<String, u64> = BTreeMap::new();
        let mut term_by_field: BTreeMap<String, u64> = BTreeMap::new();
        let mut store_total = 0u64;
        for seg in usage.segments() {
            store_total += seg.store().total().get_bytes();
            for fu in seg.positions().fields() {
                *pos_by_field.entry(fu.field_name().to_owned()).or_default() +=
                    fu.total().get_bytes();
            }
            for fu in seg.postings().fields() {
                *idx_by_field.entry(fu.field_name().to_owned()).or_default() +=
                    fu.total().get_bytes();
            }
            for fu in seg.termdict().fields() {
                *term_by_field.entry(fu.field_name().to_owned()).or_default() +=
                    fu.total().get_bytes();
            }
        }
        eprintln!(
            "INDEX {} total={:.1} MB store={:.1} MB",
            dir.display(),
            usage.total().get_bytes() as f64 / 1e6,
            store_total as f64 / 1e6
        );
        let mut fields: Vec<String> = pos_by_field
            .keys()
            .chain(idx_by_field.keys())
            .chain(term_by_field.keys())
            .cloned()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        fields.sort_by(|a, b| {
            let ta = pos_by_field.get(a).copied().unwrap_or(0)
                + idx_by_field.get(a).copied().unwrap_or(0)
                + term_by_field.get(a).copied().unwrap_or(0);
            let tb = pos_by_field.get(b).copied().unwrap_or(0)
                + idx_by_field.get(b).copied().unwrap_or(0)
                + term_by_field.get(b).copied().unwrap_or(0);
            tb.cmp(&ta)
        });
        for f in fields {
            let p = pos_by_field.get(&f).copied().unwrap_or(0);
            let i = idx_by_field.get(&f).copied().unwrap_or(0);
            let t = term_by_field.get(&f).copied().unwrap_or(0);
            if p + i + t > 100_000 {
                eprintln!(
                    "  {:<18} pos={:6.1} MB  idx={:5.1} MB  term={:5.1} MB  sum={:6.1} MB",
                    f,
                    p as f64 / 1e6,
                    i as f64 / 1e6,
                    t as f64 / 1e6,
                    (p + i + t) as f64 / 1e6
                );
            }
        }
        Ok(())
    }
}
