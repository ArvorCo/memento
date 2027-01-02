//! Universal Operational Memory Engine powered by Tantivy (mmap + Block-Max WAND +
//! Levenshtein FST fuzzy + Fast Fields) with automatic secret redaction, revision
//! superseding, error diagnosis, and fingerprint-verified tool output caching.

pub mod cache;
pub mod redact;

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use tantivy::collector::TopDocs;
use tantivy::index::IndexSettings;
use tantivy::query::{AllQuery, BooleanQuery, BoostQuery, FuzzyTermQuery, Occur, Query, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, Schema, TantivyDocument, Term, TextFieldIndexing, TextOptions, Value,
    FAST, STORED, STRING,
};
use tantivy::store::{Compressor, ZstdCompressor};
use tantivy::tokenizer::{
    AsciiFoldingFilter, LowerCaser, RemoveLongFilter, SimpleTokenizer, TextAnalyzer,
};
use tantivy::{Index, IndexReader, ReloadPolicy};
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};
use uuid::Uuid;

pub use cache::{ToolCache, ToolCacheEntry, ToolCacheStats};
pub use redact::{
    needs_redaction, redact_secrets, redact_secrets_preserving_lines, sanitize_untrusted_text,
    REDACTION_RULE_VERSION,
};

/// Returns a Tantivy `LogMergePolicy` tuned for long-lived local-first indexes:
/// merges at 6 segments per level (default 8) and expunges deleted documents once
/// a segment exceeds 20% deletes (Tantivy's default is 1.0, which never triggers
/// delete-driven compaction on its own).
pub fn compact_merge_policy() -> Box<tantivy::merge_policy::LogMergePolicy> {
    let mut policy = tantivy::merge_policy::LogMergePolicy::default();
    policy.set_min_num_segments(6);
    policy.set_del_docs_ratio_before_merge(0.20);
    Box::new(policy)
}

fn is_tantivy_orphan_segment_file(fname: &str, live_ids: &HashSet<String>) -> bool {
    let Some((prefix, ext)) = fname.split_once('.') else {
        return false;
    };
    if prefix.len() != 32 || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    if live_ids.contains(prefix) {
        return false;
    }
    matches!(ext, "fast" | "fieldnorm" | "idx" | "pos" | "store" | "term") || ext.ends_with(".del")
}

/// Force-merge every Tantivy segment that currently contains deleted documents, rewriting each
/// dirty segment one at a time in bounded RAM so zero deleted (potentially unmasked) documents
/// remain inside `.store` blocks on disk — even when the delete ratio is below `LogMergePolicy`'s
/// 20% automatic merge threshold.
///
/// Returns the number of dirty segments compacted. Callers should reload any open `IndexReader`,
/// drop the writer, and run [`gc_tantivy_index_dir`] with `Duration::ZERO` right afterward so
/// old segment files are unlinked from disk immediately.
pub fn expunge_deleted_segments(index: &Index, writer: &mut tantivy::IndexWriter) -> usize {
    expunge_deleted_segments_matching(index, writer, None)
}

/// Like [`expunge_deleted_segments`], optionally restricted to `only_ids` (plus any small
/// segment with `<= 50_000` docs, which compacts in milliseconds), avoiding unnecessary
/// multi-gigabyte merges of untouched clean segments while guaranteeing every segment that
/// held rewritten secrets is expunged.
pub fn expunge_deleted_segments_matching(
    index: &Index,
    writer: &mut tantivy::IndexWriter,
    only_ids: Option<&HashSet<tantivy::index::SegmentId>>,
) -> usize {
    const SMALL_SEGMENT_MAX_DOCS: u32 = 50_000;
    let Ok(metas) = index.searchable_segment_metas() else {
        return 0;
    };
    let dirty_ids: Vec<tantivy::index::SegmentId> = metas
        .into_iter()
        .filter(|meta| {
            meta.num_deleted_docs() > 0
                && only_ids.is_none_or(|set| {
                    meta.max_doc() <= SMALL_SEGMENT_MAX_DOCS || set.contains(&meta.id())
                })
        })
        .map(|meta| meta.id())
        .collect();
    if dirty_ids.is_empty() {
        return 0;
    }
    let mut compacted = 0usize;
    for seg_id in dirty_ids {
        if writer.merge(&[seg_id]).wait().is_ok() {
            compacted += 1;
        }
    }
    let _ = writer.garbage_collect_files().wait();
    compacted
}

/// Ask the platform allocator to return unused free heap pages back to the OS promptly
/// after large background index upgrades, redaction migrations, or ML model unloads.
pub fn release_os_memory() {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: Passing NULL requests pressure relief across all malloc zones; `goal = 0`
        // advises the allocator to release as many idle pages as possible safely.
        unsafe {
            let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: `malloc_trim(0)` asks glibc to return free heap/arena pages to the OS
        // without affecting any live allocations.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

/// Open a Tantivy `IndexWriter`, absorbing Tantivy's brief async `SegmentUpdater` thread
/// lock-release tail after a previous writer's `wait_merging_threads()` (which can stretch to a
/// few tens of ms under heavy CPU contention). If another thread or process genuinely holds the
/// index lock, still fails promptly (~80 ms).
pub fn open_tantivy_writer_with_retry(
    index: &Index,
    num_threads: usize,
    heap_bytes: usize,
) -> tantivy::Result<tantivy::IndexWriter> {
    for attempt in 0..16 {
        match index.writer_with_num_threads(num_threads, heap_bytes) {
            Ok(writer) => return Ok(writer),
            Err(tantivy::TantivyError::LockFailure(kind, msg)) if attempt < 15 => {
                let _ = (kind, msg);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(err) => return Err(err),
        }
    }
    index.writer_with_num_threads(num_threads, heap_bytes)
}

/// Reclaim both `.managed.json`-tracked and untracked orphaned Tantivy segment files
/// under `dir` while holding an exclusive `IndexWriter` lock so no concurrent writer
/// can be creating segments in the same directory.
///
/// Fast-paths in <0.1 ms without acquiring a writer lock when no orphan candidate files
/// exist on disk. Safely returns `0` without touching any file if another process or
/// thread holds the Tantivy writer lock (`LockBusy`).
pub fn gc_tantivy_index_dir(
    dir: &Path,
    index: &Index,
    min_untracked_age: std::time::Duration,
) -> usize {
    let Ok(pre_metas) = index.load_metas() else {
        return 0;
    };
    let pre_live_ids: HashSet<String> = pre_metas
        .segments
        .iter()
        .map(|s| s.id().uuid_string().replace('-', ""))
        .collect();
    let has_candidates = fs::read_dir(dir).ok().is_some_and(|entries| {
        entries.flatten().any(|entry| {
            let fname = entry.file_name().to_string_lossy().into_owned();
            is_tantivy_orphan_segment_file(&fname, &pre_live_ids)
        })
    });
    if !has_candidates {
        return 0;
    }

    let Ok(writer): tantivy::Result<tantivy::IndexWriter> =
        open_tantivy_writer_with_retry(index, 1, 15_000_000)
    else {
        return 0;
    };
    let _ = writer.garbage_collect_files().wait();
    let Ok(metas) = index.load_metas() else {
        return 0;
    };
    let live_ids: HashSet<String> = metas
        .segments
        .iter()
        .map(|s| s.id().uuid_string().replace('-', ""))
        .collect();
    let mut removed = 0usize;
    let now = SystemTime::now();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let fname = entry.file_name().to_string_lossy().into_owned();
            if !is_tantivy_orphan_segment_file(&fname, &live_ids) {
                continue;
            }
            if !min_untracked_age.is_zero() {
                let too_recent = entry
                    .metadata()
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|mt| now.duration_since(mt).ok())
                    .is_some_and(|age| age < min_untracked_age);
                if too_recent {
                    continue;
                }
            }
            if fs::remove_file(entry.path()).is_ok() {
                removed += 1;
            }
        }
    }
    let _ = writer.wait_merging_threads();
    removed
}

const TOKENIZER_NAME: &str = "ops_folded";
const RECORDS_FILENAME: &str = "ops_records.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpsKind {
    Command,
    ToolRecipe,
    ErrorFix,
    Decision,
    EnvFact,
    Preference,
    Handoff,
}

impl OpsKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::ToolRecipe => "tool_recipe",
            Self::ErrorFix => "error_fix",
            Self::Decision => "decision",
            Self::EnvFact => "env_fact",
            Self::Preference => "preference",
            Self::Handoff => "handoff",
        }
    }
}

impl fmt::Display for OpsKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OpsKind {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "command" | "cmd" | "runbook" => Ok(Self::Command),
            "tool_recipe" | "recipe" | "tool" | "trajectory" => Ok(Self::ToolRecipe),
            "error_fix" | "error" | "fix" | "gotcha" | "pitfall" => Ok(Self::ErrorFix),
            "decision" | "adr" => Ok(Self::Decision),
            "env_fact" | "env" | "environment" | "infra" => Ok(Self::EnvFact),
            "preference" | "pref" | "style" | "policy" => Ok(Self::Preference),
            "handoff" | "checkpoint" => Ok(Self::Handoff),
            other => bail!(
                "unknown memory kind `{other}`; expected one of: command, tool_recipe, error_fix, decision, env_fact, preference, handoff"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OpsStatus {
    #[default]
    Active,
    Superseded,
    Stale,
}

impl OpsStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Superseded => "superseded",
            Self::Stale => "stale",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsRecord {
    pub id: String,
    pub kind: OpsKind,
    pub repo: String,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub error_signature: Option<String>,
    #[serde(default)]
    pub file_path: Option<String>,
    #[serde(default)]
    pub symbol: Option<String>,
    #[serde(default)]
    pub decision_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub fingerprint: Option<String>,
    #[serde(default)]
    pub status: OpsStatus,
    #[serde(default)]
    pub use_count: u64,
    pub created_at: i64,
    pub updated_at: i64,
    #[serde(default)]
    pub redacted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberInput {
    pub kind: OpsKind,
    #[serde(default)]
    pub repo: Option<String>,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub error_signature: Option<String>,
    #[serde(default)]
    pub file_path: Option<String>,
    #[serde(default)]
    pub symbol: Option<String>,
    #[serde(default)]
    pub decision_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub fingerprint: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OpsSearchRequest {
    pub query: String,
    #[serde(default)]
    pub kinds: Vec<OpsKind>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub include_global: bool,
    #[serde(default)]
    pub include_superseded: bool,
    #[serde(default = "default_ops_limit")]
    pub limit: usize,
}

fn default_ops_limit() -> usize {
    10
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsHit {
    pub record: OpsRecord,
    pub score: f64,
    pub stale_warning: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnoseResult {
    pub normalized_signature: String,
    pub extracted_codes: Vec<String>,
    pub matches: Vec<OpsHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryEvent {
    pub timestamp: i64,
    pub tool: String,
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
    pub tokens_sent: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths_cited: Vec<String>,
    pub took_ms: f64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub low_confidence: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolTelemetryStats {
    pub calls: usize,
    pub total_tokens_sent: usize,
    pub avg_tokens_sent: usize,
    pub avg_took_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySummary {
    pub total_calls: usize,
    pub total_tokens_sent: usize,
    pub avg_tokens_sent: usize,
    pub avg_took_ms: f64,
    pub unique_paths_cited: usize,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub by_tool: HashMap<String, ToolTelemetryStats>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub by_client: HashMap<String, ToolTelemetryStats>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent: Vec<TelemetryEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpsStats {
    pub total_records: usize,
    pub active_records: usize,
    pub by_kind: HashMap<String, usize>,
    pub cache: ToolCacheStats,
    #[serde(default)]
    pub telemetry: TelemetrySummary,
}

#[derive(Clone, Copy)]
struct OpsFields {
    id: Field,
    kind: Field,
    repo_ci: Field,
    status: Field,
    title: Field,
    content: Field,
    command: Field,
    error_sig: Field,
    file_path: Field,
    symbol: Field,
    tags: Field,
}

fn build_schema() -> (Schema, OpsFields) {
    let mut b = Schema::builder();
    let text_indexing = TextFieldIndexing::default()
        .set_tokenizer(TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let text_opts = TextOptions::default().set_indexing_options(text_indexing);

    let id = b.add_text_field("id", STRING | STORED);
    let kind = b.add_text_field("kind", STRING | FAST);
    let repo_ci = b.add_text_field("repo_ci", STRING | FAST);
    let status = b.add_text_field("status", STRING | FAST);
    let title = b.add_text_field("title", text_opts.clone());
    let content = b.add_text_field("content", text_opts.clone());
    let command = b.add_text_field("command", text_opts.clone());
    let error_sig = b.add_text_field("error_sig", text_opts.clone());
    let file_path = b.add_text_field("file_path", text_opts.clone());
    let symbol = b.add_text_field("symbol", text_opts.clone());
    let tags = b.add_text_field("tags", text_opts);

    let schema = b.build();
    let fields = OpsFields {
        id,
        kind,
        repo_ci,
        status,
        title,
        content,
        command,
        error_sig,
        file_path,
        symbol,
        tags,
    };
    (schema, fields)
}

fn fields_from_schema(schema: &Schema) -> Result<OpsFields> {
    let f = |n: &str| {
        schema
            .get_field(n)
            .with_context(|| format!("ops schema missing field `{n}`"))
    };
    Ok(OpsFields {
        id: f("id")?,
        kind: f("kind")?,
        repo_ci: f("repo_ci")?,
        status: f("status")?,
        title: f("title")?,
        content: f("content")?,
        command: f("command")?,
        error_sig: f("error_sig")?,
        file_path: f("file_path")?,
        symbol: f("symbol")?,
        tags: f("tags")?,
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

struct StoreInner {
    records: HashMap<String, OpsRecord>,
    index: Index,
    reader: IndexReader,
    fields: OpsFields,
}

pub struct OpsStore {
    dir: PathBuf,
    inner: Mutex<StoreInner>,
    cache: ToolCache,
}

pub(crate) fn quarantine_corrupt_json_file(path: &Path) -> Result<PathBuf> {
    let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("store.json");
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut candidate = parent.join(format!("{file_name}.corrupt-{stamp}"));
    let mut seq = 1u32;
    while candidate.exists() {
        candidate = parent.join(format!("{file_name}.corrupt-{stamp}-{seq}"));
        seq = seq.saturating_add(1);
    }
    if fs::rename(path, &candidate).is_err() {
        if path.is_dir() {
            fs::remove_dir_all(path)?;
        } else {
            fs::copy(path, &candidate)?;
            let _ = fs::remove_file(path);
        }
    }
    Ok(candidate)
}

impl OpsStore {
    pub fn open_or_create(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
        }

        let records_path = dir.join(RECORDS_FILENAME);
        let mut quarantined_records = false;
        let records: HashMap<String, OpsRecord> = if fs::symlink_metadata(&records_path).is_ok() {
            match fs::read(&records_path)
                .map_err(anyhow::Error::from)
                .and_then(|raw| {
                    serde_json::from_slice::<Vec<OpsRecord>>(&raw).map_err(anyhow::Error::from)
                }) {
                Ok(list) => list
                    .into_iter()
                    .map(|mut record| {
                        // Records are masked when stored, but maybe by older rules.
                        record.title = redact_secrets(&record.title).0;
                        record.content = redact_secrets(&record.content).0;
                        record.command = redact::redact_option(record.command).0;
                        record.error_signature = redact::redact_option(record.error_signature).0;
                        (record.id.clone(), record)
                    })
                    .collect(),
                Err(parse_err) => {
                    match quarantine_corrupt_json_file(&records_path) {
                        Ok(backup) => eprintln!(
                            "memento: quarantined unreadable {} to {} (starting empty): {parse_err}",
                            records_path.display(),
                            backup.display()
                        ),
                        Err(qerr) => eprintln!(
                            "memento: unreadable {} could not be quarantined ({qerr}); starting empty: {parse_err}",
                            records_path.display()
                        ),
                    }
                    quarantined_records = true;
                    HashMap::new()
                }
            }
        } else {
            HashMap::new()
        };

        let tantivy_dir = dir.join("tantivy");
        if quarantined_records && tantivy_dir.exists() {
            let _ = fs::remove_dir_all(&tantivy_dir);
        }
        let (index, fields, needs_rebuild) = if tantivy_dir.join("meta.json").is_file() {
            match Index::open_in_dir(&tantivy_dir)
                .map_err(anyhow::Error::from)
                .and_then(|idx| {
                    register_tokenizer(&idx);
                    let f = fields_from_schema(&idx.schema())?;
                    Ok((idx, f))
                }) {
                Ok((idx, f)) => (idx, f, false),
                Err(err) => {
                    eprintln!(
                        "memento: rebuilding unreadable ops tantivy index at {}: {err}",
                        tantivy_dir.display()
                    );
                    let _ = fs::remove_dir_all(&tantivy_dir);
                    fs::create_dir_all(&tantivy_dir)?;
                    let (schema, fields) = build_schema();
                    let settings = IndexSettings {
                        docstore_compression: Compressor::Zstd(ZstdCompressor::default()),
                        ..IndexSettings::default()
                    };
                    let idx = Index::builder()
                        .schema(schema)
                        .settings(settings)
                        .create_in_dir(&tantivy_dir)?;
                    register_tokenizer(&idx);
                    (idx, fields, !records.is_empty())
                }
            }
        } else {
            fs::create_dir_all(&tantivy_dir)?;
            let (schema, fields) = build_schema();
            let settings = IndexSettings {
                docstore_compression: Compressor::Zstd(ZstdCompressor::default()),
                ..IndexSettings::default()
            };
            let idx = Index::builder()
                .schema(schema)
                .settings(settings)
                .create_in_dir(&tantivy_dir)?;
            register_tokenizer(&idx);
            (idx, fields, !records.is_empty())
        };

        if needs_rebuild {
            let mut writer = index.writer_with_num_threads(1, 20 * 1024 * 1024)?;
            for rec in records.values() {
                writer.add_document(record_to_doc(rec, fields))?;
            }
            writer.commit()?;
            writer.wait_merging_threads()?;
        }

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        let cache = ToolCache::open(dir).unwrap_or_else(|err| {
            eprintln!("memento: tool cache unavailable ({err}); starting with empty cache");
            ToolCache::empty(dir)
        });

        Ok(Self {
            dir: dir.to_path_buf(),
            inner: Mutex::new(StoreInner {
                records,
                index,
                reader,
                fields,
            }),
            cache,
        })
    }

    pub fn cache(&self) -> &ToolCache {
        &self.cache
    }

    /// Record or update a typed operational memory with automatic secret redaction,
    /// deduplication, and decision revision superseding.
    pub fn remember(&self, input: RememberInput) -> Result<OpsRecord> {
        let title_raw = input.title.trim();
        let content_raw = input.content.trim();
        if title_raw.is_empty() && content_raw.is_empty() {
            bail!("title or content must be non-empty");
        }
        let repo = input
            .repo
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("global")
            .to_owned();

        let (title, r1) = redact_secrets(title_raw);
        let (content, r2) = redact_secrets(content_raw);
        let (command, r3) = redact::redact_option(input.command.map(|s| s.trim().to_owned()));
        let (error_signature, r4) =
            redact::redact_option(input.error_signature.map(|s| normalize_error_text(&s)));
        let redacted = r1 || r2 || r3 || r4;

        let now = now_unix();
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("ops store lock poisoned"))?;

        let mut superseded_ids = Vec::new();
        // If recording an active decision with an existing decision_id, supersede prior versions.
        if input.kind == OpsKind::Decision {
            if let Some(dec_id) = input
                .decision_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                for rec in guard.records.values_mut() {
                    if rec.kind == OpsKind::Decision
                        && rec.status == OpsStatus::Active
                        && rec.repo.eq_ignore_ascii_case(&repo)
                        && rec
                            .decision_id
                            .as_deref()
                            .is_some_and(|d| d.eq_ignore_ascii_case(dec_id))
                    {
                        rec.status = OpsStatus::Superseded;
                        rec.updated_at = now;
                        superseded_ids.push(rec.id.clone());
                    }
                }
            }
        }

        // Deduplicate by (kind, repo, normalized title/command/error_signature) for non-decision kinds.
        let existing_id = if input.kind != OpsKind::Decision {
            let norm_title = fold_text(&title);
            let norm_cmd = command.as_deref().map(fold_text);
            guard
                .records
                .values()
                .find(|rec| {
                    rec.kind == input.kind
                        && rec.status == OpsStatus::Active
                        && rec.repo.eq_ignore_ascii_case(&repo)
                        && (fold_text(&rec.title) == norm_title
                            || (norm_cmd.is_some()
                                && rec.command.as_deref().map(fold_text) == norm_cmd))
                })
                .map(|rec| rec.id.clone())
        } else {
            None
        };

        let record = if let Some(id) = existing_id {
            let prev = guard.records.get(&id).cloned().unwrap();
            let mut tags = prev.tags;
            for t in input.tags {
                let t = t.trim().to_owned();
                if !t.is_empty() && !tags.iter().any(|x| x.eq_ignore_ascii_case(&t)) {
                    tags.push(t);
                }
            }
            OpsRecord {
                id,
                kind: input.kind,
                repo,
                title,
                content,
                command: command.or(prev.command),
                error_signature: error_signature.or(prev.error_signature),
                file_path: input.file_path.or(prev.file_path),
                symbol: input.symbol.or(prev.symbol),
                decision_id: input.decision_id.or(prev.decision_id),
                tags,
                fingerprint: input.fingerprint.or(prev.fingerprint),
                status: OpsStatus::Active,
                use_count: prev.use_count.saturating_add(1),
                created_at: prev.created_at,
                updated_at: now,
                redacted: redacted || prev.redacted,
            }
        } else {
            OpsRecord {
                id: format!("ops-{}", Uuid::new_v4().simple()),
                kind: input.kind,
                repo,
                title,
                content,
                command,
                error_signature,
                file_path: input.file_path,
                symbol: input.symbol,
                decision_id: input.decision_id,
                tags: input
                    .tags
                    .into_iter()
                    .map(|t| t.trim().to_owned())
                    .filter(|t| !t.is_empty())
                    .collect(),
                fingerprint: input.fingerprint,
                status: OpsStatus::Active,
                use_count: 1,
                created_at: now,
                updated_at: now,
                redacted,
            }
        };

        let fields = guard.fields;
        {
            let mut writer = guard.index.writer_with_num_threads(1, 20 * 1024 * 1024)?;
            for old_id in &superseded_ids {
                writer.delete_term(Term::from_field_text(fields.id, old_id));
                if let Some(old_rec) = guard.records.get(old_id) {
                    writer.add_document(record_to_doc(old_rec, fields))?;
                }
            }
            writer.delete_term(Term::from_field_text(fields.id, &record.id));
            writer.add_document(record_to_doc(&record, fields))?;
            writer.commit()?;
            writer.wait_merging_threads()?;
        }
        guard.reader.reload()?;
        guard.records.insert(record.id.clone(), record.clone());
        persist_records(&self.dir, &guard.records)?;
        Ok(record)
    }

    /// Search operational memories via Tantivy Block-Max WAND + Eigenvector expansion.
    pub fn search(
        &self,
        req: &OpsSearchRequest,
        semantic_terms: &[(String, f64)],
    ) -> Result<Vec<OpsHit>> {
        let limit = req.limit.clamp(1, 100);
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("ops store lock poisoned"))?;
        if guard.records.is_empty() {
            return Ok(Vec::new());
        }
        let fields = guard.fields;
        let searcher = guard.reader.searcher();
        let mut musts: Vec<(Occur, Box<dyn Query>)> = Vec::new();

        if !req.include_superseded {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.status, OpsStatus::Active.as_str()),
                    IndexRecordOption::Basic,
                )),
            ));
        }

        if !req.kinds.is_empty() {
            let kind_qs: Vec<Box<dyn Query>> = req
                .kinds
                .iter()
                .map(|k| -> Box<dyn Query> {
                    Box::new(TermQuery::new(
                        Term::from_field_text(fields.kind, k.as_str()),
                        IndexRecordOption::Basic,
                    ))
                })
                .collect();
            musts.push((Occur::Must, Box::new(BooleanQuery::union(kind_qs))));
        }

        if let Some(repo) = req.repo.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let mut repo_qs: Vec<Box<dyn Query>> = vec![Box::new(TermQuery::new(
                Term::from_field_text(fields.repo_ci, &repo.to_lowercase()),
                IndexRecordOption::Basic,
            ))];
            if req.include_global {
                repo_qs.push(Box::new(TermQuery::new(
                    Term::from_field_text(fields.repo_ci, "global"),
                    IndexRecordOption::Basic,
                )));
            }
            musts.push((Occur::Must, Box::new(BooleanQuery::union(repo_qs))));
        }

        let tokens = tokenize_query(&req.query);
        let has_query = !tokens.is_empty() || !semantic_terms.is_empty();
        if has_query {
            let mut shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
            for tok in &tokens {
                shoulds.push((Occur::Should, multi_field_ops_term(fields, tok, false)));
                if tok.chars().count() >= 5 {
                    shoulds.push((
                        Occur::Should,
                        Box::new(BoostQuery::new(
                            multi_field_ops_term(fields, tok, true),
                            0.35,
                        )),
                    ));
                }
            }
            let token_set: HashSet<&str> = tokens.iter().map(String::as_str).collect();
            for (sem, w) in semantic_terms.iter().take(10) {
                let folded = fold_text(sem);
                if *w > 0.0 && folded.chars().count() >= 3 && !token_set.contains(folded.as_str()) {
                    let boost = (*w as f32 * 1.4).clamp(0.2, 2.0);
                    shoulds.push((
                        Occur::Should,
                        Box::new(BoostQuery::new(
                            multi_field_ops_term(fields, &folded, false),
                            boost,
                        )),
                    ));
                }
            }
            if !shoulds.is_empty() {
                musts.push((Occur::Must, Box::new(BooleanQuery::new(shoulds))));
            }
        }

        let final_query: Box<dyn Query> = if musts.is_empty() {
            Box::new(AllQuery)
        } else {
            Box::new(BooleanQuery::new(musts))
        };

        let top = searcher.search(
            final_query.as_ref(),
            &TopDocs::with_limit(limit.saturating_mul(2).max(16)).order_by_score(),
        )?;
        let max_raw = top.first().map(|(s, _)| *s as f64).unwrap_or(1.0).max(1e-6);

        let now_secs = crate::freshness::now_unix_secs();
        let mut hits = Vec::with_capacity(top.len());
        for (raw, addr) in top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(id) = doc.get_first(fields.id).and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(record) = guard.records.get(id).cloned() else {
                continue;
            };
            let norm_bm25 = if has_query {
                let rel = (raw as f64 / max_raw).clamp(0.0, 1.0);
                let abs = (raw as f64 / (raw as f64 + 6.0)).clamp(0.0, 1.0);
                0.55 * rel + 0.45 * abs
            } else {
                0.5
            };
            let repo_bonus = match (&req.repo, record.repo.as_str()) {
                (Some(wanted), actual) if wanted.eq_ignore_ascii_case(actual) => 0.12,
                _ => 0.0,
            };
            let authority = ((record.use_count as f64).ln_1p() * 0.03).min(0.10);
            let stale_warning = check_file_staleness(&record);
            let stale_penalty = if stale_warning.is_some() { 0.25 } else { 0.0 };
            let base_score = (norm_bm25 + repo_bonus + authority - stale_penalty).clamp(0.0, 1.0);
            let score = crate::freshness::blend_freshness(
                base_score,
                record.updated_at,
                now_secs,
                crate::freshness::OPS_HALF_LIFE_DAYS,
                crate::freshness::OPS_FRESHNESS_WEIGHT,
            )
            .clamp(0.0, 1.0);
            hits.push(OpsHit {
                record,
                score,
                stale_warning,
            });
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.record.updated_at.cmp(&a.record.updated_at))
                .then_with(|| a.record.id.cmp(&b.record.id))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    /// Diagnose an error message or stack trace against stored `error_fix`, `command`,
    /// and `decision` memories.
    pub fn diagnose(
        &self,
        error_text: &str,
        repo: Option<&str>,
        semantic_terms: &[(String, f64)],
        limit: usize,
    ) -> Result<DiagnoseResult> {
        let (clean_err, _) = redact_secrets(error_text);
        let normalized_signature = normalize_error_text(&clean_err);
        let extracted_codes = extract_error_codes(&clean_err);

        let mut query_parts = vec![normalized_signature.clone()];
        query_parts.extend(extracted_codes.iter().cloned());
        let search_query = query_parts.join(" ");

        let matches = self.search(
            &OpsSearchRequest {
                query: search_query,
                kinds: vec![OpsKind::ErrorFix, OpsKind::Command, OpsKind::Decision],
                repo: repo.map(str::to_owned),
                include_global: true,
                include_superseded: false,
                limit: limit.clamp(1, 20),
            },
            semantic_terms,
        )?;

        Ok(DiagnoseResult {
            normalized_signature,
            extracted_codes,
            matches,
        })
    }

    pub fn list(
        &self,
        kind: Option<OpsKind>,
        repo: Option<&str>,
        limit: usize,
    ) -> Result<Vec<OpsRecord>> {
        self.list_offset(kind, repo, 0, limit)
    }

    pub fn list_offset(
        &self,
        kind: Option<OpsKind>,
        repo: Option<&str>,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<OpsRecord>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("ops store lock poisoned"))?;
        let mut out: Vec<OpsRecord> = guard
            .records
            .values()
            .filter(|r| r.status == OpsStatus::Active)
            .filter(|r| kind.is_none_or(|k| r.kind == k))
            .filter(|r| {
                repo.is_none_or(|wanted| {
                    r.repo.eq_ignore_ascii_case(wanted) || r.repo.eq_ignore_ascii_case("global")
                })
            })
            .cloned()
            .collect();
        out.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        let page = out
            .into_iter()
            .skip(offset)
            .take(limit.clamp(1, 200))
            .collect();
        Ok(page)
    }

    /// Append a local, privacy-safe tool invocation event (NO query/question text is ever logged).
    #[allow(clippy::too_many_arguments)]
    pub fn record_telemetry(
        &self,
        tool: &str,
        session_id: Option<&str>,
        client: Option<&str>,
        tokens_sent: usize,
        paths_cited: Vec<String>,
        took_ms: f64,
        low_confidence: bool,
    ) {
        use std::io::Write;
        let path = self.dir.join("telemetry.jsonl");
        let mut dedup_paths = Vec::new();
        let mut seen = HashSet::new();
        for p in paths_cited {
            if !p.is_empty() && seen.insert(p.clone()) {
                dedup_paths.push(p);
                if dedup_paths.len() >= 16 {
                    break;
                }
            }
        }
        let clean_client = client
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let event = TelemetryEvent {
            timestamp: now_unix(),
            tool: tool.to_owned(),
            session_id: session_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("unknown")
                .to_owned(),
            client: clean_client,
            tokens_sent,
            paths_cited: dedup_paths,
            took_ms: (took_ms * 100.0).round() / 100.0,
            low_confidence,
        };
        if let Ok(line) = serde_json::to_string(&event) {
            if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&path) {
                let _ = writeln!(f, "{line}");
            }
        }
    }

    pub fn telemetry_summary(&self) -> TelemetrySummary {
        let path = self.dir.join("telemetry.jsonl");
        let Ok(raw) = fs::read_to_string(&path) else {
            return TelemetrySummary::default();
        };
        let mut events: Vec<TelemetryEvent> = raw
            .lines()
            .filter_map(|line| serde_json::from_str::<TelemetryEvent>(line).ok())
            .collect();
        if events.is_empty() {
            return TelemetrySummary::default();
        }
        let total_calls = events.len();
        let mut total_tokens_sent = 0usize;
        let mut total_took_ms = 0.0f64;
        let mut unique_paths: HashSet<String> = HashSet::new();
        let mut by_tool_acc: HashMap<String, (usize, usize, f64)> = HashMap::new();
        let mut by_client_acc: HashMap<String, (usize, usize, f64)> = HashMap::new();

        for ev in &events {
            total_tokens_sent += ev.tokens_sent;
            total_took_ms += ev.took_ms;
            for p in &ev.paths_cited {
                unique_paths.insert(p.clone());
            }
            let e = by_tool_acc.entry(ev.tool.clone()).or_default();
            e.0 += 1;
            e.1 += ev.tokens_sent;
            e.2 += ev.took_ms;
            if let Some(cl) = &ev.client {
                let ce = by_client_acc.entry(cl.clone()).or_default();
                ce.0 += 1;
                ce.1 += ev.tokens_sent;
                ce.2 += ev.took_ms;
            }
        }

        let to_stats = |acc: HashMap<String, (usize, usize, f64)>| {
            acc.into_iter()
                .map(|(k, (calls, toks, ms))| {
                    (
                        k,
                        ToolTelemetryStats {
                            calls,
                            total_tokens_sent: toks,
                            avg_tokens_sent: toks / calls.max(1),
                            avg_took_ms: ((ms / calls.max(1) as f64) * 100.0).round() / 100.0,
                        },
                    )
                })
                .collect()
        };
        let by_tool = to_stats(by_tool_acc);
        let by_client = to_stats(by_client_acc);

        let recent_start = events.len().saturating_sub(20);
        let recent = events.drain(recent_start..).collect();

        TelemetrySummary {
            total_calls,
            total_tokens_sent,
            avg_tokens_sent: total_tokens_sent / total_calls.max(1),
            avg_took_ms: ((total_took_ms / total_calls.max(1) as f64) * 100.0).round() / 100.0,
            unique_paths_cited: unique_paths.len(),
            by_tool,
            by_client,
            recent,
        }
    }

    pub fn stats(&self) -> Result<OpsStats> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("ops store lock poisoned"))?;
        let mut by_kind = HashMap::new();
        let mut active_records = 0usize;
        for rec in guard.records.values() {
            if rec.status == OpsStatus::Active {
                active_records += 1;
                *by_kind.entry(rec.kind.as_str().to_owned()).or_default() += 1;
            }
        }
        Ok(OpsStats {
            total_records: guard.records.len(),
            active_records,
            by_kind,
            cache: self.cache.stats(),
            telemetry: self.telemetry_summary(),
        })
    }
}

fn record_to_doc(rec: &OpsRecord, f: OpsFields) -> TantivyDocument {
    let mut doc = TantivyDocument::new();
    doc.add_text(f.id, &rec.id);
    doc.add_text(f.kind, rec.kind.as_str());
    doc.add_text(f.repo_ci, rec.repo.to_lowercase());
    doc.add_text(f.status, rec.status.as_str());
    doc.add_text(f.title, &rec.title);
    doc.add_text(f.content, &rec.content);
    if let Some(cmd) = &rec.command {
        doc.add_text(f.command, cmd);
    }
    if let Some(sig) = &rec.error_signature {
        doc.add_text(f.error_sig, sig);
    }
    if let Some(path) = &rec.file_path {
        doc.add_text(f.file_path, path);
    }
    if let Some(sym) = &rec.symbol {
        doc.add_text(f.symbol, sym);
    }
    if !rec.tags.is_empty() {
        doc.add_text(f.tags, rec.tags.join(" "));
    }
    doc
}

fn multi_field_ops_term(f: OpsFields, folded: &str, fuzzy: bool) -> Box<dyn Query> {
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
        make(f.error_sig, 8.0),
        make(f.title, 7.0),
        make(f.symbol, 6.0),
        make(f.command, 5.5),
        make(f.tags, 4.5),
        make(f.file_path, 3.5),
        make(f.content, 1.0),
    ]))
}

fn persist_records(dir: &Path, records: &HashMap<String, OpsRecord>) -> Result<()> {
    let mut list: Vec<&OpsRecord> = records.values().collect();
    list.sort_by(|a, b| a.id.cmp(&b.id));
    let path = dir.join(RECORDS_FILENAME);
    let tmp = dir.join(".ops_records.json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(&list)?)?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

fn check_file_staleness(rec: &OpsRecord) -> Option<String> {
    let path_str = rec.file_path.as_deref()?;
    let path = Path::new(path_str);
    if path.is_absolute() && !path.exists() {
        return Some(format!("referenced file no longer exists: {path_str}"));
    }
    None
}

/// Normalize volatile hex pointers, timestamps, temp dirs, and line numbers out of error text.
pub fn normalize_error_text(raw: &str) -> String {
    static RE_HEX: OnceLock<Regex> = OnceLock::new();
    static RE_LINE_COL: OnceLock<Regex> = OnceLock::new();
    static RE_UUID: OnceLock<Regex> = OnceLock::new();
    static RE_TMP: OnceLock<Regex> = OnceLock::new();

    let hex = RE_HEX.get_or_init(|| Regex::new(r"\b0x[0-9a-fA-F]{4,}\b").unwrap());
    let line_col = RE_LINE_COL.get_or_init(|| Regex::new(r":\d+:\d+\b").unwrap());
    let uuid = RE_UUID.get_or_init(|| {
        Regex::new(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
        )
        .unwrap()
    });
    let tmp = RE_TMP.get_or_init(|| Regex::new(r"/(?:tmp|var/folders)/[^\s:']+").unwrap());

    let s = hex.replace_all(raw, "0xADDR");
    let s = uuid.replace_all(&s, "UUID");
    let s = tmp.replace_all(&s, "<TMP_PATH>");
    let s = line_col.replace_all(&s, "");
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(600)
        .collect()
}

pub fn extract_error_codes(raw: &str) -> Vec<String> {
    static RE_CODE: OnceLock<Regex> = OnceLock::new();
    let re = RE_CODE.get_or_init(|| {
        Regex::new(r"\b(?:E\d{4}|TS\d{4}|SQLITE_[A-Z_]+|ERR_[A-Z_]+|ENOENT|EACCES|EADDRINUSE|SIGKILL|SIGTERM|dyld|lib[a-z0-9_.-]+\.dylib)\b")
            .unwrap()
    });
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for m in re.find_iter(raw) {
        let s = m.as_str().to_owned();
        if seen.insert(s.clone()) {
            out.push(s);
        }
    }
    out
}

fn fold_text(text: &str) -> String {
    text.nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .flat_map(char::to_lowercase)
        .collect()
}

fn tokenize_query(text: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "by", "com", "como", "da", "das", "de", "do",
        "dos", "e", "em", "for", "from", "how", "in", "is", "it", "na", "no", "o", "of", "on",
        "or", "os", "para", "por", "que", "se", "the", "to", "um", "uma", "with",
    ];
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in text.split(|ch: char| !ch.is_alphanumeric() && !is_combining_mark(ch)) {
        let f = fold_text(raw);
        if f.chars().count() < 2 || STOP.contains(&f.as_str()) {
            continue;
        }
        if seen.insert(f.clone()) {
            out.push(f);
        }
        if out.len() >= 24 {
            break;
        }
    }
    out
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn remembers_redacts_supersedes_and_diagnoses_errors() -> Result<()> {
        let dir = tempdir()?;
        let store = OpsStore::open_or_create(dir.path())?;

        // 1. Secret redaction on command remember
        let cmd = store.remember(RememberInput {
            kind: OpsKind::Command,
            repo: Some("memento".into()),
            title: "Build with rustup".into(),
            content: "Use rustup toolchain; HF_TOKEN=hf_1234567890abcdefghij never stored".into(),
            command: Some(
                "PATH=$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin:$PATH cargo test"
                    .into(),
            ),
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: None,
            tags: vec!["rust".into(), "build".into()],
            fingerprint: None,
        })?;
        assert!(cmd.redacted);
        assert!(!cmd.content.contains("hf_123456"));

        // 2. Decision revision superseding
        let d1 = store.remember(RememberInput {
            kind: OpsKind::Decision,
            repo: Some("memento".into()),
            title: "Use SQLite FTS5".into(),
            content: "Initial vault search backend".into(),
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: Some("vault-engine".into()),
            tags: vec!["search".into()],
            fingerprint: None,
        })?;
        let d2 = store.remember(RememberInput {
            kind: OpsKind::Decision,
            repo: Some("memento".into()),
            title: "Use Tantivy 0.27".into(),
            content: "Replaced SQLite FTS5 with Tantivy for 8x smaller disk and Block-Max WAND"
                .into(),
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: Some("vault-engine".into()),
            tags: vec!["search".into()],
            fingerprint: None,
        })?;
        assert_ne!(d1.id, d2.id);
        let active_decisions = store.list(Some(OpsKind::Decision), Some("memento"), 10)?;
        assert_eq!(active_decisions.len(), 1);
        assert_eq!(active_decisions[0].title, "Use Tantivy 0.27");

        // 3. Error diagnosis with noisy stack trace
        store.remember(RememberInput {
            kind: OpsKind::ErrorFix,
            repo: Some("memento".into()),
            title: "Homebrew cargo fails on libllhttp.9.4.dylib".into(),
            content: "Prepend ~/.rustup/toolchains/stable-aarch64-apple-darwin/bin to PATH instead of /opt/homebrew/bin/cargo".into(),
            command: None,
            error_signature: Some("dyld: Library not loaded: /opt/homebrew/opt/llhttp/lib/libllhttp.9.4.dylib".into()),
            file_path: None,
            symbol: None,
            decision_id: None,
            tags: vec!["cargo".into(), "macos".into()],
            fingerprint: None,
        })?;

        let diag = store.diagnose(
            "dyld[16643]: Library not loaded: /opt/homebrew/opt/llhttp/lib/libllhttp.9.4.dylib Referenced from <0x9A6005EC>",
            Some("memento"),
            &[],
            5,
        )?;
        assert!(!diag.matches.is_empty());
        assert_eq!(
            diag.matches[0].record.title,
            "Homebrew cargo fails on libllhttp.9.4.dylib"
        );

        // 4. Fingerprint-verified tool cache
        store.cache().put(
            "cargo_metadata",
            "--no-deps",
            "memento",
            "sha-abc123",
            "7 workspace crates; HF_TOKEN=hf_1234567890abcdefghij",
            12_000,
            3600,
        )?;
        let hit = store
            .cache()
            .get("cargo_metadata", "--no-deps", "memento", "sha-abc123")?
            .expect("cache hit");
        assert!(hit.redacted);
        assert!(!hit.summary.contains("hf_123456"));
        let miss = store
            .cache()
            .get("cargo_metadata", "--no-deps", "memento", "sha-different")?;
        assert!(miss.is_none());
        Ok(())
    }

    #[test]
    fn p2_8_records_privacy_safe_telemetry_without_query_text_and_exposes_in_stats() -> Result<()> {
        let dir = tempdir()?;
        let store = OpsStore::open_or_create(dir.path())?;
        store.record_telemetry(
            "preflight",
            Some("sess-1"),
            Some("claude-code"),
            640,
            vec![
                "src/response_cache.rs".to_owned(),
                "src/privacy.rs".to_owned(),
            ],
            18.4,
            false,
        );
        store.record_telemetry(
            "search_code",
            Some("sess-1"),
            Some("claude-code"),
            420,
            vec!["src/response_cache.rs".to_owned()],
            6.2,
            false,
        );

        let stats = store.stats()?;
        assert_eq!(stats.telemetry.total_calls, 2);
        assert_eq!(stats.telemetry.total_tokens_sent, 1060);
        assert_eq!(stats.telemetry.avg_tokens_sent, 530);
        assert_eq!(stats.telemetry.unique_paths_cited, 2);
        assert_eq!(stats.telemetry.by_tool["preflight"].calls, 1);
        assert_eq!(stats.telemetry.by_tool["search_code"].calls, 1);
        assert_eq!(stats.telemetry.by_client["claude-code"].calls, 2);
        assert_eq!(
            stats.telemetry.recent[0].client.as_deref(),
            Some("claude-code")
        );

        let raw_log = fs::read_to_string(dir.path().join("telemetry.jsonl"))?;
        assert!(!raw_log.contains("\"query\""));
        assert!(!raw_log.contains("\"task\""));
        Ok(())
    }

    #[test]
    fn tdd_0426_ops_search_boosts_fresher_decisions_over_older_ones() -> Result<()> {
        let dir = tempdir()?;
        let store = OpsStore::open_or_create(dir.path())?;
        let old_rec = store.remember(RememberInput {
            kind: OpsKind::Decision,
            title: "Cache eviction policy for gateway".to_owned(),
            content: "Use LRU cache eviction policy for gateway response store.".to_owned(),
            repo: Some("demo".to_owned()),
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: None,
            tags: Vec::new(),
            fingerprint: None,
        })?;
        let fresh_rec = store.remember(RememberInput {
            kind: OpsKind::Decision,
            title: "Cache eviction policy for gateway".to_owned(),
            content: "Use LRU cache eviction policy for gateway response store.".to_owned(),
            repo: Some("demo".to_owned()),
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: None,
            tags: Vec::new(),
            fingerprint: None,
        })?;

        // Backdate `old_rec` by 180 days and give it slightly higher `use_count` (2 vs 1)
        // so without freshness boost `old_rec` would win!
        {
            let mut guard = store.inner.lock().unwrap();
            if let Some(r) = guard.records.get_mut(&old_rec.id) {
                r.updated_at -= 180 * 86_400;
                r.created_at -= 180 * 86_400;
                r.use_count = 2;
            }
        }

        let hits = store.search(
            &OpsSearchRequest {
                query: "cache eviction policy gateway".to_owned(),
                repo: Some("demo".to_owned()),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].record.id,
            fresh_rec.id,
            "fresher decision must rank #1 over 180-day-old decision: {:?}",
            hits.iter()
                .map(|h| (&h.record.id, h.score, h.record.updated_at))
                .collect::<Vec<_>>()
        );
        assert!(
            hits[0].score > hits[1].score + 0.01,
            "fresher decision must have strictly higher score: top={} second={}",
            hits[0].score,
            hits[1].score
        );
        Ok(())
    }

    #[test]
    fn tdd_0433_item2_unreadable_ops_records_backs_up_and_errors() -> Result<()> {
        // Case A: corrupted JSON syntax
        let dir_a = tempfile::tempdir()?;
        let rec_path_a = dir_a.path().join(RECORDS_FILENAME);
        let corrupt_payload = b"{not valid json!!!";
        fs::write(&rec_path_a, corrupt_payload)?;
        let store_a = OpsStore::open_or_create(dir_a.path())?;
        assert_eq!(store_a.stats()?.total_records, 0);
        assert!(
            !rec_path_a.exists(),
            "Item 2/3: unreadable ops_records.json must be quarantined out of the way"
        );
        let backups_a: Vec<_> = fs::read_dir(dir_a.path())?
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("ops_records.json.corrupt-")
            })
            .collect();
        assert_eq!(
            backups_a.len(),
            1,
            "Item 2: expected .corrupt-<date> backup for unreadable ops_records.json"
        );
        assert_eq!(fs::read(backups_a[0].path())?, corrupt_payload);

        // Case B: newer schema version with an unknown `kind` variant
        let dir_b = tempfile::tempdir()?;
        let rec_path_b = dir_b.path().join(RECORDS_FILENAME);
        let future_payload = br#"[{"id":"future-1","kind":"future_kind_v99","title":"t","content":"c","repo":"r","tags":[],"use_count":1,"created_at":1,"updated_at":1,"superseded_by":null,"redacted":false}]"#;
        fs::write(&rec_path_b, future_payload)?;
        let store_b = OpsStore::open_or_create(dir_b.path())?;
        assert_eq!(store_b.stats()?.total_records, 0);
        assert!(
            !rec_path_b.exists(),
            "Item 2/3: newer-version ops_records.json must be moved to .corrupt-<date> without bricking ops"
        );
        let backups_b: Vec<_> = fs::read_dir(dir_b.path())?
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("ops_records.json.corrupt-")
            })
            .collect();
        assert_eq!(
            backups_b.len(),
            1,
            "Item 2: expected .corrupt-<date> backup for newer-version ops_records.json"
        );
        assert_eq!(fs::read(backups_b[0].path())?, future_payload);
        Ok(())
    }

    #[test]
    fn tdd_0433_item11_decision_superseding_is_scoped_to_same_repo() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = OpsStore::open_or_create(dir.path())?;

        let dec_a1 = store.remember(RememberInput {
            kind: OpsKind::Decision,
            title: "Auth v1 in repo A".to_owned(),
            content: "Repo A uses JWT auth.".to_owned(),
            repo: Some("repo-a".to_owned()),
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: Some("auth-strategy".to_owned()),
            tags: Vec::new(),
            fingerprint: None,
        })?;

        let dec_b1 = store.remember(RememberInput {
            kind: OpsKind::Decision,
            title: "Auth v1 in repo B".to_owned(),
            content: "Repo B uses mTLS auth.".to_owned(),
            repo: Some("repo-b".to_owned()),
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: Some("auth-strategy".to_owned()),
            tags: Vec::new(),
            fingerprint: None,
        })?;

        {
            let guard = store.inner.lock().unwrap();
            assert_eq!(
                guard.records.get(&dec_a1.id).unwrap().status,
                OpsStatus::Active,
                "Item 11: decision in repo-b MUST NOT supersede decision with same decision_id in repo-a"
            );
            assert_eq!(
                guard.records.get(&dec_b1.id).unwrap().status,
                OpsStatus::Active
            );
        }

        // Same repo + same decision_id MUST still supersede the older one in repo-a only
        let dec_a2 = store.remember(RememberInput {
            kind: OpsKind::Decision,
            title: "Auth v2 in repo A".to_owned(),
            content: "Repo A switched to OAuth2.".to_owned(),
            repo: Some("REPO-A".to_owned()),
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: Some("auth-strategy".to_owned()),
            tags: Vec::new(),
            fingerprint: None,
        })?;

        let guard = store.inner.lock().unwrap();
        assert_eq!(
            guard.records.get(&dec_a1.id).unwrap().status,
            OpsStatus::Superseded
        );
        assert_eq!(
            guard.records.get(&dec_a2.id).unwrap().status,
            OpsStatus::Active
        );
        assert_eq!(
            guard.records.get(&dec_b1.id).unwrap().status,
            OpsStatus::Active,
            "Item 11: repo-b decision must remain Active when repo-a supersedes its own decision"
        );
        Ok(())
    }

    #[test]
    fn tdd_0435_item3_corrupt_ops_records_quarantined_once_and_boots_cleanly() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let rec_path = dir.path().join(RECORDS_FILENAME);
        let corrupt_payload = br#"{"broken": [json"#;
        fs::write(&rec_path, corrupt_payload)?;

        // 1st open: quarantines corrupt file to .corrupt-<ts>, moves original aside, boots empty!
        let store1 = OpsStore::open_or_create(dir.path())?;
        assert!(
            !rec_path.exists(),
            "Item 3: unreadable ops_records.json must be moved out of the way after backup"
        );
        let backups1: Vec<_> = fs::read_dir(dir.path())?
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("ops_records.json.corrupt-")
            })
            .collect();
        assert_eq!(backups1.len(), 1);
        assert_eq!(fs::read(backups1[0].path())?, corrupt_payload);
        drop(store1);

        // 2nd open (restart): must NOT create another .corrupt copy, and remember() must work!
        let store2 = OpsStore::open_or_create(dir.path())?;
        let backups2: Vec<_> = fs::read_dir(dir.path())?
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("ops_records.json.corrupt-")
            })
            .collect();
        assert_eq!(
            backups2.len(),
            1,
            "Item 3: restart must NOT create duplicate .corrupt copies"
        );
        let rec = store2.remember(RememberInput {
            kind: OpsKind::Decision,
            title: "Recovered store works".to_owned(),
            content: "New decisions persist cleanly without overwriting backup.".to_owned(),
            repo: Some("demo".to_owned()),
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: None,
            tags: Vec::new(),
            fingerprint: None,
        })?;
        assert!(!rec.id.is_empty());
        assert_eq!(
            fs::read(backups1[0].path())?,
            corrupt_payload,
            "Item 3: quarantined backup must remain intact after subsequent remember()"
        );
        Ok(())
    }

    #[test]
    fn tdd_0437_item8c_ops_records_and_tool_cache_as_directory_are_quarantined() -> Result<()> {
        let dir = tempdir()?;
        let rec_dir = dir.path().join(RECORDS_FILENAME);
        let cache_dir = dir.path().join("tool_cache.json");
        fs::create_dir_all(rec_dir.join("nested"))?;
        fs::write(rec_dir.join("nested/marker.txt"), b"keep")?;
        fs::create_dir_all(&cache_dir)?;

        let store = OpsStore::open_or_create(dir.path())?;
        assert!(
            !rec_dir.exists(),
            "Item 8c: ops_records.json directory must be quarantined out of the way"
        );
        assert!(
            !cache_dir.exists(),
            "Item 8c: tool_cache.json directory must be quarantined out of the way"
        );
        let rec_backups: Vec<_> = fs::read_dir(dir.path())?
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("ops_records.json.corrupt-")
            })
            .collect();
        assert_eq!(rec_backups.len(), 1);
        assert!(rec_backups[0].path().join("nested/marker.txt").is_file());

        // Subsequent remember() must persist cleanly to a regular ops_records.json file!
        let rec = store.remember(RememberInput {
            kind: OpsKind::Decision,
            title: "Works after dir quarantine".to_owned(),
            content: "Persisting after ops_records.json directory quarantine.".to_owned(),
            repo: Some("demo".to_owned()),
            command: None,
            error_signature: None,
            file_path: None,
            symbol: None,
            decision_id: None,
            tags: Vec::new(),
            fingerprint: None,
        })?;
        assert!(!rec.id.is_empty());
        assert!(rec_dir.is_file());
        Ok(())
    }

    #[test]
    fn tdd_0440_item6c_ops_list_offset_paginates_deterministically() -> Result<()> {
        let dir = tempdir()?;
        let store = OpsStore::open_or_create(dir.path())?;
        for idx in 0..5usize {
            store.remember(RememberInput {
                kind: OpsKind::Decision,
                title: format!("Decision item {idx}"),
                content: format!("Body for decision number {idx}."),
                repo: Some("demo".to_owned()),
                command: None,
                error_signature: None,
                file_path: None,
                symbol: None,
                decision_id: None,
                tags: Vec::new(),
                fingerprint: None,
            })?;
        }
        let all = store.list(Some(OpsKind::Decision), Some("demo"), 20)?;
        assert_eq!(all.len(), 5);
        let p0 = store.list_offset(Some(OpsKind::Decision), Some("demo"), 0, 2)?;
        let p1 = store.list_offset(Some(OpsKind::Decision), Some("demo"), 2, 2)?;
        let p2 = store.list_offset(Some(OpsKind::Decision), Some("demo"), 4, 2)?;
        let p3 = store.list_offset(Some(OpsKind::Decision), Some("demo"), 10, 2)?;
        assert_eq!(p0.len(), 2);
        assert_eq!(p1.len(), 2);
        assert_eq!(p2.len(), 1);
        assert!(p3.is_empty());
        let combined: Vec<String> = p0.into_iter().chain(p1).chain(p2).map(|r| r.id).collect();
        let all_ids: Vec<String> = all.into_iter().map(|r| r.id).collect();
        assert_eq!(combined, all_ids);
        Ok(())
    }
}
