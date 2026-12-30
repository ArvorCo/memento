//! Passage index for text and document files (`.txt`, `.md`, `.csv`, `.tsv`, `.json`, `.pdf`,
//! `.docx`, `.pptx`, `.xlsx`, `.odt`, `.rtf`, `.html`, `.yaml`, etc.) of code projects.
//!
//! Prose and documents are not code: identifiers do not matter, words are inflected, and one file
//! may mix several languages. Every file is extracted into clean UTF-8 text and split into
//! passages of whole lines, the language of each passage is detected on its own, and the vault
//! schema (accent-preserving, folded, and stemmed fields) is reused, so that a hit always leads
//! back to a file and a line range.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use tantivy::collector::DocSetCollector;
use tantivy::query::TermQuery;
use tantivy::schema::{IndexRecordOption, Term};
use tantivy::{DocAddress, IndexWriter, TantivyDocument};

use super::doc_extract::{self, DocFormat};
use super::{create_index, notes, query, Filters, Note, RefreshOptions, VaultIndex};
use crate::lang_stem;
use crate::ops_memory::redact::{needs_redaction, redact_secrets, REDACTION_RULE_VERSION};

/// Bump when passages must be rebuilt because their content or fields changed.
const FORMAT_VERSION: u32 = 6;
/// Oldest schema version whose Tantivy segments remain query-compatible while a background
/// staging rebuild upgrades the index in place to [`FORMAT_VERSION`].
const MIN_READABLE_FORMAT_VERSION: u32 = 5;
const META_FILENAME: &str = "texts_meta.json";
/// Larger plain-text files are data dumps (census microdata, training corpora), not texts someone reads.
pub const MAX_TEXT_BYTES: u64 = doc_extract::MAX_TEXT_BYTES;
const MIN_PASSAGE_CHARS: usize = 1_200;
const TARGET_PASSAGE_CHARS: usize = 3_000;
const MAX_PASSAGE_CHARS: usize = 4_500;
const EXCERPT_CHARS: usize = 240;
const MAX_STEM_TOKENS: usize = 1_536;
/// Files are read and committed in batches, so memory stays flat and an interrupted run resumes.
const BATCH_BYTES: u64 = 32 * 1024 * 1024;
const MAX_WORKERS: usize = 4;
const MAX_SCAN_WORKERS: usize = 4;
const WRITER_HEAP_BYTES: usize = 64 * 1024 * 1024;
const MIGRATION_WRITER_HEAP_BYTES: usize = 32 * 1024 * 1024;
const STREAM_UPGRADE_BATCH_DOCS: usize = 2_000;
const STREAM_UPGRADE_COMMIT_EVERY: usize = 25_000;
const RRF_K: f64 = 60.0;

/// Function words missing from the shared English and Portuguese list.
const MORE_STOPWORDS: &[&str] = &[
    // Spanish
    "al", "como", "con", "cual", "cuando", "cuanto", "del", "donde", "el", "ella", "ellos", "en",
    "entre", "es", "esa", "ese", "eso", "esta", "este", "esto", "fue", "fueron", "ha", "han",
    "hay", "la", "las", "le", "les", "lo", "los", "muy", "ni", "o", "otra", "otro", "para", "pero",
    "por", "porque", "que", "quien", "ser", "sin", "sobre", "son", "su", "sus", "tambien", "un",
    "una", "unas", "unos", "y", "ya", // French
    "au", "aux", "avec", "ce", "ces", "cette", "dans", "des", "du", "elle", "est", "et", "ils",
    "ne", "ou", "par", "pas", "pour", "qui", "sont", "sur", "une", // Italian
    "alla", "che", "ci", "da", "dal", "della", "delle", "di", "gli", "il", "nel", "nella", "non",
    "per", "si", "sono", "uno", // German
    "auf", "das", "dem", "den", "der", "ein", "eine", "einen", "fur", "ist", "mit", "nicht",
    "sich", "sind", "und", "von", "wie", "zu", "zum", "zur",
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextStats {
    pub files: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub deleted: usize,
    /// Files above [`MAX_TEXT_BYTES`], reported so that nothing is left out silently.
    pub too_large: usize,
}

impl TextStats {
    fn add(&mut self, other: Self) {
        self.files += other.files;
        self.updated += other.updated;
        self.unchanged += other.unchanged;
        self.deleted += other.deleted;
        self.too_large += other.too_large;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextHit {
    pub repo: String,
    pub file_path: String,
    pub lang: String,
    pub line_start: usize,
    pub line_end: usize,
    pub snippet: String,
    pub score: f64,
}

/// Live progress snapshot reported by background `code/texts` format upgrades and per-project
/// redaction migrations so `memento status --json` exposes `active_operation` instead of appearing
/// idle during multi-gigabyte upgrades.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextMigrationProgress {
    pub operation: String,
    pub phase: String,
    pub current_repo: String,
    pub total_repos: u64,
    pub processed_repos: u64,
    pub total_files: u64,
    pub processed_files: u64,
    pub total_passages: u64,
    pub processed_passages: u64,
    pub updated_files: u64,
    pub started_unix_ms: u128,
    pub updated_unix_ms: u128,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct TextMeta {
    version: u32,
    #[serde(default)]
    redaction_rule_version: u32,
    repos: BTreeMap<String, RepoTexts>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct RepoTexts {
    root: String,
    #[serde(default)]
    redaction_rule_version: u32,
    fingerprints: HashMap<String, String>,
}

struct PendingText {
    repo: String,
    rel: String,
    file: PathBuf,
    stamp: String,
    mtime: i64,
    size: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct Passage {
    line_start: usize,
    line_end: usize,
    text: String,
}

#[cfg(test)]
type ProgressObserver = Box<dyn Fn(&TextMigrationProgress) + Send + Sync>;

/// Texts of every indexed project, kept beside the code index.
pub struct TextIndex {
    dir: PathBuf,
    skip_dirs: &'static [&'static str],
    opened: RwLock<Option<Arc<VaultIndex>>>,
    writing: Mutex<()>,
    staging_writing: Mutex<()>,
    redaction_outdated: AtomicBool,
    reindexing: AtomicBool,
    progress: Mutex<Option<TextMigrationProgress>>,
    live_processed_passages: Arc<AtomicUsize>,
    live_files_base: AtomicUsize,
    live_files_repo_cap: AtomicUsize,
    live_repo_seen_files: Arc<AtomicUsize>,
    #[cfg(test)]
    progress_observer: Mutex<Option<ProgressObserver>>,
}

struct ReindexGuard<'a>(&'a AtomicBool);

impl Drop for ReindexGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct ProgressGuard<'a>(&'a Mutex<Option<TextMigrationProgress>>);

impl Drop for ProgressGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.0.lock() {
            *guard = None;
        }
    }
}

fn unix_now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn repo_needs_redaction_migration(meta: &TextMeta, repo: &RepoTexts) -> bool {
    if meta.redaction_rule_version == REDACTION_RULE_VERSION && repo.redaction_rule_version == 0 {
        // Legacy metadata written by an older release that did not yet track per-repo versions
        // but already finished top-level migration to the current rule version.
        return false;
    }
    repo.redaction_rule_version != REDACTION_RULE_VERSION
}

impl TextIndex {
    pub fn new(dir: PathBuf, skip_dirs: &'static [&'static str]) -> Self {
        Self {
            dir,
            skip_dirs,
            opened: RwLock::new(None),
            writing: Mutex::new(()),
            staging_writing: Mutex::new(()),
            redaction_outdated: AtomicBool::new(false),
            reindexing: AtomicBool::new(false),
            progress: Mutex::new(None),
            live_processed_passages: Arc::new(AtomicUsize::new(0)),
            live_files_base: AtomicUsize::new(0),
            live_files_repo_cap: AtomicUsize::new(0),
            live_repo_seen_files: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            progress_observer: Mutex::new(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_progress_observer<F>(&self, observer: F)
    where
        F: Fn(&TextMigrationProgress) + Send + Sync + 'static,
    {
        if let Ok(mut guard) = self.progress_observer.lock() {
            *guard = Some(Box::new(observer));
        }
    }

    fn notify_observer(&self, snap: &TextMigrationProgress) {
        #[cfg(test)]
        if let Ok(guard) = self.progress_observer.lock() {
            if let Some(cb) = guard.as_ref() {
                cb(snap);
            }
        }
        #[cfg(not(test))]
        let _ = snap;
    }

    /// Snapshot of any currently running `code/texts` upgrade or redaction migration.
    pub fn migration_progress(&self) -> Option<TextMigrationProgress> {
        let mut snap = self.progress.lock().ok().and_then(|g| g.clone())?;
        let live_passages = self.live_processed_passages.load(Ordering::Relaxed) as u64;
        if live_passages > snap.processed_passages {
            snap.processed_passages = live_passages;
            snap.updated_unix_ms = unix_now_ms();
        }
        let base = self.live_files_base.load(Ordering::Relaxed) as u64;
        let cap = self.live_files_repo_cap.load(Ordering::Relaxed) as u64;
        let seen = (self.live_repo_seen_files.load(Ordering::Relaxed) as u64).min(cap);
        let live_files = base.saturating_add(seen).min(snap.total_files);
        if live_files > snap.processed_files {
            snap.processed_files = live_files;
            snap.updated_unix_ms = unix_now_ms();
        }
        Some(snap)
    }

    fn set_progress(&self, next: TextMigrationProgress) {
        self.notify_observer(&next);
        if let Ok(mut g) = self.progress.lock() {
            *g = Some(next);
        }
    }

    fn update_progress(&self, f: impl FnOnce(&mut TextMigrationProgress)) {
        let snap = if let Ok(mut g) = self.progress.lock() {
            if let Some(p) = g.as_mut() {
                f(p);
                p.updated_unix_ms = unix_now_ms();
                Some(p.clone())
            } else {
                None
            }
        } else {
            None
        };
        if let Some(s) = snap {
            self.notify_observer(&s);
        }
    }

    /// Returns `true` while a background format upgrade or missing-index rebuild is running.
    pub fn is_reindexing(&self) -> bool {
        self.reindexing.load(Ordering::Acquire)
    }

    /// Mark whether a background rebuild/upgrade is currently scheduled or running.
    pub fn mark_reindexing(&self, active: bool) {
        self.reindexing.store(active, Ordering::Release);
    }

    /// Returns `true` when `code/texts` needs a format upgrade (e.g. v5 -> v6 from 0.4.22)
    /// or was missing/wiped while `repo_meta.json` still knows indexed projects.
    pub fn needs_format_upgrade(&self, known_repos: &[(String, PathBuf)]) -> bool {
        let path = self.dir.join(META_FILENAME);
        if path.is_file() {
            match fs::read(&path)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<TextMeta>(&bytes).ok())
            {
                Some(meta) => meta.version != FORMAT_VERSION,
                None => !known_repos.is_empty(),
            }
        } else {
            !known_repos.is_empty()
        }
    }

    /// Returns `true` when `texts_meta.json` exists for the current schema version but was
    /// written by an older `REDACTION_RULE_VERSION` (either globally or on any individual repo).
    pub fn is_redaction_outdated(&self) -> bool {
        let path = self.dir.join(META_FILENAME);
        fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<TextMeta>(&bytes).ok())
            .is_some_and(|meta| {
                meta.version == FORMAT_VERSION
                    && !meta.repos.is_empty()
                    && (meta.redaction_rule_version != REDACTION_RULE_VERSION
                        || meta
                            .repos
                            .values()
                            .any(|repo| repo_needs_redaction_migration(&meta, repo)))
            })
    }

    /// Informative per-repo map of indexed relative paths -> file sizes in bytes, computed
    /// directly from `texts_meta.json` fingerprints without walking the filesystem.
    /// Keeps reporting counts on readable legacy schema versions (e.g. v5) while a background
    /// upgrade converts the index to [`FORMAT_VERSION`].
    pub fn repo_file_sizes(&self) -> BTreeMap<String, HashMap<String, u64>> {
        let Some(meta) = self.read_meta_readable() else {
            return BTreeMap::new();
        };
        meta.repos
            .into_iter()
            .map(|(repo, texts)| {
                let sizes = texts
                    .fingerprints
                    .into_iter()
                    .map(|(rel, stamp)| (rel, notes::fingerprint_size_bytes(&stamp)))
                    .collect();
                (repo, sizes)
            })
            .collect()
    }

    /// Upgrade an older schema version (e.g. v5 -> v6) or rebuild a missing `code/texts` store
    /// from `known_repos` into a sibling staging directory and swap atomically, preserving 100%
    /// of existing projects with zero downtime on readable legacy indexes.
    ///
    /// Runs **per-project**, checkpoints each completed project into `texts.memento-rebuild` so
    /// an interrupted daemon resumes where it left off, advances `completed_batches` and exact
    /// file counts (`processed_files` / `total_files`), and does NOT hold `self.writing` across
    /// the conversion so concurrent `code index` calls pass through immediately.
    pub fn upgrade_format_if_needed(&self, known_repos: &[(String, PathBuf)]) -> Result<bool> {
        let _staging = self
            .staging_writing
            .lock()
            .map_err(|_| anyhow!("text index staging lock poisoned"))?;
        self.reindexing.store(true, Ordering::Release);
        let _guard = ReindexGuard(&self.reindexing);
        if !self.needs_format_upgrade(known_repos) {
            return Ok(false);
        }
        self.upgrade_format_resumable(known_repos)?;
        Ok(true)
    }

    /// Upgrade an existing `code/texts` index in-place when `REDACTION_RULE_VERSION` changed:
    /// - Processes **one project at a time**, skipping repos already stamped with the current
    ///   `REDACTION_RULE_VERSION` so an interrupted run resumes immediately where it left off.
    /// - Scans each repo's passages in parallel across up to 8 cores with zero-allocation SIMD
    ///   `needs_redaction` **without holding `self.writing`** so concurrent `code index` calls
    ///   never wait behind a full-workspace scan.
    /// - Acquires `self.writing` only per-repo commit and releases it between projects.
    /// - Publishes live [`TextMigrationProgress`] for `status --json`.
    /// - Force-merges any segments with deleted docs at completion and releases idle OS pages.
    pub fn migrate_redaction_if_needed(&self) -> Result<usize> {
        let Some(initial_meta) = self.read_meta_readonly()? else {
            return Ok(0);
        };
        if !self.dir.join("meta.json").is_file() || initial_meta.repos.is_empty() {
            let _writing = self
                .writing
                .lock()
                .map_err(|_| anyhow!("text index writer lock poisoned"))?;
            if let Some(mut meta) = self.read_meta_readonly()? {
                meta.redaction_rule_version = REDACTION_RULE_VERSION;
                for repo_texts in meta.repos.values_mut() {
                    repo_texts.redaction_rule_version = REDACTION_RULE_VERSION;
                }
                self.save_meta(&meta)?;
            }
            self.redaction_outdated.store(false, Ordering::Release);
            return Ok(0);
        }

        let stale_repos: Vec<String> = initial_meta
            .repos
            .iter()
            .filter(|(_, repo)| repo_needs_redaction_migration(&initial_meta, repo))
            .map(|(name, _)| name.clone())
            .collect();

        if stale_repos.is_empty() {
            let _writing = self
                .writing
                .lock()
                .map_err(|_| anyhow!("text index writer lock poisoned"))?;
            if let Some(mut meta) = self.read_meta_readonly()? {
                if meta.redaction_rule_version != REDACTION_RULE_VERSION {
                    meta.redaction_rule_version = REDACTION_RULE_VERSION;
                    self.save_meta(&meta)?;
                }
            }
            self.redaction_outdated.store(false, Ordering::Release);
            return Ok(0);
        }

        let total_files: u64 = stale_repos
            .iter()
            .map(|name| {
                initial_meta
                    .repos
                    .get(name)
                    .map_or(0, |r| r.fingerprints.len() as u64)
            })
            .sum();
        let total_passages = self.open()?.map_or(0, |idx| idx.total_docs().unwrap_or(0)) as u64;
        self.live_processed_passages.store(0, Ordering::Relaxed);
        self.live_files_base.store(0, Ordering::Relaxed);
        self.live_files_repo_cap.store(0, Ordering::Relaxed);
        self.live_repo_seen_files.store(0, Ordering::Relaxed);
        let now_ms = unix_now_ms();
        self.set_progress(TextMigrationProgress {
            operation: "texts_redaction_migration".to_owned(),
            phase: "scanning".to_owned(),
            current_repo: stale_repos[0].clone(),
            total_repos: stale_repos.len() as u64,
            processed_repos: 0,
            total_files,
            processed_files: 0,
            total_passages,
            processed_passages: 0,
            updated_files: 0,
            started_unix_ms: now_ms,
            updated_unix_ms: now_ms,
        });
        let _progress_guard = ProgressGuard(&self.progress);

        let mut total_rewritten = 0usize;
        let mut completed_files_base = 0u64;
        let mut touched_segment_ids: HashSet<tantivy::index::SegmentId> = HashSet::new();
        let scanned_passages = Arc::clone(&self.live_processed_passages);
        let repo_seen_files = Arc::clone(&self.live_repo_seen_files);

        for (repo_idx, repo_name) in stale_repos.iter().enumerate() {
            let repo_file_count = initial_meta
                .repos
                .get(repo_name)
                .map_or(0, |r| r.fingerprints.len() as u64);
            repo_seen_files.store(0, Ordering::Relaxed);
            self.live_files_base
                .store(completed_files_base as usize, Ordering::Relaxed);
            self.live_files_repo_cap
                .store(repo_file_count as usize, Ordering::Relaxed);
            self.update_progress(|p| {
                p.phase = "scanning".to_owned();
                p.current_repo = repo_name.clone();
                p.processed_repos = repo_idx as u64;
                p.processed_files = completed_files_base.min(p.total_files);
            });

            // Phase 1: Parallel zero-alloc SIMD scan of ONLY this repo's passages WITHOUT holding
            // `self.writing`, so concurrent `code index` calls proceed immediately!
            let Some(index) = self.open()? else {
                break;
            };
            let (affected_paths, repo_touched_segs) = self.scan_repo_affected_paths(
                &index,
                repo_name,
                &scanned_passages,
                &repo_seen_files,
            )?;
            self.update_progress(|p| {
                p.processed_passages = scanned_passages.load(Ordering::Relaxed) as u64;
                p.processed_files = (completed_files_base + repo_file_count).min(p.total_files);
            });

            // Phase 2: Acquire `self.writing` ONLY for this single project's rewrite + checkpoint,
            // then immediately drop it before moving to the next project!
            let repo_rewritten = {
                let _writing = self
                    .writing
                    .lock()
                    .map_err(|_| anyhow!("text index writer lock poisoned"))?;
                let Some(mut meta) = self.read_meta_readonly()? else {
                    break;
                };
                let still_stale = meta
                    .repos
                    .get(repo_name)
                    .is_some_and(|repo| repo_needs_redaction_migration(&meta, repo));
                if !still_stale {
                    0
                } else {
                    let count = if affected_paths.is_empty() {
                        0
                    } else {
                        self.update_progress(|p| {
                            p.phase = "rewriting".to_owned();
                        });
                        let write_index = self.open_for_writing()?;
                        touched_segment_ids.extend(repo_touched_segs);
                        self.rewrite_affected_paths_locked(
                            &write_index,
                            &mut meta,
                            &affected_paths,
                        )?
                    };
                    if let Some(repo_texts) = meta.repos.get_mut(repo_name) {
                        repo_texts.redaction_rule_version = REDACTION_RULE_VERSION;
                    }
                    self.save_meta(&meta)?;
                    count
                }
            };
            total_rewritten += repo_rewritten;
            completed_files_base += repo_file_count;
            repo_seen_files.store(0, Ordering::Relaxed);
            self.live_files_base
                .store(completed_files_base as usize, Ordering::Relaxed);
            self.live_files_repo_cap.store(0, Ordering::Relaxed);
            self.update_progress(|p| {
                p.processed_repos = (repo_idx + 1) as u64;
                p.processed_files = completed_files_base.min(p.total_files);
                p.updated_files = total_rewritten as u64;
            });
        }

        // Phase 3: Expunge ONLY the segments that actually held rewritten secrets (avoiding
        // unnecessary multi-GB merges of untouched clean segments while guaranteeing zero
        // rewritten unmasked secrets survive on disk), then promote top-level version.
        {
            let _writing = self
                .writing
                .lock()
                .map_err(|_| anyhow!("text index writer lock poisoned"))?;
            if let Some(mut meta) = self.read_meta_readonly()? {
                if total_rewritten > 0 && !touched_segment_ids.is_empty() {
                    if let Ok(write_index) = self.open_for_writing() {
                        self.update_progress(|p| {
                            p.phase = "compacting".to_owned();
                        });
                        let mut writer: IndexWriter = write_index
                            .index
                            .writer_with_num_threads(1, MIGRATION_WRITER_HEAP_BYTES)?;
                        writer.set_merge_policy(crate::ops_memory::compact_merge_policy());
                        crate::ops_memory::expunge_deleted_segments_matching(
                            &write_index.index,
                            &mut writer,
                            Some(&touched_segment_ids),
                        );
                        writer.wait_merging_threads()?;
                        write_index.reload()?;
                        let _ = write_index.garbage_collect_stale_files(std::time::Duration::ZERO);
                    }
                }
                let all_current = meta
                    .repos
                    .values()
                    .all(|repo| !repo_needs_redaction_migration(&meta, repo));
                if all_current {
                    meta.redaction_rule_version = REDACTION_RULE_VERSION;
                    self.save_meta(&meta)?;
                    self.redaction_outdated.store(false, Ordering::Release);
                }
            }
        }
        crate::ops_memory::release_os_memory();
        Ok(total_rewritten)
    }

    /// Bring the texts of `repos` up to date. With `workspace`, projects that no longer exist
    /// under that directory are dropped as well.
    pub fn refresh(
        &self,
        repos: &[(String, PathBuf)],
        workspace: Option<&Path>,
    ) -> Result<TextStats> {
        let mut writing = self
            .writing
            .lock()
            .map_err(|_| anyhow!("text index writer lock poisoned"))?;
        let mut in_flight_legacy_v5 = false;
        if let Some(existing) = self.read_meta_any() {
            if existing.version != FORMAT_VERSION {
                if existing.version >= MIN_READABLE_FORMAT_VERSION && self.is_reindexing() {
                    // A background v5->v6 upgrade is actively converting all projects in staging;
                    // update ONLY the requested repos on the readable v5 index without stalling
                    // `code index` behind the full conversion. The background worker will pick up
                    // any changed repos before swapping v6 atomically into place.
                    in_flight_legacy_v5 = true;
                } else {
                    // Standalone `code index` with no background upgrade running: release
                    // `self.writing` so the resumable per-project upgrade can run cleanly while
                    // preserving every other project already in `texts_meta.json`.
                    drop(writing);
                    self.upgrade_format_if_needed(repos)?;
                    writing = self
                        .writing
                        .lock()
                        .map_err(|_| anyhow!("text index writer lock poisoned"))?;
                }
            }
        }
        let _writing = writing;
        let (mut meta, needs_redaction_migration) = if in_flight_legacy_v5 {
            let meta = self
                .read_meta_readable()
                .ok_or_else(|| anyhow!("readable legacy text index vanished during refresh"))?;
            (meta, false)
        } else {
            self.load_meta_for_write()?
        };
        if needs_redaction_migration {
            // Migrate ONLY the repos requested by this `refresh()` call so `code index <one>`
            // never stalls behind an entire multi-gigabyte workspace scan or multi-GB segment
            // compaction; other repos are handled by the background per-project migrator.
            let target_names: Vec<String> = repos
                .iter()
                .map(|(name, _)| name.clone())
                .filter(|name| {
                    meta.repos
                        .get(name)
                        .is_some_and(|r| repo_needs_redaction_migration(&meta, r))
                })
                .collect();
            if !target_names.is_empty() && self.dir.join("meta.json").is_file() {
                let write_index = self.open_for_writing()?;
                let counter = Arc::new(AtomicUsize::new(0));
                let file_counter = Arc::new(AtomicUsize::new(0));
                for name in &target_names {
                    let (affected, _) =
                        self.scan_repo_affected_paths(&write_index, name, &counter, &file_counter)?;
                    if !affected.is_empty() {
                        let _ =
                            self.rewrite_affected_paths_locked(&write_index, &mut meta, &affected)?;
                    }
                    if let Some(repo_texts) = meta.repos.get_mut(name) {
                        repo_texts.redaction_rule_version = REDACTION_RULE_VERSION;
                    }
                }
                if meta
                    .repos
                    .values()
                    .all(|r| !repo_needs_redaction_migration(&meta, r))
                {
                    meta.redaction_rule_version = REDACTION_RULE_VERSION;
                    self.redaction_outdated.store(false, Ordering::Release);
                }
                self.save_meta(&meta)?;
            }
        }
        let mut stats = TextStats::default();
        let mut pending = Vec::new();
        let mut removed = Vec::new();

        for (repo, root) in repos {
            let previous = meta.repos.entry(repo.clone()).or_default();
            previous.root = root.display().to_string();
            previous.redaction_rule_version = REDACTION_RULE_VERSION;
            let scan = scan_texts(repo, root, previous, self.skip_dirs)?;
            stats.add(scan.stats);
            pending.extend(scan.pending);
            for rel in scan.deleted {
                previous.fingerprints.remove(&rel);
                removed.push(format!("{repo}/{rel}"));
            }
        }
        if let Some(workspace) = workspace {
            let current: HashSet<&str> = repos.iter().map(|(name, _)| name.as_str()).collect();
            meta.repos.retain(|repo, texts| {
                let gone = !current.contains(repo.as_str())
                    && Path::new(&texts.root).parent() == Some(workspace);
                if gone {
                    stats.deleted += texts.fingerprints.len();
                    removed.extend(texts.fingerprints.keys().map(|rel| format!("{repo}/{rel}")));
                }
                !gone
            });
        }
        meta.repos.retain(|repo, texts| {
            !texts.fingerprints.is_empty() || pending.iter().any(|item| &item.repo == repo)
        });
        if !in_flight_legacy_v5
            && meta
                .repos
                .values()
                .all(|r| r.redaction_rule_version == REDACTION_RULE_VERSION)
        {
            meta.redaction_rule_version = REDACTION_RULE_VERSION;
            self.redaction_outdated.store(false, Ordering::Release);
        }
        if pending.is_empty() && removed.is_empty() {
            if !self.dir.join(META_FILENAME).is_file() {
                fs::create_dir_all(&self.dir)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(&self.dir, fs::Permissions::from_mode(0o700));
                }
                self.save_meta(&meta)?;
            }
            if let Ok(index) = VaultIndex::open(&self.dir) {
                let _ = index.garbage_collect_stale_files(std::time::Duration::from_secs(60));
            }
            return Ok(stats);
        }

        let index = self.open_for_writing()?;
        let mut writer: IndexWriter =
            crate::ops_memory::open_tantivy_writer_with_retry(&index.index, 2, WRITER_HEAP_BYTES)?;
        writer.set_merge_policy(crate::ops_memory::compact_merge_policy());
        for path in &removed {
            writer.delete_term(Term::from_field_text(index.fields.path_exact, path));
        }
        for batch in batches(pending) {
            for (item, passages) in read_batch(batch)? {
                let path = format!("{}/{}", item.repo, item.rel);
                writer.delete_term(Term::from_field_text(index.fields.path_exact, &path));
                for passage in &passages {
                    writer.add_document(passage_doc(&index, &item, &path, passage))?;
                }
                if let Some(texts) = meta.repos.get_mut(&item.repo) {
                    texts.fingerprints.insert(item.rel, item.stamp);
                }
            }
            writer.commit()?;
            self.save_meta(&meta)?;
            // A first run over a large workspace is searchable from its first batch on.
            index.reload()?;
        }
        writer.commit()?;
        writer.wait_merging_threads()?;
        self.save_meta(&meta)?;
        index.reload()?;
        let _ = index.garbage_collect_stale_files(std::time::Duration::from_secs(60));
        Ok(stats)
    }

    /// Rank passages for one or more wordings of the same question (the original and, for example,
    /// its translation). At most one passage per file is returned, and repeated copies are merged
    /// keeping the newest document.
    ///
    /// Freshness is applied per wording before RRF fusion and the returned `TextHit.score` is the
    /// exact score used to order the final list, guaranteeing monotonic non-increasing scores.
    ///
    /// A passage must contain every content word. `relaxed` also accepts passages with half of them
    /// and tolerates typos, for searches that ask for texts and nothing else.
    pub fn search(
        &self,
        wordings: &[&str],
        repo: Option<&str>,
        limit: usize,
        relaxed: bool,
    ) -> Result<Vec<TextHit>> {
        let Some(index) = self.open()? else {
            return Ok(Vec::new());
        };
        let pool = (limit * 8).clamp(24, 200);
        let now_secs = crate::freshness::now_unix_secs();

        struct Candidate {
            rrf_sum: f64,
            max_fresh: f64,
            eff_ts: i64,
            note: Note,
        }

        let mut candidates: Vec<Candidate> = Vec::new();
        let mut position: HashMap<(String, usize), usize> = HashMap::new();
        let mut active_wordings = 0usize;

        for wording in wordings {
            let ranked = index.search_passages(wording, repo, pool, relaxed)?;
            if ranked.is_empty() {
                continue;
            }
            active_wordings += 1;

            // Apply freshness BEFORE RRF rank assignment so fresher equal/near-equal passages
            // always rank ahead of older ones and identical copies prefer the newest file.
            let mut per_wording: Vec<(f64, i64, Note)> = ranked
                .into_iter()
                .map(|mut note| {
                    let eff_ts = crate::freshness::effective_document_timestamp_at(
                        &note.path, None, None, note.mtime, now_secs,
                    );
                    let fresh = crate::freshness::blend_freshness(
                        note.score.unwrap_or(0.0),
                        eff_ts,
                        now_secs,
                        crate::freshness::PASSAGES_HALF_LIFE_DAYS,
                        crate::freshness::PASSAGES_FRESHNESS_WEIGHT,
                    );
                    note.score = Some(fresh);
                    (fresh, eff_ts, note)
                })
                .collect();
            per_wording.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.2.path.cmp(&b.2.path))
            });

            for (rank, (fresh, eff_ts, note)) in per_wording.into_iter().enumerate() {
                let gain = 1.0 / (RRF_K + rank as f64);
                let key = (note.path.clone(), note.lines.0);
                if let Some(&at) = position.get(&key) {
                    candidates[at].rrf_sum += gain;
                    if fresh > candidates[at].max_fresh {
                        candidates[at].max_fresh = fresh;
                    }
                } else {
                    position.insert(key, candidates.len());
                    candidates.push(Candidate {
                        rrf_sum: gain,
                        max_fresh: fresh,
                        eff_ts,
                        note,
                    });
                }
            }
        }

        // Compute the single authoritative final score and store it on `note.score` so the
        // returned scores are always 100% coherent with list order.
        let mut ranked_notes: Vec<(f64, i64, Note)> = candidates
            .into_iter()
            .map(|mut cand| {
                let final_score = if active_wordings <= 1 {
                    cand.max_fresh
                } else {
                    let rrf_norm =
                        (cand.rrf_sum * RRF_K / (active_wordings as f64)).clamp(0.0, 1.0);
                    (0.65 * rrf_norm + 0.35 * cand.max_fresh).clamp(0.0, 1.0)
                };
                cand.note.score = Some(final_score);
                (final_score, cand.eff_ts, cand.note)
            })
            .collect();

        ranked_notes.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.path.cmp(&b.2.path))
        });

        let mut files = HashSet::new();
        let mut copies = HashSet::new();
        let mut page: Vec<Note> = ranked_notes
            .into_iter()
            .map(|(_, _, note)| note)
            .filter(|note| files.insert(note.path.clone()) && copies.insert(note.excerpt.clone()))
            .take(limit)
            .collect();
        let outdated = self.redaction_outdated.load(Ordering::Acquire);
        index.excerpts_with_redaction(&mut page, outdated)?;
        Ok(page
            .into_iter()
            .map(|note| to_hit(note, outdated))
            .collect())
    }

    #[cfg(test)]
    pub(crate) fn overwrite_raw_passage_for_test(
        &self,
        repo: &str,
        rel: &str,
        raw_text: &str,
    ) -> Result<()> {
        let _writing = self
            .writing
            .lock()
            .map_err(|_| anyhow!("text index writer lock poisoned"))?;
        let index = self.open_for_writing()?;
        let mut writer: IndexWriter =
            crate::ops_memory::open_tantivy_writer_with_retry(&index.index, 1, 20_000_000)?;
        let path = format!("{repo}/{rel}");
        writer.delete_term(Term::from_field_text(index.fields.path_exact, &path));
        let item = PendingText {
            repo: repo.to_owned(),
            rel: rel.to_owned(),
            file: PathBuf::from(&path),
            stamp: String::new(),
            mtime: 1_700_000_000,
            size: raw_text.len() as u64,
        };
        let passage = Passage {
            line_start: 1,
            line_end: raw_text.lines().count().max(1),
            text: raw_text.to_owned(),
        };
        writer.add_document(passage_doc(&index, &item, &path, &passage))?;
        writer.commit()?;
        writer.wait_merging_threads()?;
        index.reload()?;
        Ok(())
    }

    /// Number of passages currently searchable.
    pub fn passages(&self) -> Result<usize> {
        self.open()?.map_or(Ok(0), |index| index.total_docs())
    }

    fn open(&self) -> Result<Option<Arc<VaultIndex>>> {
        if let Some(index) = self.cached()? {
            return Ok(Some(index));
        }
        let Some(meta) = self.read_meta_readable() else {
            return Ok(None);
        };
        if !self.dir.join("meta.json").is_file() || meta.repos.is_empty() {
            return Ok(None);
        }
        self.redaction_outdated.store(
            meta.redaction_rule_version != REDACTION_RULE_VERSION,
            Ordering::Release,
        );
        let index = match VaultIndex::open(&self.dir) {
            Ok(idx) => Arc::new(idx),
            Err(_) if meta.version < FORMAT_VERSION => return Ok(None),
            Err(err) => return Err(err),
        };
        self.keep(Some(Arc::clone(&index)))?;
        Ok(Some(index))
    }

    fn open_for_writing(&self) -> Result<Arc<VaultIndex>> {
        if let Some(index) = self.cached()? {
            return Ok(index);
        }
        if !self.dir.join("meta.json").is_file() {
            fs::create_dir_all(&self.dir)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&self.dir, fs::Permissions::from_mode(0o700));
            }
            create_index(&self.dir, true)?;
        }
        let index = Arc::new(VaultIndex::open(&self.dir)?);
        self.keep(Some(Arc::clone(&index)))?;
        Ok(index)
    }

    fn cached(&self) -> Result<Option<Arc<VaultIndex>>> {
        Ok(self
            .opened
            .read()
            .map_err(|_| anyhow!("text index lock poisoned"))?
            .clone())
    }

    fn keep(&self, index: Option<Arc<VaultIndex>>) -> Result<()> {
        *self
            .opened
            .write()
            .map_err(|_| anyhow!("text index lock poisoned"))? = index;
        Ok(())
    }

    /// Read persisted metadata regardless of `version` (used to collect preserved projects
    /// before upgrading an older schema layout).
    fn read_meta_any(&self) -> Option<TextMeta> {
        let path = self.dir.join(META_FILENAME);
        fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<TextMeta>(&bytes).ok())
    }

    /// Read persisted metadata when its schema version is query-compatible with the current
    /// reader (`MIN_READABLE_FORMAT_VERSION..=FORMAT_VERSION`).
    fn read_meta_readable(&self) -> Option<TextMeta> {
        self.read_meta_any()
            .filter(|meta| (MIN_READABLE_FORMAT_VERSION..=FORMAT_VERSION).contains(&meta.version))
    }

    /// Read persisted metadata without ever mutating or deleting `self.dir`.
    /// Returns `Some(meta)` whenever the schema `FORMAT_VERSION` matches (even when
    /// `redaction_rule_version` is older, so reads continue serving with defense-in-depth
    /// redaction until the background migration updates affected docs in-place).
    fn read_meta_readonly(&self) -> Result<Option<TextMeta>> {
        Ok(self
            .read_meta_any()
            .filter(|meta| meta.version == FORMAT_VERSION))
    }

    /// Convert an older format (e.g. v5) or missing `code/texts` directory into a fresh
    /// `FORMAT_VERSION` staging directory (`texts.memento-rebuild`) **one project at a time**
    /// and swap it into place atomically without losing any previously indexed project.
    ///
    /// - Commits and checkpoints `texts.memento-rebuild/texts_meta.json` after every project,
    ///   so killing the daemon mid-upgrade resumes immediately from the remaining projects.
    /// - Streams each project's passages in bounded [`STREAM_UPGRADE_BATCH_DOCS`] batches across
    ///   parallel workers without holding `self.writing`, so concurrent `code index` calls pass
    ///   through immediately; any repo modified concurrently is delta-synced before final swap.
    /// - Publishes live [`TextMigrationProgress`] with exact remaining file and repo counts
    ///   (`processed_files` / `total_files` and `processed_repos` / `total_repos`) reaching 100%.
    fn upgrade_format_resumable(&self, extra_repos: &[(String, PathBuf)]) -> Result<()> {
        if let Some(current) = self.read_meta_any() {
            if current.version == FORMAT_VERSION && self.dir.join("meta.json").is_file() {
                return Ok(());
            }
        }

        let old_meta = self.read_meta_any();
        let staging_dir = self
            .dir
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("texts.memento-rebuild");

        // Attempt to resume an interrupted staging conversion if its schema and redaction rules
        // match the current binary.
        let mut resumed_staging: Option<(VaultIndex, TextMeta)> = None;
        if staging_dir.join("meta.json").is_file() {
            if let Ok(bytes) = fs::read(staging_dir.join(META_FILENAME)) {
                if let Ok(meta) = serde_json::from_slice::<TextMeta>(&bytes) {
                    if meta.version == FORMAT_VERSION
                        && meta.redaction_rule_version == REDACTION_RULE_VERSION
                    {
                        if let Ok(idx) = VaultIndex::open(&staging_dir) {
                            resumed_staging = Some((idx, meta));
                        }
                    }
                }
            }
        }

        let (staging_index, mut new_meta) = if let Some((idx, meta)) = resumed_staging {
            (idx, meta)
        } else {
            if staging_dir.exists() {
                let _ = fs::remove_dir_all(&staging_dir);
            }
            fs::create_dir_all(&staging_dir)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&staging_dir, fs::Permissions::from_mode(0o700));
            }
            create_index(&staging_dir, true)?;
            let idx = VaultIndex::open(&staging_dir)?;
            let meta = TextMeta {
                version: FORMAT_VERSION,
                redaction_rule_version: REDACTION_RULE_VERSION,
                repos: BTreeMap::new(),
            };
            (idx, meta)
        };

        let save_staging_meta = |meta: &TextMeta| -> Result<()> {
            let tmp_meta = staging_dir.join(".texts_meta.json.tmp");
            fs::write(&tmp_meta, serde_json::to_vec(meta)?)?;
            fs::rename(&tmp_meta, staging_dir.join(META_FILENAME))?;
            Ok(())
        };

        let mut writer: IndexWriter = staging_index
            .index
            .writer_with_num_threads(2, MIGRATION_WRITER_HEAP_BYTES)?;
        writer.set_merge_policy(crate::ops_memory::compact_merge_policy());

        let old_readable = old_meta.as_ref().is_some_and(|old| {
            (MIN_READABLE_FORMAT_VERSION..=FORMAT_VERSION).contains(&old.version)
                && self.dir.join("meta.json").is_file()
                && !old.repos.is_empty()
        });
        let legacy_index = if old_readable {
            VaultIndex::open(&self.dir).ok()
        } else {
            None
        };

        let need_redact_check = old_meta
            .as_ref()
            .is_none_or(|old| old.redaction_rule_version != REDACTION_RULE_VERSION);

        // Determine which repos from `old_meta` are already cleanly staged and unchanged so
        // resumed conversions skip them cleanly.
        let repo_already_staged = |staged: &TextMeta, name: &str, expected: &RepoTexts| -> bool {
            staged.repos.get(name).is_some_and(|s| {
                s.redaction_rule_version == REDACTION_RULE_VERSION
                    && s.root == expected.root
                    && s.fingerprints == expected.fingerprints
            })
        };

        let mut pending_legacy_repos: Vec<(String, RepoTexts)> = Vec::new();
        let mut scan_targets: Vec<(String, PathBuf)> = Vec::new();
        let mut accounted_repos: HashSet<String> = HashSet::new();

        if let (Some(old), Some(_)) = (old_meta.as_ref(), legacy_index.as_ref()) {
            for (repo_name, repo_texts) in &old.repos {
                accounted_repos.insert(repo_name.clone());
                if !repo_already_staged(&new_meta, repo_name, repo_texts) {
                    pending_legacy_repos.push((
                        repo_name.clone(),
                        RepoTexts {
                            root: repo_texts.root.clone(),
                            redaction_rule_version: repo_texts.redaction_rule_version,
                            fingerprints: repo_texts.fingerprints.clone(),
                        },
                    ));
                }
            }
        } else if let Some(old) = old_meta.as_ref() {
            for (repo_name, repo_texts) in &old.repos {
                let root = PathBuf::from(&repo_texts.root);
                if root.is_dir()
                    && accounted_repos.insert(repo_name.clone())
                    && !repo_already_staged(&new_meta, repo_name, repo_texts)
                {
                    scan_targets.push((repo_name.clone(), root));
                }
            }
        }

        for (repo, root) in extra_repos {
            if accounted_repos.insert(repo.clone())
                && !new_meta.repos.contains_key(repo)
                && root.is_dir()
            {
                scan_targets.push((repo.clone(), root.clone()));
            }
        }

        // Pre-scan any disk-only extra repos (0.4.23 missing-index recovery) so `total_files`
        // reflects exact files from the very first progress event.
        let mut disk_repo_plans: Vec<(String, PathBuf, Vec<PendingText>)> =
            Vec::with_capacity(scan_targets.len());
        for (repo, root) in scan_targets {
            let empty_prev = RepoTexts::default();
            if let Ok(scan) = scan_texts(&repo, &root, &empty_prev, self.skip_dirs) {
                disk_repo_plans.push((repo, root, scan.pending));
            }
        }

        let total_repos = (pending_legacy_repos.len() + disk_repo_plans.len()) as u64;
        let total_files: u64 = pending_legacy_repos
            .iter()
            .map(|(_, r)| r.fingerprints.len() as u64)
            .sum::<u64>()
            + disk_repo_plans
                .iter()
                .map(|(_, _, items)| items.len() as u64)
                .sum::<u64>();
        let total_legacy_docs = legacy_index
            .as_ref()
            .map_or(0, |idx| idx.total_docs().unwrap_or(0) as u64);

        self.live_processed_passages.store(0, Ordering::Relaxed);
        self.live_files_base.store(0, Ordering::Relaxed);
        self.live_files_repo_cap.store(0, Ordering::Relaxed);
        self.live_repo_seen_files.store(0, Ordering::Relaxed);

        let first_repo = pending_legacy_repos
            .first()
            .map(|(n, _)| n.clone())
            .or_else(|| disk_repo_plans.first().map(|(n, _, _)| n.clone()))
            .unwrap_or_default();
        let now_ms = unix_now_ms();
        self.set_progress(TextMigrationProgress {
            operation: "texts_upgrade".to_owned(),
            phase: "upgrading".to_owned(),
            current_repo: first_repo,
            total_repos,
            processed_repos: 0,
            total_files,
            processed_files: 0,
            total_passages: total_legacy_docs,
            processed_passages: 0,
            updated_files: 0,
            started_unix_ms: now_ms,
            updated_unix_ms: now_ms,
        });
        let _progress_guard = ProgressGuard(&self.progress);

        let mut staging_had_deletes = false;
        let mut completed_repos = 0u64;
        let mut completed_files_base = 0u64;
        let mut total_updated_files = 0u64;
        let scanned_passages = Arc::clone(&self.live_processed_passages);
        let repo_seen_files = Arc::clone(&self.live_repo_seen_files);

        if let Some(ref legacy_idx) = legacy_index {
            for (repo_name, mut repo_texts) in pending_legacy_repos {
                let repo_file_count = repo_texts.fingerprints.len() as u64;
                repo_seen_files.store(0, Ordering::Relaxed);
                self.live_files_base
                    .store(completed_files_base as usize, Ordering::Relaxed);
                self.live_files_repo_cap
                    .store(repo_file_count as usize, Ordering::Relaxed);
                self.update_progress(|p| {
                    p.phase = "upgrading".to_owned();
                    p.current_repo = repo_name.clone();
                    p.processed_repos = completed_repos;
                    p.processed_files = completed_files_base.min(p.total_files);
                });

                let updated_here = self.convert_legacy_repo_into_staging(
                    legacy_idx,
                    &staging_index,
                    &mut writer,
                    &repo_name,
                    &mut repo_texts,
                    need_redact_check,
                    new_meta.repos.contains_key(&repo_name),
                    &mut staging_had_deletes,
                    &scanned_passages,
                    &repo_seen_files,
                )?;
                repo_texts.redaction_rule_version = REDACTION_RULE_VERSION;
                new_meta.repos.insert(repo_name.clone(), repo_texts);
                writer.commit()?;
                save_staging_meta(&new_meta)?;

                completed_repos += 1;
                completed_files_base += repo_file_count;
                total_updated_files += updated_here as u64;
                repo_seen_files.store(0, Ordering::Relaxed);
                self.live_files_base
                    .store(completed_files_base as usize, Ordering::Relaxed);
                self.live_files_repo_cap.store(0, Ordering::Relaxed);
                self.update_progress(|p| {
                    p.processed_repos = completed_repos;
                    p.processed_files = completed_files_base.min(p.total_files);
                    p.processed_passages = scanned_passages.load(Ordering::Relaxed) as u64;
                    p.updated_files = total_updated_files;
                });
            }
        }

        for (repo_name, root, pending_items) in disk_repo_plans {
            let repo_file_count = pending_items.len() as u64;
            repo_seen_files.store(0, Ordering::Relaxed);
            self.live_files_base
                .store(completed_files_base as usize, Ordering::Relaxed);
            self.live_files_repo_cap
                .store(repo_file_count as usize, Ordering::Relaxed);
            self.update_progress(|p| {
                p.phase = "upgrading".to_owned();
                p.current_repo = repo_name.clone();
                p.processed_repos = completed_repos;
                p.processed_files = completed_files_base.min(p.total_files);
            });

            if new_meta.repos.contains_key(&repo_name) {
                writer.delete_term(Term::from_field_text(
                    staging_index.fields.dir_ci,
                    &repo_name.to_lowercase(),
                ));
                staging_had_deletes = true;
            }
            let entry = new_meta.repos.entry(repo_name.clone()).or_default();
            entry.root = root.display().to_string();
            entry.redaction_rule_version = REDACTION_RULE_VERSION;
            let mut written_files_in_repo = 0usize;
            for batch in batches(pending_items) {
                for (item, passages) in read_batch(batch)? {
                    let path = format!("{}/{}", item.repo, item.rel);
                    for passage in &passages {
                        writer.add_document(passage_doc(&staging_index, &item, &path, passage))?;
                    }
                    entry.fingerprints.insert(item.rel, item.stamp);
                    written_files_in_repo += 1;
                    repo_seen_files.store(written_files_in_repo, Ordering::Relaxed);
                }
                writer.commit()?;
            }
            writer.commit()?;
            save_staging_meta(&new_meta)?;

            completed_repos += 1;
            completed_files_base += repo_file_count;
            total_updated_files += written_files_in_repo as u64;
            repo_seen_files.store(0, Ordering::Relaxed);
            self.live_files_base
                .store(completed_files_base as usize, Ordering::Relaxed);
            self.live_files_repo_cap.store(0, Ordering::Relaxed);
            self.update_progress(|p| {
                p.processed_repos = completed_repos;
                p.processed_files = completed_files_base.min(p.total_files);
                p.updated_files = total_updated_files;
            });
        }

        // Final promotion: acquire `self.writing` briefly to sync any repo that changed via a
        // concurrent `code index` while staging ran, expunge deleted docs, and swap atomically.
        {
            let _writing = self
                .writing
                .lock()
                .map_err(|_| anyhow!("text index writer lock poisoned"))?;
            if let Some(live_meta) = self.read_meta_any() {
                if live_meta.version == FORMAT_VERSION && self.dir.join("meta.json").is_file() {
                    drop(writer);
                    drop(staging_index);
                    let _ = fs::remove_dir_all(&staging_dir);
                    return Ok(());
                }
                if (MIN_READABLE_FORMAT_VERSION..=FORMAT_VERSION).contains(&live_meta.version)
                    && self.dir.join("meta.json").is_file()
                {
                    let delta_repos: Vec<(String, RepoTexts)> = live_meta
                        .repos
                        .iter()
                        .filter(|(name, live_repo)| {
                            new_meta.repos.get(*name).is_none_or(|staged| {
                                staged.root != live_repo.root
                                    || staged.fingerprints != live_repo.fingerprints
                            })
                        })
                        .map(|(name, live_repo)| {
                            (
                                name.clone(),
                                RepoTexts {
                                    root: live_repo.root.clone(),
                                    redaction_rule_version: live_repo.redaction_rule_version,
                                    fingerprints: live_repo.fingerprints.clone(),
                                },
                            )
                        })
                        .collect();
                    if !delta_repos.is_empty() {
                        if let Ok(fresh_legacy) = VaultIndex::open(&self.dir) {
                            let dummy_pass = Arc::new(AtomicUsize::new(0));
                            let dummy_files = Arc::new(AtomicUsize::new(0));
                            for (repo_name, mut repo_texts) in delta_repos {
                                let _ = self.convert_legacy_repo_into_staging(
                                    &fresh_legacy,
                                    &staging_index,
                                    &mut writer,
                                    &repo_name,
                                    &mut repo_texts,
                                    true,
                                    new_meta.repos.contains_key(&repo_name),
                                    &mut staging_had_deletes,
                                    &dummy_pass,
                                    &dummy_files,
                                )?;
                                repo_texts.redaction_rule_version = REDACTION_RULE_VERSION;
                                new_meta.repos.insert(repo_name, repo_texts);
                            }
                        }
                    }
                    // Drop any repo that was deleted from live_meta while staging ran.
                    let removed_repos: Vec<String> = new_meta
                        .repos
                        .keys()
                        .filter(|name| !live_meta.repos.contains_key(*name))
                        .cloned()
                        .collect();
                    for gone in removed_repos {
                        writer.delete_term(Term::from_field_text(
                            staging_index.fields.dir_ci,
                            &gone.to_lowercase(),
                        ));
                        staging_had_deletes = true;
                        new_meta.repos.remove(&gone);
                    }
                }
            }

            new_meta
                .repos
                .retain(|_, texts| !texts.fingerprints.is_empty());

            writer.commit()?;
            let has_deleted_docs = staging_had_deletes
                || staging_index
                    .index
                    .load_metas()
                    .map(|m| m.segments.iter().any(|s| s.num_deleted_docs() > 0))
                    .unwrap_or(false);
            if has_deleted_docs {
                self.update_progress(|p| {
                    p.phase = "compacting".to_owned();
                });
                crate::ops_memory::expunge_deleted_segments(&staging_index.index, &mut writer);
            }
            writer.wait_merging_threads()?;
            let _ = staging_index.garbage_collect_stale_files(std::time::Duration::ZERO);
            save_staging_meta(&new_meta)?;
            drop(staging_index);
            // Release all mmap handles held against `self.dir` BEFORE renaming it on Windows
            // (where renaming a directory with an open mmap fails with `os error 5`).
            drop(legacy_index);

            // Atomically swap staging directory into `self.dir` while holding `self.writing`.
            self.keep(None)?;
            let backup_dir = self
                .dir
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("texts.memento-old");
            if backup_dir.exists() {
                let _ = fs::remove_dir_all(&backup_dir);
            }
            let had_old = self.dir.exists();
            if had_old {
                // Retry briefly so any concurrent reader finishing a query on Windows releases its
                // mmap handles before swapping the directory.
                let mut last_err = None;
                for attempt in 0..10 {
                    match fs::rename(&self.dir, &backup_dir) {
                        Ok(()) => {
                            last_err = None;
                            break;
                        }
                        Err(err) => {
                            last_err = Some(err);
                            if attempt < 9 {
                                std::thread::sleep(std::time::Duration::from_millis(25));
                            }
                        }
                    }
                }
                if let Some(err) = last_err {
                    let _ = fs::remove_dir_all(&staging_dir);
                    return Err(err).context("swap legacy text index directory");
                }
            }
            if let Err(err) = fs::rename(&staging_dir, &self.dir) {
                if had_old && backup_dir.exists() {
                    let _ = fs::rename(&backup_dir, &self.dir);
                }
                let _ = fs::remove_dir_all(&staging_dir);
                return Err(err).context("promote upgraded text index directory");
            }
            if backup_dir.exists() {
                let _ = fs::remove_dir_all(&backup_dir);
            }
            self.redaction_outdated.store(false, Ordering::Release);
            if self.dir.join("meta.json").is_file() && !new_meta.repos.is_empty() {
                if let Ok(reopened) = VaultIndex::open(&self.dir) {
                    let _ = self.keep(Some(Arc::new(reopened)));
                }
            }
        }
        crate::ops_memory::release_os_memory();
        Ok(())
    }

    /// Stream and convert a single legacy repo's passages from `legacy_index` into `staging_index`,
    /// running zero-alloc SIMD redaction checks in parallel batches and rewriting only affected
    /// files (from disk when present, else scrubbed in-place).
    #[allow(clippy::too_many_arguments)]
    fn convert_legacy_repo_into_staging(
        &self,
        legacy_index: &VaultIndex,
        staging_index: &VaultIndex,
        writer: &mut IndexWriter,
        repo_name: &str,
        repo_texts: &mut RepoTexts,
        need_redact_check: bool,
        replace_existing_staged: bool,
        staging_had_deletes: &mut bool,
        scanned_passages: &Arc<AtomicUsize>,
        repo_seen_files: &Arc<AtomicUsize>,
    ) -> Result<usize> {
        use tantivy::schema::Value;

        if replace_existing_staged {
            writer.delete_term(Term::from_field_text(
                staging_index.fields.dir_ci,
                &repo_name.to_lowercase(),
            ));
            *staging_had_deletes = true;
        }

        let fields = legacy_index.fields;
        let searcher = legacy_index.reader.searcher();
        let repo_query = TermQuery::new(
            Term::from_field_text(fields.dir_ci, &repo_name.to_lowercase()),
            IndexRecordOption::Basic,
        );
        let mut addrs: Vec<DocAddress> = searcher
            .search(&repo_query, &DocSetCollector)?
            .into_iter()
            .collect();
        addrs.sort_unstable_by_key(|a| (a.segment_ord, a.doc_id));

        struct RawLegacyPassage {
            path: String,
            item: PendingText,
            passage: Passage,
            excerpt: String,
        }

        let mut affected_paths: HashSet<String> = HashSet::new();
        let mut batch_raw: Vec<RawLegacyPassage> = Vec::with_capacity(STREAM_UPGRADE_BATCH_DOCS);
        let mut written_since_commit = 0usize;
        let mut seen_files: HashSet<String> = HashSet::new();

        let flush_batch = |batch: &mut Vec<RawLegacyPassage>,
                           writer: &mut IndexWriter,
                           affected: &mut HashSet<String>,
                           written_since_commit: &mut usize|
         -> Result<()> {
            if batch.is_empty() {
                return Ok(());
            }
            let taken = std::mem::take(batch);
            let count = taken.len();
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, MAX_SCAN_WORKERS)
                .min((count / 64).max(1));
            let chunk_size = count.div_ceil(workers);

            let results: Vec<(Vec<TantivyDocument>, Vec<String>)> = std::thread::scope(|s| {
                let handles: Vec<_> = taken
                    .chunks(chunk_size)
                    .map(|chunk| {
                        s.spawn(move || {
                            let mut docs = Vec::with_capacity(chunk.len());
                            let mut hit_paths = Vec::new();
                            for raw in chunk {
                                let is_affected = need_redact_check
                                    && (raw.passage.text.contains("[REDACTED_SECRET]")
                                        || raw.excerpt.contains("[REDACTED_SECRET]")
                                        || needs_redaction(&raw.passage.text)
                                        || needs_redaction(&raw.excerpt));
                                if is_affected {
                                    hit_paths.push(raw.path.clone());
                                } else {
                                    docs.push(passage_doc(
                                        staging_index,
                                        &raw.item,
                                        &raw.path,
                                        &raw.passage,
                                    ));
                                }
                            }
                            (docs, hit_paths)
                        })
                    })
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });

            for (docs, hit_paths) in results {
                for p in hit_paths {
                    affected.insert(p);
                }
                for doc in docs {
                    writer.add_document(doc)?;
                    *written_since_commit += 1;
                }
            }
            scanned_passages.fetch_add(count, Ordering::Relaxed);
            if *written_since_commit >= STREAM_UPGRADE_COMMIT_EVERY {
                writer.commit()?;
                *written_since_commit = 0;
            }
            Ok(())
        };

        let mut cached_seg_ord: Option<u32> = None;
        let mut cached_store = None;
        for addr in addrs {
            if cached_seg_ord != Some(addr.segment_ord) {
                cached_store = searcher
                    .segment_reader(addr.segment_ord)
                    .get_store_reader(16)
                    .ok();
                cached_seg_ord = Some(addr.segment_ord);
            }
            let Some(store) = cached_store.as_ref() else {
                continue;
            };
            let Ok(doc) = store.get::<TantivyDocument>(addr.doc_id) else {
                continue;
            };
            let Some(path) = doc.get_first(fields.path_exact).and_then(|v| v.as_str()) else {
                continue;
            };
            let Some((doc_repo, rel)) = path.split_once('/') else {
                continue;
            };
            if doc_repo != repo_name {
                continue;
            }
            if seen_files.insert(path.to_owned()) {
                repo_seen_files.store(seen_files.len(), Ordering::Relaxed);
            }
            let body = doc
                .get_first(fields.body)
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let excerpt = doc
                .get_first(fields.excerpt)
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let mtime = doc
                .get_first(fields.mtime)
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let size = doc
                .get_first(fields.size)
                .and_then(|v| v.as_i64())
                .unwrap_or(0)
                .max(0) as u64;
            let (line_start, line_end) = fields.passage.map_or((1, 1), |pf| {
                let s = doc
                    .get_first(pf.line_start)
                    .and_then(|v| v.as_i64())
                    .unwrap_or(1)
                    .max(1) as usize;
                let e = doc
                    .get_first(pf.line_end)
                    .and_then(|v| v.as_i64())
                    .unwrap_or(s as i64)
                    .max(s as i64) as usize;
                (s, e)
            });
            batch_raw.push(RawLegacyPassage {
                path: path.to_owned(),
                item: PendingText {
                    repo: repo_name.to_owned(),
                    rel: rel.to_owned(),
                    file: PathBuf::from(path),
                    stamp: String::new(),
                    mtime,
                    size,
                },
                passage: Passage {
                    line_start,
                    line_end,
                    text: body.to_owned(),
                },
                excerpt: excerpt.to_owned(),
            });
            if batch_raw.len() >= STREAM_UPGRADE_BATCH_DOCS {
                flush_batch(
                    &mut batch_raw,
                    writer,
                    &mut affected_paths,
                    &mut written_since_commit,
                )?;
            }
        }
        flush_batch(
            &mut batch_raw,
            writer,
            &mut affected_paths,
            &mut written_since_commit,
        )?;

        if affected_paths.is_empty() {
            return Ok(0);
        }

        let mut disk_reextract: Vec<PendingText> = Vec::new();
        let mut in_place_paths: Vec<String> = Vec::new();
        for full_key in &affected_paths {
            // Remove any sibling clean passages of this file already added above.
            writer.delete_term(Term::from_field_text(
                staging_index.fields.path_exact,
                full_key,
            ));
            *staging_had_deletes = true;
            let mut scheduled_disk = false;
            if let Some((_, rel)) = full_key.split_once('/') {
                let disk_file = Path::new(&repo_texts.root).join(rel);
                if let Ok(fs_meta) = fs::metadata(&disk_file) {
                    if fs_meta.is_file() && fs_meta.len() > 0 {
                        if let (Ok(stamp), Ok(mtime)) =
                            (notes::fingerprint(&fs_meta), notes::mtime(&fs_meta))
                        {
                            disk_reextract.push(PendingText {
                                repo: repo_name.to_owned(),
                                rel: rel.to_owned(),
                                file: disk_file,
                                stamp,
                                mtime,
                                size: fs_meta.len(),
                            });
                            scheduled_disk = true;
                        }
                    }
                }
            }
            if !scheduled_disk {
                in_place_paths.push(full_key.clone());
            }
        }

        let mut rewritten = 0usize;
        for batch in batches(disk_reextract) {
            for (item, passages) in read_batch(batch)? {
                let path = format!("{}/{}", item.repo, item.rel);
                for passage in &passages {
                    writer.add_document(passage_doc(staging_index, &item, &path, passage))?;
                }
                repo_texts.fingerprints.insert(item.rel, item.stamp);
                rewritten += 1;
            }
        }
        for full_key in &in_place_paths {
            let entries = Self::load_scrubbed_passages_for_path(legacy_index, full_key)?;
            for (item, passage) in entries {
                writer.add_document(passage_doc(staging_index, &item, full_key, &passage))?;
            }
            rewritten += 1;
        }
        Ok(rewritten)
    }

    /// Load metadata for a write operation (`refresh`).
    /// - Matching `FORMAT_VERSION` + matching `REDACTION_RULE_VERSION`: keep as-is.
    /// - Matching `FORMAT_VERSION` + older `REDACTION_RULE_VERSION`: keep all repos/files and
    ///   signal an in-place targeted redaction migration (never wipes unaffected projects).
    /// - Incompatible `FORMAT_VERSION` (schema layout changed): discard old directory before rebuild.
    fn load_meta_for_write(&self) -> Result<(TextMeta, bool)> {
        if let Some(meta) = self.read_meta_readonly()? {
            let needs_migration = self.dir.join("meta.json").is_file()
                && !meta.repos.is_empty()
                && (meta.redaction_rule_version != REDACTION_RULE_VERSION
                    || meta
                        .repos
                        .values()
                        .any(|repo| repo_needs_redaction_migration(&meta, repo)));
            return Ok((meta, needs_migration));
        }
        if self.dir.is_dir() {
            self.keep(None)?;
            fs::remove_dir_all(&self.dir).context("discard outdated text index")?;
        }
        Ok((
            TextMeta {
                version: FORMAT_VERSION,
                redaction_rule_version: REDACTION_RULE_VERSION,
                repos: BTreeMap::new(),
            },
            false,
        ))
    }

    /// Parallel zero-allocation SIMD scan of a single project's stored passages to identify the
    /// exact `repo/rel` file paths whose text changes under the current `REDACTION_RULE_VERSION`
    /// or previously contained `[REDACTED_SECRET]`, plus the exact Tantivy `SegmentId`s containing
    /// those affected docs. Runs lock-free via `IndexReader::searcher()`.
    fn scan_repo_affected_paths(
        &self,
        index: &VaultIndex,
        repo_name: &str,
        scanned_counter: &Arc<AtomicUsize>,
        seen_files_counter: &Arc<AtomicUsize>,
    ) -> Result<(HashSet<String>, HashSet<tantivy::index::SegmentId>)> {
        use tantivy::schema::Value;

        let fields = index.fields;
        let searcher = index.reader.searcher();
        let repo_query = TermQuery::new(
            Term::from_field_text(fields.dir_ci, &repo_name.to_lowercase()),
            IndexRecordOption::Basic,
        );
        let mut addrs: Vec<DocAddress> = searcher
            .search(&repo_query, &DocSetCollector)?
            .into_iter()
            .collect();
        if addrs.is_empty() {
            return Ok((HashSet::new(), HashSet::new()));
        }
        addrs.sort_unstable_by_key(|a| (a.segment_ord, a.doc_id));

        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, MAX_SCAN_WORKERS)
            .min((addrs.len() / 64).max(1));
        let chunk_size = addrs.len().div_ceil(workers);
        let searcher_ref = &searcher;
        let counter_ref = scanned_counter;
        let files_counter_ref = seen_files_counter;

        let partials: Vec<(HashSet<String>, HashSet<tantivy::index::SegmentId>)> =
            std::thread::scope(|s| {
                let handles: Vec<_> = addrs
                    .chunks(chunk_size)
                    .map(|chunk| {
                        s.spawn(move || {
                            let mut local_affected = HashSet::new();
                            let mut local_segs = HashSet::new();
                            let mut cached_seg_ord: Option<u32> = None;
                            let mut cached_seg_id: Option<tantivy::index::SegmentId> = None;
                            let mut cached_store = None;
                            let mut local_count = 0usize;
                            let mut local_files = 0usize;
                            let mut prev_path = String::new();

                            for &addr in chunk {
                                if cached_seg_ord != Some(addr.segment_ord) {
                                    let seg = searcher_ref.segment_reader(addr.segment_ord);
                                    cached_seg_id = Some(seg.segment_id());
                                    cached_store = seg.get_store_reader(16).ok();
                                    cached_seg_ord = Some(addr.segment_ord);
                                }
                                let Some(store) = cached_store.as_ref() else {
                                    continue;
                                };
                                let Ok(doc) = store.get::<TantivyDocument>(addr.doc_id) else {
                                    continue;
                                };
                                local_count += 1;
                                if local_count & 0xff == 0 {
                                    counter_ref.fetch_add(256, Ordering::Relaxed);
                                }
                                let Some(path) =
                                    doc.get_first(fields.path_exact).and_then(|v| v.as_str())
                                else {
                                    continue;
                                };
                                if !path.split_once('/').is_some_and(|(r, _)| r == repo_name) {
                                    continue;
                                }
                                if prev_path != path {
                                    prev_path.clear();
                                    prev_path.push_str(path);
                                    local_files += 1;
                                    if local_files & 0x0f == 0 {
                                        files_counter_ref.fetch_add(16, Ordering::Relaxed);
                                    }
                                }
                                if local_affected.contains(path) {
                                    if let Some(sid) = cached_seg_id {
                                        local_segs.insert(sid);
                                    }
                                    continue;
                                }
                                let body = doc
                                    .get_first(fields.body)
                                    .and_then(|v| v.as_str())
                                    .unwrap_or_default();
                                let excerpt = doc
                                    .get_first(fields.excerpt)
                                    .and_then(|v| v.as_str())
                                    .unwrap_or_default();
                                if body.contains("[REDACTED_SECRET]")
                                    || excerpt.contains("[REDACTED_SECRET]")
                                    || needs_redaction(body)
                                    || needs_redaction(excerpt)
                                {
                                    local_affected.insert(path.to_owned());
                                    if let Some(sid) = cached_seg_id {
                                        local_segs.insert(sid);
                                    }
                                }
                            }
                            let rem = local_count & 0xff;
                            if rem > 0 {
                                counter_ref.fetch_add(rem, Ordering::Relaxed);
                            }
                            let rem_files = local_files & 0x0f;
                            if rem_files > 0 {
                                files_counter_ref.fetch_add(rem_files, Ordering::Relaxed);
                            }
                            (local_affected, local_segs)
                        })
                    })
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });

        let mut affected = HashSet::new();
        let mut touched_segs = HashSet::new();
        for (set, segs) in partials {
            affected.extend(set);
            touched_segs.extend(segs);
        }
        Ok((affected, touched_segs))
    }

    /// Fetch and scrub stored passages for a single unavailable file path via direct `TermQuery`
    /// lookup (O(passages in file), never scanning unrelated segments).
    fn load_scrubbed_passages_for_path(
        index: &VaultIndex,
        full_key: &str,
    ) -> Result<Vec<(PendingText, Passage)>> {
        use tantivy::schema::Value;

        let fields = index.fields;
        let searcher = index.reader.searcher();
        let q = TermQuery::new(
            Term::from_field_text(fields.path_exact, full_key),
            IndexRecordOption::Basic,
        );
        let addrs = searcher.search(&q, &DocSetCollector)?;
        let (repo, rel) = full_key.split_once('/').unwrap_or(("", full_key));
        let mut out = Vec::with_capacity(addrs.len());
        for addr in addrs {
            let Ok(doc) = searcher.doc::<TantivyDocument>(addr) else {
                continue;
            };
            let body = doc
                .get_first(fields.body)
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let mtime = doc
                .get_first(fields.mtime)
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let size = doc
                .get_first(fields.size)
                .and_then(|v| v.as_i64())
                .unwrap_or(0)
                .max(0) as u64;
            let (line_start, line_end) = fields.passage.map_or((1, 1), |pf| {
                let s = doc
                    .get_first(pf.line_start)
                    .and_then(|v| v.as_i64())
                    .unwrap_or(1)
                    .max(1) as usize;
                let e = doc
                    .get_first(pf.line_end)
                    .and_then(|v| v.as_i64())
                    .unwrap_or(s as i64)
                    .max(s as i64) as usize;
                (s, e)
            });
            out.push((
                PendingText {
                    repo: repo.to_owned(),
                    rel: rel.to_owned(),
                    file: PathBuf::from(full_key),
                    stamp: String::new(),
                    mtime,
                    size,
                },
                Passage {
                    line_start,
                    line_end,
                    text: redact_secrets(body).0,
                },
            ));
        }
        Ok(out)
    }

    /// Rewrite ONLY the `affected_paths` of a single project while holding `self.writing`.
    fn rewrite_affected_paths_locked(
        &self,
        index: &VaultIndex,
        meta: &mut TextMeta,
        affected_paths: &HashSet<String>,
    ) -> Result<usize> {
        if affected_paths.is_empty() {
            return Ok(0);
        }
        let fields = index.fields;
        let mut disk_reextract: Vec<PendingText> = Vec::new();
        let mut in_place_paths: Vec<String> = Vec::new();

        for full_key in affected_paths {
            let mut scheduled_disk = false;
            if let Some((repo, rel)) = full_key.split_once('/') {
                if let Some(repo_texts) = meta.repos.get(repo) {
                    let disk_file = Path::new(&repo_texts.root).join(rel);
                    if let Ok(fs_meta) = fs::metadata(&disk_file) {
                        if fs_meta.is_file() && fs_meta.len() > 0 {
                            if let (Ok(stamp), Ok(mtime)) =
                                (notes::fingerprint(&fs_meta), notes::mtime(&fs_meta))
                            {
                                disk_reextract.push(PendingText {
                                    repo: repo.to_owned(),
                                    rel: rel.to_owned(),
                                    file: disk_file,
                                    stamp,
                                    mtime,
                                    size: fs_meta.len(),
                                });
                                scheduled_disk = true;
                            }
                        }
                    }
                }
            }
            if !scheduled_disk {
                in_place_paths.push(full_key.clone());
            }
        }

        // Load scrubbed in-place passages before acquiring the Tantivy writer.
        let mut in_place_docs: Vec<(String, Vec<(PendingText, Passage)>)> =
            Vec::with_capacity(in_place_paths.len());
        for full_key in in_place_paths {
            let entries = Self::load_scrubbed_passages_for_path(index, &full_key)?;
            if !entries.is_empty() {
                in_place_docs.push((full_key, entries));
            }
        }

        let mut writer: IndexWriter = index
            .index
            .writer_with_num_threads(1, MIGRATION_WRITER_HEAP_BYTES)?;
        writer.set_merge_policy(crate::ops_memory::compact_merge_policy());
        let mut rewritten = 0usize;

        for batch in batches(disk_reextract) {
            for (item, passages) in read_batch(batch)? {
                let path = format!("{}/{}", item.repo, item.rel);
                writer.delete_term(Term::from_field_text(fields.path_exact, &path));
                for passage in &passages {
                    writer.add_document(passage_doc(index, &item, &path, passage))?;
                }
                if let Some(texts) = meta.repos.get_mut(&item.repo) {
                    texts.fingerprints.insert(item.rel, item.stamp);
                }
                rewritten += 1;
            }
        }

        for (path, entries) in in_place_docs {
            writer.delete_term(Term::from_field_text(fields.path_exact, &path));
            for (item, passage) in entries {
                writer.add_document(passage_doc(index, &item, &path, &passage))?;
            }
            rewritten += 1;
        }

        writer.commit()?;
        writer.wait_merging_threads()?;
        index.reload()?;
        Ok(rewritten)
    }

    fn save_meta(&self, meta: &TextMeta) -> Result<()> {
        let tmp = self.dir.join(".texts_meta.json.tmp");
        fs::write(&tmp, serde_json::to_vec(meta)?)?;
        fs::rename(&tmp, self.dir.join(META_FILENAME))?;
        Ok(())
    }
}

impl VaultIndex {
    fn search_passages(
        &self,
        question: &str,
        repo: Option<&str>,
        limit: usize,
        relaxed: bool,
    ) -> Result<Vec<Note>> {
        let parsed = query::Terms::parse(question);
        let mut terms = parsed.without_stopwords().unwrap_or(parsed);
        if terms.0.iter().any(|term| !is_extra_stopword(term)) {
            terms.0.retain(|term| !is_extra_stopword(term));
        }
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let searcher = self.reader.searcher();
        let filters = Filters {
            dir: repo,
            ..Filters::default()
        };
        let filter_clauses = self.build_filter_clauses(&searcher, &filters, None)?;
        let mut attempts = vec![(terms.0.len(), false)];
        if relaxed {
            attempts.push((terms.0.len(), true));
            if terms.0.len() > 2 {
                attempts.push((terms.0.len().div_ceil(2), false));
            }
        }
        for (required, fuzzy) in attempts {
            let query = self.build_query_requiring(&searcher, &terms, fuzzy, required);
            let page = self.execute_query_paged(
                &searcher,
                Some(query),
                &filter_clauses,
                None,
                0,
                Some(limit),
                false,
            )?;
            if !page.notes.is_empty() {
                return Ok(page.notes);
            }
        }
        Ok(Vec::new())
    }
}

fn is_extra_stopword(term: &query::TermItem) -> bool {
    !term.phrase && MORE_STOPWORDS.contains(&term.folded.as_str())
}

fn to_hit(note: Note, redact_on_read: bool) -> TextHit {
    let (repo, file_path) = note
        .path
        .split_once('/')
        .unwrap_or((note.dir.as_str(), note.path.as_str()));
    let snippet_raw = note.body_match.as_deref().unwrap_or(&note.excerpt);
    let snippet_joined = snippet_raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let snippet = if redact_on_read {
        redact_secrets(&snippet_joined).0
    } else {
        snippet_joined
    };
    TextHit {
        repo: repo.to_owned(),
        file_path: file_path.to_owned(),
        lang: note.lang.clone(),
        line_start: note.lines.0,
        line_end: note.lines.1,
        snippet,
        score: note.score.unwrap_or(0.0),
    }
}

struct TextScan {
    stats: TextStats,
    pending: Vec<PendingText>,
    deleted: Vec<String>,
}

fn scan_texts(
    repo: &str,
    root: &Path,
    previous: &RepoTexts,
    skip_dirs: &[&str],
) -> Result<TextScan> {
    let filter = notes::VaultFilter::from_root(root, &RefreshOptions::smart_vault())?;
    let mut stats = TextStats::default();
    let mut pending = Vec::new();
    let mut seen = HashSet::new();
    let mut complete = true;
    let walk = walkdir::WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| {
            let skipped = entry.depth() > 0
                && entry.file_type().is_dir()
                && (entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| skip_dirs.contains(&name))
                    || entry.path().join("pyvenv.cfg").is_file());
            !skipped && filter.allow_entry(root, entry)
        });
    for entry in walk {
        let Ok(entry) = entry else {
            // A directory that cannot be read now must not look like a deleted one.
            complete = false;
            continue;
        };
        let Some(fmt) = entry
            .file_type()
            .is_file()
            .then(|| DocFormat::from_path(entry.path()))
            .flatten()
        else {
            continue;
        };
        let (Ok(rel), Ok(meta)) = (notes::relative(root, entry.path()), entry.metadata()) else {
            complete = false;
            continue;
        };
        if meta.len() == 0 {
            continue;
        }
        if meta.len() > fmt.max_bytes() {
            stats.too_large += 1;
            continue;
        }
        stats.files += 1;
        let stamp = notes::fingerprint(&meta)?;
        if previous.fingerprints.get(&rel) == Some(&stamp) {
            stats.unchanged += 1;
        } else {
            stats.updated += 1;
            pending.push(PendingText {
                repo: repo.to_owned(),
                rel: rel.clone(),
                file: entry.path().to_path_buf(),
                stamp,
                mtime: notes::mtime(&meta)?,
                size: meta.len(),
            });
        }
        seen.insert(rel);
    }
    let deleted: Vec<String> = if complete {
        previous
            .fingerprints
            .keys()
            .filter(|rel| !seen.contains(*rel))
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    stats.deleted = deleted.len();
    Ok(TextScan {
        stats,
        pending,
        deleted,
    })
}

fn batches(pending: Vec<PendingText>) -> Vec<Vec<PendingText>> {
    let mut out: Vec<Vec<PendingText>> = Vec::new();
    let mut size = u64::MAX;
    for item in pending {
        if size.saturating_add(item.size) > BATCH_BYTES {
            out.push(Vec::new());
            size = 0;
        }
        size += item.size;
        if let Some(batch) = out.last_mut() {
            batch.push(item);
        }
    }
    out
}

type ReadText = (PendingText, Vec<Passage>);

fn read_batch(batch: Vec<PendingText>) -> Result<Vec<ReadText>> {
    let workers = std::thread::available_parallelism()
        .map_or(1, |cores| cores.get().min(MAX_WORKERS))
        .min(batch.len().max(1));
    let mut shares: Vec<Vec<PendingText>> = (0..workers).map(|_| Vec::new()).collect();
    for (at, item) in batch.into_iter().enumerate() {
        shares[at % workers].push(item);
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = shares
            .into_iter()
            .map(|share| {
                scope.spawn(move || {
                    share
                        .into_iter()
                        .filter_map(|mut item| {
                            // A file that vanished or cannot be read is tried again next time.
                            let bytes = fs::read(&item.file).ok()?;
                            let extracted = std::panic::catch_unwind(|| {
                                doc_extract::extract_document_text(&item.file, &bytes)
                            })
                            .ok()
                            .flatten();
                            let passages = extracted
                                .map(|text| {
                                    if let Some(fm_ts) =
                                        crate::freshness::extract_frontmatter_date_unix_at(
                                            &text,
                                            crate::freshness::now_unix_secs(),
                                        )
                                    {
                                        item.mtime = fm_ts;
                                    }
                                    split_passages(&redact_secrets(&text).0)
                                })
                                .unwrap_or_default();
                            Some((item, passages))
                        })
                        .collect::<Vec<ReadText>>()
                })
            })
            .collect();
        let mut out = Vec::new();
        for handle in handles {
            out.extend(
                handle
                    .join()
                    .map_err(|_| anyhow!("text reader thread panicked"))?,
            );
        }
        Ok(out)
    })
}

fn passage_doc(
    index: &VaultIndex,
    item: &PendingText,
    path: &str,
    passage: &Passage,
) -> TantivyDocument {
    let fields = &index.fields;
    let title = Path::new(&item.rel)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or(&item.rel);
    let subdir = path
        .match_indices('/')
        .nth(1)
        .map_or(path, |(second, _)| &path[..second]);
    let excerpt: String = passage
        .text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(EXCERPT_CHARS)
        .collect();
    let lang = lang_stem::detect_dominant_language(&passage.text);

    let mut doc = TantivyDocument::new();
    doc.add_text(fields.path_exact, path);
    doc.add_text(fields.path_ci, path.to_lowercase());
    doc.add_text(fields.path_text, path);
    doc.add_text(fields.title, title);
    doc.add_text(fields.title_ci, title.to_lowercase());
    doc.add_text(fields.body, &passage.text);
    doc.add_text(fields.excerpt, excerpt);
    doc.add_text(fields.dir_ci, item.repo.to_lowercase());
    doc.add_text(fields.dir_exact, &item.repo);
    doc.add_text(fields.subdir_ci, subdir.to_lowercase());
    doc.add_text(fields.subdir_exact, subdir);
    let ext = Path::new(&item.rel)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "txt".to_owned());
    doc.add_text(fields.ext_ci, &ext);
    doc.add_i64(fields.mtime, item.mtime);
    doc.add_i64(fields.links_count, 0);
    doc.add_i64(fields.size, item.size as i64);
    if let Some(field) = fields.unfolded_copy {
        let unfolded = super::extract_accented_tokens(&passage.text);
        if !unfolded.is_empty() {
            doc.add_text(field, unfolded);
        }
    }
    if let Some(field) = fields.stemmed_copy {
        doc.add_text(
            field,
            lang_stem::build_stemmed_copy_field(&passage.text, Some(lang), false, MAX_STEM_TOKENS),
        );
    }
    if let Some(passage_fields) = fields.passage {
        doc.add_text(passage_fields.lang, lang.label());
        doc.add_i64(passage_fields.line_start, passage.line_start as i64);
        doc.add_i64(passage_fields.line_end, passage.line_end as i64);
    }
    doc
}

/// Split a text into passages of whole lines, preferably at a paragraph, heading, or rule.
fn split_passages(content: &str) -> Vec<Passage> {
    let mut splitter = Splitter::default();
    for (at, line) in content.lines().enumerate() {
        splitter.push(at + 1, line.trim_end());
    }
    splitter.close();
    splitter.passages
}

#[derive(Default)]
struct Splitter {
    passages: Vec<Passage>,
    text: String,
    chars: usize,
    line_start: usize,
    line_end: usize,
}

impl Splitter {
    fn push(&mut self, number: usize, line: &str) {
        if line.trim().is_empty() {
            if self.chars >= TARGET_PASSAGE_CHARS {
                self.close();
            } else if !self.text.is_empty() {
                self.text.push('\n');
            }
            return;
        }
        let length = line.chars().count();
        if (self.chars >= MIN_PASSAGE_CHARS && starts_section(line))
            || (self.chars > 0 && self.chars + length > MAX_PASSAGE_CHARS)
        {
            self.close();
        }
        if length <= MAX_PASSAGE_CHARS {
            self.append(number, line, length);
            return;
        }
        // A file without line breaks is cut between words; the pieces share the line number.
        let mut piece = String::new();
        let mut size = 0;
        for word in line.split_inclusive(char::is_whitespace) {
            let word_size = word.chars().count();
            if size > 0 && size + word_size > TARGET_PASSAGE_CHARS {
                self.append(number, piece.trim_end(), size);
                self.close();
                piece.clear();
                size = 0;
            }
            piece.push_str(word);
            size += word_size;
        }
        self.append(number, piece.trim_end(), size);
    }

    fn append(&mut self, number: usize, line: &str, length: usize) {
        if self.chars == 0 {
            self.line_start = number;
        }
        self.text.push_str(line);
        self.text.push('\n');
        self.chars += length;
        self.line_end = number;
    }

    fn close(&mut self) {
        let text = std::mem::take(&mut self.text);
        self.chars = 0;
        if text.chars().any(char::is_alphanumeric) {
            self.passages.push(Passage {
                line_start: self.line_start,
                line_end: self.line_end,
                text: text.trim_end().to_owned(),
            });
        }
    }
}

fn starts_section(line: &str) -> bool {
    let line = line.trim();
    let is_rule = line.chars().count() >= 3
        && line
            .chars()
            .all(|ch| matches!(ch, '-' | '=' | '*' | '_' | '#' | '~'));
    let after_marks = line.trim_start_matches('#');
    is_rule || (after_marks.len() < line.len() && after_marks.starts_with(' '))
}

#[cfg(test)]
mod tests {
    use super::doc_extract::decode_text;
    use super::*;
    use tempfile::tempdir;

    const PT: &str = "Hoje de manhã, a Polícia Civil prendeu quinze suspeitos em oito estados. \
        As prisões foram decretadas pela Justiça depois das investigações sobre os atentados.";
    const ES: &str = "Los fiscales sitúan el presunto acuerdo criminal en 2005, cuando ocupaba el \
        cargo de ministro del Interior. Las investigaciones siguen abiertas en Francia.";
    const EN: &str =
        "The senators were debating the new sanctions while the markets kept falling. \
        Several lawmakers said the negotiations would resume next week in Geneva.";

    fn project(files: &[(&str, &[u8])]) -> Result<tempfile::TempDir> {
        let dir = tempdir()?;
        for (rel, bytes) in files {
            let path = dir.path().join(rel);
            fs::create_dir_all(path.parent().context("parent")?)?;
            fs::write(path, bytes)?;
        }
        Ok(dir)
    }

    fn indexed(
        files: &[(&str, &[u8])],
    ) -> Result<(TextIndex, tempfile::TempDir, tempfile::TempDir)> {
        let root = project(files)?;
        let store = tempdir()?;
        let index = TextIndex::new(store.path().join("texts"), &["logs"]);
        index.refresh(&[("radio".to_owned(), root.path().to_path_buf())], None)?;
        Ok((index, root, store))
    }

    fn found(index: &TextIndex, question: &str) -> Result<Vec<String>> {
        let hits = index.search(&[question], None, 5, false)?;
        Ok(hits.into_iter().map(|hit| hit.file_path).collect())
    }

    #[test]
    fn each_passage_is_stemmed_in_its_own_language() -> Result<()> {
        let filler = |text: &str| format!("{text}\n\n").repeat(24);
        let mixed = [filler(PT), filler(ES), filler(EN)].join("----\n");
        let (index, _root, _store) = indexed(&[("originais/mundo.txt", mixed.as_bytes())])?;
        assert!(index.passages()? >= 3);
        for (question, lang) in [
            ("prisão decretada", "pt"),
            ("fiscal francés acuerdos criminales", "es"),
            ("senator debated sanction", "en"),
        ] {
            let hits = index.search(&[question], None, 5, true)?;
            let hit = hits.first().with_context(|| question.to_owned())?;
            assert_eq!(hit.lang, lang, "{question}");
            assert!(hit.line_start >= 1 && hit.line_end >= hit.line_start);
        }
        Ok(())
    }

    #[test]
    fn accents_and_inflection_do_not_matter() -> Result<()> {
        let (index, _root, _store) = indexed(&[("roteiro1.txt", PT.as_bytes())])?;
        for question in [
            "prisões",
            "prisoes",
            "prisão",
            "policia civil",
            "investigação do atentado",
        ] {
            assert_eq!(found(&index, question)?, ["roteiro1.txt"], "{question}");
        }
        assert!(found(&index, "polícia federal")?.is_empty());
        Ok(())
    }

    #[test]
    fn follows_changes_and_deletions() -> Result<()> {
        let (index, root, _store) = indexed(&[
            ("a.txt", PT.as_bytes()),
            ("logs/run.txt", "polícia no log".as_bytes()),
        ])?;
        let repos = [("radio".to_owned(), root.path().to_path_buf())];
        let again = index.refresh(&repos, None)?;
        assert_eq!((again.files, again.unchanged, again.updated), (1, 1, 0));

        fs::write(root.path().join("a.txt"), EN)?;
        fs::write(root.path().join("b.txt"), ES)?;
        let changed = index.refresh(&repos, None)?;
        assert_eq!((changed.updated, changed.deleted), (2, 0));
        assert!(found(&index, "polícia")?.is_empty());
        assert_eq!(found(&index, "sanctions")?, ["a.txt"]);

        fs::remove_file(root.path().join("a.txt"))?;
        assert_eq!(index.refresh(&repos, None)?.deleted, 1);
        assert!(found(&index, "sanctions")?.is_empty());
        assert_eq!(found(&index, "fiscales")?, ["b.txt"]);
        Ok(())
    }

    #[test]
    fn a_project_removed_from_the_workspace_is_dropped() -> Result<()> {
        let workspace = project(&[("um/a.txt", PT.as_bytes()), ("dois/b.txt", PT.as_bytes())])?;
        let store = tempdir()?;
        let index = TextIndex::new(store.path().join("texts"), &[]);
        let repo = |name: &str| (name.to_owned(), workspace.path().join(name));
        index.refresh(&[repo("um"), repo("dois")], Some(workspace.path()))?;
        fs::remove_dir_all(workspace.path().join("dois"))?;
        let stats = index.refresh(&[repo("um")], Some(workspace.path()))?;
        assert_eq!(stats.deleted, 1);
        let hits = index.search(&["polícia"], None, 5, false)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].repo, "um");
        Ok(())
    }

    #[test]
    fn copies_are_merged_and_projects_can_be_filtered() -> Result<()> {
        let (index, root, _store) =
            indexed(&[("a.txt", PT.as_bytes()), ("bak/a.txt", PT.as_bytes())])?;
        assert_eq!(found(&index, "polícia civil")?.len(), 1);
        let other = project(&[("c.txt", EN.as_bytes())])?;
        let repos = [
            ("radio".to_owned(), root.path().to_path_buf()),
            ("Outro".to_owned(), other.path().to_path_buf()),
        ];
        index.refresh(&repos, None)?;
        assert!(index
            .search(&["polícia"], Some("outro"), 5, false)?
            .is_empty());
        assert_eq!(
            index.search(&["senators"], Some("outro"), 5, false)?.len(),
            1
        );
        Ok(())
    }

    #[test]
    fn a_translated_wording_reaches_texts_in_the_other_language() -> Result<()> {
        let (index, _root, _store) =
            indexed(&[("pt.txt", PT.as_bytes()), ("en.txt", EN.as_bytes())])?;
        let hits = index.search(&["novas sanções", "new sanctions"], None, 5, false)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].file_path, "en.txt");
        Ok(())
    }

    #[test]
    fn only_searches_for_texts_are_relaxed() -> Result<()> {
        let (index, _root, _store) = indexed(&[("a.txt", PT.as_bytes())])?;
        let question = "polícia prendeu suspeitos ontem";
        assert!(index.search(&[question], None, 5, false)?.is_empty());
        assert_eq!(index.search(&[question], None, 5, true)?.len(), 1);
        assert_eq!(index.search(&["investigassões"], None, 5, true)?.len(), 1);
        Ok(())
    }

    #[test]
    fn secrets_are_masked_and_private_or_binary_files_skipped() -> Result<()> {
        let secret = format!("chave do painel: sk-{}", "a1B2c3D4e5F6g7H8i9J0".repeat(2));
        let (index, _root, _store) = indexed(&[
            ("notas.txt", secret.as_bytes()),
            ("credentials.txt", b"painel confidencial"),
            ("dump.txt", b"painel\0\x01\x02"),
        ])?;
        let hits = index.search(&["painel"], None, 5, false)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].file_path, "notas.txt");
        assert!(!hits[0].snippet.contains("a1B2c3D4"), "{}", hits[0].snippet);
        Ok(())
    }

    #[test]
    fn decodes_the_encodings_found_in_old_files() {
        assert_eq!(decode_text("ação".as_bytes()).as_deref(), Some("ação"));
        assert_eq!(decode_text(b"\xEF\xBB\xBFa").as_deref(), Some("a"));
        assert_eq!(
            decode_text(b"a\xE7\xE3o \x93sim\x94").as_deref(),
            Some("ação “sim”")
        );
        assert_eq!(decode_text(b"\xFF\xFEa\0\xE7\0").as_deref(), Some("aç"));
        assert_eq!(decode_text(b"a\0b"), None);
    }

    #[test]
    fn a_damaged_utf8_file_keeps_its_accents() {
        let mut bytes = "ação e reação".as_bytes().to_vec();
        bytes.push(0xC3);
        assert!(decode_text(&bytes).is_some_and(|text| text.starts_with("ação e reação")));
    }

    #[test]
    fn passages_keep_line_numbers_and_break_at_sections() {
        let paragraph = "palavra ".repeat(100);
        let content = format!("{paragraph}\n{paragraph}\n====\n{paragraph}\n");
        let passages = split_passages(&content);
        let lines: Vec<_> = passages
            .iter()
            .map(|p| (p.line_start, p.line_end))
            .collect();
        assert_eq!(lines, [(1, 2), (3, 4)]);
    }

    #[test]
    fn a_file_without_line_breaks_is_still_split() {
        let passages = split_passages(&"palavra ".repeat(2_000));
        assert!(passages.len() >= 5);
        assert!(passages
            .iter()
            .all(|p| p.text.chars().count() <= MAX_PASSAGE_CHARS && p.line_start == 1));
        let words: usize = passages
            .iter()
            .map(|p| p.text.split_whitespace().count())
            .sum();
        assert_eq!(words, 2_000);
    }

    #[test]
    fn data_dumps_are_counted_but_not_indexed() -> Result<()> {
        let root = project(&[("a.txt", PT.as_bytes())])?;
        let dump = "0123456789 ".repeat(MAX_TEXT_BYTES as usize / 11 + 1);
        fs::write(root.path().join("microdados.txt"), dump)?;
        let store = tempdir()?;
        let index = TextIndex::new(store.path().join("texts"), &[]);
        let stats = index.refresh(&[("dados".to_owned(), root.path().to_path_buf())], None)?;
        assert_eq!((stats.files, stats.too_large), (1, 1));
        Ok(())
    }

    #[test]
    fn indexes_multiformat_project_documents_csv_json_md_pptx_docx_xlsx_rtf() -> Result<()> {
        use std::io::{Cursor, Write};
        use zip::write::SimpleFileOptions;
        use zip::ZipWriter;

        let make_zip = |entries: &[(&str, &str)]| -> Vec<u8> {
            let mut buf = Cursor::new(Vec::new());
            {
                let mut zw = ZipWriter::new(&mut buf);
                let opts = SimpleFileOptions::default();
                for (name, content) in entries {
                    zw.start_file(*name, opts).unwrap();
                    zw.write_all(content.as_bytes()).unwrap();
                }
                zw.finish().unwrap();
            }
            buf.into_inner()
        };

        let pptx = make_zip(&[(
            "ppt/slides/slide1.xml",
            r#"<p:sld><a:p><a:t>Apresentação sobre inflação energética no Mercosul</a:t></a:p></p:sld>"#,
        )]);
        let docx = make_zip(&[(
            "word/document.xml",
            r#"<w:document><w:body><w:p><w:r><w:t>Parecer jurídico sobre licitação ferroviária</w:t></w:r></w:p></w:body></w:document>"#,
        )]);
        let xlsx = make_zip(&[
            (
                "xl/sharedStrings.xml",
                r#"<sst><si><t>Indicador</t></si><si><t>Superávit primário estadual</t></si></sst>"#,
            ),
            (
                "xl/workbook.xml",
                r#"<workbook><sheets><sheet name="Fiscal" sheetId="1"/></sheets></workbook>"#,
            ),
            (
                "xl/worksheets/sheet1.xml",
                r#"<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row></sheetData></worksheet>"#,
            ),
        ]);
        let rtf = br#"{\rtf1\ansi Cl\'e1usula de confidencialidade banc\'e1ria}"#;

        let (index, _root, _store) = indexed(&[
            ("edicoes/730/roteiro.txt", PT.as_bytes()),
            (
                "edicoes/730/brief.md",
                "# Pauta\nAnálise tributária da reforma\n".as_bytes(),
            ),
            (
                "merge/mundo.json",
                r#"[{"secao":"Giro LATAM","titulo":"Brigada médica retorna de Guatemala"}]"#
                    .as_bytes(),
            ),
            (
                "dados/votos.csv",
                "Municipio,Candidato,Votos\nCampinas,Albuquerque,48200\n".as_bytes(),
            ),
            ("edicoes/391/economia.pptx", &pptx),
            ("contratos/parecer.docx", &docx),
            ("planilhas/fiscal.xlsx", &xlsx),
            ("notas/clausula.rtf", rtf),
            (
                "package-lock.json",
                br#"{"name":"ignored-lockfile-token-xyz"}"#,
            ),
        ])?;

        assert_eq!(
            found(&index, "reforma tributária")?,
            ["edicoes/730/brief.md"]
        );
        assert_eq!(
            found(&index, "brigada médica Guatemala")?,
            ["merge/mundo.json"]
        );
        assert_eq!(found(&index, "Campinas Albuquerque")?, ["dados/votos.csv"]);
        assert_eq!(
            found(&index, "inflação energética Mercosul")?,
            ["edicoes/391/economia.pptx"]
        );
        assert_eq!(
            found(&index, "licitação ferroviária")?,
            ["contratos/parecer.docx"]
        );
        assert_eq!(
            found(&index, "superávit primário estadual")?,
            ["planilhas/fiscal.xlsx"]
        );
        assert_eq!(
            found(&index, "confidencialidade bancária")?,
            ["notas/clausula.rtf"]
        );
        assert!(found(&index, "ignored-lockfile-token-xyz")?.is_empty());
        Ok(())
    }

    #[test]
    fn tdd_0424_text_index_redaction_upgrade_preserves_all_files_and_masks_on_read() -> Result<()> {
        let root = project(&[
            ("dados/amostra_01.txt", PT.as_bytes()),
            ("dados/amostra_02.txt", ES.as_bytes()),
            ("dados/amostra_03.txt", EN.as_bytes()),
            (
                "dados/segredo_antigo.txt",
                b"Configuracao de acesso do servidor: skopeo copy --creds app:ZxUpgradeText99 docker://x",
            ),
        ])?;
        let store = tempdir()?;
        let texts_dir = store.path().join("texts");
        let index = TextIndex::new(texts_dir.clone(), &[]);
        let repos = [("projeto_dados".to_owned(), root.path().to_path_buf())];
        index.refresh(&repos, None)?;
        assert_eq!(index.passages()?, 4);

        // Simulate an older binary (older REDACTION_RULE_VERSION) that persisted an unredacted
        // secret inside Tantivy and an older `redaction_rule_version` in `texts_meta.json`.
        {
            let vidx = VaultIndex::open(&texts_dir)?;
            let fields = vidx.fields;
            let mut writer: IndexWriter = vidx.index.writer_with_num_threads(1, 20_000_000)?;
            let path = "projeto_dados/dados/segredo_antigo.txt";
            writer.delete_term(Term::from_field_text(fields.path_exact, path));
            let item = PendingText {
                repo: "projeto_dados".to_owned(),
                rel: "dados/segredo_antigo.txt".to_owned(),
                file: root.path().join("dados/segredo_antigo.txt"),
                stamp: String::new(),
                mtime: 1,
                size: 86,
            };
            let stale_passage = Passage {
                line_start: 1,
                line_end: 1,
                text: "Configuracao de acesso do servidor: skopeo copy --creds app:ZxUpgradeText99 docker://x".to_owned(),
            };
            writer.add_document(passage_doc(&vidx, &item, path, &stale_passage))?;
            writer.commit()?;
        }
        let meta_path = texts_dir.join(META_FILENAME);
        let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        meta_val["redaction_rule_version"] = serde_json::json!(REDACTION_RULE_VERSION - 1);
        if let Some(repos_obj) = meta_val["repos"].as_object_mut() {
            for repo_val in repos_obj.values_mut() {
                if let Some(obj) = repo_val.as_object_mut() {
                    obj.remove("redaction_rule_version");
                }
            }
        }
        fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;

        // Re-open with a fresh `TextIndex`: reading MUST NOT wipe `code/texts` AND must mask
        // the stale unredacted secret on read!
        let reopened = TextIndex::new(texts_dir.clone(), &[]);
        assert!(reopened.is_redaction_outdated());
        let clean_hits = reopened.search(&["polícia civil"], None, 5, false)?;
        assert_eq!(
            clean_hits.len(),
            1,
            "open() must NOT discard existing project texts on redaction version bump"
        );
        assert_eq!(clean_hits[0].file_path, "dados/amostra_01.txt");

        let stale_hits = reopened.search(&["acesso servidor skopeo"], None, 5, true)?;
        assert_eq!(stale_hits.len(), 1);
        assert!(
            !stale_hits[0].snippet.contains("ZxUpgradeText99"),
            "stale text index leaked secret on read: {}",
            stale_hits[0].snippet
        );
        assert!(texts_dir.is_dir(), "texts directory must stay intact");

        // Targeted in-place migration rewrites ONLY the 1 affected file, preserves all 4 files,
        // bumps redaction_rule_version, and purges the raw secret token from Tantivy.
        let rewritten = reopened.migrate_redaction_if_needed()?;
        assert_eq!(
            rewritten, 1,
            "only the 1 affected document should be rewritten"
        );
        assert!(!reopened.is_redaction_outdated());
        assert_eq!(reopened.passages()?, 4);
        assert!(reopened
            .search(&["ZxUpgradeText99"], None, 5, true)?
            .is_empty());

        // Subsequent refresh without file changes must be a zero-rewrite no-op!
        let noop = reopened.refresh(&repos, None)?;
        assert_eq!(
            (noop.files, noop.updated, noop.unchanged, noop.deleted),
            (4, 0, 4, 0)
        );

        // Per-repo informative file sizes match disk bytes.
        let sizes = reopened.repo_file_sizes();
        let proj = sizes.get("projeto_dados").expect("projeto_dados stats");
        assert_eq!(proj.len(), 4);
        assert_eq!(
            proj.get("dados/amostra_01.txt").copied(),
            Some(PT.len() as u64)
        );
        Ok(())
    }

    #[test]
    fn tdd_0426_project_texts_boost_fresher_documents_over_older_equals() -> Result<()> {
        let base = "Relatório técnico de auditoria energética nas usinas solares do Nordeste com metas anuais de despacho.";
        let root = project(&[
            (
                "a_2021-03-15_relatorio.txt",
                format!("{base} Edição arquivada primeiro trimestre.\n").as_bytes(),
            ),
            (
                "b_antigo_relatorio.txt",
                format!("{base} Edição anterior consolidada sem revisão.\n").as_bytes(),
            ),
            (
                "z_atual_relatorio.txt",
                format!("{base} Edição corrente validada pela equipe.\n").as_bytes(),
            ),
        ])?;
        let old_time = std::time::SystemTime::now() - std::time::Duration::from_secs(200 * 86_400);
        fs::File::options()
            .write(true)
            .open(root.path().join("b_antigo_relatorio.txt"))?
            .set_modified(old_time)?;

        let store = tempdir()?;
        let index = TextIndex::new(store.path().join("texts"), &[]);
        index.refresh(&[("energia".to_owned(), root.path().to_path_buf())], None)?;

        let hits = index.search(&["auditoria energética usinas solares"], None, 5, false)?;
        assert_eq!(
            hits.len(),
            3,
            "all three distinct editions must be returned"
        );
        let paths: Vec<&str> = hits.iter().map(|h| h.file_path.as_str()).collect();
        assert_eq!(
            paths.first().copied(),
            Some("z_atual_relatorio.txt"),
            "project texts search must boost fresher document ahead of older alphabetical equals: {paths:?}"
        );
        assert!(
            hits[0].score > hits[1].score,
            "fresher passage must have strictly higher score: top={} second={}",
            hits[0].score,
            hits[1].score
        );
        Ok(())
    }

    #[test]
    fn tdd_0427_item1_v5_upgrade_preserves_both_projects_and_single_repo_refresh_never_wipes_other(
    ) -> Result<()> {
        let alpha = project(&[
            ("docs/arquitetura.md", PT.as_bytes()),
            (
                "docs/nota_segredo.md",
                b"Deploy config: poetry config http-basic.r app ZxLegacyV5Secret99\n",
            ),
        ])?;
        let beta = project(&[
            ("guias/operacao.md", ES.as_bytes()),
            ("guias/manual.md", EN.as_bytes()),
        ])?;
        let store = tempdir()?;
        let texts_dir = store.path().join("texts");

        // Index both projects, then drop the writer/reader handle (simulating stopping 0.4.22,
        // required on Windows where open mmap handles block directory rename) and rewrite
        // `texts_meta.json` to simulate a 0.4.22 store (`version: 5, redaction_rule_version: 9`).
        {
            let initial = TextIndex::new(texts_dir.clone(), &[]);
            initial.refresh(
                &[
                    ("proj_alpha".to_owned(), alpha.path().to_path_buf()),
                    ("proj_beta".to_owned(), beta.path().to_path_buf()),
                ],
                None,
            )?;
        }
        let meta_path = texts_dir.join(META_FILENAME);
        let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        meta_val["version"] = serde_json::json!(5);
        meta_val["redaction_rule_version"] = serde_json::json!(9);
        fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;

        // 1. Opening a 0.4.22 (v5) store MUST still report both projects' text_files and return
        //    hits immediately instead of empty / text_files: 0.
        let reopened = TextIndex::new(texts_dir.clone(), &[]);
        let sizes = reopened.repo_file_sizes();
        assert_eq!(
            sizes.get("proj_alpha").map(|m| m.len()),
            Some(2),
            "v5 store must keep reporting proj_alpha text_files in status"
        );
        assert_eq!(
            sizes.get("proj_beta").map(|m| m.len()),
            Some(2),
            "v5 store must keep reporting proj_beta text_files in status"
        );
        let hits_alpha = reopened.search(&["polícia civil"], Some("proj_alpha"), 5, true)?;
        assert_eq!(
            hits_alpha.len(),
            1,
            "v5 store must remain searchable for proj_alpha before upgrade finishes"
        );
        let hits_beta =
            reopened.search(&["fiscales acuerdo criminal"], Some("proj_beta"), 5, true)?;
        assert_eq!(
            hits_beta.len(),
            1,
            "v5 store must remain searchable for proj_beta before upgrade finishes"
        );
        // Secret in stale v5 store MUST be scrubbed on read even before upgrade completes!
        let secret_hits =
            reopened.search(&["deploy config poetry"], Some("proj_alpha"), 5, true)?;
        assert!(
            secret_hits
                .iter()
                .all(|h| !h.snippet.contains("ZxLegacyV5Secret99")),
            "v5 store must scrub newly added secret formats on read: {secret_hits:?}"
        );

        // 2. Refreshing ONLY proj_alpha on a v5 store MUST upgrade to v6 WITHOUT deleting proj_beta!
        reopened.refresh(
            &[("proj_alpha".to_owned(), alpha.path().to_path_buf())],
            None,
        )?;
        let upgraded_meta: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        assert_eq!(
            upgraded_meta["version"].as_u64(),
            Some(FORMAT_VERSION as u64),
            "texts_meta.json must upgrade to FORMAT_VERSION={FORMAT_VERSION}"
        );
        assert!(
            upgraded_meta["repos"].get("proj_alpha").is_some(),
            "proj_alpha must be present after single-repo refresh"
        );
        assert!(
            upgraded_meta["repos"].get("proj_beta").is_some(),
            "proj_beta MUST NOT be wiped when refreshing only proj_alpha on a v5 store"
        );
        let hits_beta_after =
            reopened.search(&["fiscales acuerdo criminal"], Some("proj_beta"), 5, true)?;
        assert_eq!(
            hits_beta_after.len(),
            1,
            "proj_beta texts must remain searchable after single-repo refresh of proj_alpha"
        );
        Ok(())
    }

    #[test]
    fn tdd_0428_item1_text_search_orders_by_final_score_and_dedup_keeps_newest() -> Result<()> {
        // Exact reproduction from Prompt 0.4.27 Item 1:
        // Two notes differing by 1 word ("novo" vs "velho"), 365 days vs 1500 days old.
        let root = project(&[
            (
                "a_velho.md",
                b"O texto velho explica a colheita de ervilha em detalhes.\n",
            ),
            (
                "z_novo.md",
                b"O texto novo explica a colheita de ervilha em detalhes.\n",
            ),
            (
                "b_identico_velho.md",
                b"Guia completo sobre semeadura de lentilha no inverno rigoroso.\n",
            ),
            (
                "y_identico_novo.md",
                b"Guia completo sobre semeadura de lentilha no inverno rigoroso.\n",
            ),
            (
                "c_medio.md",
                b"Resumo sobre colheita de ervilha no campo.\n",
            ),
        ])?;

        let now = std::time::SystemTime::now();
        let set_age = |rel: &str, days: u64| -> Result<()> {
            let ts = now - std::time::Duration::from_secs(days * 86_400);
            fs::File::options()
                .write(true)
                .open(root.path().join(rel))?
                .set_modified(ts)?;
            Ok(())
        };
        set_age("a_velho.md", 1500)?;
        set_age("z_novo.md", 365)?;
        set_age("b_identico_velho.md", 1500)?;
        set_age("y_identico_novo.md", 365)?;
        set_age("c_medio.md", 800)?;

        let store = tempdir()?;
        let index = TextIndex::new(store.path().join("texts"), &[]);
        index.refresh(&[("agro".to_owned(), root.path().to_path_buf())], None)?;

        // 1. Single wording: newer must come BEFORE older AND scores must be monotonically non-increasing.
        let hits = index.search(&["colheita de ervilha"], Some("agro"), 10, true)?;
        assert!(hits.len() >= 2, "expected at least 2 hits: {hits:?}");
        let pos_novo = hits
            .iter()
            .position(|h| h.file_path == "z_novo.md")
            .expect("z_novo.md present");
        let pos_velho = hits
            .iter()
            .position(|h| h.file_path == "a_velho.md")
            .expect("a_velho.md present");
        assert!(
            pos_novo < pos_velho,
            "newer text (365d) must rank ahead of older text (1500d): {:?}",
            hits.iter()
                .map(|h| (&h.file_path, h.score))
                .collect::<Vec<_>>()
        );
        for pair in hits.windows(2) {
            assert!(
                pair[0].score >= pair[1].score,
                "returned scores must be monotonically non-increasing: {} ({}) < {} ({})",
                pair[0].file_path,
                pair[0].score,
                pair[1].file_path,
                pair[1].score
            );
        }

        // 2. Multi-wording (PT + EN RRF): newer still ahead AND scores strictly monotone!
        let hits_multi = index.search(
            &["colheita de ervilha", "pea harvest details"],
            Some("agro"),
            10,
            true,
        )?;
        let m_novo = hits_multi
            .iter()
            .position(|h| h.file_path == "z_novo.md")
            .expect("z_novo.md present in multi");
        let m_velho = hits_multi
            .iter()
            .position(|h| h.file_path == "a_velho.md")
            .expect("a_velho.md present in multi");
        assert!(
            m_novo < m_velho,
            "multi-wording search must rank newer ahead of older: {:?}",
            hits_multi
                .iter()
                .map(|h| (&h.file_path, h.score))
                .collect::<Vec<_>>()
        );
        for pair in hits_multi.windows(2) {
            assert!(
                pair[0].score >= pair[1].score,
                "multi-wording scores must be monotonically non-increasing: {} ({}) < {} ({})",
                pair[0].file_path,
                pair[0].score,
                pair[1].file_path,
                pair[1].score
            );
        }

        // 3. Identical texts: dedup keeps ONLY ONE copy, and it MUST be the newer one!
        let dup_hits = index.search(&["semeadura de lentilha"], Some("agro"), 10, true)?;
        assert_eq!(
            dup_hits.len(),
            1,
            "identical texts should deduplicate to 1 hit: {dup_hits:?}"
        );
        assert_eq!(
            dup_hits[0].file_path, "y_identico_novo.md",
            "when two texts are identical, dedup must keep the newer file, not {}",
            dup_hits[0].file_path
        );
        Ok(())
    }

    #[test]
    fn tdd_0429_item1_resumable_per_project_redaction_migration_reports_progress_and_expunges_store(
    ) -> Result<()> {
        let alpha = project(&[
            (
                "docs/clean_a.md",
                b"Relatorio anual de agricultura familiar sem credenciais.\n",
            ),
            (
                "docs/secret_a.md",
                b"Acesso: SLACK_SIGNING=ZxItem1AlphaSecret99\n",
            ),
        ])?;
        let beta = project(&[
            (
                "docs/clean_b.md",
                b"Estudo hidrologico da bacia do rio sem credenciais.\n",
            ),
            (
                "docs/secret_b.md",
                b"Acesso: ngrok config add-authtoken ZxItem1BetaSecret88\n",
            ),
        ])?;
        let store = tempdir()?;
        let texts_dir = store.path().join("texts");

        {
            let index = TextIndex::new(texts_dir.clone(), &[]);
            index.refresh(
                &[
                    ("proj_alpha".to_owned(), alpha.path().to_path_buf()),
                    ("proj_beta".to_owned(), beta.path().to_path_buf()),
                ],
                None,
            )?;
            // Inject raw unmasked secrets simulating an older redaction_rule_version!
            index.overwrite_raw_passage_for_test(
                "proj_alpha",
                "docs/secret_a.md",
                "Acesso: SLACK_SIGNING=ZxItem1AlphaSecret99",
            )?;
            index.overwrite_raw_passage_for_test(
                "proj_beta",
                "docs/secret_b.md",
                "Acesso: ngrok config add-authtoken ZxItem1BetaSecret88",
            )?;
        }

        // Simulate partial resumption: proj_alpha was ALREADY migrated to current version before
        // a daemon kill, while proj_beta is still on an older version!
        let meta_path = texts_dir.join(META_FILENAME);
        let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        meta_val["redaction_rule_version"] = serde_json::json!(REDACTION_RULE_VERSION - 1);
        meta_val["repos"]["proj_alpha"]["redaction_rule_version"] =
            serde_json::json!(REDACTION_RULE_VERSION);
        meta_val["repos"]["proj_beta"]["redaction_rule_version"] =
            serde_json::json!(REDACTION_RULE_VERSION - 1);
        fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;

        let reopened = TextIndex::new(texts_dir.clone(), &[]);
        assert!(reopened.is_redaction_outdated());
        let rewritten = reopened.migrate_redaction_if_needed()?;
        // Resumption MUST skip already-migrated proj_alpha and rewrite ONLY proj_beta's 1 secret doc!
        assert_eq!(
            rewritten, 1,
            "resumable migration must skip proj_alpha (already migrated) and rewrite only proj_beta (1 file)"
        );
        // After migration, both repos have per-repo redaction_rule_version persisted, and
        // migration progress is cleared (`None`).
        let final_meta: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        assert_eq!(
            final_meta["redaction_rule_version"].as_u64(),
            Some(REDACTION_RULE_VERSION as u64)
        );
        assert_eq!(
            final_meta["repos"]["proj_beta"]["redaction_rule_version"].as_u64(),
            Some(REDACTION_RULE_VERSION as u64),
            "per-repo redaction_rule_version must be persisted for resumption"
        );
        // Deleted docs from proj_beta's rewritten secret must be expunged from `.store` segments!
        let vidx = VaultIndex::open(&texts_dir)?;
        let metas = vidx.index.load_metas()?;
        let total_deleted: u32 = metas.segments.iter().map(|s| s.num_deleted_docs()).sum();
        assert_eq!(
            total_deleted, 0,
            "code/texts migration must expunge deleted docs from segments on disk"
        );
        // Progress must be cleared once migration finishes.
        assert!(reopened.migration_progress().is_none());
        Ok(())
    }

    #[test]
    fn tdd_0429_item1_streaming_v5_upgrade_preserves_projects_expunges_and_stamps_repos(
    ) -> Result<()> {
        let p1 = project(&[
            (
                "notes/clean.md",
                b"Guia de arquitetura local e sincronizacao.\n",
            ),
            (
                "notes/leak.md",
                b"Comando VPN: tailscale up --authkey ZxStreamV5Leak99\n",
            ),
        ])?;
        let p2 = project(&[(
            "docs/manual.md",
            b"Manual operacional de manutencao preventiva.\n",
        )])?;
        let store = tempdir()?;
        let texts_dir = store.path().join("texts");

        {
            let index = TextIndex::new(texts_dir.clone(), &[]);
            index.refresh(
                &[
                    ("p1".to_owned(), p1.path().to_path_buf()),
                    ("p2".to_owned(), p2.path().to_path_buf()),
                ],
                None,
            )?;
            // Inject raw unmasked passage and downgrade texts_meta.json to v5 / older redaction.
            index.overwrite_raw_passage_for_test(
                "p1",
                "notes/leak.md",
                "Comando VPN: tailscale up --authkey ZxStreamV5Leak99",
            )?;
            let meta_path = texts_dir.join(META_FILENAME);
            let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
            meta_val["version"] = serde_json::json!(5);
            meta_val["redaction_rule_version"] = serde_json::json!(REDACTION_RULE_VERSION - 1);
            fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;
        }

        let upgraded = TextIndex::new(texts_dir.clone(), &[]);
        assert!(upgraded.needs_format_upgrade(&[]));
        assert!(upgraded.upgrade_format_if_needed(&[])?);
        assert!(upgraded.migration_progress().is_none());

        let meta_val: serde_json::Value =
            serde_json::from_slice(&fs::read(texts_dir.join(META_FILENAME))?)?;
        assert_eq!(meta_val["version"].as_u64(), Some(FORMAT_VERSION as u64));
        assert_eq!(
            meta_val["redaction_rule_version"].as_u64(),
            Some(REDACTION_RULE_VERSION as u64)
        );
        assert_eq!(
            meta_val["repos"]["p1"]["redaction_rule_version"].as_u64(),
            Some(REDACTION_RULE_VERSION as u64)
        );
        assert_eq!(
            meta_val["repos"]["p2"]["redaction_rule_version"].as_u64(),
            Some(REDACTION_RULE_VERSION as u64)
        );

        let hits_p2 = upgraded.search(&["manutencao preventiva"], Some("p2"), 5, true)?;
        assert_eq!(hits_p2.len(), 1, "p2 must survive streaming v5->v6 upgrade");
        let hits_p1 = upgraded.search(&["tailscale"], Some("p1"), 5, true)?;
        assert_eq!(hits_p1.len(), 1);
        assert!(
            !hits_p1[0].snippet.contains("ZxStreamV5Leak99"),
            "upgraded secret leaked: {:?}",
            hits_p1[0].snippet
        );

        let vidx = VaultIndex::open(&texts_dir)?;
        let metas = vidx.index.load_metas()?;
        let total_deleted: u32 = metas.segments.iter().map(|s| s.num_deleted_docs()).sum();
        assert_eq!(
            total_deleted, 0,
            "streaming v5->v6 upgrade must leave 0 deleted docs on disk"
        );
        Ok(())
    }

    #[test]
    fn tdd_0432_item1_and_item2_v5_upgrade_per_project_resumable_nonblocking_and_file_counts(
    ) -> Result<()> {
        // Multi-passage files (>4 KB each -> multiple passages per file!) so file counts
        // are strictly smaller than passage counts and Item 2a is genuinely verified.
        let big_body = "Relatorio tecnico sobre operacao distribuida sem credenciais. ".repeat(140);
        let p_a = project(&[
            ("a1.md", format!("Alpha um.\n\n{big_body}\n").as_bytes()),
            ("a2.md", format!("Alpha dois.\n\n{big_body}\n").as_bytes()),
        ])?;
        let p_b = project(&[
            ("b1.md", format!("Beta um.\n\n{big_body}\n").as_bytes()),
            (
                "b2.md",
                format!("Beta segredo: TELEGRAM_BOT=ZxV5BetaBot99\n\n{big_body}\n").as_bytes(),
            ),
            ("b3.md", format!("Beta tres.\n\n{big_body}\n").as_bytes()),
        ])?;
        let p_c = project(&[
            ("c1.md", format!("Gamma um.\n\n{big_body}\n").as_bytes()),
            ("c2.md", format!("Gamma dois.\n\n{big_body}\n").as_bytes()),
        ])?;
        let store = tempdir()?;
        let texts_dir = store.path().join("texts");

        {
            let index = TextIndex::new(texts_dir.clone(), &[]);
            index.refresh(
                &[
                    ("p_a".to_owned(), p_a.path().to_path_buf()),
                    ("p_b".to_owned(), p_b.path().to_path_buf()),
                    ("p_c".to_owned(), p_c.path().to_path_buf()),
                ],
                None,
            )?;
            // Confirm we have strictly more passages than files (7 files -> 14+ passages).
            assert!(
                index.passages()? > 7,
                "fixture must generate multiple passages per file"
            );
            // Inject raw unmasked passage in p_b and downgrade texts_meta.json to v5.
            index.overwrite_raw_passage_for_test(
                "p_b",
                "b2.md",
                "Beta segredo: TELEGRAM_BOT=ZxV5BetaBot99",
            )?;
            let meta_path = texts_dir.join(META_FILENAME);
            let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
            meta_val["version"] = serde_json::json!(5);
            meta_val["redaction_rule_version"] = serde_json::json!(REDACTION_RULE_VERSION - 1);
            fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;
        }

        // 1) Simulate a partial v5->v6 upgrade interrupted AFTER p_a finished into staging:
        //    Create staging_dir with p_a already migrated & checkpointed!
        let staging_dir = store.path().join("texts.memento-rebuild");
        {
            let staging_idx = TextIndex::new(staging_dir.clone(), &[]);
            staging_idx.refresh(&[("p_a".to_owned(), p_a.path().to_path_buf())], None)?;
        }

        let upgraded = TextIndex::new(texts_dir.clone(), &[]);
        // Capture every progress snapshot emitted during the resumed v5->v6 upgrade!
        let history = Arc::new(Mutex::new(Vec::<TextMigrationProgress>::new()));
        let history_cb = Arc::clone(&history);
        upgraded.set_progress_observer(move |p| {
            history_cb.lock().unwrap().push(p.clone());
        });

        assert!(upgraded.needs_format_upgrade(&[]));
        assert!(upgraded.upgrade_format_if_needed(&[])?);

        let snaps = history.lock().unwrap();
        assert!(
            !snaps.is_empty(),
            "expected progress snapshots during v5->v6 upgrade"
        );
        // Resumed upgrade MUST see ONLY the 2 remaining repos (p_b, p_c) and ONLY their 5 files
        // (NOT all 3 repos / 7 files / 14+ passages)!
        assert_eq!(
            snaps[0].total_repos, 2,
            "resumed v5->v6 must skip already-staged p_a and schedule only 2 remaining repos: {:?}",
            snaps[0]
        );
        assert_eq!(
            snaps[0].total_files, 5,
            "Item 2a/2b: total_files must count ONLY the 5 files in remaining repos (p_b=3 + p_c=2), not passages: {:?}",
            snaps[0]
        );
        // `processed_repos` (`completed_batches`) MUST advance from 0 -> 1 -> 2!
        let seen_batches: Vec<u64> = snaps.iter().map(|s| s.processed_repos).collect();
        assert!(
            seen_batches.contains(&1) && seen_batches.contains(&2),
            "Item 1: v5->v6 must advance completed_batches per repo (expected 1 and 2 in {seen_batches:?})"
        );
        // Final snapshot before completion MUST reach 100% (`processed_files == total_files == 5`)!
        let max_files = snaps.iter().map(|s| s.processed_files).max().unwrap_or(0);
        assert_eq!(
            max_files, 5,
            "Item 2b: resumed upgrade must reach 100% (5/5 files), saw max {max_files}"
        );

        // Verify all 3 repos survived and p_b's secret is scrubbed & expunged from disk!
        for (repo, q) in [
            ("p_a", "Alpha dois"),
            ("p_b", "Beta tres"),
            ("p_c", "Gamma dois"),
        ] {
            let hits = upgraded.search(&[q], Some(repo), 5, true)?;
            assert_eq!(hits.len(), 1, "repo {repo} missing after resumed v5->v6");
        }
        let leak_hits = upgraded.search(&["TELEGRAM_BOT"], Some("p_b"), 5, true)?;
        assert_eq!(leak_hits.len(), 1);
        assert!(!leak_hits[0].snippet.contains("ZxV5BetaBot99"));

        // 2) Verify Item 2a/2b on `migrate_redaction_if_needed()` resume as well:
        //    Mark p_a & p_b migrated (r=current), p_c stale (r=current-1, 2 files, >=4 passages).
        let meta_path = texts_dir.join(META_FILENAME);
        let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        meta_val["redaction_rule_version"] = serde_json::json!(REDACTION_RULE_VERSION - 1);
        meta_val["repos"]["p_c"]["redaction_rule_version"] =
            serde_json::json!(REDACTION_RULE_VERSION - 1);
        fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;

        let red_hist = Arc::new(Mutex::new(Vec::<TextMigrationProgress>::new()));
        let red_hist_cb = Arc::clone(&red_hist);
        let reopened = TextIndex::new(texts_dir.clone(), &[]);
        reopened.set_progress_observer(move |p| {
            red_hist_cb.lock().unwrap().push(p.clone());
        });
        reopened.migrate_redaction_if_needed()?;
        let rsnaps = red_hist.lock().unwrap();
        assert_eq!(rsnaps[0].total_repos, 1, "only p_c should be pending");
        assert_eq!(
            rsnaps[0].total_files, 2,
            "Item 2a/2b: resumed migration total_files must be 2 (p_c files), not passages: {:?}",
            rsnaps[0]
        );
        let max_rfiles = rsnaps.iter().map(|s| s.processed_files).max().unwrap_or(0);
        assert_eq!(
            max_rfiles, 2,
            "Item 2b: resumed migration must reach 100% (2/2 files), saw {max_rfiles}"
        );

        // 3) Verify `refresh()` during an in-flight v5->v6 (`reindexing == true`) does NOT
        //    block or discard other repos, and its fresh file edit survives the final swap!
        //    Drop prior TextIndex handles first so Windows releases mmap handles before swapping.
        drop(reopened);
        drop(upgraded);
        let mut v5_meta: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        v5_meta["version"] = serde_json::json!(5);
        fs::write(&meta_path, serde_json::to_vec(&v5_meta)?)?;

        let live = TextIndex::new(texts_dir.clone(), &[]);
        live.mark_reindexing(true);
        fs::write(
            p_c.path().join("c_fresh.md"),
            "Documento recem adicionado durante v5.\n",
        )?;
        let stats = live.refresh(&[("p_c".to_owned(), p_c.path().to_path_buf())], None)?;
        assert_eq!(stats.updated, 1);
        // Meta stayed v5 so the background upgrade still runs and converts everything to v6!
        let mid_meta: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
        assert_eq!(
            mid_meta["version"].as_u64(),
            Some(5),
            "in-flight refresh during v5 upgrade must leave format upgrade to background worker"
        );
        assert!(live.upgrade_format_if_needed(&[])?);
        let fresh_hits = live.search(&["recem adicionado"], Some("p_c"), 5, true)?;
        assert_eq!(
            fresh_hits.len(),
            1,
            "file added via concurrent code index during v5->v6 must survive final swap"
        );
        Ok(())
    }
}
