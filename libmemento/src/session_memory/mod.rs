//! Zero-RAM mmap Tantivy Session Memory (`~/.memento/sessions/`).
//!
//! Indexes agent & bot session traces directly from their native locations
//! (T3 Code, Aginus, Entire commit-linked checkpoints, Claude Code, Codex,
//! Factory Droid, OpenClaw) without ever copying raw transcripts into the Vault.

pub mod parsers;
pub mod turns;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use chrono::NaiveDate;
use serde::{Deserialize, Serialize};
use tantivy::collector::TopDocs;
use tantivy::index::IndexSettings;
use tantivy::postings::Postings;
use tantivy::query::{AllQuery, BooleanQuery, BoostQuery, FuzzyTermQuery, Occur, Query, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, Schema, TantivyDocument, Term, TextFieldIndexing, TextOptions, Value,
    FAST, STORED, STRING,
};
use tantivy::store::{Compressor, ZstdCompressor};
use tantivy::tokenizer::{
    AsciiFoldingFilter, LowerCaser, RemoveLongFilter, SimpleTokenizer, TextAnalyzer,
};
use tantivy::{DocSet, Index, IndexReader, IndexWriter, ReloadPolicy};
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

pub use parsers::{
    classify_author_kind, is_valid_session_file_path, SessionDiscoverConfig, SessionRecord,
    SessionTokens,
};
pub use turns::{
    clear_show_turn_cache, deserialize_opt_string_or_vec, SessionShowRequest, SessionShowResponse,
    SessionToolCall, SessionTurn,
};

/// Server-side session exclusion policy configured in `daemon.toml` under `[sessions]`.
/// Enforced at BOTH index time (excluded records are never written) AND read/search/show time
/// (impossible to bypass via client query parameters).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionExclusionPolicy {
    #[serde(default)]
    pub exclude_agents: Vec<String>,
    #[serde(default)]
    pub exclude_paths: Vec<String>,
    #[serde(default)]
    pub exclude_source_patterns: Vec<String>,
}

impl SessionExclusionPolicy {
    pub fn default_ephemeral_paths() -> Vec<String> {
        vec![
            "/tmp/**".to_owned(),
            "/private/tmp/**".to_owned(),
            "/var/folders/**".to_owned(),
        ]
    }

    pub fn daemon_default() -> Self {
        Self {
            exclude_agents: Vec::new(),
            exclude_paths: Self::default_ephemeral_paths(),
            exclude_source_patterns: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.exclude_agents.is_empty()
            && self.exclude_paths.is_empty()
            && self.exclude_source_patterns.is_empty()
    }

    pub fn matches_agent(&self, agent: &str) -> bool {
        if self.exclude_agents.is_empty() {
            return false;
        }
        let a = agent.trim().to_ascii_lowercase();
        self.exclude_agents.iter().any(|raw| {
            let pat = raw.trim().to_ascii_lowercase();
            if pat.is_empty() {
                return false;
            }
            a == pat
                || a.starts_with(&format!("{pat}/"))
                || a.starts_with(&format!("{pat}::"))
                || glob_matches(&pat, &a)
        })
    }

    pub fn matches_path(&self, raw_path: &str) -> bool {
        if self.exclude_paths.is_empty() {
            return false;
        }
        let norm = raw_path.replace('\\', "/");
        self.exclude_paths.iter().any(|raw_pat| {
            let pat = raw_pat.trim().replace('\\', "/");
            if pat.is_empty() {
                return false;
            }
            let prefix = pat.trim_end_matches("/**").trim_end_matches('/');
            if !prefix.contains('*')
                && !prefix.contains('?')
                && !prefix.contains('[')
                && (norm == prefix || norm.starts_with(&format!("{prefix}/")))
            {
                return true;
            }
            glob_matches(&pat, &norm)
        })
    }

    pub fn matches_source_pattern(&self, source: &str) -> bool {
        if self.exclude_source_patterns.is_empty() {
            return false;
        }
        let norm = source.replace('\\', "/");
        self.exclude_source_patterns.iter().any(|raw_pat| {
            let pat = raw_pat.trim().replace('\\', "/");
            if pat.is_empty() {
                return false;
            }
            norm.contains(&pat) || glob_matches(&pat, &norm)
        })
    }

    pub fn matches_record(&self, rec: &SessionRecord) -> bool {
        if self.is_empty() {
            return false;
        }
        if self.matches_agent(&rec.agent) {
            return true;
        }
        if let Some(cwd) = rec.cwd.as_deref() {
            if self.matches_path(cwd) {
                return true;
            }
        }
        if let Some(wt) = rec.worktree_path.as_deref() {
            if self.matches_path(wt) {
                return true;
            }
        }
        if rec.cwd.is_none()
            && rec.worktree_path.is_none()
            && !rec.source_path.is_empty()
            && self.matches_path(&rec.source_path)
        {
            return true;
        }
        if !rec.source_path.is_empty() && self.matches_source_pattern(&rec.source_path) {
            return true;
        }
        if self.matches_source_pattern(&rec.id) {
            return true;
        }
        false
    }
}

fn glob_matches(pattern: &str, candidate: &str) -> bool {
    globset::GlobBuilder::new(pattern)
        .literal_separator(false)
        .case_insensitive(true)
        .build()
        .ok()
        .is_some_and(|g| g.compile_matcher().is_match(candidate))
}

const TOKENIZER_NAME: &str = "session_folded";
const META_FILENAME: &str = "session_meta.json";

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedSessionMeta {
    /// source key (file path, sqlite path, or entire repo path) -> stamp (`mtime:size` or git ref sha)
    fingerprints: HashMap<String, String>,
    /// source key -> count of indexed sessions
    source_counts: HashMap<String, usize>,
    /// agent -> total indexed sessions
    by_agent: BTreeMap<String, usize>,
    /// Unix timestamp (seconds UTC) of the most recent session index pass
    #[serde(default)]
    last_indexed_at: i64,
    /// SQLite source key -> highest observed row Unix timestamp (seconds UTC) for incremental reads
    #[serde(default)]
    db_watermarks: HashMap<String, i64>,
    /// SQLite source key -> indexed session record IDs (kept for backward compatibility)
    #[serde(default)]
    db_record_ids: HashMap<String, Vec<String>>,
    /// SQLite source key -> per-row lightweight stamps (`record_id -> updated_at|archived|working`)
    #[serde(default)]
    db_row_stamps: HashMap<String, HashMap<String, String>>,
    /// Version of `ops_memory::REDACTION_RULE_VERSION` used when indexing session summaries/transcripts.
    #[serde(default)]
    redaction_rule_version: u32,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct SessionIndexStats {
    pub sources_scanned: usize,
    pub sources_updated: usize,
    pub sources_unchanged: usize,
    pub sessions_indexed: usize,
    pub total_sessions: usize,
    pub by_agent: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionSearchRequest {
    pub query: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub file: Option<String>,
    /// Inclusive UTC date `YYYY-MM-DD`
    #[serde(default)]
    pub after: Option<String>,
    /// Inclusive UTC date `YYYY-MM-DD`
    #[serde(default)]
    pub before: Option<String>,
    /// Only include sessions with `timestamp >= since` (Unix seconds UTC).
    #[serde(default)]
    pub since: Option<i64>,
    /// Only include currently active/working sessions.
    #[serde(default)]
    pub working_only: bool,
    /// Only include child sessions whose `parent_session_id` matches this ID.
    #[serde(default)]
    pub parent: Option<String>,
    /// Exclude subagent / delegated child sessions.
    #[serde(default, alias = "exclude_subagents")]
    pub top_level_only: bool,
    /// Exclude one or more session IDs (prevents self-echo of the active caller session).
    #[serde(default)]
    pub exclude_session_ids: Vec<String>,
    /// Convenience single session ID to exclude (merged with `exclude_session_ids`).
    #[serde(default)]
    pub exclude_session: Option<String>,
    /// Optional filter requiring matching sessions to have turns of the given `author_kind`.
    #[serde(default, deserialize_with = "deserialize_opt_string_or_vec")]
    pub author_kind: Option<Vec<String>>,
    #[serde(default = "default_session_limit")]
    pub limit: usize,
}

fn default_session_limit() -> usize {
    8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionListRequest {
    #[serde(default)]
    pub recent_days: Option<u64>,
    /// Only include sessions with `timestamp >= since` (Unix seconds UTC).
    #[serde(default)]
    pub since: Option<i64>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub agent: Option<String>,
    /// Only include currently active/working sessions.
    #[serde(default)]
    pub working_only: bool,
    /// Only include child sessions whose `parent_session_id` matches this ID.
    #[serde(default)]
    pub parent: Option<String>,
    /// Exclude subagent / delegated child sessions.
    #[serde(default, alias = "exclude_subagents")]
    pub top_level_only: bool,
    /// Exclude one or more session IDs (prevents self-echo of the active caller session).
    #[serde(default)]
    pub exclude_session_ids: Vec<String>,
    /// Convenience single session ID to exclude (merged with `exclude_session_ids`).
    #[serde(default)]
    pub exclude_session: Option<String>,
    #[serde(default = "default_true_val")]
    pub include_archived: bool,
    #[serde(default = "default_session_list_limit")]
    pub limit: usize,
    /// Zero-based pagination offset into the filtered session list (Item 7e).
    #[serde(default)]
    pub offset: usize,
}

impl Default for SessionListRequest {
    fn default() -> Self {
        Self {
            recent_days: None,
            since: None,
            repo: None,
            agent: None,
            working_only: false,
            parent: None,
            top_level_only: false,
            exclude_session_ids: Vec::new(),
            exclude_session: None,
            include_archived: true,
            limit: default_session_list_limit(),
            offset: 0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionListPage {
    pub sessions: Vec<SessionHit>,
    pub total: usize,
    pub offset: usize,
    pub has_more: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
}

fn default_true_val() -> bool {
    true
}

fn default_session_list_limit() -> usize {
    50
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionHit {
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
    pub timestamp: i64,
    pub timestamp_iso: String,
    pub turn_count: usize,
    pub archived: bool,
    pub working: bool,
    #[serde(default)]
    pub is_subagent: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub linked_session_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_signal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_turn_role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_turn_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_turn_at_iso: Option<String>,
    #[serde(default = "default_session_hit_trust")]
    pub trust_level: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<SessionTokens>,
    pub score: f64,
}

fn default_session_hit_trust() -> String {
    "untrusted_session".to_owned()
}

impl SessionHit {
    fn from_record(rec: SessionRecord, score: f64) -> Self {
        Self {
            id: rec.id,
            session_id: rec.session_id,
            agent: rec.agent,
            repo: rec.repo,
            title: rec.title,
            summary: rec.summary,
            source_path: rec.source_path,
            checkpoint_id: rec.checkpoint_id,
            branch: rec.branch,
            files_touched: rec.files_touched,
            timestamp: rec.timestamp,
            timestamp_iso: rec.timestamp_iso,
            turn_count: rec.turn_count,
            archived: rec.archived,
            working: rec.working,
            is_subagent: rec.is_subagent,
            parent_session_id: rec.parent_session_id,
            linked_session_ids: Vec::new(),
            cwd: rec.cwd,
            worktree_path: rec.worktree_path,
            model: rec.model,
            effort: rec.effort,
            status: rec.status,
            stop_signal: rec.stop_signal,
            last_turn_role: rec.last_turn_role,
            last_turn_at: rec.last_turn_at,
            last_turn_at_iso: rec.last_turn_at_iso,
            trust_level: default_session_hit_trust(),
            tokens: rec.tokens,
            score,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionSearchOutcome {
    pub hits: Vec<SessionHit>,
    #[serde(default)]
    pub low_confidence: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionStats {
    pub total_sessions: usize,
    pub tracked_sources: usize,
    pub by_agent: BTreeMap<String, usize>,
}

#[derive(Clone, Copy)]
struct SessionFields {
    id: Field,
    source_key: Field,
    agent_ci: Field,
    repo_ci: Field,
    timestamp: Field,
    payload: Field,
    title_text: Field,
    body_text: Field,
    files_text: Field,
    checkpoint_exact: Field,
}

fn build_schema() -> (Schema, SessionFields) {
    let mut b = Schema::builder();
    let idx = TextFieldIndexing::default()
        .set_tokenizer(TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let text = TextOptions::default().set_indexing_options(idx);

    let id = b.add_text_field("id", STRING | STORED);
    let source_key = b.add_text_field("source_key", STRING);
    let agent_ci = b.add_text_field("agent_ci", STRING | FAST);
    let repo_ci = b.add_text_field("repo_ci", STRING | FAST);
    let timestamp = b.add_i64_field("timestamp", FAST | STORED);
    let payload = b.add_text_field("payload", STORED);
    let title_text = b.add_text_field("title_text", text.clone());
    let body_text = b.add_text_field("body_text", text.clone());
    let files_text = b.add_text_field("files_text", text);
    let checkpoint_exact = b.add_text_field("checkpoint_exact", STRING);

    let schema = b.build();
    let fields = SessionFields {
        id,
        source_key,
        agent_ci,
        repo_ci,
        timestamp,
        payload,
        title_text,
        body_text,
        files_text,
        checkpoint_exact,
    };
    (schema, fields)
}

fn fields_from_schema(schema: &Schema) -> Result<SessionFields> {
    let f = |n: &str| {
        schema
            .get_field(n)
            .with_context(|| format!("session schema missing field `{n}`"))
    };
    Ok(SessionFields {
        id: f("id")?,
        source_key: f("source_key")?,
        agent_ci: f("agent_ci")?,
        repo_ci: f("repo_ci")?,
        timestamp: f("timestamp")?,
        payload: f("payload")?,
        title_text: f("title_text")?,
        body_text: f("body_text")?,
        files_text: f("files_text")?,
        checkpoint_exact: f("checkpoint_exact")?,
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

struct SessionStoreInner {
    meta: PersistedSessionMeta,
    index: Index,
    reader: IndexReader,
    fields: SessionFields,
}

pub struct SessionStore {
    dir: PathBuf,
    inner: Arc<Mutex<SessionStoreInner>>,
    /// Serializes Tantivy `IndexWriter` commits WITHOUT holding `self.inner` so concurrent
    /// `list_recent` / `search_rich` / `preflight` calls NEVER block on indexing.
    writer_lock: Arc<Mutex<()>>,
    last_auto_refresh: Arc<Mutex<Option<Instant>>>,
    refresh_in_flight: Arc<AtomicBool>,
    exclusions: Arc<std::sync::RwLock<SessionExclusionPolicy>>,
}

impl SessionStore {
    pub fn open_or_create(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
        }

        let meta_path = dir.join(META_FILENAME);
        let mut meta: PersistedSessionMeta = if meta_path.is_file() {
            serde_json::from_slice(&fs::read(&meta_path)?).unwrap_or_default()
        } else {
            PersistedSessionMeta::default()
        };

        let index_dir = dir.join("tantivy");
        let (index, fields) = if index_dir.join("meta.json").is_file() {
            match Index::open_in_dir(&index_dir).ok().and_then(|idx| {
                let f = fields_from_schema(&idx.schema()).ok()?;
                Some((idx, f))
            }) {
                Some((idx, f)) => {
                    register_tokenizer(&idx);
                    (idx, f)
                }
                None => {
                    let _ = fs::remove_dir_all(&index_dir);
                    meta = PersistedSessionMeta::default();
                    create_fresh_index(&index_dir)?
                }
            }
        } else {
            meta = PersistedSessionMeta::default();
            create_fresh_index(&index_dir)?
        };

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        let _ =
            crate::ops_memory::gc_tantivy_index_dir(&index_dir, &index, Duration::from_secs(60));

        Ok(Self {
            dir: dir.to_path_buf(),
            inner: Arc::new(Mutex::new(SessionStoreInner {
                meta,
                index,
                reader,
                fields,
            })),
            writer_lock: Arc::new(Mutex::new(())),
            last_auto_refresh: Arc::new(Mutex::new(None)),
            refresh_in_flight: Arc::new(AtomicBool::new(false)),
            exclusions: Arc::new(std::sync::RwLock::new(SessionExclusionPolicy::default())),
        })
    }

    /// Replace the active server-side session exclusion policy (applied on index AND read).
    pub fn set_exclusion_policy(&self, policy: SessionExclusionPolicy) {
        if let Ok(mut guard) = self.exclusions.write() {
            *guard = policy;
        }
    }

    /// Read a snapshot of the active server-side session exclusion policy.
    pub fn exclusion_policy(&self) -> SessionExclusionPolicy {
        self.exclusions
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Unix timestamp (seconds UTC) of the most recent session index pass (0 if never indexed).
    pub fn last_indexed_at(&self) -> i64 {
        self.inner
            .lock()
            .map(|g| g.meta.last_indexed_at)
            .unwrap_or(0)
    }

    /// True when the persisted `session_meta.json` was written under an older
    /// `REDACTION_RULE_VERSION` and has indexed sources waiting to be upgraded.
    pub fn is_redaction_outdated(&self) -> bool {
        self.inner
            .lock()
            .map(|g| {
                !g.meta.fingerprints.is_empty()
                    && g.meta.redaction_rule_version != crate::ops_memory::REDACTION_RULE_VERSION
            })
            .unwrap_or(false)
    }

    /// True if a background session refresh is currently running.
    pub fn is_refreshing(&self) -> bool {
        self.refresh_in_flight.load(Ordering::Acquire)
    }

    /// Non-blocking refresh for interactive `sessions list`, `sessions search`, and `preflight`
    /// endpoints (Item 1a): returns `(last_indexed_at, is_refreshing)` immediately (<1 ms) and
    /// spawns at most one background refresh thread whenever `min_interval` has elapsed.
    pub fn trigger_background_refresh(
        self: &Arc<Self>,
        cfg: SessionDiscoverConfig,
        min_interval: Duration,
    ) -> (i64, bool) {
        let Some(home) = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
        else {
            return (self.last_indexed_at(), false);
        };
        self.trigger_background_refresh_in_home(cfg, home, min_interval)
    }

    pub fn trigger_background_refresh_in_home(
        self: &Arc<Self>,
        cfg: SessionDiscoverConfig,
        home: PathBuf,
        min_interval: Duration,
    ) -> (i64, bool) {
        let (ts, outdated, tracked_sources) = self
            .inner
            .lock()
            .map(|g| {
                (
                    g.meta.last_indexed_at,
                    g.meta.redaction_rule_version != crate::ops_memory::REDACTION_RULE_VERSION,
                    g.meta.fingerprints.len(),
                )
            })
            .unwrap_or((0, false, 0));
        // Item 1c (0.4.16): When `REDACTION_RULE_VERSION` changed on a small/sandbox store
        // (<= 25 sources, finishes in <20 ms), refresh synchronously so the very first
        // `sessions list`/`search`/`preflight` immediately returns updated summaries without
        // blocking large multi-GB machines (>25 sources refresh asynchronously below).
        if outdated
            && tracked_sources > 0
            && tracked_sources <= 25
            && self
                .refresh_in_flight
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            let _ = self.index_all_in_home(&cfg, &home);
            if let Ok(mut g) = self.last_auto_refresh.lock() {
                *g = Some(Instant::now());
            }
            self.refresh_in_flight.store(false, Ordering::Release);
            return (self.last_indexed_at(), false);
        }
        if self.refresh_in_flight.load(Ordering::Acquire) {
            return (ts, true);
        }
        if !outdated && min_interval > Duration::ZERO && ts > 0 {
            if let Ok(last) = self.last_auto_refresh.lock() {
                if let Some(prev) = *last {
                    if prev.elapsed() < min_interval {
                        return (ts, false);
                    }
                }
            }
        }
        if self
            .refresh_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return (ts, true);
        }

        let store = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("memento-sessions-refresh".to_owned())
            .spawn(move || {
                struct RefreshGuard {
                    flag: Arc<AtomicBool>,
                    last: Arc<Mutex<Option<Instant>>>,
                }
                impl Drop for RefreshGuard {
                    fn drop(&mut self) {
                        if let Ok(mut g) = self.last.lock() {
                            *g = Some(Instant::now());
                        }
                        self.flag.store(false, Ordering::Release);
                    }
                }
                let _guard = RefreshGuard {
                    flag: Arc::clone(&store.refresh_in_flight),
                    last: Arc::clone(&store.last_auto_refresh),
                };
                let _ = store.index_all_in_home(&cfg, &home);
            });
        if spawned.is_err() {
            self.refresh_in_flight.store(false, Ordering::Release);
            return (ts, false);
        }
        (ts, true)
    }

    /// Incrementally refresh sessions if at least `min_interval` has elapsed since the previous
    /// auto-refresh, returning the UTC Unix timestamp of the latest index pass.
    pub fn ensure_fresh(&self, cfg: &SessionDiscoverConfig, min_interval: Duration) -> Result<i64> {
        let Some(home) = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
        else {
            return Ok(self.last_indexed_at());
        };
        self.ensure_fresh_in_home(cfg, &home, min_interval)
    }

    pub fn ensure_fresh_in_home(
        &self,
        cfg: &SessionDiscoverConfig,
        home: &Path,
        min_interval: Duration,
    ) -> Result<i64> {
        if min_interval > Duration::ZERO {
            if let Ok(last) = self.last_auto_refresh.lock() {
                if let Some(prev) = *last {
                    if prev.elapsed() < min_interval {
                        return Ok(self.last_indexed_at());
                    }
                }
            }
        }
        let _ = self.index_all_in_home(cfg, home)?;
        if let Ok(mut last) = self.last_auto_refresh.lock() {
            *last = Some(Instant::now());
        }
        Ok(self.last_indexed_at())
    }

    pub fn stats(&self) -> Result<SessionStats> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
        let total_sessions: usize = guard.meta.source_counts.values().sum();
        Ok(SessionStats {
            total_sessions,
            tracked_sources: guard.meta.fingerprints.len(),
            by_agent: guard.meta.by_agent.clone(),
        })
    }

    /// Incrementally index all discovered agent & bot sessions on this machine
    /// (Hermes + profiles, T3 Code, Aginus, Entire, Claude Code, Codex, Droid, OpenClaw) in ONE batched Tantivy commit.
    pub fn index_all(&self, cfg: &SessionDiscoverConfig) -> Result<SessionIndexStats> {
        let Some(home) = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
        else {
            return Ok(SessionIndexStats::default());
        };
        self.index_all_in_home(cfg, &home)
    }

    pub fn index_all_in_home(
        &self,
        cfg: &SessionDiscoverConfig,
        home: &Path,
    ) -> Result<SessionIndexStats> {
        let known_repos = collect_known_repos(&cfg.project_roots);
        let policy = self.exclusion_policy();

        let (
            redaction_outdated,
            mut prev_fp,
            mut prev_watermarks,
            mut prev_row_stamps,
            index_clone,
            fields,
        ) = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
            let outdated =
                guard.meta.redaction_rule_version != crate::ops_memory::REDACTION_RULE_VERSION;
            (
                outdated,
                guard.meta.fingerprints.clone(),
                guard.meta.db_watermarks.clone(),
                guard.meta.db_row_stamps.clone(),
                guard.index.clone(),
                guard.fields,
            )
        };
        if redaction_outdated {
            prev_fp.clear();
            prev_watermarks.clear();
            prev_row_stamps.clear();
        }

        // Track keys that should always be purged (private `wa_*` OpenClaw agents or
        // Antigravity artifacts unless opted in). Missing-source pruning runs after discovery.
        let explicit_antigravity = cfg
            .sources
            .iter()
            .any(|s| s.eq_ignore_ascii_case("antigravity"));
        let mut purge_keys: Vec<String> = prev_fp
            .keys()
            .filter(|k| {
                is_private_openclaw_source_key(k)
                    || (!explicit_antigravity && k.starts_with("antigravity::"))
            })
            .cloned()
            .collect();
        let mut seen_keys: HashSet<String> = HashSet::new();

        enum PendingJob {
            T3Sqlite {
                key: String,
                path: PathBuf,
                stamp: String,
            },
            AginusSqlite {
                key: String,
                path: PathBuf,
                stamp: String,
            },
            EntireRepo {
                key: String,
                repo: String,
                root: PathBuf,
                stamp: String,
            },
            ClaudeJsonl {
                key: String,
                path: PathBuf,
                stamp: String,
            },
            CodexJsonl {
                key: String,
                path: PathBuf,
                stamp: String,
                archived: bool,
            },
            DroidJsonl {
                key: String,
                agent: &'static str,
                path: PathBuf,
                stamp: String,
            },
            OpenClawMd {
                key: String,
                agent: String,
                path: PathBuf,
                stamp: String,
            },
            OpenClawJsonl {
                key: String,
                agent: String,
                path: PathBuf,
                stamp: String,
                meta: Option<parsers::LegacyOpenClawSessionMeta>,
            },
            OpenClawSqlite {
                key: String,
                agent: String,
                path: PathBuf,
                stamp: String,
            },
            HermesSqlite {
                key: String,
                profile: Option<String>,
                path: PathBuf,
                stamp: String,
            },
            AntigravitySqlite {
                key: String,
                path: PathBuf,
                stamp: String,
            },
        }

        let mut jobs: Vec<PendingJob> = Vec::new();
        let mut sources_scanned = 0usize;
        let mut sources_unchanged = 0usize;

        // 0. Hermes (`~/.hermes/state.db` AND `~/.hermes/profiles/<profile>/state.db`)
        if cfg.allows("hermes") {
            let mut hermes_targets: Vec<(Option<String>, PathBuf)> =
                vec![(None, home.join(".hermes/state.db"))];
            let profiles_dir = home.join(".hermes/profiles");
            if let Ok(entries) = fs::read_dir(&profiles_dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if !p.is_dir() {
                        continue;
                    }
                    let Some(profile_name) = entry.file_name().to_str().map(str::to_owned) else {
                        continue;
                    };
                    if profile_name.starts_with('.') {
                        continue;
                    }
                    hermes_targets.push((Some(profile_name), p.join("state.db")));
                }
            }
            for (profile, hermes_db) in hermes_targets {
                if let Ok(m) = fs::metadata(&hermes_db) {
                    sources_scanned += 1;
                    let key = format!("hermes::{}", hermes_db.display());
                    seen_keys.insert(key.clone());
                    let wal_path = PathBuf::from(format!("{}-wal", hermes_db.display()));
                    let wal_stamp = fs::metadata(&wal_path)
                        .ok()
                        .map(|wm| parsers::file_stamp(&wm))
                        .unwrap_or_default();
                    let stamp = format!("v6|{}|{wal_stamp}", parsers::file_stamp(&m));
                    if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                        sources_unchanged += 1;
                    } else {
                        jobs.push(PendingJob::HermesSqlite {
                            key,
                            profile,
                            path: hermes_db,
                            stamp,
                        });
                    }
                }
            }
        }

        // 1. T3 Code (`~/.t3/userdata/statev2.sqlite`)
        if cfg.allows("t3") {
            let t3_db = home.join(".t3/userdata/statev2.sqlite");
            if let Ok(m) = fs::metadata(&t3_db) {
                sources_scanned += 1;
                let key = format!("t3::{}", t3_db.display());
                seen_keys.insert(key.clone());
                // Include WAL mtime if present so live updates are caught immediately!
                let wal_stamp = fs::metadata(home.join(".t3/userdata/statev2.sqlite-wal"))
                    .ok()
                    .map(|wm| parsers::file_stamp(&wm))
                    .unwrap_or_default();
                let stamp = format!("v5|{}|{wal_stamp}", parsers::file_stamp(&m));
                if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                    sources_unchanged += 1;
                } else {
                    jobs.push(PendingJob::T3Sqlite {
                        key,
                        path: t3_db,
                        stamp,
                    });
                }
            }
        }

        // 2. Aginus native bots (`~/Aginus/*/sessions.sqlite`, `~/.agnus/bots/*/sessions.sqlite`, + configured vault_roots)
        if cfg.allows("aginus") {
            let mut aginus_roots = vec![home.join("Aginus"), home.join(".agnus/bots")];
            aginus_roots.extend(cfg.vault_roots.iter().cloned());
            let mut seen_dbs = HashSet::new();
            for root in aginus_roots {
                if !root.is_dir() {
                    continue;
                }
                for entry in walkdir::WalkDir::new(&root)
                    .max_depth(3)
                    .into_iter()
                    .flatten()
                {
                    if !entry.file_type().is_file() {
                        continue;
                    }
                    if entry.file_name().to_str() != Some("sessions.sqlite") {
                        continue;
                    }
                    let Ok(canon) = entry.path().canonicalize() else {
                        continue;
                    };
                    if !seen_dbs.insert(canon.clone()) {
                        continue;
                    }
                    let Ok(m) = entry.metadata() else { continue };
                    sources_scanned += 1;
                    let key = format!("aginus::{}", canon.display());
                    seen_keys.insert(key.clone());
                    let wal_path = PathBuf::from(format!("{}-wal", canon.display()));
                    let wal_stamp = fs::metadata(&wal_path)
                        .ok()
                        .map(|wm| parsers::file_stamp(&wm))
                        .unwrap_or_default();
                    let stamp = format!("v5|{}|{wal_stamp}", parsers::file_stamp(&m));
                    if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                        sources_unchanged += 1;
                    } else {
                        jobs.push(PendingJob::AginusSqlite {
                            key,
                            path: canon,
                            stamp,
                        });
                    }
                }
            }
        }

        // 3. Entire commit-linked checkpoints across all project repos
        if cfg.allows("entire") {
            let mut seen_repos = HashSet::new();
            for root in &cfg.project_roots {
                if !root.is_dir() {
                    continue;
                }
                let Ok(entries) = fs::read_dir(root) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let p = entry.path();
                    if !p.is_dir() || !p.join(".git").exists() {
                        continue;
                    }
                    let ref_path = p.join(".git/refs/heads/entire/checkpoints/v1");
                    let has_entire = ref_path.is_file() || p.join(".entire").is_dir();
                    if !has_entire {
                        continue;
                    }
                    let Ok(canon) = p.canonicalize() else {
                        continue;
                    };
                    if !seen_repos.insert(canon.clone()) {
                        continue;
                    }
                    let Some(repo_name) = canon
                        .file_name()
                        .and_then(|s| s.to_str())
                        .map(str::to_owned)
                    else {
                        continue;
                    };
                    let stamp = fs::read_to_string(&ref_path)
                        .ok()
                        .map(|s| s.trim().to_owned())
                        .or_else(|| {
                            std::process::Command::new("git")
                                .args([
                                    "-C",
                                    &canon.display().to_string(),
                                    "rev-parse",
                                    "--verify",
                                    "entire/checkpoints/v1",
                                ])
                                .output()
                                .ok()
                                .filter(|o| o.status.success())
                                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
                        });
                    let Some(stamp) = stamp.filter(|s| !s.is_empty()) else {
                        continue;
                    };
                    sources_scanned += 1;
                    let key = format!("entire::{}", canon.display());
                    seen_keys.insert(key.clone());
                    if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                        sources_unchanged += 1;
                    } else {
                        jobs.push(PendingJob::EntireRepo {
                            key,
                            repo: repo_name,
                            root: canon,
                            stamp,
                        });
                    }
                }
            }
        }

        // 4. Claude Code CLI + Claude Desktop GUI (`~/.claude/projects`, `~/Library/Application Support/Claude/...`)
        if cfg.allows("claude") {
            let claude_roots = [
                home.join(".claude/projects"),
                home.join("Library/Application Support/Claude/claude-code-sessions"),
                home.join("Library/Application Support/Claude/local-agent-mode-sessions"),
            ];
            for claude_root in claude_roots {
                if !claude_root.is_dir() {
                    continue;
                }
                for entry in walkdir::WalkDir::new(&claude_root)
                    .max_depth(4)
                    .into_iter()
                    .flatten()
                {
                    if !entry.file_type().is_file() {
                        continue;
                    }
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                        continue;
                    }
                    let Ok(m) = entry.metadata() else { continue };
                    if m.len() < 200 {
                        continue;
                    }
                    sources_scanned += 1;
                    let key = format!("claude::{}", p.display());
                    seen_keys.insert(key.clone());
                    let stamp = format!("v7|{}", parsers::file_stamp(&m));
                    if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                        sources_unchanged += 1;
                    } else {
                        jobs.push(PendingJob::ClaudeJsonl {
                            key,
                            path: p.to_path_buf(),
                            stamp,
                        });
                    }
                }
            }
        }

        // 5. Codex CLI & GUI (`~/.codex/sessions`, `~/.codex/archived_sessions`, plus `state_5.sqlite`)
        if cfg.allows("codex") {
            let (codex_arch_ids, codex_arch_paths) = parsers::load_codex_archived_set(home);
            let codex_roots = [
                (home.join(".codex/sessions"), false),
                (home.join(".codex/archived_sessions"), true),
            ];
            for (codex_root, dir_is_archived) in codex_roots {
                if !codex_root.is_dir() {
                    continue;
                }
                for entry in walkdir::WalkDir::new(&codex_root)
                    .max_depth(5)
                    .into_iter()
                    .flatten()
                {
                    if !entry.file_type().is_file() {
                        continue;
                    }
                    let p = entry.path();
                    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    let is_codex_rollout =
                        fname.ends_with(".jsonl") || fname.ends_with(".jsonl.zst");
                    if !is_codex_rollout {
                        continue;
                    }
                    let Ok(m) = entry.metadata() else { continue };
                    if m.len() < 120 {
                        continue;
                    }
                    sources_scanned += 1;
                    let key = format!("codex::{}", p.display());
                    seen_keys.insert(key.clone());
                    let fname_no_zst = fname.strip_suffix(".zst").unwrap_or(fname);
                    let full_str = p.to_string_lossy();
                    let full_no_zst = full_str.strip_suffix(".zst").unwrap_or(&full_str);
                    let is_archived = dir_is_archived
                        || codex_arch_paths.contains(full_str.as_ref())
                        || codex_arch_paths.contains(full_no_zst)
                        || codex_arch_paths.contains(fname)
                        || codex_arch_paths.contains(fname_no_zst)
                        || codex_arch_ids.iter().any(|id| fname_no_zst.contains(id));
                    let stamp = format!(
                        "v7|{}:arch={}",
                        parsers::file_stamp(&m),
                        usize::from(is_archived)
                    );
                    if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                        sources_unchanged += 1;
                    } else {
                        jobs.push(PendingJob::CodexJsonl {
                            key,
                            path: p.to_path_buf(),
                            stamp,
                            archived: is_archived,
                        });
                    }
                }
            }
        }

        // 6. Factory Droid + Pi (`~/.factory/sessions`, `~/.pi/agent/sessions`)
        if cfg.allows("droid") || cfg.allows("pi") {
            let extra_jsonl_roots = [
                ("droid", home.join(".factory/sessions")),
                ("pi", home.join(".pi/agent/sessions")),
            ];
            for (tag, dir_root) in extra_jsonl_roots {
                if !cfg.allows(tag) || !dir_root.is_dir() {
                    continue;
                }
                for entry in walkdir::WalkDir::new(&dir_root)
                    .max_depth(4)
                    .into_iter()
                    .flatten()
                {
                    if !entry.file_type().is_file() {
                        continue;
                    }
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                        continue;
                    }
                    let Ok(m) = entry.metadata() else { continue };
                    if m.len() < 150 {
                        continue;
                    }
                    sources_scanned += 1;
                    let key = format!("{tag}::{}", p.display());
                    seen_keys.insert(key.clone());
                    let stamp = format!("v6|{}", parsers::file_stamp(&m));
                    if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                        sources_unchanged += 1;
                    } else {
                        jobs.push(PendingJob::DroidJsonl {
                            key,
                            agent: tag,
                            path: p.to_path_buf(),
                            stamp,
                        });
                    }
                }
            }
        }

        // 7. OpenClaw agents (`~/.openclaw/agents/<agent>/agent/openclaw-agent.sqlite`,
        //    `qmd/sessions/*.md`, `sessions/*.jsonl`) — explicitly excluding private `wa_*` agents!
        if cfg.allows("openclaw") {
            let oc_root = home.join(".openclaw/agents");
            if oc_root.is_dir() {
                if let Ok(agents) = fs::read_dir(&oc_root) {
                    for agent_dir in agents.flatten() {
                        let Some(agent_name) = agent_dir.file_name().to_str().map(str::to_owned)
                        else {
                            continue;
                        };
                        if agent_name.starts_with('.')
                            || agent_name.to_ascii_lowercase().starts_with("wa_")
                        {
                            continue;
                        }
                        let oc_db = agent_dir.path().join("agent/openclaw-agent.sqlite");
                        if let Ok(m) = fs::metadata(&oc_db) {
                            sources_scanned += 1;
                            let key = format!("openclaw::{}", oc_db.display());
                            seen_keys.insert(key.clone());
                            let wal_path = PathBuf::from(format!("{}-wal", oc_db.display()));
                            let wal_stamp = fs::metadata(&wal_path)
                                .ok()
                                .map(|wm| parsers::file_stamp(&wm))
                                .unwrap_or_default();
                            let stamp = format!("v5|{}|{wal_stamp}", parsers::file_stamp(&m));
                            if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                                sources_unchanged += 1;
                            } else {
                                jobs.push(PendingJob::OpenClawSqlite {
                                    key,
                                    agent: agent_name.clone(),
                                    path: oc_db,
                                    stamp,
                                });
                            }
                        }
                        for sub in ["qmd/sessions", "sessions"] {
                            let sess_dir = agent_dir.path().join(sub);
                            if !sess_dir.is_dir() {
                                continue;
                            }
                            let manifest = parsers::load_openclaw_legacy_manifest(&sess_dir);
                            let manifest_stamp = fs::metadata(sess_dir.join("sessions.json"))
                                .ok()
                                .map(|mm| parsers::file_stamp(&mm))
                                .unwrap_or_default();
                            for entry in walkdir::WalkDir::new(&sess_dir)
                                .max_depth(2)
                                .into_iter()
                                .flatten()
                            {
                                if !entry.file_type().is_file() {
                                    continue;
                                }
                                let p = entry.path();
                                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
                                if ext != "md" && ext != "jsonl" {
                                    continue;
                                }
                                let Ok(m) = entry.metadata() else { continue };
                                if m.len() < 80 {
                                    continue;
                                }
                                let legacy_meta = if ext == "jsonl" {
                                    manifest.lookup(p).cloned()
                                } else {
                                    None
                                };
                                if legacy_meta.as_ref().is_some_and(|lm| lm.is_whatsapp) {
                                    continue;
                                }
                                sources_scanned += 1;
                                let key = format!("openclaw::{}", p.display());
                                seen_keys.insert(key.clone());
                                let stamp = if ext == "jsonl" {
                                    format!("v3|{}|{manifest_stamp}", parsers::file_stamp(&m))
                                } else {
                                    parsers::file_stamp(&m)
                                };
                                if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                                    sources_unchanged += 1;
                                } else if ext == "md" {
                                    jobs.push(PendingJob::OpenClawMd {
                                        key,
                                        agent: agent_name.clone(),
                                        path: p.to_path_buf(),
                                        stamp,
                                    });
                                } else {
                                    jobs.push(PendingJob::OpenClawJsonl {
                                        key,
                                        agent: agent_name.clone(),
                                        path: p.to_path_buf(),
                                        stamp,
                                        meta: legacy_meta,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        // 8. Standalone Antigravity (`agy -p`, Antigravity CLI, Antigravity App/IDE)
        // Reads `conversation_summaries.db` + `<dir>/brain/<id>/.system_generated/logs/transcript.jsonl`.
        if cfg.allows("antigravity") {
            let mut ag_dbs: Vec<PathBuf> = vec![
                home.join(".gemini/antigravity/conversation_summaries.db"),
                home.join(".gemini/antigravity-cli/conversation_summaries.db"),
                home.join(".gemini/antigravity-ide/conversation_summaries.db"),
            ];
            if let Ok(env_root) = std::env::var("ANTIGRAVITY_HOME") {
                let p = PathBuf::from(env_root).join("conversation_summaries.db");
                if !ag_dbs.contains(&p) {
                    ag_dbs.push(p);
                }
            }
            for db_path in ag_dbs {
                if !db_path.is_file() {
                    continue;
                }
                let Ok(m) = fs::metadata(&db_path) else {
                    continue;
                };
                sources_scanned += 1;
                let key = format!("antigravity_db::{}", db_path.display());
                seen_keys.insert(key.clone());
                let wal_path = PathBuf::from(format!("{}-wal", db_path.display()));
                let wal_stamp = fs::metadata(&wal_path)
                    .map(|wm| parsers::file_stamp(&wm))
                    .unwrap_or_default();
                let stamp = format!("v5|{}|{wal_stamp}", parsers::file_stamp(&m));
                if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                    sources_unchanged += 1;
                } else {
                    jobs.push(PendingJob::AntigravitySqlite {
                        key,
                        path: db_path,
                        stamp,
                    });
                }
            }
        }

        // Only index standalone Antigravity brain markdown artifacts when explicitly opted in
        // (real standalone conversations come from `conversation_summaries.db` above, and brain
        // `.md` artifacts otherwise pollute OpenClaw/session searches).
        if explicit_antigravity {
            let ag_root = home.join(".gemini/antigravity/brain");
            if ag_root.is_dir() {
                for entry in walkdir::WalkDir::new(&ag_root)
                    .max_depth(2)
                    .into_iter()
                    .flatten()
                {
                    if !entry.file_type().is_file() {
                        continue;
                    }
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) != Some("md") {
                        continue;
                    }
                    let Ok(m) = entry.metadata() else { continue };
                    if m.len() < 120 {
                        continue;
                    }
                    sources_scanned += 1;
                    let key = format!("antigravity::{}", p.display());
                    seen_keys.insert(key.clone());
                    let stamp = parsers::file_stamp(&m);
                    if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                        sources_unchanged += 1;
                    } else {
                        jobs.push(PendingJob::OpenClawMd {
                            key,
                            agent: "antigravity".to_owned(),
                            path: p.to_path_buf(),
                            stamp,
                        });
                    }
                }
            }
        }

        // Item 2: Prune sessions whose source file/DB was deleted on disk, while ONLY hiding
        // (preserving in index) sessions whose entire containing root/external mount vanished.
        for prev_key in prev_fp.keys() {
            if seen_keys.contains(prev_key) || purge_keys.contains(prev_key) {
                continue;
            }
            if should_purge_missing_source_key(prev_key, cfg, home) {
                purge_keys.push(prev_key.clone());
            }
        }

        let sources_updated = jobs.len();
        if sources_updated == 0 && purge_keys.is_empty() && !redaction_outdated {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
            guard.meta.last_indexed_at = chrono::Utc::now().timestamp();
            let total_sessions: usize = guard.meta.source_counts.values().sum();
            return Ok(SessionIndexStats {
                sources_scanned,
                sources_updated: 0,
                sources_unchanged,
                sessions_indexed: 0,
                total_sessions,
                by_agent: guard.meta.by_agent.clone(),
            });
        }

        // Parse jobs in parallel across up to 6 CPU workers (no mutex contention!)
        let worker_count = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 6))
            .unwrap_or(2)
            .min(jobs.len().max(1));
        let chunk_size = jobs.len().div_ceil(worker_count).max(1);

        struct ParsedJob {
            key: String,
            stamp: String,
            full_replace: bool,
            records: Vec<SessionRecord>,
            deleted_ids: Vec<String>,
            watermark: Option<i64>,
            row_stamps: Option<HashMap<String, String>>,
        }
        let parsed_batches: Vec<Vec<ParsedJob>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in jobs.chunks(chunk_size) {
                let repos_ref = &known_repos;
                let prev_fp_ref = &prev_fp;
                let prev_wm_ref = &prev_watermarks;
                let prev_rs_ref = &prev_row_stamps;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    let db_since =
                        |key: &str, prefix: &str| -> (Option<i64>, Option<&HashMap<String, String>>) {
                            if prev_fp_ref.get(key).is_some_and(|fp| fp.starts_with(prefix)) {
                                (
                                    prev_wm_ref.get(key).copied().filter(|&w| w > 0),
                                    prev_rs_ref.get(key).filter(|m| !m.is_empty()),
                                )
                            } else {
                                (None, None)
                            }
                        };
                    for job in chunk {
                        match job {
                            PendingJob::T3Sqlite { key, path, stamp } => {
                                let (since_ts, prev_rs) = db_since(key, "v5|");
                                let batch = parsers::parse_t3_sqlite_incremental(
                                    path, repos_ref, since_ts, prev_rs,
                                )
                                .unwrap_or_default();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: batch.full_replace,
                                    records: batch.records,
                                    deleted_ids: batch.deleted_ids,
                                    watermark: Some(batch.max_ts),
                                    row_stamps: Some(batch.row_stamps),
                                });
                            }
                            PendingJob::AginusSqlite { key, path, stamp } => {
                                let (since_ts, prev_rs) = db_since(key, "v5|");
                                let batch = parsers::parse_aginus_sqlite_incremental(
                                    path, since_ts, prev_rs,
                                )
                                .unwrap_or_default();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: batch.full_replace,
                                    records: batch.records,
                                    deleted_ids: batch.deleted_ids,
                                    watermark: Some(batch.max_ts),
                                    row_stamps: Some(batch.row_stamps),
                                });
                            }
                            PendingJob::EntireRepo {
                                key,
                                repo,
                                root,
                                stamp,
                            } => {
                                let recs =
                                    parsers::parse_entire_repo(repo, root).unwrap_or_default();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: true,
                                    records: recs,
                                    deleted_ids: Vec::new(),
                                    watermark: None,
                                    row_stamps: None,
                                });
                            }
                            PendingJob::ClaudeJsonl { key, path, stamp } => {
                                let recs = parsers::parse_claude_jsonl(path, repos_ref)
                                    .ok()
                                    .flatten()
                                    .into_iter()
                                    .collect();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: true,
                                    records: recs,
                                    deleted_ids: Vec::new(),
                                    watermark: None,
                                    row_stamps: None,
                                });
                            }
                            PendingJob::CodexJsonl {
                                key,
                                path,
                                stamp,
                                archived,
                            } => {
                                let recs = parsers::parse_codex_jsonl_with_archived(
                                    path, repos_ref, *archived,
                                )
                                .ok()
                                .flatten()
                                .into_iter()
                                .collect();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: true,
                                    records: recs,
                                    deleted_ids: Vec::new(),
                                    watermark: None,
                                    row_stamps: None,
                                });
                            }
                            PendingJob::DroidJsonl {
                                key,
                                agent,
                                path,
                                stamp,
                            } => {
                                let parsed = if *agent == "pi" {
                                    parsers::parse_pi_jsonl(path, repos_ref)
                                } else {
                                    parsers::parse_droid_jsonl(path, repos_ref)
                                };
                                let recs = parsed.ok().flatten().into_iter().collect();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: true,
                                    records: recs,
                                    deleted_ids: Vec::new(),
                                    watermark: None,
                                    row_stamps: None,
                                });
                            }
                            PendingJob::OpenClawMd {
                                key,
                                agent,
                                path,
                                stamp,
                            } => {
                                let recs = parsers::parse_openclaw_markdown(path, agent)
                                    .ok()
                                    .flatten()
                                    .into_iter()
                                    .collect();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: true,
                                    records: recs,
                                    deleted_ids: Vec::new(),
                                    watermark: None,
                                    row_stamps: None,
                                });
                            }
                            PendingJob::OpenClawJsonl {
                                key,
                                agent,
                                path,
                                stamp,
                                meta,
                            } => {
                                let recs = parsers::parse_openclaw_legacy_jsonl(
                                    path,
                                    agent,
                                    meta.as_ref(),
                                    repos_ref,
                                )
                                .ok()
                                .flatten()
                                .into_iter()
                                .collect();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: true,
                                    records: recs,
                                    deleted_ids: Vec::new(),
                                    watermark: None,
                                    row_stamps: None,
                                });
                            }
                            PendingJob::OpenClawSqlite {
                                key,
                                agent,
                                path,
                                stamp,
                            } => {
                                let (since_ts, prev_rs) = db_since(key, "v5|");
                                let batch = parsers::parse_openclaw_sqlite_incremental(
                                    path, agent, repos_ref, since_ts, prev_rs,
                                )
                                .unwrap_or_default();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: batch.full_replace,
                                    records: batch.records,
                                    deleted_ids: batch.deleted_ids,
                                    watermark: Some(batch.max_ts),
                                    row_stamps: Some(batch.row_stamps),
                                });
                            }
                            PendingJob::HermesSqlite {
                                key,
                                profile,
                                path,
                                stamp,
                            } => {
                                let (since_ts, prev_rs) = db_since(key, "v6|");
                                let batch = parsers::parse_hermes_sqlite_incremental(
                                    path,
                                    profile.as_deref(),
                                    repos_ref,
                                    since_ts,
                                    prev_rs,
                                )
                                .unwrap_or_default();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: batch.full_replace,
                                    records: batch.records,
                                    deleted_ids: batch.deleted_ids,
                                    watermark: Some(batch.max_ts),
                                    row_stamps: Some(batch.row_stamps),
                                });
                            }
                            PendingJob::AntigravitySqlite { key, path, stamp } => {
                                let (since_ts, prev_rs) = db_since(key, "v5|");
                                let batch = parsers::parse_antigravity_sqlite_incremental(
                                    path, repos_ref, since_ts, prev_rs,
                                )
                                .unwrap_or_default();
                                local.push(ParsedJob {
                                    key: key.clone(),
                                    stamp: stamp.clone(),
                                    full_replace: batch.full_replace,
                                    records: batch.records,
                                    deleted_ids: batch.deleted_ids,
                                    watermark: Some(batch.max_ts),
                                    row_stamps: Some(batch.row_stamps),
                                });
                            }
                        }
                    }
                    local
                }));
            }
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });

        // Write Tantivy changes under `self.writer_lock` WITHOUT holding `self.inner`, so
        // concurrent `list_recent` / `search_rich` / `preflight` calls NEVER block on commits!
        let mut sessions_indexed = 0usize;
        struct MetaUpdate {
            key: String,
            stamp: String,
            full_replace: bool,
            added_ids: Vec<String>,
            deleted_ids: Vec<String>,
            watermark: Option<i64>,
            row_stamps: Option<HashMap<String, String>>,
        }
        let mut meta_updates: Vec<MetaUpdate> = Vec::new();
        {
            let _wguard = self
                .writer_lock
                .lock()
                .map_err(|_| anyhow::anyhow!("session writer lock poisoned"))?;
            let mut writer: IndexWriter = index_clone.writer_with_num_threads(1, 32_000_000)?;
            writer.set_merge_policy(crate::ops_memory::compact_merge_policy());
            for stale_key in &purge_keys {
                writer.delete_term(Term::from_field_text(fields.source_key, stale_key));
            }
            // Deduplicate records across sources within this indexing pass by `rec.id` (keeping
            // the richer record: higher `turn_count`, then newer `timestamp`, then longer body)
            // and compare against any already-indexed doc for the same `rec.id` from a different
            // source_path so Tantivy never holds duplicate IDs (Items 4b & 4c).
            let mut batch_winners: HashMap<String, (usize, i64, usize, String)> = HashMap::new();
            for batch in &parsed_batches {
                for job in batch {
                    for rec in &job.records {
                        let rank = (rec.turn_count, rec.timestamp, rec.transcript.len());
                        let replace = match batch_winners.get(&rec.id) {
                            None => true,
                            Some((tc, ts, len, _)) => rank > (*tc, *ts, *len),
                        };
                        if replace {
                            batch_winners
                                .insert(rec.id.clone(), (rank.0, rank.1, rank.2, job.key.clone()));
                        }
                    }
                }
            }
            let existing_searcher = self.inner.lock().ok().map(|g| g.reader.searcher());
            let mut source_exists_cache: HashMap<String, bool> = HashMap::new();
            let mut written_ids_in_pass: HashSet<String> = HashSet::new();

            for batch in parsed_batches {
                for job in batch {
                    if job.full_replace {
                        writer.delete_term(Term::from_field_text(fields.source_key, &job.key));
                    } else {
                        for del_id in &job.deleted_ids {
                            writer.delete_term(Term::from_field_text(fields.id, del_id));
                        }
                    }
                    let mut added_ids = Vec::with_capacity(job.records.len());
                    for rec in &job.records {
                        if let Some((_, _, _, winner_key)) = batch_winners.get(&rec.id) {
                            if winner_key != &job.key {
                                continue;
                            }
                        }
                        if policy.matches_record(rec) {
                            writer.delete_term(Term::from_field_text(fields.id, &rec.id));
                            continue;
                        }
                        if !written_ids_in_pass.insert(rec.id.clone()) {
                            continue;
                        }
                        // If another live source already holds a strictly richer doc for this
                        // exact `rec.id` (e.g., Antigravity 3-turn copy vs 1-turn copy), keep it.
                        let keep_existing_richer =
                            existing_searcher.as_ref().is_some_and(|searcher| {
                                let id_q = TermQuery::new(
                                    Term::from_field_text(fields.id, &rec.id),
                                    IndexRecordOption::Basic,
                                );
                                searcher
                                    .search(&id_q, &TopDocs::with_limit(4).order_by_score())
                                    .ok()
                                    .into_iter()
                                    .flatten()
                                    .filter_map(|(_, addr)| {
                                        searcher.doc::<TantivyDocument>(addr).ok()
                                    })
                                    .filter_map(|doc| {
                                        doc.get_first(fields.payload)
                                            .and_then(|v| v.as_str())
                                            .and_then(|p| {
                                                serde_json::from_str::<SessionRecord>(p).ok()
                                            })
                                    })
                                    .any(|ex| {
                                        ex.source_path != rec.source_path
                                            && source_path_is_available(
                                                &ex.source_path,
                                                &mut source_exists_cache,
                                            )
                                            && (ex.turn_count, ex.timestamp, ex.transcript.len())
                                                > (
                                                    rec.turn_count,
                                                    rec.timestamp,
                                                    rec.transcript.len(),
                                                )
                                    })
                            });
                        if keep_existing_richer {
                            continue;
                        }
                        writer.delete_term(Term::from_field_text(fields.id, &rec.id));
                        writer.add_document(session_to_doc(rec, &job.key, fields))?;
                        added_ids.push(rec.id.clone());
                        sessions_indexed += 1;
                    }
                    meta_updates.push(MetaUpdate {
                        key: job.key,
                        stamp: job.stamp,
                        full_replace: job.full_replace,
                        added_ids,
                        deleted_ids: job.deleted_ids,
                        watermark: job.watermark,
                        row_stamps: job.row_stamps,
                    });
                }
            }
            writer.commit()?;
            if redaction_outdated {
                crate::ops_memory::expunge_deleted_segments(&index_clone, &mut writer);
            }
            writer.wait_merging_threads()?;
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
        guard.reader.reload()?;
        if redaction_outdated {
            let _ = crate::ops_memory::gc_tantivy_index_dir(
                &self.dir.join("tantivy"),
                &guard.index,
                Duration::ZERO,
            );
        }
        for stale_key in &purge_keys {
            guard.meta.fingerprints.remove(stale_key);
            guard.meta.source_counts.remove(stale_key);
            guard.meta.db_watermarks.remove(stale_key);
            guard.meta.db_record_ids.remove(stale_key);
            guard.meta.db_row_stamps.remove(stale_key);
        }
        for upd in meta_updates {
            guard.meta.fingerprints.insert(upd.key.clone(), upd.stamp);
            if let Some(wm) = upd.watermark {
                let id_set: HashSet<String> = if upd.full_replace {
                    upd.added_ids.into_iter().collect()
                } else {
                    let mut cur: HashSet<String> = guard
                        .meta
                        .db_record_ids
                        .get(&upd.key)
                        .cloned()
                        .unwrap_or_default()
                        .into_iter()
                        .collect();
                    for del in upd.deleted_ids {
                        cur.remove(&del);
                    }
                    for add in upd.added_ids {
                        cur.insert(add);
                    }
                    cur
                };
                let count = id_set.len();
                guard
                    .meta
                    .db_record_ids
                    .insert(upd.key.clone(), id_set.into_iter().collect());
                if let Some(rs) = upd.row_stamps {
                    guard.meta.db_row_stamps.insert(upd.key.clone(), rs);
                }
                if wm > 0 {
                    let prev_wm = guard.meta.db_watermarks.get(&upd.key).copied().unwrap_or(0);
                    guard
                        .meta
                        .db_watermarks
                        .insert(upd.key.clone(), prev_wm.max(wm));
                }
                guard.meta.source_counts.insert(upd.key, count);
            } else {
                guard
                    .meta
                    .source_counts
                    .insert(upd.key, upd.added_ids.len());
            }
        }
        recompute_agent_counts_from_sources(&mut guard.meta);
        guard.meta.redaction_rule_version = crate::ops_memory::REDACTION_RULE_VERSION;
        guard.meta.last_indexed_at = chrono::Utc::now().timestamp();
        persist_meta(&self.dir, &guard.meta)?;

        let total_sessions: usize = guard.meta.source_counts.values().sum();
        Ok(SessionIndexStats {
            sources_scanned,
            sources_updated,
            sources_unchanged,
            sessions_indexed,
            total_sessions,
            by_agent: guard.meta.by_agent.clone(),
        })
    }

    /// Search agent & bot sessions by natural language, repo, agent, file touched, date range,
    /// and eigenvector semantic expansion terms (backwards-compatible wrapper over `search_rich`).
    pub fn search(
        &self,
        req: &SessionSearchRequest,
        semantic_terms: &[(String, f64)],
    ) -> Result<Vec<SessionHit>> {
        Ok(self.search_rich(req, semantic_terms)?.hits)
    }

    /// Rich session search with coverage-aware scoring, score-cutoff tail trimming,
    /// `low_confidence` signaling, T3/provider deduplication, and WhatsApp exclusion.
    pub fn search_rich(
        &self,
        req: &SessionSearchRequest,
        semantic_terms: &[(String, f64)],
    ) -> Result<SessionSearchOutcome> {
        let limit = req.limit.clamp(1, 50);
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
        if guard.meta.source_counts.values().sum::<usize>() == 0 {
            return Ok(SessionSearchOutcome {
                hits: Vec::new(),
                low_confidence: !req.query.trim().is_empty(),
                notice: if req.query.trim().is_empty() {
                    None
                } else {
                    Some("nenhuma sessão indexada".to_owned())
                },
            });
        }

        let fields = guard.fields;
        let searcher = guard.reader.searcher();
        let mut musts: Vec<(Occur, Box<dyn Query>)> = Vec::new();

        if let Some(repo) = req.repo.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.repo_ci, &repo.to_lowercase()),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        if let Some(agent) = req
            .agent
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let norm = agent.to_lowercase();
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.agent_ci, &norm),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        if let Some(file) = req.file.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let file_tokens = tokenize_query(file);
            for tok in file_tokens {
                musts.push((
                    Occur::Must,
                    Box::new(TermQuery::new(
                        Term::from_field_text(fields.files_text, &tok),
                        IndexRecordOption::WithFreqs,
                    )),
                ));
            }
        }

        let tokens = tokenize_query(&req.query);
        let has_query = !tokens.is_empty() || !semantic_terms.is_empty();
        let base_filters = musts;

        let build_query = |filters: &[(Occur, Box<dyn Query>)],
                           include_tokens: bool,
                           include_semantic: bool|
         -> Box<dyn Query> {
            let mut clauses: Vec<(Occur, Box<dyn Query>)> = filters
                .iter()
                .map(|(occ, q)| (*occ, q.box_clone()))
                .collect();

            if include_tokens && !tokens.is_empty() {
                let mut token_shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
                for tok in &tokens {
                    token_shoulds.push((
                        Occur::Should,
                        Box::new(BoostQuery::new(
                            Box::new(TermQuery::new(
                                Term::from_field_text(fields.checkpoint_exact, tok),
                                IndexRecordOption::Basic,
                            )),
                            20.0,
                        )),
                    ));
                    token_shoulds.push((
                        Occur::Should,
                        Box::new(BoostQuery::new(
                            multi_field_session_term(fields, tok, false),
                            3.0,
                        )),
                    ));
                    if tok.chars().count() >= 5 {
                        token_shoulds.push((
                            Occur::Should,
                            Box::new(BoostQuery::new(
                                multi_field_session_term(fields, tok, true),
                                0.45,
                            )),
                        ));
                    }
                }
                if !token_shoulds.is_empty() {
                    clauses.push((Occur::Must, Box::new(BooleanQuery::new(token_shoulds))));
                }
            }

            if include_semantic && !semantic_terms.is_empty() {
                let token_set: HashSet<&str> = tokens.iter().map(String::as_str).collect();
                let mut sem_shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
                for (sem, w) in semantic_terms.iter().take(6) {
                    let folded = fold_text(sem);
                    if *w >= 0.40
                        && folded.chars().count() >= 3
                        && !token_set.contains(folded.as_str())
                    {
                        let boost = (*w as f32 * 0.30).clamp(0.08, 0.35);
                        sem_shoulds.push((
                            Occur::Should,
                            Box::new(BoostQuery::new(
                                multi_field_session_term(fields, &folded, false),
                                boost,
                            )),
                        ));
                    }
                }
                if !sem_shoulds.is_empty() {
                    let occ = if include_tokens && !tokens.is_empty() {
                        Occur::Should
                    } else {
                        Occur::Must
                    };
                    clauses.push((occ, Box::new(BooleanQuery::new(sem_shoulds))));
                }
            }

            if clauses.is_empty() {
                Box::new(AllQuery)
            } else {
                Box::new(BooleanQuery::new(clauses))
            }
        };

        let after_ts = match (
            req.after.as_deref().and_then(|s| parse_date_ts(s, false)),
            req.since,
        ) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let before_ts = req.before.as_deref().and_then(|s| parse_date_ts(s, true));
        let parent_filter = req
            .parent
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let search_fetch_limit =
            if req.working_only || req.since.is_some() || parent_filter.is_some() {
                limit.saturating_mul(25).clamp(200, 4_000)
            } else {
                limit.saturating_mul(6).max(48)
            };

        let primary_q = build_query(&base_filters, true, true);
        let mut top = searcher.search(
            primary_q.as_ref(),
            &TopDocs::with_limit(search_fetch_limit).order_by_score(),
        )?;
        let mut used_semantic_fallback = false;
        if top.is_empty() && !tokens.is_empty() && !semantic_terms.is_empty() {
            let fallback_q = build_query(&base_filters, false, true);
            top = searcher.search(
                fallback_q.as_ref(),
                &TopDocs::with_limit(search_fetch_limit).order_by_score(),
            )?;
            used_semantic_fallback = !top.is_empty();
        }
        if top.is_empty() {
            return Ok(SessionSearchOutcome {
                hits: Vec::new(),
                low_confidence: has_query,
                notice: if has_query {
                    Some("low confidence: no matching sessions found".to_owned())
                } else {
                    None
                },
            });
        }
        let max_raw = top.first().map(|(s, _)| *s as f64).unwrap_or(1.0).max(1e-6);
        let total_docs = (searcher.num_docs() as f64).max(1.0);
        let token_df = |tok: &str| -> u64 {
            let d_t = searcher
                .doc_freq(&Term::from_field_text(fields.title_text, tok))
                .unwrap_or(0);
            let d_b = searcher
                .doc_freq(&Term::from_field_text(fields.body_text, tok))
                .unwrap_or(0);
            let d_f = searcher
                .doc_freq(&Term::from_field_text(fields.files_text, tok))
                .unwrap_or(0);
            let d_a = searcher
                .doc_freq(&Term::from_field_text(fields.agent_ci, tok))
                .unwrap_or(0);
            d_t.max(d_b).max(d_f).max(d_a)
        };
        let token_idfs: Vec<f64> = tokens
            .iter()
            .map(|tok| {
                let df = token_df(tok);
                ((total_docs + 1.0) / (df as f64 + 1.0)).ln() + 1.0
            })
            .collect();
        let total_idf: f64 = token_idfs.iter().sum::<f64>().max(1e-6);

        let policy = self.exclusion_policy();
        let excluded_sids =
            collect_excluded_session_ids(&req.exclude_session_ids, req.exclude_session.as_deref());
        let mut source_exists_cache: HashMap<String, bool> = HashMap::new();
        let mut fusion_meta: HashMap<String, SessionFusionMeta> = HashMap::new();
        // (hit, matched_tokens, title_matched_tokens, idf_cov, raw_bm25, header_matched_tokens)
        let mut scored: Vec<(SessionHit, usize, usize, f64, f64, usize)> = Vec::new();
        for (raw, addr) in top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(payload) = doc.get_first(fields.payload).and_then(|v| v.as_str()) else {
                continue;
            };
            let Ok(rec) = serde_json::from_str::<SessionRecord>(payload) else {
                continue;
            };
            if is_whatsapp_session_record(&rec)
                || policy.matches_record(&rec)
                || session_id_is_excluded(&rec.id, &rec.session_id, &excluded_sids)
                || (req.top_level_only && rec.is_subagent)
                || !source_path_is_available(&rec.source_path, &mut source_exists_cache)
            {
                continue;
            }
            if let Some(ref wanted_kinds) = req.author_kind {
                if !wanted_kinds.is_empty() && !record_has_author_kind(&rec, wanted_kinds) {
                    continue;
                }
            }
            if after_ts.is_some_and(|a| rec.timestamp < a)
                || before_ts.is_some_and(|b| rec.timestamp > b)
            {
                continue;
            }
            if let Some(wanted_parent) = parent_filter {
                if !parent_id_matches(rec.parent_session_id.as_deref(), wanted_parent) {
                    continue;
                }
            }
            let title_folded = fold_text(&format!("{} {}", rec.title, rec.repo));
            let title_words: Vec<&str> = title_folded
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .collect();
            let hay_folded = fold_text(&format!(
                "{} {} {} {} {} {} {}",
                rec.agent,
                rec.repo,
                rec.title,
                rec.summary,
                rec.transcript,
                rec.checkpoint_id.as_deref().unwrap_or(""),
                rec.files_touched.join(" ")
            ));
            let hay_words: Vec<&str> = hay_folded
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .collect();
            let body_inv = searcher
                .segment_reader(addr.segment_ord)
                .inverted_index(fields.body_text)
                .ok();
            let mut header_matched_tokens = 0usize;
            let mut body_only_matched_tokens = 0usize;
            let mut title_matched_tokens = 0usize;
            let mut matched_idf = 0.0f64;
            for (idx, tok) in tokens.iter().enumerate() {
                let in_header = hay_words.iter().any(|w| {
                    *w == tok.as_str()
                        || (tok.len() >= 5 && w.starts_with(tok.as_str()))
                        || (w.len() >= 5 && tok.starts_with(*w))
                });
                if in_header {
                    header_matched_tokens += 1;
                    matched_idf += token_idfs[idx];
                    let in_title = title_words.iter().any(|w| {
                        *w == tok.as_str()
                            || (tok.len() >= 5 && w.starts_with(tok.as_str()))
                            || (w.len() >= 5 && tok.starts_with(*w))
                    });
                    if in_title {
                        title_matched_tokens += 1;
                    }
                } else if let Some(ref inv) = body_inv {
                    let term = Term::from_field_text(fields.body_text, tok);
                    if let Ok(Some(mut postings)) =
                        inv.read_postings(&term, IndexRecordOption::WithFreqs)
                    {
                        let first = postings.doc();
                        if first == addr.doc_id
                            || (first < addr.doc_id && postings.seek(addr.doc_id) == addr.doc_id)
                        {
                            body_only_matched_tokens += 1;
                            // Deep transcript-only mentions get discounted IDF credit compared to
                            // title/summary matches so incidental words in 250 KB conversations
                            // cannot outrank title anchors or clear low_confidence on unrelated queries.
                            let tf = postings.term_freq();
                            let weight = if tf >= 3 { 0.65 } else { 0.40 };
                            matched_idf += token_idfs[idx] * weight;
                        }
                    }
                }
            }
            let matched_tokens = header_matched_tokens + body_only_matched_tokens;
            let idf_cov = if tokens.is_empty() {
                1.0
            } else {
                (matched_idf / total_idf).clamp(0.0, 1.0)
            };
            let bm25 = if has_query {
                let rel = (raw as f64 / max_raw).clamp(0.0, 1.0);
                let abs = (raw as f64 / (raw as f64 + 8.0)).clamp(0.0, 1.0);
                0.55 * rel + 0.45 * abs
            } else {
                0.5
            };
            let entire_bonus = if rec.checkpoint_id.is_some() {
                0.06
            } else {
                0.0
            };
            let title_bonus = if title_matched_tokens >= 1 && has_query {
                0.12
            } else {
                0.0
            };
            let mut score = if !has_query {
                0.5
            } else if tokens.len() >= 2 {
                // Blend BM25 with IDF-weighted query-term coverage so matching only a single
                // common word while rarer terms are absent drops cleanly into low confidence.
                (0.42 * bm25 + 0.58 * idf_cov + entire_bonus + title_bonus).clamp(0.0, 1.0)
            } else {
                (0.75 * bm25 + 0.25 * idf_cov + entire_bonus + title_bonus).clamp(0.0, 1.0)
            };
            if tokens.len() >= 2
                && ((matched_tokens <= 1 && idf_cov < 0.62)
                    || (header_matched_tokens == 0 && idf_cov < 0.62))
            {
                score = (score * 0.68).min(0.49);
            }

            if !rec.native_session_ids.is_empty() || rec.originator.is_some() {
                fusion_meta.insert(
                    rec.id.clone(),
                    SessionFusionMeta {
                        native_session_ids: rec.native_session_ids.clone(),
                        originator: rec.originator.clone(),
                    },
                );
            }
            scored.push((
                SessionHit::from_record(rec, score),
                matched_tokens,
                title_matched_tokens,
                idf_cov,
                raw as f64,
                header_matched_tokens,
            ));
        }

        if has_query {
            scored.sort_by(|a, b| {
                b.0.score
                    .total_cmp(&a.0.score)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| b.5.cmp(&a.5))
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.0.timestamp.cmp(&a.0.timestamp))
            });
        } else {
            scored.sort_by_key(|b| std::cmp::Reverse(b.0.timestamp));
        }

        // Item 6 + Item 4 (0.4.8): Score cutoff + IDF-coverage + #1-vs-#2 separation margin
        // so clear separated hits (e.g. `0.40 vs 0.14` on a rare title anchor like "android")
        // are accepted with `low_confidence=false`, while generic single-word overlaps
        // (`"aprendizado de máquina"`, `0.44 vs 0.40`) remain `low_confidence=true`.
        let mut low_confidence = used_semantic_fallback;
        let mut notice = None;
        let filtered_hits: Vec<SessionHit> = if has_query && !scored.is_empty() {
            let top_score = scored[0].0.score;
            let top_matched = scored[0].1;
            let top_title_matched = scored[0].2;
            let top_idf_cov = scored[0].3;
            let top_raw = scored[0].4;
            let second_score = scored.get(1).map(|x| x.0.score).unwrap_or(0.0);
            let second_raw = scored.get(1).map(|x| x.4).unwrap_or(0.0);
            let multi_term = tokens.len() >= 2;
            let min_abs = 0.50;
            let min_rel = top_score * 0.65;

            let strong_separation = !used_semantic_fallback
                && top_matched >= 1
                && (top_title_matched >= 1 || top_idf_cov >= 0.48)
                && ((scored.len() == 1
                    && (!multi_term || top_title_matched >= 1 || top_matched >= 2))
                    || (scored.len() >= 2
                        && top_score - second_score >= 0.15
                        && top_score >= second_score * 1.50)
                    || (second_raw > 0.0
                        && top_raw >= second_raw * 1.85
                        && top_title_matched >= 1
                        && top_idf_cov >= 0.30));

            let strong: Vec<SessionHit> = scored
                .iter()
                .filter(|(hit, matched, tmatched, idf_cov, _raw, hmatched)| {
                    if hit.score < min_abs || hit.score < min_rel {
                        return false;
                    }
                    if multi_term && top_matched >= 2 && *matched < 2 && hit.score < 0.72 {
                        return false;
                    }
                    if multi_term && *matched < 2 && *idf_cov < 0.62 {
                        return false;
                    }
                    if multi_term && *hmatched == 0 && *idf_cov < 0.65 {
                        return false;
                    }
                    if multi_term && *tmatched == 0 && *hmatched < 2 && *idf_cov < 0.65 {
                        return false;
                    }
                    if tokens.len() >= 3 && *matched <= 1 && hit.score < 0.75 {
                        return false;
                    }
                    true
                })
                .map(|(h, _, _, _, _, _)| h.clone())
                .collect();

            if !strong.is_empty() {
                strong
            } else if strong_separation {
                // Top-1 clearly dominates the runner-up on a specific title/rare-term anchor:
                // return the dominant match(es) confidently without flagging low_confidence!
                scored
                    .into_iter()
                    .filter(|(h, matched, _, _, _, _)| *matched >= 1 && h.score >= top_score * 0.65)
                    .take(limit)
                    .map(|(h, _, _, _, _, _)| h)
                    .collect()
            } else {
                low_confidence = true;
                notice = Some(
                    "low confidence: no strong session match; showing best candidates".to_owned(),
                );
                scored
                    .into_iter()
                    .filter(|(_, matched, _, _, raw, _)| *matched > 0 || *raw >= 4.0)
                    .take(3)
                    .map(|(h, _, _, _, _, _)| h)
                    .collect()
            }
        } else {
            scored.into_iter().map(|(h, _, _, _, _, _)| h).collect()
        };

        let filtered_hits = dedupe_hits_by_id(filtered_hits);
        let mut deduped = if req.agent.as_deref().map(str::trim).unwrap_or("").is_empty() {
            dedupe_t3_and_provider_sessions(filtered_hits, &fusion_meta)
        } else {
            let mut list = filtered_hits;
            if let Some(af) = req
                .agent
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                propagate_t3_state_to_filtered(&searcher, fields, &mut list, &fusion_meta, af);
            }
            list
        };
        if req.working_only {
            deduped.retain(|h| h.working);
        }
        let outdated = !guard.meta.fingerprints.is_empty()
            && guard.meta.redaction_rule_version != crate::ops_memory::REDACTION_RULE_VERSION;
        drop(guard);

        // Apply non-saturating hyperbolic freshness AFTER low_confidence gating so recent
        // sessions rise above older equal matches without ever masking weak unrelated queries.
        if has_query && !deduped.is_empty() {
            let now_secs = crate::freshness::now_unix_secs();
            for hit in &mut deduped {
                let mut s = crate::freshness::blend_freshness(
                    hit.score,
                    hit.timestamp,
                    now_secs,
                    crate::freshness::SESSION_HALF_LIFE_DAYS,
                    crate::freshness::SESSION_FRESHNESS_WEIGHT,
                );
                if hit.working {
                    s = (s + 0.02).min(1.0);
                }
                hit.score = s.clamp(0.0, 1.0);
            }
            deduped.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| b.timestamp.cmp(&a.timestamp))
                    .then_with(|| a.session_id.cmp(&b.session_id))
            });
        }

        deduped.truncate(limit);
        sanitize_hits_during_upgrade(outdated, &mut deduped);

        Ok(SessionSearchOutcome {
            hits: deduped,
            low_confidence,
            notice,
        })
    }

    /// List sessions ordered by most recent timestamp (for sidebar UIs like Aginus),
    /// with optional `--recent <days>`, `--since`, `--repo`, `--agent`, `--working`, `--parent`,
    /// `include_archived`, and `--offset` pagination.
    pub fn list_recent(&self, req: &SessionListRequest) -> Result<Vec<SessionHit>> {
        Ok(self.list_recent_page(req)?.sessions)
    }

    /// Paginated session listing supporting `offset` and returning `total`, `has_more`, and
    /// `next_offset` so callers can page past the per-call limit of 500 (Item 7e).
    pub fn list_recent_page(&self, req: &SessionListRequest) -> Result<SessionListPage> {
        let limit = req.limit.clamp(1, 500);
        let offset = req.offset;
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
        if guard.meta.source_counts.values().sum::<usize>() == 0 {
            return Ok(SessionListPage {
                sessions: Vec::new(),
                total: 0,
                offset,
                has_more: false,
                next_offset: None,
            });
        }

        let fields = guard.fields;
        let searcher = guard.reader.searcher();
        let mut musts: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        if let Some(repo) = req.repo.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.repo_ci, &repo.to_lowercase()),
                    IndexRecordOption::Basic,
                )),
            ));
        }
        let agent_filter = req
            .agent
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(agent) = agent_filter {
            musts.push((
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(fields.agent_ci, &agent.to_lowercase()),
                    IndexRecordOption::Basic,
                )),
            ));
        }

        let q: Box<dyn Query> = if musts.is_empty() {
            Box::new(AllQuery)
        } else {
            Box::new(BooleanQuery::new(musts))
        };

        let total_indexed: usize = guard.meta.source_counts.values().sum();
        let parent_filter = req
            .parent
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let fetch_limit = total_indexed
            .max(offset.saturating_add(limit).saturating_mul(2))
            .clamp(200, 50_000);
        let top = searcher.search(
            q.as_ref(),
            &TopDocs::with_limit(fetch_limit)
                .order_by_fast_field::<i64>("timestamp", tantivy::Order::Desc),
        )?;
        let recent_min_ts = req
            .recent_days
            .map(|days| chrono::Utc::now().timestamp() - (days as i64).saturating_mul(86_400));
        let min_ts = match (recent_min_ts, req.since) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let policy = self.exclusion_policy();
        let excluded_sids =
            collect_excluded_session_ids(&req.exclude_session_ids, req.exclude_session.as_deref());
        let mut source_exists_cache: HashMap<String, bool> = HashMap::new();
        let mut fusion_meta: HashMap<String, SessionFusionMeta> = HashMap::new();
        let mut out = Vec::with_capacity(top.len().min(2048));
        for (_ts_val, addr) in top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(payload) = doc.get_first(fields.payload).and_then(|v| v.as_str()) else {
                continue;
            };
            let Ok(rec) = serde_json::from_str::<SessionRecord>(payload) else {
                continue;
            };
            if is_whatsapp_session_record(&rec)
                || policy.matches_record(&rec)
                || session_id_is_excluded(&rec.id, &rec.session_id, &excluded_sids)
                || (req.top_level_only && rec.is_subagent)
                || !source_path_is_available(&rec.source_path, &mut source_exists_cache)
            {
                continue;
            }
            if min_ts.is_some_and(|cut| rec.timestamp < cut) {
                // `top` is ordered descending by `timestamp`, so once we pass `min_ts` no older
                // record can match!
                break;
            }
            if !req.include_archived && rec.archived {
                continue;
            }
            if let Some(wanted_parent) = parent_filter {
                if !parent_id_matches(rec.parent_session_id.as_deref(), wanted_parent) {
                    continue;
                }
            }
            if !rec.native_session_ids.is_empty() || rec.originator.is_some() {
                fusion_meta.insert(
                    rec.id.clone(),
                    SessionFusionMeta {
                        native_session_ids: rec.native_session_ids.clone(),
                        originator: rec.originator.clone(),
                    },
                );
            }
            out.push(SessionHit::from_record(rec, 1.0));
        }
        let mut out = dedupe_hits_by_id(out);
        let mut final_list = if agent_filter.is_none() {
            dedupe_t3_and_provider_sessions(out, &fusion_meta)
        } else {
            if let Some(af) = agent_filter {
                propagate_t3_state_to_filtered(&searcher, fields, &mut out, &fusion_meta, af);
            }
            out
        };
        if req.working_only {
            final_list.retain(|h| h.working);
        }
        let outdated = !guard.meta.fingerprints.is_empty()
            && guard.meta.redaction_rule_version != crate::ops_memory::REDACTION_RULE_VERSION;
        drop(guard);
        final_list.sort_by_key(|b| std::cmp::Reverse(b.timestamp));
        let total = final_list.len();
        let mut page: Vec<SessionHit> = final_list.into_iter().skip(offset).take(limit).collect();
        let has_more = offset.saturating_add(page.len()) < total;
        let next_offset = has_more.then_some(offset.saturating_add(page.len()));
        sanitize_hits_during_upgrade(outdated, &mut page);
        Ok(SessionListPage {
            sessions: page,
            total,
            offset,
            has_more,
            next_offset,
        })
    }

    /// Read a single session and its normalized, paginated, secret-redacted turns (`sessions show`).
    /// Accepts either the full record `id` (e.g. `codex::abc`, `t3::xyz`) or raw `session_id`.
    pub fn show(&self, req: &SessionShowRequest) -> Result<Option<SessionShowResponse>> {
        let started = Instant::now();
        let wanted = req.id.trim();
        if wanted.is_empty() {
            return Ok(None);
        }
        let (rec_opt, outdated) = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
            let fields = guard.fields;
            let searcher = guard.reader.searcher();
            let outdated = !guard.meta.fingerprints.is_empty()
                && guard.meta.redaction_rule_version != crate::ops_memory::REDACTION_RULE_VERSION;

            // Fast path: exact match on Tantivy `id` field (prefer richest live copy if legacy
            // duplicates ever existed across multiple source roots)
            let exact_q = TermQuery::new(
                Term::from_field_text(fields.id, wanted),
                IndexRecordOption::Basic,
            );
            let mut found: Option<SessionRecord> = None;
            if let Ok(top) = searcher.search(&exact_q, &TopDocs::with_limit(8).order_by_score()) {
                let mut exists_cache = HashMap::new();
                for (_, addr) in top {
                    if let Ok(doc) = searcher.doc::<TantivyDocument>(addr) {
                        if let Some(payload) =
                            doc.get_first(fields.payload).and_then(|v| v.as_str())
                        {
                            if let Ok(rec) = serde_json::from_str::<SessionRecord>(payload) {
                                let live =
                                    source_path_is_available(&rec.source_path, &mut exists_cache);
                                let better = match &found {
                                    None => true,
                                    Some(cur) => {
                                        let cur_live = source_path_is_available(
                                            &cur.source_path,
                                            &mut exists_cache,
                                        );
                                        (live, rec.turn_count, rec.timestamp, rec.transcript.len())
                                            > (
                                                cur_live,
                                                cur.turn_count,
                                                cur.timestamp,
                                                cur.transcript.len(),
                                            )
                                    }
                                };
                                if better {
                                    found = Some(rec);
                                }
                            }
                        }
                    }
                }
            }

            // Fallback: scan for matching raw `session_id` (newest match wins)
            if found.is_none() {
                let total = guard
                    .meta
                    .source_counts
                    .values()
                    .sum::<usize>()
                    .clamp(200, 20_000);
                if let Ok(top) = searcher.search(
                    &AllQuery,
                    &TopDocs::with_limit(total)
                        .order_by_fast_field::<i64>("timestamp", tantivy::Order::Desc),
                ) {
                    for (_, addr) in top {
                        let Ok(doc) = searcher.doc::<TantivyDocument>(addr) else {
                            continue;
                        };
                        let Some(payload) = doc.get_first(fields.payload).and_then(|v| v.as_str())
                        else {
                            continue;
                        };
                        if !payload.contains(wanted) {
                            continue;
                        }
                        if let Ok(rec) = serde_json::from_str::<SessionRecord>(payload) {
                            if rec.id == wanted || rec.session_id == wanted {
                                found = Some(rec);
                                break;
                            }
                        }
                    }
                }
            }
            (found, outdated)
        };

        let policy = self.exclusion_policy();
        let Some(rec) = rec_opt else {
            return Ok(None);
        };
        if is_whatsapp_session_record(&rec) || policy.matches_record(&rec) {
            return Ok(None);
        }

        let loaded = turns::load_session_turns(
            &rec,
            req.after_turn,
            req.tail,
            req.author_kind.as_deref(),
            req.limit,
            req.max_chars,
        );
        let returned_turns = loaded.turns.len();
        let mut hit = SessionHit::from_record(rec, 1.0);
        hit.turn_count = loaded.total_turns;
        let mut hit_slice = [hit];
        sanitize_hits_during_upgrade(outdated, &mut hit_slice);
        let [session] = hit_slice;

        Ok(Some(SessionShowResponse {
            session,
            turns: loaded.turns,
            total_turns: loaded.total_turns,
            matched_turns: loaded.matched_turns,
            returned_turns,
            has_more: loaded.has_more,
            next_after_turn: loaded.next_after_turn,
            truncated: loaded.truncated,
            effective_max_chars: loaded.effective_max_chars,
            stop_reason: loaded.stop_reason,
            trust_level: default_session_hit_trust(),
            took_ms: started.elapsed().as_secs_f64() * 1000.0,
        }))
    }
}

fn collect_excluded_session_ids(many: &[String], single: Option<&str>) -> HashSet<String> {
    let mut set = HashSet::new();
    for s in many {
        let t = s.trim();
        if !t.is_empty() {
            set.insert(t.to_owned());
            set.insert(strip_id_prefix(t).to_owned());
        }
    }
    if let Some(s) = single.map(str::trim).filter(|s| !s.is_empty()) {
        set.insert(s.to_owned());
        set.insert(strip_id_prefix(s).to_owned());
    }
    set
}

fn session_id_is_excluded(id: &str, session_id: &str, excluded: &HashSet<String>) -> bool {
    if excluded.is_empty() {
        return false;
    }
    excluded.contains(id) || excluded.contains(session_id) || excluded.contains(strip_id_prefix(id))
}

fn record_has_author_kind(rec: &SessionRecord, wanted: &[String]) -> bool {
    for line in rec.transcript.lines() {
        let trimmed = line.trim();
        let kind = if let Some(rest) = trimmed.strip_prefix("U: ") {
            classify_author_kind("user", rest)
        } else if trimmed.starts_with("A: ") {
            "assistant"
        } else {
            continue;
        };
        if wanted.iter().any(|w| w.eq_ignore_ascii_case(kind)) {
            return true;
        }
    }
    rec.last_turn_role
        .as_deref()
        .is_some_and(|r| wanted.iter().any(|w| w.eq_ignore_ascii_case(r)))
}

fn strip_id_prefix(s: &str) -> &str {
    s.rsplit_once("::").map(|(_, tail)| tail).unwrap_or(s)
}

fn parent_id_matches(parent_opt: Option<&str>, wanted: &str) -> bool {
    let Some(parent) = parent_opt.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    parent == wanted || strip_id_prefix(parent) == strip_id_prefix(wanted)
}

/// Re-parse small JSONL/Markdown hits directly from disk during the brief window after an
/// upgrade (`outdated == true`) within an 80 ms budget so stale pre-upgrade half-redacted
/// titles/summaries never leak on the very first call. Any hit that cannot be re-read within
/// the budget hides its unverified stale title/summary until the background refresh finishes.
fn sanitize_hits_during_upgrade(outdated: bool, hits: &mut [SessionHit]) {
    if !outdated {
        mask_secrets(hits);
        return;
    }
    let budget = Duration::from_millis(80);
    let started = Instant::now();
    let known: HashMap<String, String> = HashMap::new();
    for hit in hits.iter_mut() {
        let mut refreshed = false;
        if started.elapsed() < budget {
            if let Some(fresh) = reparse_single_session_file_for_upgrade(hit, &known) {
                hit.title = fresh.title;
                hit.summary = fresh.summary;
                refreshed = true;
            }
        }
        if !refreshed {
            hit.title = "[refreshing session...]".to_owned();
            hit.summary.clear();
        }
    }
    mask_secrets(hits);
}

fn reparse_single_session_file_for_upgrade(
    hit: &SessionHit,
    known: &HashMap<String, String>,
) -> Option<SessionRecord> {
    let path = Path::new(&hit.source_path);
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 512 * 1024 {
        return None;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(ext.as_str(), "sqlite" | "sqlite3" | "db") {
        return None;
    }
    let agent_l = hit.agent.to_ascii_lowercase();
    if agent_l == "claude" {
        return parsers::parse_claude_jsonl(path, known).ok().flatten();
    }
    if agent_l == "codex" {
        return parsers::parse_codex_jsonl_with_archived(path, known, hit.archived)
            .ok()
            .flatten();
    }
    if agent_l == "droid" {
        return parsers::parse_droid_jsonl(path, known).ok().flatten();
    }
    if agent_l == "pi" {
        return parsers::parse_pi_jsonl(path, known).ok().flatten();
    }
    if ext == "md" {
        return parsers::parse_openclaw_markdown(path, &hit.agent)
            .ok()
            .flatten();
    }
    if ext == "jsonl" {
        return parsers::parse_openclaw_legacy_jsonl(path, &hit.agent, None, known)
            .ok()
            .flatten();
    }
    None
}

/// Sessions are masked when they are read. Those read before a rule existed are masked here.
fn mask_secrets(hits: &mut [SessionHit]) {
    for hit in hits.iter_mut() {
        hit.title = crate::ops_memory::redact_secrets(&hit.title).0;
        hit.summary = crate::ops_memory::redact_secrets(&hit.summary).0;
        if let Some(ref mut branch) = hit.branch {
            *branch = crate::ops_memory::redact_secrets(branch).0;
        }
        if let Some(ref mut cwd) = hit.cwd {
            *cwd = crate::ops_memory::redact_secrets(cwd).0;
        }
        if let Some(ref mut wt) = hit.worktree_path {
            *wt = crate::ops_memory::redact_secrets(wt).0;
        }
        if let Some(ref mut model) = hit.model {
            *model = crate::ops_memory::redact_secrets(model).0;
        }
        hit.files_touched
            .retain(|p| !p.contains("://") && !p.contains('@'));
        for fp in &mut hit.files_touched {
            *fp = crate::ops_memory::redact_secrets(fp).0;
        }
    }
}

fn is_whatsapp_session_record(rec: &SessionRecord) -> bool {
    let agent_l = rec.agent.to_ascii_lowercase();
    if agent_l.starts_with("hermes/whatsapp") || agent_l.starts_with("openclaw/wa_") {
        return true;
    }
    let src_l = rec.source_path.to_ascii_lowercase();
    if src_l.contains("/agents/wa_") || src_l.contains("\\agents\\wa_") {
        return true;
    }
    rec.title.to_ascii_lowercase().contains(":whatsapp:")
}

fn t3_underlying_agent(agent: &str) -> Option<&'static str> {
    let lower = agent.to_ascii_lowercase();
    if !lower.starts_with("t3/") {
        return None;
    }
    let prov = lower.trim_start_matches("t3/");
    if prov.contains("claude") {
        Some("claude")
    } else if prov.contains("codex") {
        Some("codex")
    } else if prov.contains("antigravity") {
        Some("antigravity")
    } else {
        None
    }
}

fn base_provider_agent(agent: &str) -> &str {
    agent.split('/').next().unwrap_or(agent)
}

#[derive(Debug, Clone, Default)]
struct SessionFusionMeta {
    native_session_ids: Vec<String>,
    originator: Option<String>,
}

fn is_t3_originator(orig: Option<&str>) -> bool {
    let Some(raw) = orig else {
        return false;
    };
    let l = raw.trim().to_ascii_lowercase();
    l.contains("t3-code") || l.contains("t3 code") || l == "t3code" || l == "t3"
}

/// Deduplicate `SessionHit`s by exact `id`, keeping the most complete entry (highest `turn_count`,
/// then newest `timestamp`, then longest `summary`) while preserving relative list order.
fn dedupe_hits_by_id(hits: Vec<SessionHit>) -> Vec<SessionHit> {
    let mut best_pos: HashMap<String, usize> = HashMap::with_capacity(hits.len());
    let mut out: Vec<SessionHit> = Vec::with_capacity(hits.len());
    for hit in hits {
        if let Some(&pos) = best_pos.get(&hit.id) {
            let cur = &out[pos];
            if (hit.turn_count, hit.timestamp, hit.summary.len())
                > (cur.turn_count, cur.timestamp, cur.summary.len())
            {
                out[pos] = hit;
            }
        } else {
            best_pos.insert(hit.id.clone(), out.len());
            out.push(hit);
        }
    }
    out
}

/// Merge duplicate T3 Code + underlying provider sessions using exact native ID linkage
/// (`orchestration_v2_projection_provider_threads.payload_json $.nativeThreadRef.nativeId`),
/// falling back to repo/time proximity ONLY when the T3 thread has no native IDs AND the provider
/// session explicitly declares T3 origin (`entrypoint: "t3-code"` / `originator: "T3 Code"`).
/// Independent CLI sessions are NEVER fused.
fn dedupe_t3_and_provider_sessions(
    hits: Vec<SessionHit>,
    fusion_meta: &HashMap<String, SessionFusionMeta>,
) -> Vec<SessionHit> {
    let mut t3_indices: Vec<usize> = Vec::new();
    let mut native_id_to_t3: HashMap<(String, String), usize> = HashMap::new();
    let mut merged = hits;
    for (idx, h) in merged.iter().enumerate() {
        if let Some(under) = t3_underlying_agent(&h.agent) {
            t3_indices.push(idx);
            if let Some(meta) = fusion_meta.get(&h.id) {
                for nid in &meta.native_session_ids {
                    let key = (under.to_owned(), nid.to_ascii_lowercase());
                    native_id_to_t3.entry(key).or_insert(idx);
                }
            }
        }
    }
    if t3_indices.is_empty() {
        return merged;
    }

    // Pass 1: resolve all exact `nativeId` matches (100% unambiguous) and collect candidate
    // keyless T3 matches (ONLY when native session explicitly declares T3 origin AND there is
    // a single unique keyless T3 thread in the 10-minute window!).
    let mut exact_pairs: Vec<(usize, usize)> = Vec::new();
    let mut keyless_pairs: Vec<(usize, usize)> = Vec::new();
    let mut keyless_t3_use_count: HashMap<usize, usize> = HashMap::new();

    for ci in 0..merged.len() {
        if t3_underlying_agent(&merged[ci].agent).is_some() {
            continue;
        }
        let c_base = base_provider_agent(&merged[ci].agent).to_ascii_lowercase();
        if !matches!(c_base.as_str(), "claude" | "codex" | "antigravity") {
            continue;
        }
        if let Some(&ti) =
            native_id_to_t3.get(&(c_base.clone(), merged[ci].session_id.to_ascii_lowercase()))
        {
            exact_pairs.push((ci, ti));
            continue;
        }
        let c_orig = fusion_meta
            .get(&merged[ci].id)
            .and_then(|m| m.originator.as_deref());
        if !is_t3_originator(c_orig) {
            continue;
        }
        let mut unique_cand: Option<usize> = None;
        let mut ambig = false;
        for &ti in &t3_indices {
            if t3_underlying_agent(&merged[ti].agent) != Some(c_base.as_str()) {
                continue;
            }
            let t3_has_nids = fusion_meta
                .get(&merged[ti].id)
                .is_some_and(|m| !m.native_session_ids.is_empty());
            if t3_has_nids {
                continue;
            }
            if merged[ti].is_subagent != merged[ci].is_subagent {
                continue;
            }
            if !merged[ti].repo.eq_ignore_ascii_case(&merged[ci].repo) {
                continue;
            }
            let diff = (merged[ti].timestamp - merged[ci].timestamp).abs();
            if diff <= 600 {
                if unique_cand.is_some() {
                    ambig = true;
                    break;
                }
                unique_cand = Some(ti);
            }
        }
        if !ambig {
            if let Some(ti) = unique_cand {
                *keyless_t3_use_count.entry(ti).or_insert(0) += 1;
                keyless_pairs.push((ci, ti));
            }
        }
    }

    let mut dropped: HashSet<usize> = HashSet::new();
    let fuse_pairs = exact_pairs.into_iter().chain(
        keyless_pairs
            .into_iter()
            .filter(|(_, ti)| keyless_t3_use_count.get(ti).copied() == Some(1)),
    );
    for (ci, ti) in fuse_pairs {
        let child = merged[ci].clone();
        let parent = &mut merged[ti];
        parent.working = parent.working || child.working;
        parent.archived = parent.archived && child.archived;
        if parent.cwd.is_none() {
            parent.cwd = child.cwd;
        }
        if parent.worktree_path.is_none() {
            parent.worktree_path = child.worktree_path;
        }
        if parent.branch.is_none() {
            parent.branch = child.branch;
        }
        if parent.model.is_none() {
            parent.model = child.model;
        }
        if parent.effort.is_none() {
            parent.effort = child.effort;
        }
        if parent.tokens.is_none() {
            parent.tokens = child.tokens;
        }
        if parent.status.is_none()
            || (child.working && parent.status.as_deref() == Some("completed"))
        {
            parent.status = child.status;
        }
        if child.timestamp > parent.timestamp {
            parent.timestamp = child.timestamp;
            parent.timestamp_iso = child.timestamp_iso;
        }
        parent.turn_count = parent.turn_count.max(child.turn_count);
        parent.score = parent.score.max(child.score);
        if !parent.linked_session_ids.contains(&child.session_id) {
            parent.linked_session_ids.push(child.session_id);
        }
        for f in child.files_touched {
            if parent.files_touched.len() < 40 && !parent.files_touched.contains(&f) {
                parent.files_touched.push(f);
            }
        }
        dropped.insert(ci);
    }

    if dropped.is_empty() {
        return merged;
    }
    merged
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| !dropped.contains(idx))
        .map(|(_, h)| h)
        .collect()
}

/// When filtering by an underlying CLI agent (`--agent claude` / `--agent codex`), look up
/// matching T3 parent threads by exact `native_session_ids` (or explicit T3 originator fallback)
/// so `working=true` and `parent_session_id` propagate accurately without touching CLI sessions.
fn propagate_t3_state_to_filtered(
    searcher: &tantivy::Searcher,
    fields: SessionFields,
    hits: &mut [SessionHit],
    fusion_meta: &HashMap<String, SessionFusionMeta>,
    agent_filter: &str,
) {
    let norm = agent_filter.to_ascii_lowercase();
    if !matches!(norm.as_str(), "claude" | "codex" | "antigravity") || hits.is_empty() {
        return;
    }
    let t3_q = TermQuery::new(
        Term::from_field_text(fields.agent_ci, "t3"),
        IndexRecordOption::Basic,
    );
    let Ok(top) = searcher.search(
        &t3_q,
        &TopDocs::with_limit(2_000).order_by_fast_field::<i64>("timestamp", tantivy::Order::Desc),
    ) else {
        return;
    };
    let mut t3_recs: Vec<SessionRecord> = Vec::new();
    let mut native_id_to_t3: HashMap<String, usize> = HashMap::new();
    for (_ts, addr) in top {
        if let Ok(doc) = searcher.doc::<TantivyDocument>(addr) {
            if let Some(payload) = doc.get_first(fields.payload).and_then(|v| v.as_str()) {
                if let Ok(rec) = serde_json::from_str::<SessionRecord>(payload) {
                    if t3_underlying_agent(&rec.agent) == Some(norm.as_str()) {
                        let idx = t3_recs.len();
                        for nid in &rec.native_session_ids {
                            native_id_to_t3
                                .entry(nid.to_ascii_lowercase())
                                .or_insert(idx);
                        }
                        t3_recs.push(rec);
                    }
                }
            }
        }
    }
    if t3_recs.is_empty() {
        return;
    }
    for hit in hits.iter_mut() {
        if hit.agent.to_ascii_lowercase().starts_with("t3/") {
            continue;
        }
        // 1. Exact nativeId lookup
        let matched = native_id_to_t3
            .get(&hit.session_id.to_ascii_lowercase())
            .map(|&idx| &t3_recs[idx])
            .or_else(|| {
                // 2. Fallback ONLY if native file explicitly declares T3 origin, T3 thread has no
                //    recorded `native_session_ids`, AND there is a SINGLE unique candidate T3
                //    thread in the 10-minute window (never cross-link parallel keyless threads).
                let orig = fusion_meta
                    .get(&hit.id)
                    .and_then(|m| m.originator.as_deref());
                if !is_t3_originator(orig) {
                    return None;
                }
                let mut unique_cand: Option<&SessionRecord> = None;
                for t3 in &t3_recs {
                    if !t3.native_session_ids.is_empty()
                        || t3.id == hit.id
                        || t3.session_id == hit.session_id
                        || t3.is_subagent != hit.is_subagent
                        || !t3.repo.eq_ignore_ascii_case(&hit.repo)
                    {
                        continue;
                    }
                    let diff = (t3.timestamp - hit.timestamp).abs();
                    if diff <= 600 {
                        if unique_cand.is_some() {
                            return None;
                        }
                        unique_cand = Some(t3);
                    }
                }
                unique_cand
            });
        if let Some(t3) = matched {
            hit.working = hit.working || t3.working;
            if hit.parent_session_id.is_none() {
                hit.parent_session_id = Some(t3.session_id.clone());
            }
        }
    }
}

/// Fast per-call cached check whether a session's backing file/DB/repo path currently exists on disk.
fn source_path_is_available(source_path: &str, cache: &mut HashMap<String, bool>) -> bool {
    let base = source_path.split('#').next().unwrap_or("").trim();
    let p = Path::new(base);
    if base.is_empty() || !p.is_absolute() {
        return true;
    }
    if let Some(&exists) = cache.get(base) {
        return exists;
    }
    let exists = p.exists();
    cache.insert(base.to_owned(), exists);
    exists
}

/// True when `path` lives under an external volume mount (`/Volumes/<vol>`, `/mnt/<vol>`,
/// `/media/<user>/<vol>`) whose mount point itself is currently absent (unmounted external disk).
fn is_under_unmounted_volume(path: &Path) -> bool {
    let comps: Vec<String> = path
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    // macOS `/Volumes/<vol>/...` -> components: ["/", "Volumes", "<vol>", ...]
    if comps.len() >= 3 && comps[1] == "Volumes" {
        let mount = PathBuf::from("/").join(&comps[1]).join(&comps[2]);
        return !mount.is_dir();
    }
    // Linux `/mnt/<vol>/...`
    if comps.len() >= 3 && comps[1] == "mnt" {
        let mount = PathBuf::from("/").join(&comps[1]).join(&comps[2]);
        return !mount.is_dir();
    }
    // Linux `/media/<user>/<vol>/...`
    if comps.len() >= 4 && comps[1] == "media" {
        let mount = PathBuf::from("/")
            .join(&comps[1])
            .join(&comps[2])
            .join(&comps[3]);
        return !mount.is_dir();
    }
    false
}

/// Decide whether a `prev_fp` key that was NOT discovered in the current `index_all_in_home` scan
/// should be permanently purged from the index (deleted file/DB) vs kept & hidden (whole folder
/// or external volume unmounted).
fn should_purge_missing_source_key(key: &str, cfg: &SessionDiscoverConfig, home: &Path) -> bool {
    let Some((tag, raw_path)) = key.split_once("::") else {
        return false;
    };
    if !cfg.allows(tag) {
        return false;
    }
    let fs_path = Path::new(raw_path);
    // If the file still exists on disk (e.g. now skipped as legacy WhatsApp or below min size),
    // purge its stale index entry.
    if fs_path.exists() {
        return true;
    }
    // Never permanently purge sessions stored on an unmounted external drive.
    if is_under_unmounted_volume(fs_path) {
        return false;
    }
    // Check if the missing path belonged to a configured external `vault_roots` / `project_roots`
    // directory whose entire root folder is currently missing -> hide only, do NOT purge!
    for root in cfg.vault_roots.iter().chain(cfg.project_roots.iter()) {
        if fs_path.starts_with(root) {
            return root.is_dir();
        }
        // Also handle canonicalized `/private/var/...` vs `/var/...` on macOS
        if let Some(root_str) = root.to_str() {
            let alt = if let Some(s) = root_str.strip_prefix("/private") {
                PathBuf::from(s)
            } else {
                PathBuf::from(format!("/private{root_str}"))
            };
            if fs_path.starts_with(&alt) {
                return root.is_dir() || alt.is_dir();
            }
        }
    }
    // If the immediate parent directory still exists, the specific file/DB was deleted -> purge.
    if fs_path.parent().is_some_and(Path::is_dir) {
        return true;
    }
    // Otherwise check whether the top-level store root for this runtime still exists:
    // if the store root exists (e.g. `~/.claude/projects`), only a subfolder/file was removed -> purge;
    // if the entire store root vanished (e.g. unmounted external/synced folder), keep & hide.
    let store_roots: Vec<PathBuf> = match tag {
        "hermes" => vec![home.join(".hermes")],
        "t3" => vec![home.join(".t3/userdata"), home.join(".t3")],
        "aginus" => vec![home.join("Aginus"), home.join(".agnus/bots")],
        "claude" => vec![
            home.join(".claude/projects"),
            home.join("Library/Application Support/Claude/claude-code-sessions"),
            home.join("Library/Application Support/Claude/local-agent-mode-sessions"),
        ],
        "codex" => vec![
            home.join(".codex/sessions"),
            home.join(".codex/archived_sessions"),
        ],
        "droid" => vec![home.join(".factory/sessions")],
        "pi" => vec![home.join(".pi/agent/sessions")],
        "openclaw" => vec![home.join(".openclaw/agents")],
        "antigravity" => vec![home.join(".gemini/antigravity/brain")],
        "antigravity_db" => vec![
            home.join(".gemini/antigravity"),
            home.join(".gemini/antigravity-cli"),
            home.join(".gemini/antigravity-ide"),
        ],
        _ => Vec::new(),
    };
    for sr in &store_roots {
        if fs_path.starts_with(sr) {
            return sr.is_dir();
        }
    }
    // Unknown root: only purge if an ancestor directory right above parent exists (`home` itself).
    fs_path.starts_with(home) && home.is_dir()
}

fn is_private_openclaw_source_key(key: &str) -> bool {
    if !key.starts_with("openclaw::") {
        return false;
    }
    let lower = key.to_ascii_lowercase();
    lower.contains("/agents/wa_") || lower.contains("\\agents\\wa_")
}

fn create_fresh_index(index_dir: &Path) -> Result<(Index, SessionFields)> {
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

fn session_to_doc(rec: &SessionRecord, source_key: &str, f: SessionFields) -> TantivyDocument {
    let mut doc = TantivyDocument::new();
    doc.add_text(f.id, &rec.id);
    doc.add_text(f.source_key, source_key);
    // Index full agent (`hermes/apollo`), base (`hermes`), and profile (`apollo`) in `agent_ci`
    // so both `--agent openclaw` and queries like "OpenClaw" or "apollo" match directly!
    let lower_agent = rec.agent.to_lowercase();
    doc.add_text(f.agent_ci, &lower_agent);
    if let Some((base, sub)) = lower_agent.split_once('/') {
        doc.add_text(f.agent_ci, base);
        if !sub.is_empty() {
            doc.add_text(f.agent_ci, sub);
        }
    }
    doc.add_text(f.repo_ci, rec.repo.to_lowercase());
    doc.add_i64(f.timestamp, rec.timestamp);
    if let Some(cp) = &rec.checkpoint_id {
        doc.add_text(f.checkpoint_exact, cp.to_lowercase());
    }
    doc.add_text(f.title_text, &rec.title);
    doc.add_text(f.body_text, &rec.transcript);
    if !rec.files_touched.is_empty() {
        doc.add_text(f.files_text, rec.files_touched.join(" "));
    }

    // Store compact record (without duplicating giant transcript in stored summary payload)
    let mut compact = rec.clone();
    compact.transcript = compact.summary.clone();
    if let Ok(json) = serde_json::to_string(&compact) {
        doc.add_text(f.payload, json);
    }
    doc
}

fn multi_field_session_term(f: SessionFields, folded: &str, fuzzy: bool) -> Box<dyn Query> {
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
        Box::new(BoostQuery::new(
            Box::new(TermQuery::new(
                Term::from_field_text(f.agent_ci, folded),
                IndexRecordOption::Basic,
            )),
            14.0,
        )),
        make(f.title_text, 8.0),
        make(f.files_text, 6.0),
        make(f.body_text, 3.0),
    ]))
}

fn collect_known_repos(project_roots: &[PathBuf]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for root in project_roots {
        if let Some(name) = root.file_name().and_then(|s| s.to_str()) {
            map.insert(name.to_lowercase(), name.to_owned());
        }
        if let Ok(entries) = fs::read_dir(root) {
            for e in entries.flatten() {
                if e.path().is_dir() {
                    if let Some(name) = e.file_name().to_str() {
                        if !name.starts_with('.') {
                            map.insert(name.to_lowercase(), name.to_owned());
                        }
                    }
                }
            }
        }
    }
    map
}

fn recompute_agent_counts_from_sources(meta: &mut PersistedSessionMeta) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for (key, cnt) in &meta.source_counts {
        if *cnt == 0 {
            continue;
        }
        let agent = key.split("::").next().unwrap_or("other").to_owned();
        *counts.entry(agent).or_default() += *cnt;
    }
    meta.by_agent = counts;
}

fn persist_meta(dir: &Path, meta: &PersistedSessionMeta) -> Result<()> {
    let path = dir.join(META_FILENAME);
    let tmp = dir.join(".session_meta.json.tmp");
    fs::write(&tmp, serde_json::to_vec(meta)?)?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

fn parse_date_ts(raw: &str, end_of_day: bool) -> Option<i64> {
    let d = NaiveDate::parse_from_str(raw.trim(), "%Y-%m-%d").ok()?;
    let dt = if end_of_day {
        d.and_hms_opt(23, 59, 59)?
    } else {
        d.and_hms_opt(0, 0, 0)?
    };
    Some(dt.and_utc().timestamp())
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
        if out.len() >= 18 {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn run_sql(db: &Path, sql: &str) -> Result<()> {
        rusqlite::Connection::open(db)?.execute_batch(sql)?;
        Ok(())
    }

    #[test]
    fn tdd_item6_and_7_hermes_profiles_openclaw_skip_wa_archived_working_and_list_recent(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;

        // 1) Hermes profile with archived & auto_archived columns + a legacy profile WITHOUT auto_archived
        let hermes_apollo = fake_home.path().join(".hermes/profiles/apollo");
        fs::create_dir_all(&hermes_apollo)?;
        let apollo_db = hermes_apollo.join("state.db");
        let now_ts = chrono::Utc::now().timestamp();
        let old_ts = now_ts - 30 * 86_400; // 30 days ago
        let recent_ts = now_ts - 300; // 5 minutes ago
        let init_apollo = format!(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, title TEXT, display_name TEXT, cwd TEXT, git_repo_root TEXT, git_branch TEXT, started_at REAL, ended_at REAL, last_activity_at REAL, archived INTEGER DEFAULT 0, auto_archived INTEGER DEFAULT 0);
             CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, timestamp REAL);
             INSERT INTO sessions VALUES ('h-recent', 'cli', 'Apollo active deploy', NULL, '/tmp/memento', '/tmp/memento', 'main', {recent_ts}, NULL, {recent_ts}, 0, 0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-recent', 'user', 'Deploy Hermes profile apollo', {recent_ts});
             INSERT INTO sessions VALUES ('h-arch', 'telegram', 'Apollo archived chat', NULL, '/tmp/memento', '/tmp/memento', 'main', {old_ts}, {old_ts}, {old_ts}, 1, 0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-arch', 'user', 'Old archived apollo thread', {old_ts});"
        );
        run_sql(&apollo_db, &init_apollo)?;

        let hermes_legacy = fake_home.path().join(".hermes/profiles/legacy");
        fs::create_dir_all(&hermes_legacy)?;
        let legacy_db = hermes_legacy.join("state.db");
        let init_legacy = format!(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, title TEXT, display_name TEXT, cwd TEXT, git_repo_root TEXT, git_branch TEXT, started_at REAL, ended_at REAL, last_activity_at REAL, archived INTEGER DEFAULT 0);
             CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, timestamp REAL);
             INSERT INTO sessions VALUES ('h-leg', 'cli', 'Legacy profile check', NULL, '/tmp/aginus', '/tmp/aginus', 'main', {recent_ts}, {recent_ts}, {recent_ts}, 0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-leg', 'user', 'Check legacy hermes schema without auto_archived', {recent_ts});"
        );
        run_sql(&legacy_db, &init_legacy)?;

        // 2) OpenClaw non-wa agent with BOTH FTS and transcript_events-only sessions, plus a private wa_* agent
        let oc_eleven = fake_home.path().join(".openclaw/agents/eleven/agent");
        fs::create_dir_all(&oc_eleven)?;
        let eleven_db = oc_eleven.join("openclaw-agent.sqlite");
        let recent_ms = recent_ts * 1000;
        let init_eleven = format!(
            "CREATE TABLE session_nodes (session_key TEXT, current_session_id TEXT, display_name TEXT, label TEXT, project_id TEXT, status TEXT, archived_at INTEGER, updated_at INTEGER, last_activity_at INTEGER);
             CREATE TABLE session_transcript_fts_content (id INTEGER PRIMARY KEY, c0 TEXT, c1 TEXT, c2 TEXT, c3 TEXT, c4 REAL);
             CREATE TABLE transcript_events (session_id TEXT, seq INTEGER, event_json TEXT, created_at INTEGER, message_role TEXT);
             INSERT INTO session_nodes VALUES ('agent:eleven:main', 'oc-s1', 'Eleven active ops', NULL, 'aginus', 'running', NULL, {recent_ms}, {recent_ms});
             INSERT INTO session_transcript_fts_content VALUES (1, 'Monitor OpenClaw pipeline status', 'oc-s1', 'm1', 'user', {recent_ms});
             INSERT INTO session_nodes VALUES ('agent:eleven:old', 'oc-s2', 'Eleven archived ev', NULL, 'aginus', 'done', {recent_ms}, {recent_ms}, {recent_ms});
             INSERT INTO transcript_events VALUES ('oc-s2', 1, '{{\"message\":{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"OpenClaw transcript event only body\"}}]}}}}', {recent_ms}, 'user');"
        );
        run_sql(&eleven_db, &init_eleven)?;

        let oc_wa = fake_home.path().join(".openclaw/agents/wa_551199999/agent");
        fs::create_dir_all(&oc_wa)?;
        let wa_db = oc_wa.join("openclaw-agent.sqlite");
        let init_wa = format!(
            "CREATE TABLE session_nodes (session_key TEXT, current_session_id TEXT, display_name TEXT, label TEXT, project_id TEXT, status TEXT, archived_at INTEGER, updated_at INTEGER, last_activity_at INTEGER);
             CREATE TABLE session_transcript_fts_content (id INTEGER PRIMARY KEY, c0 TEXT, c1 TEXT, c2 TEXT, c3 TEXT, c4 REAL);
             INSERT INTO session_nodes VALUES ('agent:wa:1', 'wa-priv-1', 'Private WhatsApp', NULL, '', 'done', NULL, {recent_ms}, {recent_ms});
             INSERT INTO session_transcript_fts_content VALUES (1, 'Private secret whatsapp message', 'wa-priv-1', 'm1', 'user', {recent_ms});"
        );
        run_sql(&wa_db, &init_wa)?;

        // 3) Antigravity artifact mentioning "OpenClaw" — must NOT hijack OpenClaw search!
        let ag_art = fake_home.path().join(".gemini/antigravity/brain/conv-1");
        fs::create_dir_all(&ag_art)?;
        fs::write(
            ag_art.join("walkthrough.md"),
            "# OpenClaw Integration Plan\n\nOpenClaw OpenClaw OpenClaw artifact notes.\n",
        )?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        let stats = store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;
        assert!(
            stats.total_sessions >= 5,
            "expected Hermes profiles (3) + OpenClaw eleven (2) indexed, got {:?}",
            stats
        );

        // Private wa_* agent MUST NOT be indexed
        let wa_hits = store.search(
            &SessionSearchRequest {
                query: "Private secret whatsapp".to_owned(),
                limit: 10,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            wa_hits.is_empty(),
            "Item 6: wa_* private agents must never be indexed, got {:?}",
            wa_hits
        );

        // Searching "OpenClaw" must return actual OpenClaw sessions, NOT Antigravity artifacts!
        let oc_hits = store.search(
            &SessionSearchRequest {
                query: "OpenClaw".to_owned(),
                limit: 10,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            !oc_hits.is_empty() && oc_hits[0].agent.starts_with("openclaw/"),
            "Item 6: searching 'OpenClaw' must return OpenClaw sessions first, got {:?}",
            oc_hits
                .iter()
                .map(|h| (&h.agent, &h.title, h.archived, h.working))
                .collect::<Vec<_>>()
        );
        assert!(
            oc_hits
                .iter()
                .any(|h| h.session_id == "oc-s1" && h.working && !h.archived),
            "Item 7: oc-s1 must have working=true, archived=false"
        );
        assert!(
            oc_hits.iter().any(|h| h.session_id == "oc-s2" && h.archived && !h.working),
            "Item 7: oc-s2 (transcript_events only) must be indexed with archived=true, working=false"
        );

        // Hermes profiles (both apollo & legacy) must be searchable with archived/working flags
        let hermes_hits = store.search(
            &SessionSearchRequest {
                query: "apollo".to_owned(),
                limit: 10,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            hermes_hits.iter().any(|h| h.session_id == "h-recent" && h.working && !h.archived),
            "Item 6/7: Hermes apollo active session must have working=true, archived=false, got {:?}",
            hermes_hits
        );
        assert!(
            hermes_hits
                .iter()
                .any(|h| h.session_id == "h-arch" && h.archived && !h.working),
            "Item 6/7: Hermes apollo archived session must have archived=true, working=false"
        );

        // Item 7: sessions list --recent 7 returns only recent sessions (excludes 30-day-old h-arch), newest first!
        let recent = store.list_recent(&SessionListRequest {
            recent_days: Some(7),
            limit: 50,
            ..Default::default()
        })?;
        assert!(
            recent.iter().any(|h| h.session_id == "h-recent")
                && recent.iter().any(|h| h.session_id == "oc-s1")
                && !recent.iter().any(|h| h.session_id == "h-arch"),
            "Item 7: list_recent(7) must include recent sessions and exclude 30-day-old h-arch, got {:?}",
            recent.iter().map(|h| &h.session_id).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn indexes_and_searches_sessions_with_repo_agent_and_file_filters() -> Result<()> {
        let dir = tempdir()?;
        let store = SessionStore::open_or_create(dir.path())?;

        // Manually write two parsed sessions through Tantivy to test search + filters cleanly
        {
            let mut guard = store.inner.lock().unwrap();
            let f = guard.fields;
            let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 20_000_000)?;
            let r1 = SessionRecord {
                id: "t3::thr-1".to_owned(),
                session_id: "thr-1".to_owned(),
                agent: "t3/antigravity".to_owned(),
                repo: "memento".to_owned(),
                title: "Replace SQLite FTS5 with Tantivy 0.27".to_owned(),
                summary: "U: Replace FTS5 | A: Implemented Tantivy vault_search".to_owned(),
                transcript: "Replaced SQLite FTS5 with Tantivy 0.27 mmap Block-Max WAND".to_owned(),
                source_path: "statev2.sqlite#thread:thr-1".to_owned(),
                checkpoint_id: None,
                branch: Some("main".to_owned()),
                files_touched: vec!["libmemento/src/vault_search/mod.rs".to_owned()],
                timestamp: 1_798_000_000,
                timestamp_iso: "2026-12-23T00:00:00Z".to_owned(),
                turn_count: 6,
                redacted: false,
                archived: false,
                working: false,
                is_subagent: false,
                parent_session_id: None,
                ..Default::default()
            };
            let r2 = SessionRecord {
                id: "entire::PNAD::abc123".to_owned(),
                session_id: "sess-pnad".to_owned(),
                agent: "entire".to_owned(),
                repo: "PNAD".to_owned(),
                title: "Sankey transfer audit for Quaest".to_owned(),
                summary: "Audited voter transfer sankey chart".to_owned(),
                transcript: "Audited voter transfer sankey chart in quaest-july-audit.py"
                    .to_owned(),
                source_path: "PNAD#entire:abc123".to_owned(),
                checkpoint_id: Some("abc123".to_owned()),
                branch: Some("main".to_owned()),
                files_touched: vec!["scripts/quaest-july-audit.py".to_owned()],
                timestamp: 1_798_010_000,
                timestamp_iso: "2026-12-23T02:46:40Z".to_owned(),
                turn_count: 4,
                redacted: false,
                archived: false,
                working: false,
                is_subagent: false,
                parent_session_id: None,
                ..Default::default()
            };
            writer.add_document(session_to_doc(&r1, "t3::db", f))?;
            writer.add_document(session_to_doc(&r2, "entire::pnad", f))?;
            writer.commit()?;
            writer.wait_merging_threads()?;
            guard.reader.reload()?;
            guard.meta.source_counts.insert("t3::db".to_owned(), 1);
            guard
                .meta
                .source_counts
                .insert("entire::pnad".to_owned(), 1);
        }

        let hits = store.search(
            &SessionSearchRequest {
                query: "tantivy".to_owned(),
                repo: Some("memento".to_owned()),
                agent: Some("t3".to_owned()),
                file: Some("vault_search".to_owned()),
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].session_id, "thr-1");

        let cp_hits = store.search(
            &SessionSearchRequest {
                query: "abc123".to_owned(),
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(cp_hits.len(), 1);
        assert_eq!(cp_hits[0].repo, "PNAD");
        Ok(())
    }

    #[test]
    fn tdd_044_item7_codex_archived_from_sqlite_and_zst_and_item8_auto_refresh() -> Result<()> {
        use std::io::Write;

        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let codex_dir = fake_home.path().join(".codex");
        let sessions_dir = codex_dir.join("sessions/2026/12/24");
        let archived_dir = codex_dir.join("archived_sessions");
        fs::create_dir_all(&sessions_dir)?;
        fs::create_dir_all(&archived_dir)?;

        // 1) Active session in ~/.codex/sessions/ that state_5.sqlite later marks archived=1
        let active_rollout = sessions_dir.join("rollout-2026-12-24-codex-sql-arch.jsonl");
        fs::write(
            &active_rollout,
            concat!(
                r#"{"type":"session_meta","payload":{"id":"codex-sql-arch","cwd":"/tmp/aginus","git":{"branch":"main"}}}"#,
                "\n",
                r#"{"type":"event_msg","payload":{"type":"user_message","message":"Refactor Mac pairing flow in HostConnection.swift"}}"#,
                "\n",
                r#"{"type":"event_msg","payload":{"type":"agent_message","message":"Completed pairing refactor."}}"#,
                "\n",
            ),
        )?;

        // 2) Archived compressed `.jsonl.zst` session inside ~/.codex/archived_sessions/
        let zst_path = archived_dir.join("rollout-2026-12-20-codex-zst-arch.jsonl.zst");
        let zst_payload = concat!(
            r#"{"type":"session_meta","payload":{"id":"codex-zst-arch","cwd":"/tmp/aginus","git":{"branch":"main"}}}"#,
            "\n",
            r#"{"type":"event_msg","payload":{"type":"user_message","message":"Investigate archived Swift layout glitch"}}"#,
            "\n",
            r#"{"type":"event_msg","payload":{"type":"agent_message","message":"Fixed archived Swift layout glitch."}}"#,
            "\n",
        );
        {
            let f = fs::File::create(&zst_path)?;
            let mut enc = zstd::stream::Encoder::new(f, 3)?;
            enc.write_all(zst_payload.as_bytes())?;
            enc.finish()?;
        }

        // 3) Create ~/.codex/state_5.sqlite marking `codex-sql-arch` as archived=1
        let db_path = codex_dir.join("state_5.sqlite");
        run_sql(
            &db_path,
            &format!(
                "CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT, archived INTEGER, title TEXT);
                 INSERT INTO threads VALUES ('codex-sql-arch', '{}', 1, 'Refactor Mac pairing flow');",
                active_rollout.display()
            ),
        )?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        let cfg = SessionDiscoverConfig {
            sources: vec!["codex".to_owned()],
            ..Default::default()
        };
        store.index_all_in_home(&cfg, fake_home.path())?;

        let codex_list = store.list_recent(&SessionListRequest {
            agent: Some("codex".to_owned()),
            limit: 20,
            ..Default::default()
        })?;
        assert!(
            codex_list
                .iter()
                .any(|s| s.session_id == "codex-sql-arch" && s.archived),
            "Item 7: Codex session with archived=1 in state_5.sqlite must be marked archived=true, got {:?}",
            codex_list
                .iter()
                .map(|s| (&s.session_id, s.archived))
                .collect::<Vec<_>>()
        );
        assert!(
            codex_list
                .iter()
                .any(|s| s.session_id == "codex-zst-arch" && s.archived),
            "Item 7: Codex .jsonl.zst inside archived_sessions must be indexed with archived=true, got {:?}",
            codex_list
                .iter()
                .map(|s| (&s.session_id, s.archived))
                .collect::<Vec<_>>()
        );

        // Item 8: Adding a brand new session on disk and calling ensure_fresh_in_home picks it up automatically
        let fresh_rollout = sessions_dir.join("rollout-2026-12-24-codex-fresh-live.jsonl");
        fs::write(
            &fresh_rollout,
            concat!(
                r#"{"type":"session_meta","payload":{"id":"codex-fresh-live","cwd":"/tmp/aginus","git":{"branch":"main"}}}"#,
                "\n",
                r#"{"type":"event_msg","payload":{"type":"user_message","message":"Live session just started"}}"#,
                "\n",
                r#"{"type":"event_msg","payload":{"type":"agent_message","message":"Working on live task now."}}"#,
                "\n",
            ),
        )?;
        let indexed_ts =
            store.ensure_fresh_in_home(&cfg, fake_home.path(), std::time::Duration::ZERO)?;
        assert!(
            indexed_ts > 0,
            "Item 8: ensure_fresh must return positive last_indexed_at timestamp"
        );
        let after_list = store.list_recent(&SessionListRequest {
            agent: Some("codex".to_owned()),
            limit: 20,
            ..Default::default()
        })?;
        assert!(
            after_list
                .iter()
                .any(|s| s.session_id == "codex-fresh-live" && !s.archived),
            "Item 8: ensure_fresh must auto-index new sessions before list/search"
        );
        Ok(())
    }

    #[test]
    fn tdd_046_item4_dedupes_t3_claude_duplicate_and_propagates_working_status() -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let now_ts = chrono::Utc::now().timestamp();
        let t3_iso = chrono::DateTime::<chrono::Utc>::from_timestamp(now_ts - 60, 0)
            .unwrap()
            .to_rfc3339();
        let claude_iso = chrono::DateTime::<chrono::Utc>::from_timestamp(now_ts - 10, 0)
            .unwrap()
            .to_rfc3339();

        // 1) T3 SQLite with running `t3/claudeAgent` thread in `aginus`
        let t3_dir = fake_home.path().join(".t3/userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");
        let sql = format!(
            "CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, title TEXT, workspace_root TEXT);
             CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT PRIMARY KEY, project_id TEXT, title TEXT, default_provider TEXT, created_at TEXT, updated_at TEXT, archived_at TEXT, deleted_at TEXT);
             CREATE TABLE orchestration_v2_projection_runs (run_id TEXT PRIMARY KEY, thread_id TEXT, status TEXT);
             CREATE TABLE orchestration_v2_projection_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT, role TEXT, streaming INTEGER, created_at TEXT, search_text TEXT, payload_json TEXT);
             INSERT INTO projection_projects VALUES ('p1', 'aginus', '/tmp/aginus');
             INSERT INTO orchestration_v2_projection_threads VALUES ('t3-thr-1', 'p1', 'UX nativa SwiftUI Apple', 'claudeAgent', '{t3_iso}', '{t3_iso}', NULL, NULL);
             INSERT INTO orchestration_v2_projection_runs VALUES ('r1', 't3-thr-1', 'running');
             INSERT INTO orchestration_v2_projection_messages (thread_id, role, streaming, created_at, search_text, payload_json) VALUES ('t3-thr-1', 'user', 0, '{t3_iso}', 'Refatorar sidebar nativa do aginus', '{{}}');"
        );
        run_sql(&t3_db, &sql)?;

        // 2) Underlying Claude Code JSONL created by T3 in the same repo 50s later (`working=false`)
        let claude_proj = fake_home.path().join(".claude/projects/-tmp-aginus");
        fs::create_dir_all(&claude_proj)?;
        fs::write(
            claude_proj.join("claude-child-uuid.jsonl"),
            format!(
                "{{\"type\":\"user\",\"entrypoint\":\"t3-code\",\"cwd\":\"/tmp/aginus\",\"gitBranch\":\"main\",\"timestamp\":\"{claude_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"Refatorar sidebar nativa do aginus\"}}}}\n\
                 {{\"type\":\"assistant\",\"entrypoint\":\"t3-code\",\"timestamp\":\"{claude_iso}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"Atualizei SidebarView.swift\"}}]}}}}\n"
            ),
        )?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;

        // Combined list MUST merge/dedupe into ONE session with working=true
        let combined = store.list_recent(&SessionListRequest {
            recent_days: Some(7),
            limit: 20,
            ..Default::default()
        })?;
        assert_eq!(
            combined.len(),
            1,
            "Item 4: T3 claudeAgent + underlying Claude session must not be listed twice, got {:?}",
            combined
                .iter()
                .map(|s| (&s.agent, &s.session_id, s.working))
                .collect::<Vec<_>>()
        );
        assert_eq!(combined[0].agent, "t3/claudeAgent");
        assert!(
            combined[0].working,
            "Item 4: merged session must keep working=true"
        );

        // Filtered --agent claude MUST also propagate working=true from parent T3 thread
        let claude_only = store.list_recent(&SessionListRequest {
            recent_days: Some(7),
            agent: Some("claude".to_owned()),
            limit: 20,
            ..Default::default()
        })?;
        assert_eq!(claude_only.len(), 1);
        assert!(
            claude_only[0].working,
            "Item 4: underlying Claude session must inherit working=true from running T3 parent"
        );
        Ok(())
    }

    #[test]
    fn tdd_046_item5_clean_titles_codex_uuid_and_subagent_flag() -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let now_iso = chrono::Utc::now().to_rfc3339();

        // 1) Claude session starting with /clear then /goal wrapper
        let claude_proj = fake_home.path().join(".claude/projects/-tmp-memento");
        fs::create_dir_all(&claude_proj)?;
        fs::write(
            claude_proj.join("sess-goal-1.jsonl"),
            format!(
                "{{\"type\":\"user\",\"cwd\":\"/tmp/memento\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"<command-name>/clear</command-name> <command-message>clear</command-message> <command-args></command-args>\"}}}}\n\
                 {{\"type\":\"user\",\"cwd\":\"/tmp/memento\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"<command-name>/goal</command-name> <command-message>goal</command-message> <command-args>Corrigir o grafo do vault e deduplicar sessoes</command-args>\"}}}}\n\
                 {{\"type\":\"assistant\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"Vou corrigir agora.\"}}]}}}}\n"
            ),
        )?;

        // 2) Claude subagent session (`agent-...jsonl` + isSidechain)
        fs::write(
            claude_proj.join("agent-a6c8ac46.jsonl"),
            format!(
                "{{\"type\":\"user\",\"isSidechain\":true,\"cwd\":\"/tmp/memento\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"Audit helper module\"}}}}\n\
                 {{\"type\":\"assistant\",\"isSidechain\":true,\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"Audit complete\"}}]}}}}\n"
            ),
        )?;

        // 3) Codex rollout whose filename has the real UUID while lines contain `payload.id = "msg_..."`
        //    and an `# AGENTS.md instructions` boilerplate turn before the real user request!
        let codex_dir = fake_home.path().join(".codex/sessions/2026/12/24");
        fs::create_dir_all(&codex_dir)?;
        let real_uuid = "01a2aacb-288a-7c93-847b-31f947db2b77";
        fs::write(
            codex_dir.join(format!("rollout-2026-12-24T22-22-50-{real_uuid}.jsonl")),
            format!(
                "{{\"type\":\"session_meta\",\"payload\":{{\"id\":\"{real_uuid}\",\"cwd\":\"/tmp/aginus\"}}}}\n\
                 {{\"type\":\"response_item\",\"payload\":{{\"id\":\"msg_01a2aacc-5b35-77a3-9ac2-9f5ec59ca6a5\",\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"# AGENTS.md instructions for /tmp/aginus\\n<INSTRUCTIONS>\\nAlways follow repo rules\\n</INSTRUCTIONS>\"}}]}}}}\n\
                 {{\"type\":\"response_item\",\"payload\":{{\"id\":\"msg_01a2aacc-5b35-77a3-9ac2-9f5ec59ca6a6\",\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"Investigar erro de pareamento no host\"}}]}}}}\n\
                 {{\"type\":\"response_item\",\"payload\":{{\"id\":\"msg_01a2aacc-5b35-77a3-9ac2-9f5ec59ca6a7\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"Encontrei o erro em HostConnection.swift\"}}]}}}}\n"
            ),
        )?;

        // 4) T3 delegated subagent thread
        let t3_dir = fake_home.path().join(".t3/userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");
        let sql = format!(
            "CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, title TEXT, workspace_root TEXT);
             CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT PRIMARY KEY, project_id TEXT, title TEXT, default_provider TEXT, created_at TEXT, updated_at TEXT, archived_at TEXT, deleted_at TEXT);
             CREATE TABLE orchestration_v2_projection_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT, role TEXT, streaming INTEGER, created_at TEXT, search_text TEXT, payload_json TEXT);
             INSERT INTO projection_projects VALUES ('p1', 'memento', '/tmp/memento');
             INSERT INTO orchestration_v2_projection_threads VALUES ('thread:delegated-task:abc123', 'p1', 'Subagent code audit', 'codex', '{now_iso}', '{now_iso}', NULL, NULL);
             INSERT INTO orchestration_v2_projection_messages (thread_id, role, streaming, created_at, search_text, payload_json) VALUES ('thread:delegated-task:abc123', 'user', 0, '{now_iso}', 'Run subagent audit', '{{}}');"
        );
        run_sql(&t3_db, &sql)?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;

        let all = store.list_recent(&SessionListRequest {
            limit: 20,
            ..Default::default()
        })?;

        let claude_goal = all
            .iter()
            .find(|s| s.session_id == "sess-goal-1")
            .expect("claude goal session present");
        assert!(
            !claude_goal.title.contains("<command-name>")
                && !claude_goal.title.contains("/clear")
                && claude_goal.title.contains("Corrigir o grafo do vault"),
            "Item 5: Claude title must strip XML command wrappers and /clear, got {:?}",
            claude_goal.title
        );

        let codex = all
            .iter()
            .find(|s| s.agent == "codex")
            .expect("codex session present");
        assert_eq!(
            codex.session_id, real_uuid,
            "Item 5: Codex session_id must be conversation UUID (not msg_...), got {:?}",
            codex.session_id
        );
        assert!(
            !codex.title.contains("AGENTS.md")
                && !codex.title.contains("<INSTRUCTIONS>")
                && codex.title.contains("Investigar erro de pareamento"),
            "Item 5: Codex title must skip AGENTS.md system prompt and use real request, got {:?}",
            codex.title
        );

        // Verify subagent marking on both Claude sidechain and T3 delegated task
        let claude_sub = all
            .iter()
            .find(|s| s.session_id == "agent-a6c8ac46")
            .expect("claude subagent present");
        let t3_sub = all
            .iter()
            .find(|s| s.session_id == "thread:delegated-task:abc123")
            .expect("t3 subagent present");
        assert!(
            claude_sub.is_subagent && t3_sub.is_subagent,
            "Item 5: subagent sessions must have is_subagent=true"
        );
        assert!(
            !claude_goal.is_subagent && !codex.is_subagent,
            "Item 5: primary sessions must have is_subagent=false"
        );
        Ok(())
    }

    #[test]
    fn tdd_046_item6_sessions_search_cuts_off_weak_tail_and_flags_low_confidence() -> Result<()> {
        let dir = tempdir()?;
        let store = SessionStore::open_or_create(dir.path())?;
        {
            let mut guard = store.inner.lock().unwrap();
            let f = guard.fields;
            let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 20_000_000)?;
            let make_rec = |id: &str, title: &str, body: &str| SessionRecord {
                id: format!("claude::{id}"),
                session_id: id.to_owned(),
                agent: "claude".to_owned(),
                repo: "memento".to_owned(),
                title: title.to_owned(),
                summary: body.to_owned(),
                transcript: body.to_owned(),
                source_path: dir.path().display().to_string(),
                checkpoint_id: None,
                branch: None,
                files_touched: Vec::new(),
                timestamp: 1_798_000_000,
                timestamp_iso: "2026-12-23T00:00:00Z".to_owned(),
                turn_count: 4,
                redacted: false,
                archived: false,
                working: false,
                is_subagent: false,
                parent_session_id: None,
                ..Default::default()
            };
            writer.add_document(session_to_doc(
                &make_rec(
                    "ml-1",
                    "Experimento de aprendizado de máquina no Verbo",
                    "Treinamos aprendizado de máquina com gradiente e avaliação de perda.",
                ),
                "claude::ml-1",
                f,
            ))?;
            // 6 unrelated sessions that only share a single generic word ("máquina") or nothing
            for i in 0..6 {
                writer.add_document(session_to_doc(
                    &make_rec(
                        &format!("noise-{i}"),
                        &format!("Limpeza de disco da máquina local #{i}"),
                        &format!("Removemos logs temporários da máquina de café e backups #{i}."),
                    ),
                    &format!("claude::noise-{i}"),
                    f,
                ))?;
            }
            writer.commit()?;
            writer.wait_merging_threads()?;
            guard.reader.reload()?;
            guard
                .meta
                .source_counts
                .insert("claude::ml-1".to_owned(), 1);
            for i in 0..6 {
                guard
                    .meta
                    .source_counts
                    .insert(format!("claude::noise-{i}"), 1);
            }
        }

        let outcome = store.search_rich(
            &SessionSearchRequest {
                query: "aprendizado de máquina".to_owned(),
                limit: 8,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            !outcome.low_confidence,
            "Item 6: strong match must not be marked low_confidence"
        );
        assert_eq!(
            outcome.hits.len(),
            1,
            "Item 6: weak single-term tail hits must be cut off instead of padding the list, got {:?}",
            outcome
                .hits
                .iter()
                .map(|h| (&h.session_id, h.score))
                .collect::<Vec<_>>()
        );
        assert_eq!(outcome.hits[0].session_id, "ml-1");

        // Unrelated query with weak/no match must return low_confidence=true
        let weak = store.search_rich(
            &SessionSearchRequest {
                query: "submarino quântico orbital".to_owned(),
                limit: 8,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            weak.low_confidence,
            "Item 6: unmatched query must set low_confidence=true"
        );
        Ok(())
    }

    #[test]
    fn tdd_046_item7_whatsapp_excluded_from_hermes_and_openclaw_sqlite() -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let now_ts = chrono::Utc::now().timestamp();
        let now_ms = now_ts * 1000;

        // 1) Hermes DB with 1 CLI session + 2 WhatsApp sessions (`whatsapp`, `whatsapp_gateway`)
        let hermes_dir = fake_home.path().join(".hermes");
        fs::create_dir_all(&hermes_dir)?;
        let hermes_db = hermes_dir.join("state.db");
        let init_hermes = format!(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, title TEXT, cwd TEXT, started_at REAL, ended_at REAL, last_activity_at REAL, archived INTEGER DEFAULT 0);
             CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, timestamp REAL);
             INSERT INTO sessions VALUES ('h-cli-ok', 'cli', 'Hermes CLI normal work', '/tmp/memento', {now_ts}, NULL, {now_ts}, 0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-cli-ok', 'user', 'Normal CLI architecture task', {now_ts});
             INSERT INTO sessions VALUES ('h-wa-1', 'whatsapp', 'Private WA chat 1', '/tmp/memento', {now_ts}, NULL, {now_ts}, 0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-wa-1', 'user', 'wasecretalpha private family chat', {now_ts});
             INSERT INTO sessions VALUES ('h-wa-2', 'WhatsApp_Bridge', 'Private WA chat 2', '/tmp/memento', {now_ts}, NULL, {now_ts}, 0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-wa-2', 'user', 'wasecretbeta private family chat', {now_ts});"
        );
        run_sql(&hermes_db, &init_hermes)?;

        // 2) OpenClaw non-`wa_*` agent (`main`) containing:
        //    - 1 normal web session
        //    - 1 session with `:whatsapp:` in session_key (in session_nodes + FTS + transcript_events)
        //    - 1 session with `channel = 'whatsapp'` in session_windows (plus FTS + transcript_events)
        //    - 1 session with `channel = 'whatsapp_web'` in session_windows ONLY
        let oc_main = fake_home.path().join(".openclaw/agents/main/agent");
        fs::create_dir_all(&oc_main)?;
        let main_db = oc_main.join("openclaw-agent.sqlite");
        let init_main = format!(
            "CREATE TABLE session_nodes (session_key TEXT, current_session_id TEXT, display_name TEXT, label TEXT, project_id TEXT, status TEXT, archived_at INTEGER, updated_at INTEGER, last_activity_at INTEGER);
             CREATE TABLE session_transcript_fts_content (id INTEGER PRIMARY KEY, c0 TEXT, c1 TEXT, c2 TEXT, c3 TEXT, c4 REAL);
             CREATE TABLE transcript_events (session_id TEXT, seq INTEGER, event_json TEXT, created_at INTEGER, message_role TEXT);
             CREATE TABLE session_windows (session_id TEXT, session_key TEXT, channel TEXT, display_name TEXT, status TEXT, created_at INTEGER, updated_at INTEGER, row_transcript_json TEXT);
             INSERT INTO session_nodes VALUES ('agent:main:web:1', 'oc-web-ok', 'Main web ops', NULL, 'memento', 'done', NULL, {now_ms}, {now_ms});
             INSERT INTO session_transcript_fts_content VALUES (1, 'Normal web monitoring check', 'oc-web-ok', 'm1', 'user', {now_ms});
             INSERT INTO session_nodes VALUES ('agent:main:whatsapp:direct:+5511999', 'oc-wa-key', 'Private WA direct', NULL, '', 'done', NULL, {now_ms}, {now_ms});
             INSERT INTO session_transcript_fts_content VALUES (2, 'wasecretgamma private chat', 'oc-wa-key', 'm2', 'user', {now_ms});
             INSERT INTO session_nodes VALUES ('agent:main:chan', 'oc-wa-win', 'Private WA window', NULL, '', 'done', NULL, {now_ms}, {now_ms});
             INSERT INTO session_windows VALUES ('oc-wa-win', 'agent:main:chan', 'whatsapp', 'Private WA window', 'done', {now_ms}, {now_ms}, '{{\"lastMessagePreview\":\"wasecretdelta\"}}');
             INSERT INTO session_transcript_fts_content VALUES (3, 'wasecretdelta private chat', 'oc-wa-win', 'm3', 'user', {now_ms});
             INSERT INTO session_windows VALUES ('oc-wa-win2', 'agent:main:chan2', 'whatsapp_web', 'Private WA web', 'done', {now_ms}, {now_ms}, '{{\"lastMessagePreview\":\"wasecretepsilon\"}}');"
        );
        run_sql(&main_db, &init_main)?;

        // 3) OpenClaw `wa_*` agent directory (must also be skipped entirely)
        let oc_wa = fake_home.path().join(".openclaw/agents/wa_contact1/agent");
        fs::create_dir_all(&oc_wa)?;
        let wa_db = oc_wa.join("openclaw-agent.sqlite");
        let init_wa = format!(
            "CREATE TABLE session_nodes (session_key TEXT, current_session_id TEXT, display_name TEXT, label TEXT, project_id TEXT, status TEXT, archived_at INTEGER, updated_at INTEGER, last_activity_at INTEGER);
             CREATE TABLE session_transcript_fts_content (id INTEGER PRIMARY KEY, c0 TEXT, c1 TEXT, c2 TEXT, c3 TEXT, c4 REAL);
             INSERT INTO session_nodes VALUES ('agent:wa:1', 'oc-wa-agent', 'Private WA agent', NULL, '', 'done', NULL, {now_ms}, {now_ms});
             INSERT INTO session_transcript_fts_content VALUES (1, 'wasecretzeta private chat', 'oc-wa-agent', 'm1', 'user', {now_ms});"
        );
        run_sql(&wa_db, &init_wa)?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        let stats = store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;
        assert_eq!(
            stats.total_sessions, 2,
            "Item 7: ONLY the 2 non-WhatsApp sessions (h-cli-ok + oc-web-ok) must be indexed & counted, got {:?}",
            stats
        );

        let listed = store.list_recent(&SessionListRequest {
            limit: 50,
            ..Default::default()
        })?;
        let ids: Vec<&str> = listed.iter().map(|s| s.session_id.as_str()).collect();
        assert_eq!(
            listed.len(),
            2,
            "Item 7: list_recent must show zero WhatsApp sessions, got {:?}",
            ids
        );
        assert!(ids.contains(&"h-cli-ok") && ids.contains(&"oc-web-ok"));

        for secret in [
            "wasecretalpha",
            "wasecretbeta",
            "wasecretgamma",
            "wasecretdelta",
            "wasecretepsilon",
            "wasecretzeta",
        ] {
            let res = store.search(
                &SessionSearchRequest {
                    query: secret.to_owned(),
                    limit: 10,
                    ..Default::default()
                },
                &[],
            )?;
            assert!(
                res.is_empty(),
                "Item 7: WhatsApp secret {secret} must never appear in search, got {:?}",
                res
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_047_item2_deleted_sources_pruned_and_unmounted_folder_hidden_until_back() -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let external_parent = tempdir()?;
        let ext_vault = external_parent.path().join("ext_drive");
        let ext_bot = ext_vault.join("mybot");
        fs::create_dir_all(&ext_bot)?;

        let now_ts = chrono::Utc::now().timestamp();
        let claude_proj = fake_home.path().join(".claude/projects/-Users-dev-aginus");
        fs::create_dir_all(&claude_proj)?;
        let keep_file = claude_proj.join("sess-keep.jsonl");
        let del_file = claude_proj.join("sess-deleted.jsonl");
        fs::write(
            &keep_file,
            r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-24T10:00:00Z","message":{"role":"user","content":"Keep this active session in the index permanently"}}
{"type":"assistant","timestamp":"2026-12-24T10:00:10Z","message":{"role":"assistant","content":"Done keeping active session with enough content bytes."}}
"#,
        )?;
        fs::write(
            &del_file,
            r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-24T10:05:00Z","message":{"role":"user","content":"Ephemeral session ghosttoken42 that will be deleted from disk"}}
{"type":"assistant","timestamp":"2026-12-24T10:05:10Z","message":{"role":"assistant","content":"Done with ephemeral ghosttoken42 content bytes."}}
"#,
        )?;

        // External-folder Aginus bot SQLite (simulating a mounted external volume / vault root)
        let ext_db = ext_bot.join("sessions.sqlite");
        let init_ext = format!(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, bot_id TEXT, title TEXT, summary TEXT, status TEXT, created_at INTEGER, updated_at INTEGER);
             CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, created_at INTEGER);
             INSERT INTO sessions VALUES ('ext-1', 'mybot', 'External drive session', 'externaldrivealpha work', 'done', {now_ts}, {now_ts});
             INSERT INTO messages (session_id, role, content, created_at) VALUES ('ext-1', 'user', 'Work stored on externaldrivealpha mount', {now_ts});"
        );
        run_sql(&ext_db, &init_ext)?;

        let cfg = SessionDiscoverConfig {
            vault_roots: vec![ext_vault.clone()],
            ..Default::default()
        };
        let store = SessionStore::open_or_create(store_dir.path())?;
        let st1 = store.index_all_in_home(&cfg, fake_home.path())?;
        assert_eq!(st1.total_sessions, 3);

        // 1) Delete `del_file` while its parent dir still exists -> MUST be pruned from index!
        fs::remove_file(&del_file)?;
        let st2 = store.index_all_in_home(&cfg, fake_home.path())?;
        assert_eq!(
            st2.total_sessions, 2,
            "Item 2: deleted file must be pruned from total_sessions, got {:?}",
            st2
        );
        let listed2 = store.list_recent(&SessionListRequest {
            limit: 50,
            ..Default::default()
        })?;
        assert!(
            !listed2.iter().any(|s| s.session_id == "sess-deleted"),
            "Item 2: deleted source must not appear in sessions list"
        );
        let found_ghost = store.search(
            &SessionSearchRequest {
                query: "ghosttoken42".to_owned(),
                limit: 10,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            found_ghost.is_empty(),
            "Item 2: deleted source must not appear in sessions search"
        );

        // 2) Simulate unmounting external drive (`ext_vault` renamed away so the entire root folder disappears)
        let parked_vault = external_parent.path().join("ext_drive_unmounted");
        fs::rename(&ext_vault, &parked_vault)?;
        let _st3 = store.index_all_in_home(&cfg, fake_home.path())?;
        let listed_unmounted = store.list_recent(&SessionListRequest {
            limit: 50,
            ..Default::default()
        })?;
        assert!(
            !listed_unmounted.iter().any(|s| s.session_id == "ext-1"),
            "Item 2: session on unmounted folder must be hidden in list_recent"
        );
        let search_unmounted = store.search(
            &SessionSearchRequest {
                query: "externaldrivealpha".to_owned(),
                limit: 10,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            search_unmounted.is_empty(),
            "Item 2: session on unmounted folder must be hidden in search"
        );

        // 3) Re-mount external drive -> session must reappear IMMEDIATELY without needing re-index!
        fs::rename(&parked_vault, &ext_vault)?;
        let listed_remounted = store.list_recent(&SessionListRequest {
            limit: 50,
            ..Default::default()
        })?;
        assert!(
            listed_remounted.iter().any(|s| s.session_id == "ext-1"),
            "Item 2: unmounted-folder session must only be hidden (not purged) and reappear when mounted again, got {:?}",
            listed_remounted.iter().map(|s| &s.session_id).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_047_item3_claude_caveat_local_command_title_skipped() -> Result<()> {
        let dir = tempdir()?;
        let proj = dir.path().join("-Users-dev-aginus");
        fs::create_dir_all(&proj)?;
        let f1 = proj.join("sess-caveat-plain.jsonl");
        fs::write(
            &f1,
            concat!(
                r#"{"type":"user","isMeta":true,"cwd":"/tmp/aginus","timestamp":"2026-12-24T10:00:00Z","message":{"role":"user","content":"Caveat: The messages below were generated by the user while running local commands. DO NOT respond to these messages or otherwise consider them in your response unless the user explicitly asks you to."}}"#,
                "\n",
                r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-24T10:00:01Z","message":{"role":"user","content":"<command-name>/clear</command-name><command-message>clear</command-message><command-args></command-args>"}}"#,
                "\n",
                r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-24T10:00:02Z","message":{"role":"user","content":"Corrigir timeout na conexão do pareamento Swift"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-24T10:00:05Z","message":{"role":"assistant","content":"Vou analisar o timeout em HostConnection.swift."}}"#,
                "\n",
            ),
        )?;
        let f2 = proj.join("sess-caveat-nonmeta.jsonl");
        fs::write(
            &f2,
            concat!(
                r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-24T10:01:00Z","message":{"role":"user","content":"Caveat: The messages below were generated by the user while running local commands. DO NOT respond to these messages or otherwise consider them in your response unless the user explicitly asks you to."}}"#,
                "\n",
                r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-24T10:01:02Z","message":{"role":"user","content":"Implementar cache incremental no índice de código"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-24T10:01:05Z","message":{"role":"assistant","content":"Certo, atualizando o cache incremental."}}"#,
                "\n",
            ),
        )?;

        let mut known = HashMap::new();
        known.insert("aginus".to_owned(), "aginus".to_owned());
        let r1 = parsers::parse_claude_jsonl(&f1, &known)?.expect("parsed f1");
        assert!(
            !r1.title.starts_with("Caveat:"),
            "Item 3: must skip Caveat local-command block in title, got {:?}",
            r1.title
        );
        assert!(
            r1.title.contains("Corrigir timeout"),
            "Item 3: must use first real user request as title, got {:?}",
            r1.title
        );
        let r2 = parsers::parse_claude_jsonl(&f2, &known)?.expect("parsed f2");
        assert!(
            !r2.title.starts_with("Caveat:"),
            "Item 3: must skip plain-text Caveat block even without isMeta, got {:?}",
            r2.title
        );
        assert!(
            r2.title.contains("Implementar cache incremental"),
            "Item 3: must use first real user request as title, got {:?}",
            r2.title
        );
        Ok(())
    }

    #[test]
    fn tdd_047_item4_single_common_word_overlap_sets_low_confidence() -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let proj = fake_home.path().join(".claude/projects/-Users-dev-memento");
        fs::create_dir_all(&proj)?;

        // Several unrelated sessions mentioning the common word "máquina" (never "aprendizado")
        for i in 1..=6 {
            let p = proj.join(format!("sess-mac-{i}.jsonl"));
            let body = if i <= 2 {
                format!(
                    r#"{{"type":"user","cwd":"/tmp/memento","timestamp":"2026-12-24T10:0{i}:00Z","message":{{"role":"user","content":"Instalar o binário na máquina nova e reiniciar a máquina {i}"}}}}
{{"type":"assistant","timestamp":"2026-12-24T10:0{i}:10Z","message":{{"role":"assistant","content":"Instalado na máquina {i} com sucesso, serviço ativo na máquina."}}}}
"#
                )
            } else {
                format!(
                    r#"{{"type":"user","cwd":"/tmp/memento","timestamp":"2026-12-24T10:0{i}:00Z","message":{{"role":"user","content":"Ajustar rotina de backup {i} para o disco local da máquina"}}}}
{{"type":"assistant","timestamp":"2026-12-24T10:0{i}:10Z","message":{{"role":"assistant","content":"Backup {i} validado sem erros no daemon."}}}}
"#
                )
            };
            fs::write(&p, body)?;
        }

        let store = SessionStore::open_or_create(store_dir.path())?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;

        let out = store.search_rich(
            &SessionSearchRequest {
                query: "aprendizado de máquina".to_owned(),
                limit: 8,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            out.low_confidence,
            "Item 4: query matching only a single common word ('máquina') with 'aprendizado' absent MUST set low_confidence=true, got hits={:?}",
            out.hits.iter().map(|h| (&h.title, h.score)).collect::<Vec<_>>()
        );
        assert!(
            out.notice.is_some(),
            "Item 4: low_confidence search must include a notice"
        );
        Ok(())
    }

    #[test]
    fn tdd_047_item7_parent_session_id_populated_across_subagents() -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let now_ts = chrono::Utc::now().timestamp();
        let now_ms = now_ts * 1000;

        // 1) Claude subagent under `<parent_uuid>/subagents/agent-abc123.jsonl`
        let claude_sub_dir = fake_home.path().join(
            ".claude/projects/-Users-dev-aginus/8ef237c2-a151-49f2-b6c9-5e8a0b34232e/subagents",
        );
        fs::create_dir_all(&claude_sub_dir)?;
        fs::write(
            claude_sub_dir.join("agent-abc123.jsonl"),
            r#"{"type":"user","isSidechain":true,"sessionId":"8ef237c2-a151-49f2-b6c9-5e8a0b34232e","agentId":"abc123","cwd":"/tmp/aginus","timestamp":"2026-12-24T10:00:00Z","message":{"role":"user","content":"Audit Swift concurrency safety in HostConnection.swift"}}
{"type":"assistant","isSidechain":true,"sessionId":"8ef237c2-a151-49f2-b6c9-5e8a0b34232e","agentId":"abc123","timestamp":"2026-12-24T10:00:10Z","message":{"role":"assistant","content":"Completed audit of actor isolation in HostConnection.swift."}}
"#,
        )?;

        // 2) Codex subagent with `parent_thread_id` in `session_meta.payload`
        let codex_dir = fake_home.path().join(".codex/sessions/2026/12/24");
        fs::create_dir_all(&codex_dir)?;
        fs::write(
            codex_dir
                .join("rollout-2026-12-24T12-00-00-01a293cb-6632-7283-b2d9-1e17d58b31ba.jsonl"),
            r#"{"type":"session_meta","payload":{"id":"01a293cb-6632-7283-b2d9-1e17d58b31ba","parent_thread_id":"01a29316-2671-7b50-bb80-617303b21cd5","cwd":"/tmp/aginus","source":{"subagent":{"thread_spawn":{"parent_thread_id":"01a29316-2671-7b50-bb80-617303b21cd5"}}}}}
{"type":"event_msg","payload":{"type":"user_message","message":"Inspect Codex subagent parent propagation"}}
{"type":"event_msg","payload":{"type":"agent_message","message":"Checked subagent parent linkage."}}
"#,
        )?;

        // 3) T3 Code subagent linked via `orchestration_v2_projection_subagents`
        let t3_dir = fake_home.path().join(".t3/userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");
        let init_t3 = r#"
            CREATE TABLE projection_projects (project_id TEXT, title TEXT, workspace_root TEXT);
            CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT, project_id TEXT, title TEXT, default_provider TEXT, created_at TEXT, updated_at TEXT, archived_at TEXT, deleted_at TEXT);
            CREATE TABLE orchestration_v2_projection_messages (thread_id TEXT, role TEXT, streaming INTEGER, created_at TEXT, search_text TEXT, payload_json TEXT);
            CREATE TABLE orchestration_v2_projection_subagents (subagent_id TEXT, thread_id TEXT, child_thread_id TEXT, status TEXT);
            INSERT INTO projection_projects VALUES ('p1', 'aginus', '/tmp/aginus');
            INSERT INTO orchestration_v2_projection_threads VALUES ('t3-parent-1', 'p1', 'Main thread', 'claudeAgent', '2026-12-24T12:00:00Z', '2026-12-24T12:00:00Z', NULL, NULL);
            INSERT INTO orchestration_v2_projection_messages VALUES ('t3-parent-1', 'user', 0, '2026-12-24T12:00:00Z', 'Coordinate security audit', NULL);
            INSERT INTO orchestration_v2_projection_threads VALUES ('thread:subagent:child99', 'p1', 'Security audit child', 'claudeAgent', '2026-12-24T12:01:00Z', '2026-12-24T12:01:00Z', NULL, NULL);
            INSERT INTO orchestration_v2_projection_messages VALUES ('thread:subagent:child99', 'user', 0, '2026-12-24T12:01:00Z', 'Run security audit on aginus', NULL);
            INSERT INTO orchestration_v2_projection_subagents VALUES ('sub-1', 't3-parent-1', 'thread:subagent:child99', 'completed');
        "#;
        run_sql(&t3_db, init_t3)?;

        // 4) Hermes subagent with `parent_session_id`
        let hermes_dir = fake_home.path().join(".hermes");
        fs::create_dir_all(&hermes_dir)?;
        let hermes_db = hermes_dir.join("state.db");
        let init_hermes = format!(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, title TEXT, parent_session_id TEXT, cwd TEXT, started_at REAL, ended_at REAL, last_activity_at REAL, archived INTEGER DEFAULT 0);
             CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, timestamp REAL);
             INSERT INTO sessions VALUES ('h-sub-1', 'subagent', 'Hermes child task', 'h-parent-0', '/tmp/aginus', {now_ts}, {now_ts}, {now_ts}, 0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-sub-1', 'user', 'Run hermes child analysis', {now_ts});"
        );
        run_sql(&hermes_db, &init_hermes)?;

        // 5) OpenClaw SQLite subagent with `parent_session_key`
        let oc_dir = fake_home.path().join(".openclaw/agents/main/agent");
        fs::create_dir_all(&oc_dir)?;
        let oc_db = oc_dir.join("openclaw-agent.sqlite");
        let init_oc = format!(
            "CREATE TABLE session_nodes (session_key TEXT, current_session_id TEXT, parent_session_key TEXT, spawned_by TEXT, display_name TEXT, label TEXT, project_id TEXT, status TEXT, archived_at INTEGER, updated_at INTEGER, last_activity_at INTEGER);
             CREATE TABLE session_transcript_fts_content (id INTEGER PRIMARY KEY, c0 TEXT, c1 TEXT, c2 TEXT, c3 TEXT, c4 REAL);
             INSERT INTO session_nodes VALUES ('agent:main:web', 'oc-parent-1', NULL, NULL, 'Parent web', NULL, 'aginus', 'done', NULL, {now_ms}, {now_ms});
             INSERT INTO session_transcript_fts_content VALUES (1, 'Parent orchestrator task', 'oc-parent-1', 'm1', 'user', {now_ms});
             INSERT INTO session_nodes VALUES ('agent:main:subagent:child1', 'oc-sub-1', 'agent:main:web', 'oc-parent-1', 'Child worker', NULL, 'aginus', 'done', NULL, {now_ms}, {now_ms});
             INSERT INTO session_transcript_fts_content VALUES (2, 'Child subagent worker task', 'oc-sub-1', 'm2', 'user', {now_ms});"
        );
        run_sql(&oc_db, &init_oc)?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;
        let list = store.list_recent(&SessionListRequest {
            limit: 50,
            ..Default::default()
        })?;
        let find = |sid: &str| {
            list.iter()
                .find(|s| s.session_id == sid)
                .unwrap_or_else(|| panic!("missing session {sid} in {list:?}"))
        };

        let claude_sub = find("agent-abc123");
        assert!(claude_sub.is_subagent);
        assert_eq!(
            claude_sub.parent_session_id.as_deref(),
            Some("8ef237c2-a151-49f2-b6c9-5e8a0b34232e"),
            "Item 7: Claude subagent must populate parent_session_id"
        );

        let codex_sub = find("01a293cb-6632-7283-b2d9-1e17d58b31ba");
        assert!(codex_sub.is_subagent);
        assert_eq!(
            codex_sub.parent_session_id.as_deref(),
            Some("01a29316-2671-7b50-bb80-617303b21cd5"),
            "Item 7: Codex subagent must populate parent_session_id"
        );

        let t3_sub = find("thread:subagent:child99");
        assert!(t3_sub.is_subagent);
        assert_eq!(
            t3_sub.parent_session_id.as_deref(),
            Some("t3-parent-1"),
            "Item 7: T3 subagent must populate parent_session_id"
        );

        let hermes_sub = find("h-sub-1");
        assert!(hermes_sub.is_subagent);
        assert_eq!(
            hermes_sub.parent_session_id.as_deref(),
            Some("h-parent-0"),
            "Item 7: Hermes subagent must populate parent_session_id"
        );

        let oc_sub = find("oc-sub-1");
        assert!(oc_sub.is_subagent);
        assert_eq!(
            oc_sub.parent_session_id.as_deref(),
            Some("oc-parent-1"),
            "Item 7: OpenClaw subagent must populate parent_session_id"
        );
        Ok(())
    }

    #[test]
    fn tdd_047_item8_legacy_openclaw_jsonl_filters_whatsapp_and_keeps_openclaw_agent() -> Result<()>
    {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let sess_dir = fake_home.path().join(".openclaw/agents/main/sessions");
        fs::create_dir_all(&sess_dir)?;

        let wa_jsonl = sess_dir.join("wa-legacy-01.jsonl");
        let ok_jsonl = sess_dir.join("web-legacy-02.jsonl");
        fs::write(
            &wa_jsonl,
            concat!(
                r#"{"type":"session_start","id":"wa-legacy-01","timestamp":"2026-12-24T11:00:00Z"}"#,
                "\n",
                r#"{"type":"message","timestamp":"2026-12-24T11:00:05Z","message":{"role":"user","content":"legacywasecret999 private message from whatsapp"}}"#,
                "\n",
                r#"{"type":"message","timestamp":"2026-12-24T11:00:10Z","message":{"role":"assistant","content":"Private reply on whatsapp."}}"#,
                "\n",
            ),
        )?;
        fs::write(
            &ok_jsonl,
            concat!(
                r#"{"type":"session_start","id":"web-legacy-02","timestamp":"2026-12-24T11:05:00Z"}"#,
                "\n",
                r#"{"type":"message","timestamp":"2026-12-24T11:05:05Z","message":{"role":"user","content":"Check legacy OpenClaw webchat deployment"}}"#,
                "\n",
                r#"{"type":"message","timestamp":"2026-12-24T11:05:10Z","message":{"role":"assistant","content":"Legacy OpenClaw webchat deployment looks healthy."}}"#,
                "\n",
            ),
        )?;
        fs::write(
            sess_dir.join("sessions.json"),
            serde_json::json!({
                "agent:main:whatsapp:direct:+5511988887777": {
                    "sessionId": "wa-legacy-01",
                    "sessionFile": wa_jsonl,
                    "channel": "whatsapp",
                    "displayName": "Private WhatsApp Legacy"
                },
                "agent:main:webchat:ops": {
                    "sessionId": "web-legacy-02",
                    "sessionFile": ok_jsonl,
                    "channel": "webchat",
                    "displayName": "OpenClaw Ops Legacy"
                }
            })
            .to_string(),
        )?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        let stats = store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;
        assert_eq!(
            stats.total_sessions, 1,
            "Item 8: legacy OpenClaw :whatsapp: session must NOT be indexed, got {:?}",
            stats
        );
        let list = store.list_recent(&SessionListRequest {
            limit: 20,
            ..Default::default()
        })?;
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].session_id, "web-legacy-02");
        assert_eq!(
            list[0].agent, "openclaw/main",
            "Item 8: legacy OpenClaw jsonl must have agent 'openclaw/main', NOT 'droid', got {:?}",
            list[0].agent
        );
        let wa_search = store.search(
            &SessionSearchRequest {
                query: "legacywasecret999".to_owned(),
                limit: 10,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            wa_search.is_empty(),
            "Item 8: legacy OpenClaw :whatsapp: must never appear in search"
        );
        Ok(())
    }

    #[test]
    fn tdd_048_item6_strips_codex_ide_setup_user_action_and_original_request_titles() -> Result<()>
    {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let codex_dir = fake_home.path().join(".codex/sessions/2026/12/25");
        let claude_dir = fake_home.path().join(".claude/projects/-tmp-aginus");
        fs::create_dir_all(&codex_dir)?;
        fs::create_dir_all(&claude_dir)?;

        // 1) Codex IDE setup wrapper -> must extract text after `## My request for Codex:`
        fs::write(
            codex_dir
                .join("rollout-2026-12-25T10-00-00-11111111-1111-1111-1111-111111111111.jsonl"),
            concat!(
                r#"{"type":"session_meta","payload":{"id":"11111111-1111-1111-1111-111111111111","cwd":"/tmp/RadioCafe"}}"#,
                "\n",
                r##"{"type":"event_msg","payload":{"type":"user_message","message":"# Context from my IDE setup:\n\n## Active file: src/page.tsx\n\n## Open tabs:\n- a.txt\n\n## My request for Codex:\nBuild a link validator button for the merge editor page"}}"##,
                "\n",
                r#"{"type":"event_msg","payload":{"type":"agent_message","message":"I will add the validator button in merge-editor."}}"#,
                "\n",
            ),
        )?;

        // 2) Codex `<user_action><context>User initiated a review...` -> skip `<user_action>` and use actual user message
        fs::write(
            codex_dir
                .join("rollout-2026-12-25T10-05-00-22222222-2222-2222-2222-222222222222.jsonl"),
            concat!(
                r#"{"type":"session_meta","payload":{"id":"22222222-2222-2222-2222-222222222222","cwd":"/tmp/amigo-app"}}"#,
                "\n",
                r#"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"<user_action>\n  <context>User initiated a review task. Here's the full review output.</context>\n  <action>review</action>\n  <results>Swapped client IDs</results>\n</user_action>"}]}}"#,
                "\n",
                r#"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Open a GitHub issue for the iOS Google sign-in regression"}]}}"#,
                "\n",
                r#"{"type":"event_msg","payload":{"type":"agent_message","message":"Opening the issue now."}}"#,
                "\n",
            ),
        )?;

        // 3) Claude `Original request\n...` wrapper with AGINUS complementary guidance footer
        fs::write(
            claude_dir.join("claude-orig-req-01.jsonl"),
            concat!(
                r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-25T10:10:00Z","message":{"role":"user","content":"Original request\nEm um layout SwiftUI, qual container empilha as views na vertical?\n\nAGINUS · Complementary guidance\nKeep the user's own voice."}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-25T10:10:05Z","message":{"role":"assistant","content":[{"type":"text","text":"VStack"}]}}"#,
                "\n",
            ),
        )?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;
        let list = store.list_recent(&SessionListRequest {
            limit: 20,
            ..Default::default()
        })?;
        let title_of = |sid: &str| {
            list.iter()
                .find(|s| s.session_id == sid)
                .map(|s| s.title.clone())
                .unwrap_or_default()
        };

        let t1 = title_of("11111111-1111-1111-1111-111111111111");
        assert!(
            t1.starts_with("Build a link validator button")
                && !t1.contains("Context from my IDE setup"),
            "Item 6: IDE setup wrapper must be stripped, got {t1:?}"
        );
        let t2 = title_of("22222222-2222-2222-2222-222222222222");
        assert!(
            t2.starts_with("Open a GitHub issue") && !t2.contains("<user_action>"),
            "Item 6: <user_action> review wrapper must be skipped, got {t2:?}"
        );
        let t3 = title_of("claude-orig-req-01");
        assert!(
            t3.starts_with("Em um layout SwiftUI")
                && !t3.starts_with("Original request")
                && !t3.contains("Complementary guidance"),
            "Item 6: Original request wrapper + AGINUS guidance must be stripped, got {t3:?}"
        );
        Ok(())
    }

    #[test]
    fn tdd_048_item4_low_confidence_accepts_separated_and_transcript_hits_while_rejecting_generic_overlap(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let claude_dir = fake_home.path().join(".claude/projects/-tmp-aginus");
        fs::create_dir_all(&claude_dir)?;

        // Session 1: clear Android hit (matches rare term `android` in title, huge separation over rest)
        fs::write(
            claude_dir.join("sess-android.jsonl"),
            concat!(
                r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-24T10:00:00Z","message":{"role":"user","content":"App Android e release R2"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-24T10:00:10Z","message":{"role":"assistant","content":[{"type":"text","text":"Configurei o build Kotlin Android e o upload para R2."}]}}"#,
                "\n",
            ),
        )?;
        // Session 2: clear native Mac interface hit (`nativa` in title, `mac` and `interface` in transcript)
        fs::write(
            claude_dir.join("sess-mac.jsonl"),
            concat!(
                r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-24T11:00:00Z","message":{"role":"user","content":"UX nativa SwiftUI Apple"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-24T11:00:10Z","message":{"role":"assistant","content":[{"type":"text","text":"Implementei a interface do app de desktop para Mac usando SwiftUI."}]}}"#,
                "\n",
            ),
        )?;
        // Session 3: clear Rust rewrite hit (`Rust` in title, `rewrite` and `project` in transcript)
        fs::write(
            claude_dir.join("sess-rust.jsonl"),
            concat!(
                r#"{"type":"user","cwd":"/tmp/aginus","timestamp":"2026-12-24T12:00:00Z","message":{"role":"user","content":"Reengenharia completa em Rust"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-24T12:00:10Z","message":{"role":"assistant","content":[{"type":"text","text":"We will rewrite the entire project core in Rust for speed and low memory."}]}}"#,
                "\n",
            ),
        )?;
        // Background sessions containing the generic word `maquina` (for false-positive control)
        for i in 0..8 {
            fs::write(
                claude_dir.join(format!("sess-maquina-{i}.jsonl")),
                format!(
                    "{{\"type\":\"user\",\"cwd\":\"/tmp/ops\",\"timestamp\":\"2026-12-20T10:0{i}:00Z\",\"message\":{{\"role\":\"user\",\"content\":\"Verificar espaço em disco e SSH nesta máquina {i}\"}}}}\n\
                     {{\"type\":\"assistant\",\"timestamp\":\"2026-12-20T10:0{i}:10Z\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"A máquina {i} tem disco livre suficiente.\"}}]}}}}\n"
                ),
            )?;
        }

        let store = SessionStore::open_or_create(store_dir.path())?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;

        // 1) "aplicativo para celular android" -> sess-android #1 with low_confidence=false!
        let r_android = store.search_rich(
            &SessionSearchRequest {
                query: "aplicativo para celular android".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(
            r_android.hits.first().map(|h| h.session_id.as_str()),
            Some("sess-android")
        );
        assert!(
            !r_android.low_confidence,
            "Item 4: separated #1 Android match must NOT be flagged low_confidence, got {:?}",
            r_android
        );

        // 2) "interface nativa do mac" -> sess-mac #1 with low_confidence=false!
        let r_mac = store.search_rich(
            &SessionSearchRequest {
                query: "interface nativa do mac".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(
            r_mac.hits.first().map(|h| h.session_id.as_str()),
            Some("sess-mac")
        );
        assert!(
            !r_mac.low_confidence,
            "Item 4: transcript + title match for native mac interface must NOT be low_confidence, got {:?}",
            r_mac
        );

        // 3) "rewrite the project in rust" -> sess-rust #1 with low_confidence=false!
        let r_rust = store.search_rich(
            &SessionSearchRequest {
                query: "rewrite the project in rust".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(
            r_rust.hits.first().map(|h| h.session_id.as_str()),
            Some("sess-rust")
        );
        assert!(
            !r_rust.low_confidence,
            "Item 4: transcript + title match for Rust rewrite must NOT be low_confidence, got {:?}",
            r_rust
        );

        // 4) Control: "aprendizado de máquina" must STILL be low_confidence=true!
        let r_ml = store.search_rich(
            &SessionSearchRequest {
                query: "aprendizado de máquina".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            r_ml.low_confidence,
            "Item 4 control: generic single-word overlap (`máquina`) must remain low_confidence=true, got {:?}",
            r_ml
        );
        Ok(())
    }

    #[test]
    fn tdd_048_item4_long_transcript_beyond_summary_counts_in_coverage() -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let claude_dir = fake_home.path().join(".claude/projects/-tmp-aginus");
        fs::create_dir_all(&claude_dir)?;

        // Put matching terms in turn 3 (beyond the ~320-char stored `summary`, inside Tantivy `body_text`).
        let filler =
            "Initial architecture bootstrap notes and workspace planning details. ".repeat(6);
        let mac_long = format!(
            "{{\"type\":\"user\",\"timestamp\":\"2026-12-24T10:00:00Z\",\"message\":{{\"role\":\"user\",\"content\":\"UX nativa SwiftUI Apple\"}}}}\n\
             {{\"type\":\"assistant\",\"timestamp\":\"2026-12-24T10:00:10Z\",\"message\":{{\"role\":\"assistant\",\"content\":\"{filler}\"}}}}\n\
             {{\"type\":\"user\",\"timestamp\":\"2026-12-24T10:01:00Z\",\"message\":{{\"role\":\"user\",\"content\":\"Construimos a interface nativa do mac com SwiftUI. O aprendizado de maquina ficou para depois.\"}}}}\n"
        );
        fs::write(claude_dir.join("sess-mac-long.jsonl"), mac_long)?;

        let rust_long = format!(
            "{{\"type\":\"user\",\"timestamp\":\"2026-12-24T11:00:00Z\",\"message\":{{\"role\":\"user\",\"content\":\"Reengenharia completa em Rust\"}}}}\n\
             {{\"type\":\"assistant\",\"timestamp\":\"2026-12-24T11:00:10Z\",\"message\":{{\"role\":\"assistant\",\"content\":\"{filler}\"}}}}\n\
             {{\"type\":\"user\",\"timestamp\":\"2026-12-24T11:01:00Z\",\"message\":{{\"role\":\"user\",\"content\":\"We will migrate the entire project codebase into Rust crates.\"}}}}\n"
        );
        fs::write(claude_dir.join("sess-rust-long.jsonl"), rust_long)?;

        let android_short = "{\"type\":\"user\",\"timestamp\":\"2026-12-24T12:00:00Z\",\"message\":{\"role\":\"user\",\"content\":\"App Android e release R2\"}}\n\
             {\"type\":\"assistant\",\"timestamp\":\"2026-12-24T12:00:10Z\",\"message\":{\"role\":\"assistant\",\"content\":\"Empacotando APK para Play Store.\"}}\n";
        fs::write(claude_dir.join("sess-android.jsonl"), android_short)?;

        // Add runner-up sessions so separation alone cannot mask missed body_text terms.
        let other1 = format!(
            "{{\"type\":\"user\",\"timestamp\":\"2026-12-24T09:00:00Z\",\"message\":{{\"role\":\"user\",\"content\":\"Criar guia da interface web\"}}}}\n\
             {{\"type\":\"assistant\",\"timestamp\":\"2026-12-24T09:00:10Z\",\"message\":{{\"role\":\"assistant\",\"content\":\"{filler}\"}}}}\n\
             {{\"type\":\"user\",\"timestamp\":\"2026-12-24T09:01:00Z\",\"message\":{{\"role\":\"user\",\"content\":\"Atualizando interface web.\"}}}}\n"
        );
        fs::write(claude_dir.join("sess-other-ui.jsonl"), other1)?;
        let other2 = format!(
            "{{\"type\":\"user\",\"timestamp\":\"2026-12-24T09:30:00Z\",\"message\":{{\"role\":\"user\",\"content\":\"Núcleo Rust e TUI 2.0\"}}}}\n\
             {{\"type\":\"assistant\",\"timestamp\":\"2026-12-24T09:30:10Z\",\"message\":{{\"role\":\"assistant\",\"content\":\"{filler}\"}}}}\n\
             {{\"type\":\"user\",\"timestamp\":\"2026-12-24T09:31:00Z\",\"message\":{{\"role\":\"user\",\"content\":\"TUI em Rust.\"}}}}\n"
        );
        fs::write(claude_dir.join("sess-other-rust.jsonl"), other2)?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;

        let r_mac = store.search_rich(
            &SessionSearchRequest {
                query: "interface nativa do mac".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(
            r_mac.hits.first().map(|h| h.session_id.as_str()),
            Some("sess-mac-long")
        );
        assert!(
            !r_mac.low_confidence,
            "Item 4: terms in full Tantivy body_text beyond 260-char summary must clear low_confidence, got {:?}",
            r_mac
        );

        let r_rust = store.search_rich(
            &SessionSearchRequest {
                query: "rewrite the project in rust".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(
            r_rust.hits.first().map(|h| h.session_id.as_str()),
            Some("sess-rust-long")
        );
        assert!(
            !r_rust.low_confidence,
            "Item 4: project + rust in full Tantivy body_text beyond 260-char summary must clear low_confidence, got {:?}",
            r_rust
        );

        let r_android = store.search_rich(
            &SessionSearchRequest {
                query: "aplicativo para celular android".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(
            r_android.hits.first().map(|h| h.session_id.as_str()),
            Some("sess-android")
        );
        assert!(!r_android.low_confidence);

        let r_ml = store.search_rich(
            &SessionSearchRequest {
                query: "aprendizado de máquina".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            r_ml.low_confidence,
            "Item 4: stray 1x deep body mention with zero title/summary anchor must stay low_confidence=true, got {:?}",
            r_ml
        );
        Ok(())
    }

    #[test]
    fn tdd_0412_item1_sessions_mask_tables_suffixes_phrases_and_cli_commands() -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let claude_dir = fake_home.path().join(".claude/projects/-tmp-secrets");
        fs::create_dir_all(&claude_dir)?;

        let jsonl = concat!(
            "{\"type\":\"user\",\"timestamp\":\"2026-12-25T10:00:00Z\",\"message\":{\"role\":\"user\",\"content\":\"| servico | senha |\\n|---|---|\\n| prod | TableLeak9911 |\"}}\n",
            "{\"type\":\"assistant\",\"timestamp\":\"2026-12-25T10:00:10Z\",\"message\":{\"role\":\"assistant\",\"content\":\"SENHA_BANCO=BancoLeak8822 MINHA_APP_SECRET_KEY_V2=KeyLeak7733 mysql -u root -pMysqlLeak6644 sshpass -p SshLeak5555 curl -u admin:CurlLeak4466 redis-cli -a RedisLeak3377 <password>XmlLeak2288</password> use a senha PhraseLeak1199 para entrar\"}}\n"
        );
        fs::write(claude_dir.join("sess-secrets.jsonl"), jsonl)?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;

        let listed = store.list_recent(&SessionListRequest {
            recent_days: Some(30),
            limit: 10,
            ..Default::default()
        })?;
        assert_eq!(listed.len(), 1);
        let hit = &listed[0];
        let combined = format!("{} || {}", hit.title, hit.summary);
        for leaked in [
            "TableLeak9911",
            "BancoLeak8822",
            "KeyLeak7733",
            "MysqlLeak6644",
            "SshLeak5555",
            "CurlLeak4466",
            "RedisLeak3377",
            "XmlLeak2288",
            "PhraseLeak1199",
        ] {
            assert!(
                !combined.contains(leaked),
                "Item 1: secret {leaked:?} leaked in session list title/summary: {combined}"
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_048_item1b_incremental_sqlite_rereads_only_modified_rows_and_preserves_old_sessions(
    ) -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let t3_dir = fake_home.path().join(".t3/userdata");
        let oc_dir = fake_home.path().join(".openclaw/agents/dev/agent");
        fs::create_dir_all(&t3_dir)?;
        fs::create_dir_all(&oc_dir)?;

        let t3_db = t3_dir.join("statev2.sqlite");
        run_sql(
            &t3_db,
            r#"CREATE TABLE projection_projects (
                project_id TEXT PRIMARY KEY,
                title TEXT,
                workspace_root TEXT NOT NULL
            );
            CREATE TABLE orchestration_v2_projection_threads (
                thread_id TEXT PRIMARY KEY,
                project_id TEXT,
                title TEXT,
                default_provider TEXT,
                archived_at TEXT,
                created_at TEXT,
                updated_at TEXT,
                deleted_at TEXT
            );
            CREATE TABLE orchestration_v2_projection_messages (
                message_id TEXT PRIMARY KEY,
                thread_id TEXT,
                role TEXT,
                search_text TEXT,
                payload_json TEXT,
                streaming INTEGER DEFAULT 0,
                created_at TEXT
            );
            INSERT INTO projection_projects VALUES ('p1', 'alpha', '/tmp/alpha');
            INSERT INTO orchestration_v2_projection_threads VALUES
                ('th-old', 'p1', 'Old untouched thread', 'claudeAgent', NULL, '2026-12-20T10:00:00Z', '2026-12-20T10:05:00Z', NULL),
                ('th-del', 'p1', 'Thread to delete', 'claudeAgent', NULL, '2026-12-20T11:00:00Z', '2026-12-20T11:05:00Z', NULL);
            INSERT INTO orchestration_v2_projection_messages VALUES
                ('m1', 'th-old', 'user', 'Keep original quantum scheduler design', NULL, 0, '2026-12-20T10:01:00Z'),
                ('m1a', 'th-old', 'assistant', 'Keeping scheduler design intact.', NULL, 0, '2026-12-20T10:02:00Z'),
                ('m2', 'th-del', 'user', 'Temporary scratchpad conversation', NULL, 0, '2026-12-20T11:01:00Z'),
                ('m2a', 'th-del', 'assistant', 'Done.', NULL, 0, '2026-12-20T11:02:00Z');"#,
        )?;

        let oc_db = oc_dir.join("openclaw-agent.sqlite");
        run_sql(
            &oc_db,
            r#"CREATE TABLE session_nodes (
                current_session_id TEXT PRIMARY KEY,
                session_key TEXT,
                display_name TEXT,
                updated_at INTEGER,
                archived_at INTEGER
            );
            CREATE TABLE transcript_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                message_role TEXT,
                event_json TEXT,
                created_at INTEGER
            );
            INSERT INTO session_nodes VALUES
                ('oc-old', 'agent:dev:main', 'Old OpenClaw session', 1766225100000, NULL);
            INSERT INTO transcript_events (session_id, message_role, event_json, created_at) VALUES
                ('oc-old', 'user', '{"role":"user","content":"Original preserved OpenClaw notes"}', 1766224805000),
                ('oc-old', 'assistant', '{"role":"assistant","content":"Saved those notes."}', 1766224810000);"#,
        )?;

        let store = SessionStore::open_or_create(store_dir.path())?;
        let st1 = store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;
        assert_eq!(st1.total_sessions, 3);

        // Read persisted watermarks and exact per-row stamps for incremental delta test
        let (t3_wm, t3_prev_rs, oc_wm, oc_prev_rs) = {
            let g = store.inner.lock().unwrap();
            // Looked up by kind: Windows accepts the same path written with either separator.
            let key_of = |kind: &str| {
                let mut keys = g.meta.db_watermarks.keys();
                keys.find(|key| key.starts_with(kind)).cloned()
            };
            let t3_k = key_of("t3::").expect("t3 key persisted");
            let oc_k = key_of("openclaw::").expect("openclaw key persisted");
            (
                *g.meta
                    .db_watermarks
                    .get(&t3_k)
                    .expect("t3 watermark persisted"),
                g.meta
                    .db_row_stamps
                    .get(&t3_k)
                    .cloned()
                    .expect("t3 row stamps persisted"),
                *g.meta
                    .db_watermarks
                    .get(&oc_k)
                    .expect("openclaw watermark persisted"),
                g.meta
                    .db_row_stamps
                    .get(&oc_k)
                    .cloned()
                    .expect("openclaw row stamps persisted"),
            )
        };

        std::thread::sleep(Duration::from_millis(20));
        run_sql(
            &t3_db,
            r#"UPDATE orchestration_v2_projection_threads
               SET deleted_at = '2026-12-25T09:00:00Z' WHERE thread_id = 'th-del';
               INSERT INTO orchestration_v2_projection_threads VALUES
                  ('th-new', 'p1', 'Brand new incremental thread', 'claudeAgent', NULL, '2026-12-25T09:05:00Z', '2026-12-25T09:06:00Z', NULL);
               INSERT INTO orchestration_v2_projection_messages VALUES
                  ('m3', 'th-new', 'user', 'Incremental row sync for T3 database', NULL, 0, '2026-12-25T09:05:30Z'),
                  ('m3a', 'th-new', 'assistant', 'Synced incrementally.', NULL, 0, '2026-12-25T09:05:45Z');"#,
        )?;
        run_sql(
            &oc_db,
            r#"INSERT INTO session_nodes VALUES
                  ('oc-new', 'agent:dev:sub', 'Fresh OpenClaw delta', 1766653600000, NULL);
               INSERT INTO transcript_events (session_id, message_role, event_json, created_at) VALUES
                  ('oc-new', 'user', '{"role":"user","content":"Only this new OpenClaw row should be read"}', 1766653550000),
                  ('oc-new', 'assistant', '{"role":"assistant","content":"Confirmed incremental read."}', 1766653560000);"#,
        )?;

        // Verify incremental parsers ONLY return the changed row (`full_replace == false`)
        let empty_repos = HashMap::new();
        let t3_delta = parsers::parse_t3_sqlite_incremental(
            &t3_db,
            &empty_repos,
            Some(t3_wm),
            Some(&t3_prev_rs),
        )?;
        assert!(!t3_delta.full_replace, "T3 must use incremental delta mode");
        assert_eq!(
            t3_delta.records.len(),
            1,
            "T3 incremental parser must only re-read the 1 new thread, not th-old"
        );
        assert_eq!(t3_delta.records[0].session_id, "th-new");
        assert!(
            t3_delta.deleted_ids.iter().any(|id| id == "t3::th-del"),
            "deleted T3 thread must appear in deleted_ids, got {:?}",
            t3_delta.deleted_ids
        );
        assert!(
            !t3_delta.deleted_ids.iter().any(|id| id == "t3::th-old"),
            "untouched T3 thread must NOT be deleted"
        );

        let oc_delta = parsers::parse_openclaw_sqlite_incremental(
            &oc_db,
            "dev",
            &empty_repos,
            Some(oc_wm),
            Some(&oc_prev_rs),
        )?;
        assert!(
            !oc_delta.full_replace,
            "OpenClaw must use incremental delta mode"
        );
        assert_eq!(
            oc_delta.records.len(),
            1,
            "OpenClaw incremental parser must only re-read oc-new, not oc-old"
        );
        assert_eq!(oc_delta.records[0].session_id, "oc-new");
        assert!(oc_delta.deleted_ids.is_empty());

        // Run incremental index update through SessionStore: old untouched sessions preserved,
        // new sessions indexed, deleted session pruned!
        let st2 = store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;
        assert_eq!(st2.total_sessions, 4);
        let listed = store.list_recent(&SessionListRequest {
            limit: 20,
            ..Default::default()
        })?;
        let ids: HashSet<&str> = listed.iter().map(|s| s.session_id.as_str()).collect();
        assert!(ids.contains("th-old"), "untouched T3 row must remain");
        assert!(ids.contains("th-new"), "new T3 row must be indexed");
        assert!(!ids.contains("th-del"), "deleted T3 row must be pruned");
        assert!(ids.contains("oc-old"), "untouched OpenClaw row must remain");
        assert!(ids.contains("oc-new"), "new OpenClaw row must be indexed");
        Ok(())
    }

    #[test]
    fn tdd_048_item1a_background_refresh_returns_immediately_without_blocking() -> Result<()> {
        let store_dir = tempdir()?;
        let fake_home = tempdir()?;
        let claude_dir = fake_home.path().join(".claude/projects/-tmp-bgtest");
        fs::create_dir_all(&claude_dir)?;

        fs::write(
            claude_dir.join("initial-01.jsonl"),
            concat!(
                r#"{"type":"user","cwd":"/tmp/bgtest","timestamp":"2026-12-24T10:00:00Z","message":{"role":"user","content":"Initial indexed session"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-24T10:00:05Z","message":{"role":"assistant","content":[{"type":"text","text":"Initial reply."}]}}"#,
                "\n",
            ),
        )?;

        let store = Arc::new(SessionStore::open_or_create(store_dir.path())?);
        store.index_all_in_home(&SessionDiscoverConfig::default(), fake_home.path())?;

        // Write a second session after initial index
        fs::write(
            claude_dir.join("later-02.jsonl"),
            concat!(
                r#"{"type":"user","cwd":"/tmp/bgtest","timestamp":"2026-12-25T10:00:00Z","message":{"role":"user","content":"Background refreshed session zebra"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-25T10:00:05Z","message":{"role":"assistant","content":[{"type":"text","text":"Zebra reply."}]}}"#,
                "\n",
            ),
        )?;

        // Trigger non-blocking background refresh with Duration::ZERO cooldown
        let t0 = std::time::Instant::now();
        let (_ts, started_bg) = store.trigger_background_refresh_in_home(
            SessionDiscoverConfig::default(),
            fake_home.path().to_path_buf(),
            Duration::ZERO,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(started_bg, "background refresh should be triggered");
        assert!(
            elapsed_ms < 50.0,
            "Item 1a: trigger_background_refresh must return immediately (<50ms), took {elapsed_ms:.1}ms"
        );

        // Immediate read must succeed without blocking
        let immediate = store.list_recent(&SessionListRequest {
            limit: 10,
            ..Default::default()
        })?;
        assert!(!immediate.is_empty());

        // The worker writes to disk, which an antivirus or a busy machine can slow down a lot
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        let mut found_new = false;
        while std::time::Instant::now() < deadline {
            if !store.is_refreshing() {
                let after = store.list_recent(&SessionListRequest {
                    limit: 10,
                    ..Default::default()
                })?;
                if after.iter().any(|s| s.session_id == "later-02") {
                    found_new = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(
            found_new,
            "Item 1a: background refresh must eventually index new session `later-02`"
        );
        Ok(())
    }

    #[test]
    fn tdd_0412_item6a_unwraps_pasted_content_claude_titles() -> Result<()> {
        let dir = tempdir()?;
        let claude_dir = dir.path().join("-Users-dev-arvor-intelligence");
        fs::create_dir_all(&claude_dir)?;
        let f1 = claude_dir.join("sess-pasted-1.jsonl");
        fs::write(
            &f1,
            concat!(
                r#"{"type":"user","cwd":"/tmp/intelligence","timestamp":"2026-12-25T10:00:00Z","message":{"role":"user","content":"\n\n<pasted_content id=\"b637\">\nDeixar os logins funcionando com Convex Auth em dev e produção.\n</pasted_content id=\"b637\">\n\nMe avise se precisar de algo."}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-25T10:00:05Z","message":{"role":"assistant","content":[{"type":"text","text":"Vou verificar o Convex Auth."}]}}"#,
                "\n",
            ),
        )?;
        let f2 = claude_dir.join("sess-pasted-2.jsonl");
        fs::write(
            &f2,
            concat!(
                r#"{"type":"user","cwd":"/tmp/intelligence","timestamp":"2026-12-25T10:01:00Z","message":{"role":"user","content":"<pasted_content id=\"a1b2\">/goal Corrigir pipeline de login</pasted_content>"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-25T10:01:05Z","message":{"role":"assistant","content":[{"type":"text","text":"Ok."}]}}"#,
                "\n",
            ),
        )?;

        let mut known = HashMap::new();
        known.insert("intelligence".to_owned(), "intelligence".to_owned());

        let r1 = parsers::parse_claude_jsonl(&f1, &known)?.expect("parsed f1");
        assert!(
            !r1.title.contains("<pasted_content")
                && !r1.title.contains("</pasted_content")
                && r1.title.starts_with("Deixar os logins funcionando"),
            "Item 6a: <pasted_content id=...> wrapper must be stripped from title, got {:?}",
            r1.title
        );
        assert!(
            !r1.transcript.contains("<pasted_content")
                && !r1.transcript.contains("</pasted_content"),
            "Item 6a: <pasted_content> tags must not remain in transcript: {:?}",
            r1.transcript
        );

        let r2 = parsers::parse_claude_jsonl(&f2, &known)?.expect("parsed f2");
        assert!(
            !r2.title.contains("<pasted_content")
                && !r2.title.contains("</pasted_content")
                && r2.title.contains("Corrigir pipeline de login"),
            "Item 6a: <pasted_content> wrapper around /goal prompt must be stripped, got {:?}",
            r2.title
        );
        Ok(())
    }

    #[test]
    fn tdd_0415_item1_session_summary_does_not_bleed_table_columns_into_reply() -> Result<()> {
        let dir = tempdir()?;
        let claude_dir = dir.path().join("-Users-dev-arvor-demo");
        fs::create_dir_all(&claude_dir)?;
        let f = claude_dir.join("sess-table-reply.jsonl");
        let user_msg = "Resultado dos testes:\n| suite | pass | fail |\n|---|---|---|\n| interface | todas | nenhuma |";
        let assistant_msg = "suite validada com sucesso";
        fs::write(
            &f,
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "type": "user",
                    "sessionId": "sess-table-reply",
                    "cwd": "/tmp/demo",
                    "timestamp": "2026-12-26T01:00:00Z",
                    "message": {"role": "user", "content": user_msg}
                }),
                serde_json::json!({
                    "type": "assistant",
                    "sessionId": "sess-table-reply",
                    "cwd": "/tmp/demo",
                    "timestamp": "2026-12-26T01:00:05Z",
                    "message": {"role": "assistant", "content": assistant_msg}
                }),
            ),
        )?;

        let mut known = HashMap::new();
        known.insert("demo".to_owned(), "demo".to_owned());
        let rec = parsers::parse_claude_jsonl(&f, &known)?.expect("parsed session");
        let mut hits = vec![SessionHit {
            id: rec.id.clone(),
            session_id: rec.session_id.clone(),
            agent: rec.agent.clone(),
            repo: rec.repo.clone(),
            title: rec.title.clone(),
            summary: rec.summary.clone(),
            timestamp: rec.timestamp,
            timestamp_iso: rec.timestamp_iso.clone(),
            score: 1.0,
            turn_count: rec.turn_count,
            files_touched: rec.files_touched.clone(),
            checkpoint_id: rec.checkpoint_id.clone(),
            branch: rec.branch.clone(),
            source_path: rec.source_path.clone(),
            archived: false,
            working: false,
            is_subagent: false,
            parent_session_id: None,
            linked_session_ids: Vec::new(),
            ..Default::default()
        }];
        mask_secrets(&mut hits);
        let summary = &hits[0].summary;
        assert!(
            !summary.contains("[REDACTED_SECRET]"),
            "Item 1: harmless test table + assistant reply must not be redacted in summary: {summary:?}"
        );
        assert!(
            summary.contains("todas") && summary.contains("suite validada"),
            "Item 1: summary must keep both table text and reply intact: {summary:?}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0416_item1c_stale_session_meta_reparses_summary_on_redaction_rule_upgrade() -> Result<()>
    {
        let dir = tempdir()?;
        let data_dir = dir.path().join("sessions");
        let fake_home = dir.path().join("home");
        let claude_dir = fake_home.join(".claude/projects/-Users-dev-demo");
        fs::create_dir_all(&claude_dir)?;
        let f = claude_dir.join("sess-upgrade.jsonl");
        fs::write(
            &f,
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "type": "user",
                    "sessionId": "sess-upgrade",
                    "cwd": "/tmp/demo",
                    "timestamp": "2026-12-26T02:00:00Z",
                    "message": {"role": "user", "content": "Tabela:\n| suite | pass | fail |\n|---|---|---|\n| interface | todas | nenhuma |"}
                }),
                serde_json::json!({
                    "type": "assistant",
                    "sessionId": "sess-upgrade",
                    "cwd": "/tmp/demo",
                    "timestamp": "2026-12-26T02:00:05Z",
                    "message": {"role": "assistant", "content": "suite validada"}
                }),
            ),
        )?;

        let cfg = SessionDiscoverConfig {
            sources: vec!["claude".to_owned()],
            ..Default::default()
        };
        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&cfg, &fake_home)?;

        // Simulate a 0.4.14 session store: keep the exact same file fingerprint, overwrite the
        // stored summary with the old ` | A: ` + over-masked `[REDACTED_SECRET]`, and omit
        // `redaction_rule_version` from `session_meta.json`.
        {
            let guard = store.inner.lock().unwrap();
            let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 20_000_000)?;
            let searcher = guard.reader.searcher();
            let docs = searcher.search(&AllQuery, &TopDocs::with_limit(10).order_by_score())?;
            assert_eq!(docs.len(), 1);
            let old_doc: TantivyDocument = searcher.doc(docs[0].1)?;
            let orig_source_key = guard
                .meta
                .fingerprints
                .keys()
                .next()
                .expect("indexed source key")
                .clone();
            let payload_str = old_doc
                .get_first(guard.fields.payload)
                .and_then(|v| v.as_str())
                .unwrap();
            let mut rec: SessionRecord = serde_json::from_str(payload_str)?;
            rec.summary = "U: Tabela: | suite | pass | fail | | interface | [REDACTED_SECRET] | nenhuma | | A: suite validada".to_owned();
            writer.delete_all_documents()?;
            let mut new_doc = TantivyDocument::new();
            new_doc.add_text(guard.fields.id, &rec.id);
            new_doc.add_text(guard.fields.source_key, &orig_source_key);
            new_doc.add_text(guard.fields.agent_ci, rec.agent.to_lowercase());
            new_doc.add_text(guard.fields.repo_ci, rec.repo.to_lowercase());
            new_doc.add_i64(guard.fields.timestamp, rec.timestamp);
            new_doc.add_text(guard.fields.payload, serde_json::to_string(&rec)?);
            new_doc.add_text(guard.fields.title_text, &rec.title);
            new_doc.add_text(guard.fields.body_text, &rec.summary);
            writer.add_document(new_doc)?;
            writer.commit()?;
            guard.reader.reload()?;
            let meta_path = data_dir.join(META_FILENAME);
            let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
            meta_val
                .as_object_mut()
                .unwrap()
                .remove("redaction_rule_version");
            fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;
        }
        drop(store);

        // Reopen with the new version and run `index_all_in_home`: even though the JSONL mtime/size
        // did NOT change, the outdated `redaction_rule_version` MUST force re-parsing so the old
        // ` | A: ` and false `[REDACTED_SECRET]` disappear!
        let reopened = SessionStore::open_or_create(&data_dir)?;
        let stats = reopened.index_all_in_home(&cfg, &fake_home)?;
        assert!(
            stats.sources_updated >= 1,
            "Item 1c: outdated redaction_rule_version must re-parse unchanged sources, got {stats:?}"
        );
        let hits = reopened.list_recent(&SessionListRequest {
            limit: 10,
            ..Default::default()
        })?;
        assert_eq!(hits.len(), 1);
        assert!(
            !hits[0].summary.contains(" | A:")
                && !hits[0].summary.contains("[REDACTED_SECRET]")
                && hits[0].summary.contains("todas"),
            "Item 1c: upgraded session summary must replace stale ` | A:` and false mask, got {:?}",
            hits[0].summary
        );
        Ok(())
    }

    #[test]
    fn tdd_0419_item2a_stale_session_dual_command_summary_masked_on_first_read_before_bg_refresh(
    ) -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("sessions");
        let fake_home = dir.path().join("home");
        let claude_dir = fake_home.join(".claude/projects/-Users-dev-demo");
        fs::create_dir_all(&claude_dir)?;
        let f = claude_dir.join("sess-dual.jsonl");
        fs::write(
            &f,
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "type": "user",
                    "sessionId": "sess-dual",
                    "cwd": "/tmp/demo",
                    "timestamp": "2026-12-26T02:00:00Z",
                    "message": {"role": "user", "content": "Rode sqlcmd -U sa -P ZxFirstSess11"}
                }),
                serde_json::json!({
                    "type": "assistant",
                    "sessionId": "sess-dual",
                    "cwd": "/tmp/demo",
                    "timestamp": "2026-12-26T02:00:05Z",
                    "message": {"role": "assistant", "content": "Executei sqlcmd -U sa -P ZxSecondSess22"}
                }),
            ),
        )?;

        let cfg = SessionDiscoverConfig {
            sources: vec!["claude".to_owned()],
            ..Default::default()
        };
        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&cfg, &fake_home)?;

        // Simulate a stale 0.4.15 store with >25 tracked sources (so background refresh runs
        // asynchronously) whose stored summary still holds unredacted `U: sqlcmd ... · A: sqlcmd ...`.
        {
            let guard = store.inner.lock().unwrap();
            let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 20_000_000)?;
            let searcher = guard.reader.searcher();
            let docs = searcher.search(&AllQuery, &TopDocs::with_limit(10).order_by_score())?;
            let old_doc: TantivyDocument = searcher.doc(docs[0].1)?;
            let orig_source_key = guard
                .meta
                .fingerprints
                .keys()
                .next()
                .expect("indexed source key")
                .clone();
            let payload_str = old_doc
                .get_first(guard.fields.payload)
                .and_then(|v| v.as_str())
                .unwrap();
            let mut rec: SessionRecord = serde_json::from_str(payload_str)?;
            rec.title = "Rode sqlcmd -U sa -P ZxFirstSess11".to_owned();
            rec.summary =
                "U: Rode sqlcmd -U sa -P ZxFirstSess11 · A: Executei sqlcmd -U sa -P ZxSecondSess22"
                    .to_owned();
            writer.delete_all_documents()?;
            let mut new_doc = TantivyDocument::new();
            new_doc.add_text(guard.fields.id, &rec.id);
            new_doc.add_text(guard.fields.source_key, &orig_source_key);
            new_doc.add_text(guard.fields.agent_ci, rec.agent.to_lowercase());
            new_doc.add_text(guard.fields.repo_ci, rec.repo.to_lowercase());
            new_doc.add_i64(guard.fields.timestamp, rec.timestamp);
            new_doc.add_text(guard.fields.payload, serde_json::to_string(&rec)?);
            new_doc.add_text(guard.fields.title_text, &rec.title);
            new_doc.add_text(guard.fields.body_text, &rec.summary);
            writer.add_document(new_doc)?;
            writer.commit()?;
            guard.reader.reload()?;
            let meta_path = data_dir.join(META_FILENAME);
            let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
            meta_val
                .as_object_mut()
                .unwrap()
                .remove("redaction_rule_version");
            fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;
        }
        drop(store);

        // Immediately reading BEFORE background refresh completes MUST mask BOTH occurrences
        // in title & summary on the VERY FIRST call!
        let reopened = SessionStore::open_or_create(&data_dir)?;
        let listed = reopened.list_recent(&SessionListRequest {
            limit: 10,
            ..Default::default()
        })?;
        assert_eq!(listed.len(), 1);
        assert!(
            !listed[0].title.contains("ZxFirstSess11")
                && !listed[0].summary.contains("ZxFirstSess11")
                && !listed[0].summary.contains("ZxSecondSess22"),
            "Item 2a: first list_recent before bg refresh leaked secret: title={:?} summary={:?}",
            listed[0].title,
            listed[0].summary
        );

        let searched = reopened.search_rich(
            &SessionSearchRequest {
                query: "sqlcmd".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert!(!searched.hits.is_empty());
        for h in &searched.hits {
            assert!(
                !h.title.contains("ZxFirstSess11")
                    && !h.summary.contains("ZxFirstSess11")
                    && !h.summary.contains("ZxSecondSess22"),
                "Item 2a: first search_rich before bg refresh leaked secret: title={:?} summary={:?}",
                h.title,
                h.summary
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_0423_item2_60_sessions_first_call_after_upgrade_zero_leaks() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("sessions");
        let fake_home = dir.path().join("home");
        let claude_proj = fake_home.join(".claude").join("projects").join("demo");
        fs::create_dir_all(&claude_proj)?;

        // Create 65 sessions (>25 sync threshold) so opening with a newer REDACTION_RULE_VERSION
        // simulates the exact >=60-session async upgrade window reported in Item 2.
        for i in 0..64 {
            fs::write(
                claude_proj.join(format!("filler-{i:03}.jsonl")),
                format!(
                    concat!(
                        r#"{{"type":"user","cwd":"/tmp/demo","timestamp":"2026-12-26T01:{:02}:00Z","message":{{"role":"user","content":"Normal engineering work task number {}"}}}}"#,
                        "\n",
                        r#"{{"type":"assistant","timestamp":"2026-12-26T01:{:02}:05Z","message":{{"role":"assistant","content":"Completed normal engineering work task number {} successfully."}}}}"#,
                        "\n"
                    ),
                    i % 60,
                    i,
                    i % 60,
                    i
                ),
            )?;
        }
        let target_file = claude_proj.join("target-065.jsonl");
        fs::write(
            &target_file,
            concat!(
                r#"{"type":"user","cwd":"/tmp/demo","timestamp":"2026-12-27T01:00:00Z","message":{"role":"user","content":"Run curl -u \"admin:ZxSessEscA\\\";ZxSessEscB\" x and http --auth \"app:ZxSessHttpA\\\" ZxSessHttpB\" x"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-27T01:00:05Z","message":{"role":"assistant","content":"Stored DB_PASSWORD='ZxSessDbA & ZxSessDbB'"}}"#,
                "\n",
            ),
        )?;

        let store = SessionStore::open_or_create(&data_dir)?;
        let cfg = SessionDiscoverConfig::default();
        store.index_all_in_home(&cfg, &fake_home)?;

        // Overwrite target-065 in Tantivy with the exact stale 0.4.21 half-redacted summary
        // and downgrade persisted redaction_rule_version to 8.
        {
            let guard = store.inner.lock().unwrap();
            let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 20_000_000)?;
            let searcher = guard.reader.searcher();
            let mut target_rec: Option<(SessionRecord, String)> = None;
            let docs = searcher.search(
                &tantivy::query::AllQuery,
                &tantivy::collector::TopDocs::with_limit(200).order_by_score(),
            )?;
            for (_, addr) in docs {
                let doc: TantivyDocument = searcher.doc(addr)?;
                let payload_str = doc
                    .get_first(guard.fields.payload)
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();
                let sk = doc
                    .get_first(guard.fields.source_key)
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_owned();
                if let Ok(rec) = serde_json::from_str::<SessionRecord>(payload_str) {
                    if rec.source_path.ends_with("target-065.jsonl") {
                        target_rec = Some((rec, sk));
                        break;
                    }
                }
            }
            let (mut rec, sk) = target_rec.expect("target-065 indexed");
            // Exact artifacts saved by 0.4.21 (stripped backslash before closing quote + truncated DB_PASSWORD):
            rec.title = r#"Run curl -u "admin:[REDACTED_SECRET]";ZxSessEscB" x"#.to_owned();
            rec.summary = r#"U: Run curl -u "admin:[REDACTED_SECRET]";ZxSessEscB" x and http --auth "app:[REDACTED_SECRET]" ZxSessHttpB" x · A: Stored DB_PASSWORD='ZxSessDbA & ZxSessDbB…"#.to_owned();
            writer.delete_term(Term::from_field_text(guard.fields.id, &rec.id));
            let mut new_doc = TantivyDocument::new();
            new_doc.add_text(guard.fields.id, &rec.id);
            new_doc.add_text(guard.fields.source_key, &sk);
            new_doc.add_text(guard.fields.agent_ci, rec.agent.to_lowercase());
            new_doc.add_text(guard.fields.repo_ci, rec.repo.to_lowercase());
            new_doc.add_i64(guard.fields.timestamp, rec.timestamp);
            new_doc.add_text(guard.fields.payload, serde_json::to_string(&rec)?);
            new_doc.add_text(guard.fields.title_text, &rec.title);
            new_doc.add_text(guard.fields.body_text, &rec.summary);
            writer.add_document(new_doc)?;
            writer.commit()?;
            guard.reader.reload()?;
            let meta_path = data_dir.join(META_FILENAME);
            let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path)?)?;
            meta_val
                .as_object_mut()
                .unwrap()
                .insert("redaction_rule_version".to_owned(), serde_json::json!(8));
            fs::write(&meta_path, serde_json::to_vec(&meta_val)?)?;
        }
        drop(store);

        // Reopen with current version (WITHOUT running background refresh yet — simulates the
        // exact 0.25s..1.5s first-call window on 60..400 sessions!).
        let reopened = SessionStore::open_or_create(&data_dir)?;
        assert!(reopened.is_redaction_outdated());

        let listed = reopened.list_recent(&SessionListRequest {
            limit: 500,
            ..Default::default()
        })?;
        assert_eq!(listed.len(), 65);
        for h in &listed {
            for sec in ["ZxSessEscB", "ZxSessHttpB", "ZxSessDbA", "ZxSessDbB"] {
                assert!(
                    !h.title.contains(sec) && !h.summary.contains(sec),
                    "Item 2 first list_recent leaked {sec:?}: title={:?} summary={:?}",
                    h.title,
                    h.summary
                );
            }
        }

        let searched = reopened.search_rich(
            &SessionSearchRequest {
                query: "curl".to_owned(),
                limit: 10,
                ..Default::default()
            },
            &[],
        )?;
        for h in &searched.hits {
            for sec in ["ZxSessEscB", "ZxSessHttpB", "ZxSessDbA", "ZxSessDbB"] {
                assert!(
                    !h.title.contains(sec) && !h.summary.contains(sec),
                    "Item 2 first search_rich leaked {sec:?}: title={:?} summary={:?}",
                    h.title,
                    h.summary
                );
            }
        }
        Ok(())
    }

    #[test]
    fn tdd_0426_sessions_search_boosts_fresher_sessions_without_breaking_low_confidence(
    ) -> Result<()> {
        let dir = tempdir()?;
        let store_dir = dir.path().join("sessions");
        let fake_home = dir.path().join("home");
        let fake_claude = fake_home.join(".claude/projects/-tmp-demo");
        fs::create_dir_all(&fake_claude)?;

        let now = chrono::Utc::now();
        let ts_old = (now - chrono::Duration::days(150)).to_rfc3339();
        let ts_new = (now - chrono::Duration::minutes(30)).to_rfc3339();
        let ts_now = (now - chrono::Duration::minutes(1)).to_rfc3339();

        // Alphabetically FIRST session id (`aaa-...`) is 150 days old
        let old_path = fake_claude.join("aaa-old-session.jsonl");
        fs::write(
            &old_path,
            format!(
                "{{\"type\":\"user\",\"timestamp\":\"{ts_old}\",\"cwd\":\"/tmp/demo\",\"message\":{{\"role\":\"user\",\"content\":\"investigar vazamento de memoria no websocket do daemon\"}}}}\n\
                 {{\"type\":\"assistant\",\"timestamp\":\"{ts_old}\",\"message\":{{\"role\":\"assistant\",\"content\":\"Corrigimos o vazamento de memoria no websocket do daemon limitando a fila.\"}}}}\n"
            ),
        )?;
        // Alphabetically LAST session id (`zzz-...`) is 30 minutes old with equivalent text
        let new_path = fake_claude.join("zzz-fresh-session.jsonl");
        fs::write(
            &new_path,
            format!(
                "{{\"type\":\"user\",\"timestamp\":\"{ts_new}\",\"cwd\":\"/tmp/demo\",\"message\":{{\"role\":\"user\",\"content\":\"investigar vazamento de memoria no websocket do daemon\"}}}}\n\
                 {{\"type\":\"assistant\",\"timestamp\":\"{ts_new}\",\"message\":{{\"role\":\"assistant\",\"content\":\"Corrigimos o vazamento de memoria no websocket do daemon limitando a fila.\"}}}}\n"
            ),
        )?;
        // Brand-new unrelated session (1 minute ago) must NOT clear low_confidence
        let unrelated_path = fake_claude.join("zzz-unrelated-now.jsonl");
        fs::write(
            &unrelated_path,
            format!(
                "{{\"type\":\"user\",\"timestamp\":\"{ts_now}\",\"cwd\":\"/tmp/demo\",\"message\":{{\"role\":\"user\",\"content\":\"receita de bolo de cenoura com cobertura de chocolate\"}}}}\n\
                 {{\"type\":\"assistant\",\"timestamp\":\"{ts_now}\",\"message\":{{\"role\":\"assistant\",\"content\":\"Misture cenoura, ovos, oleo, farinha e acucar e leve ao forno.\"}}}}\n"
            ),
        )?;

        let store = SessionStore::open_or_create(&store_dir)?;
        let cfg = SessionDiscoverConfig::default();
        let stats = store.index_all_in_home(&cfg, &fake_home)?;
        assert_eq!(stats.total_sessions, 3);

        let outcome = store.search_rich(
            &SessionSearchRequest {
                query: "vazamento memoria websocket daemon".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert!(!outcome.low_confidence, "expected confident hit");
        assert!(outcome.hits.len() >= 2);
        assert_eq!(
            outcome.hits[0].session_id,
            "zzz-fresh-session",
            "fresher matching session must rank #1 over 150-day-old equal: {:?}",
            outcome
                .hits
                .iter()
                .map(|h| (&h.session_id, h.score))
                .collect::<Vec<_>>()
        );
        assert!(
            outcome.hits[0].score > outcome.hits[1].score + 0.02,
            "fresher session must carry a measurable freshness boost: top={} second={}",
            outcome.hits[0].score,
            outcome.hits[1].score
        );

        // Unrelated query touching only 1 weak body word must STILL be low_confidence despite 1m recency
        let weak = store.search_rich(
            &SessionSearchRequest {
                query: "forno quantico astronave".to_owned(),
                limit: 5,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            weak.low_confidence,
            "freshness must never mask low_confidence on weak unrelated match: {:?}",
            weak.hits
        );
        Ok(())
    }

    #[test]
    fn tdd_0433_item6_credential_url_never_leaks_in_files_touched_or_branch() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let fake_home = tmp.path().join("home");
        let store_dir = tmp.path().join("sessions_store");

        // 1. Codex JSONL mentioning a credential URL ending in .toml/.sql alongside a real path
        let codex_dir = fake_home.join(".codex").join("sessions").join("2026/12/28");
        fs::create_dir_all(&codex_dir)?;
        let codex_file = codex_dir.join("rollout-url-leak.jsonl");
        let codex_lines = [
            serde_json::json!({
                "type": "session_meta",
                "payload": {
                    "id": "codex-url-leak-1",
                    "cwd": "/workspace/demo",
                    "git": { "branch": "fix/API_KEY=ZkBranchLeak7799" }
                }
            })
            .to_string(),
            serde_json::json!({
                "type": "event_msg",
                "payload": {
                    "type": "user_message",
                    "message": "Check https://admin:TopSecretUrlPass99@git.example.com/org/config.toml and postgres://dbuser:DbPass8877@db.internal/app/schema.sql and src/auth/login.rs"
                }
            })
            .to_string(),
        ]
        .join("\n");
        fs::write(&codex_file, format!("{codex_lines}\n"))?;

        // 2. OpenClaw markdown mentioning a credential URL
        let oc_dir = fake_home
            .join(".openclaw")
            .join("agents")
            .join("ops")
            .join("sessions");
        fs::create_dir_all(&oc_dir)?;
        fs::write(
            oc_dir.join("oc-url-leak.md"),
            "# Deploy notes\nFetched ftp://ops:FtpSecretLeak55@files.example.com/deploy/run.sh and updated scripts/build.sh\n",
        )?;

        let store = SessionStore::open_or_create(&store_dir)?;
        let cfg = SessionDiscoverConfig::default();
        let _ = store.index_all_in_home(&cfg, &fake_home)?;

        let listed = store.list_recent(&SessionListRequest {
            limit: 20,
            ..Default::default()
        })?;
        assert!(listed.len() >= 2, "expected indexed sessions");
        let serialized = serde_json::to_string(&listed)?;
        for secret in [
            "TopSecretUrlPass99",
            "DbPass8877",
            "FtpSecretLeak55",
            "ZkBranchLeak7799",
        ] {
            assert!(
                !serialized.contains(secret),
                "Item 6: secret {secret:?} leaked in session list JSON: {serialized}"
            );
        }
        for hit in &listed {
            for fp in &hit.files_touched {
                assert!(
                    !fp.contains("://") && !fp.contains('@'),
                    "Item 6: URL/credential token leaked into files_touched: {fp:?}"
                );
            }
        }
        let codex_hit = listed
            .iter()
            .find(|h| h.session_id == "codex-url-leak-1")
            .expect("codex session indexed");
        assert!(
            codex_hit
                .files_touched
                .iter()
                .any(|p| p == "src/auth/login.rs"),
            "real file path must still be extracted: {:?}",
            codex_hit.files_touched
        );

        // 3. Secondary defense: mask_secrets must also mask stale hits from older index versions
        let mut stale = vec![SessionHit {
            id: "stale::1".to_owned(),
            session_id: "stale-1".to_owned(),
            agent: "codex".to_owned(),
            repo: "demo".to_owned(),
            title: "safe".to_owned(),
            summary: "safe".to_owned(),
            source_path: "/tmp/s.jsonl".to_owned(),
            checkpoint_id: None,
            branch: Some("feat/TOKEN=StaleBranchLeak44".to_owned()),
            files_touched: vec![
                "https://u:StaleFileLeak33@example.com/a/b.toml".to_owned(),
                "src/lib.rs".to_owned(),
            ],
            timestamp: 1,
            timestamp_iso: "1970-01-01T00:00:01Z".to_owned(),
            turn_count: 1,
            score: 1.0,
            archived: false,
            working: false,
            is_subagent: false,
            parent_session_id: None,
            linked_session_ids: Vec::new(),
            ..Default::default()
        }];
        mask_secrets(&mut stale);
        let stale_json = serde_json::to_string(&stale)?;
        assert!(
            !stale_json.contains("StaleBranchLeak44") && !stale_json.contains("StaleFileLeak33"),
            "Item 6: mask_secrets must redact files_touched and branch: {stale_json}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0433_feature_a_b_c_d_sessions_show_metadata_filters_and_standalone_antigravity(
    ) -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let fake_home = tmp.path().join("home");
        let store_dir = tmp.path().join("sessions_store");
        let now = chrono::Utc::now().timestamp();
        let now_iso = chrono::DateTime::<chrono::Utc>::from_timestamp(now - 60, 0)
            .unwrap()
            .to_rfc3339();
        let old_iso = chrono::DateTime::<chrono::Utc>::from_timestamp(now - 7200, 0)
            .unwrap()
            .to_rfc3339();

        // 1) Claude session with multi-turn tool calls, tokens, model, effort, cwd, branch + secret in tool output
        let claude_dir = fake_home.join(".claude/projects/-tmp-ws-alpha");
        fs::create_dir_all(&claude_dir)?;
        let claude_lines = [
            serde_json::json!({
                "type": "user",
                "cwd": "/tmp/ws/alpha",
                "gitBranch": "feat/session-show",
                "timestamp": old_iso,
                "message": { "role": "user", "content": "Inspect src/lib.rs for auth bug" }
            })
            .to_string(),
            serde_json::json!({
                "type": "assistant",
                "cwd": "/tmp/ws/alpha",
                "gitBranch": "feat/session-show",
                "effort": "high",
                "timestamp": old_iso,
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "stop_reason": "tool_use",
                    "usage": { "input_tokens": 1200, "cache_read_input_tokens": 300, "cache_creation_input_tokens": 50, "output_tokens": 210 },
                    "content": [
                        { "type": "text", "text": "Reading src/lib.rs now." },
                        { "type": "tool_use", "id": "tu-1", "name": "Read", "input": { "file_path": "src/lib.rs", "note": "API_KEY=ZkClaudeToolIn99" } }
                    ]
                }
            })
            .to_string(),
            serde_json::json!({
                "type": "user",
                "cwd": "/tmp/ws/alpha",
                "timestamp": old_iso,
                "message": {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "tu-1", "is_error": true, "content": "error: postgres://u:ZkClaudeToolOut88@db/app" }
                    ]
                }
            })
            .to_string(),
            serde_json::json!({
                "type": "assistant",
                "cwd": "/tmp/ws/alpha",
                "timestamp": now_iso,
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "stop_reason": "end_turn",
                    "usage": { "input_tokens": 800, "output_tokens": 140 },
                    "content": [{ "type": "text", "text": "Fixed the auth validation in src/lib.rs." }]
                }
            })
            .to_string(),
        ]
        .join("\n");
        fs::write(
            claude_dir.join("claude-s1.jsonl"),
            format!("{claude_lines}\n"),
        )?;

        // 2) Codex subagent session with parent_thread_id, model, effort, tokens, cwd, branch
        let codex_dir = fake_home.join(".codex/sessions/2026/12/29");
        fs::create_dir_all(&codex_dir)?;
        let codex_lines = [
            serde_json::json!({
                "type": "session_meta",
                "timestamp": now_iso,
                "payload": {
                    "id": "codex-child-1",
                    "cwd": "/tmp/ws/alpha",
                    "source": { "subagent": { "thread_spawn": { "parent_thread_id": "parent-root-42" } } },
                    "git": { "branch": "feat/codex-sub" }
                }
            })
            .to_string(),
            serde_json::json!({
                "type": "turn_context",
                "timestamp": now_iso,
                "payload": { "model": "gpt-5.3-codex", "effort": "xhigh", "cwd": "/tmp/ws/alpha" }
            })
            .to_string(),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "user_message", "message": "Audit src/auth.rs" }
            })
            .to_string(),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": { "type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{\"cmd\":\"cat src/auth.rs\"}" }
            })
            .to_string(),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": { "type": "function_call_output", "call_id": "c1", "output": "ok DB_PASS=ZkCodexToolOut77" }
            })
            .to_string(),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "agent_message", "message": "Audit complete." }
            })
            .to_string(),
            serde_json::json!({
                "type": "token_usage_record",
                "model": "gpt-5.3-codex",
                "thread_token_usage": { "input_tokens": 5000, "cached_input_tokens": 1200, "output_tokens": 450 }
            })
            .to_string(),
        ]
        .join("\n");
        fs::write(
            codex_dir.join("rollout-codex-child-1.jsonl"),
            format!("{codex_lines}\n"),
        )?;

        // 3) Droid subagent session with sibling .settings.json (branch, model, effort, parent, tokens)
        let droid_dir = fake_home.join(".factory/sessions/-tmp-ws-alpha");
        fs::create_dir_all(&droid_dir)?;
        fs::write(
            droid_dir.join("droid-sub-1.settings.json"),
            serde_json::json!({
                "cwd": "/tmp/ws/alpha",
                "gitBranch": "feat/droid-branch",
                "model": "droid-opus-1",
                "reasoningEffort": "medium",
                "parentSessionId": "parent-root-42",
                "tokenUsage": { "input_tokens": 900, "output_tokens": 300 }
            })
            .to_string(),
        )?;
        let droid_lines = [
            serde_json::json!({ "type": "session_start", "id": "droid-sub-1", "title": "Droid review", "cwd": "/tmp/ws/alpha" }).to_string(),
            serde_json::json!({ "timestamp": now_iso, "message": { "role": "user", "content": "Review parser" } }).to_string(),
            serde_json::json!({ "timestamp": now_iso, "message": { "role": "assistant", "content": "Looks good." } }).to_string(),
        ]
        .join("\n");
        fs::write(
            droid_dir.join("droid-sub-1.jsonl"),
            format!("{droid_lines}\n"),
        )?;

        // 4) T3 SQLite session with branch, worktreePath, modelSelection, pending approval, turn_items, tokens
        let t3_dir = fake_home.join(".t3/userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");
        let t3_payload = serde_json::json!({
            "branch": "feat/t3-worktree",
            "worktreePath": "/tmp/wt/alpha-feat",
            "modelSelection": { "model": "claude-opus-4-7", "options": { "reasoningEffort": "high" } }
        })
        .to_string()
        .replace('\'', "''");
        let t3_tok_payload = serde_json::json!({
            "turnTokenUsage": { "inputTokens": 4000, "cachedInputTokens": 1500, "cacheCreationTokens": 200, "outputTokens": 600 }
        })
        .to_string()
        .replace('\'', "''");
        let t3_cmd_payload = serde_json::json!({
            "input": "cargo test -- TOKEN=ZkT3CmdSecret66",
            "output": "test result: ok",
            "exitCode": 0
        })
        .to_string()
        .replace('\'', "''");
        let t3_sql = format!(
            "CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, title TEXT, workspace_root TEXT);
             CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT PRIMARY KEY, project_id TEXT, title TEXT, default_provider TEXT, created_at TEXT, updated_at TEXT, archived_at TEXT, deleted_at TEXT, payload_json TEXT);
             CREATE TABLE orchestration_v2_projection_runs (run_id TEXT PRIMARY KEY, thread_id TEXT, ordinal INTEGER, status TEXT);
             CREATE TABLE orchestration_v2_projection_run_attempts (attempt_id TEXT PRIMARY KEY, thread_id TEXT, run_id TEXT);
             CREATE TABLE orchestration_v2_projection_runtime_requests (runtime_request_id TEXT PRIMARY KEY, thread_id TEXT, kind TEXT, status TEXT, created_at TEXT);
             CREATE TABLE orchestration_v2_projection_provider_turns (provider_turn_id TEXT PRIMARY KEY, thread_id TEXT, run_attempt_id TEXT, payload_json TEXT);
             CREATE TABLE orchestration_v2_projection_messages (message_id TEXT PRIMARY KEY, thread_id TEXT, run_id TEXT, role TEXT, streaming INTEGER, created_at TEXT, search_text TEXT, payload_json TEXT);
             CREATE TABLE orchestration_v2_projection_turn_items (turn_item_id TEXT PRIMARY KEY, thread_id TEXT, run_id TEXT, ordinal INTEGER, type TEXT, status TEXT, payload_json TEXT);
             INSERT INTO projection_projects VALUES ('p1', 'alpha', '/tmp/ws/alpha');
             INSERT INTO orchestration_v2_projection_threads VALUES ('t3-thr-1', 'p1', 'T3 worktree thread', 'claudeAgent', '{now_iso}', '{now_iso}', NULL, NULL, '{t3_payload}');
             INSERT INTO orchestration_v2_projection_runs VALUES ('r1', 't3-thr-1', 1, 'running');
             INSERT INTO orchestration_v2_projection_run_attempts VALUES ('att1', 't3-thr-1', 'r1');
             INSERT INTO orchestration_v2_projection_runtime_requests VALUES ('rr1', 't3-thr-1', 'command_approval', 'pending', '{now_iso}');
             INSERT INTO orchestration_v2_projection_provider_turns VALUES ('pt1', 't3-thr-1', 'att1', '{t3_tok_payload}');
             INSERT INTO orchestration_v2_projection_messages VALUES ('m1', 't3-thr-1', 'r1', 'user', 0, '{old_iso}', 'Run tests on worktree', '{{}}');
             INSERT INTO orchestration_v2_projection_messages VALUES ('m2', 't3-thr-1', 'r1', 'assistant', 0, '{now_iso}', 'Waiting for approval to run tests.', '{{}}');
             INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti1', 't3-thr-1', 'r1', 1, 'command_execution', 'completed', '{t3_cmd_payload}');"
        );
        run_sql(&t3_db, &t3_sql)?;

        // 5) Standalone Antigravity (`agy -p`) DB + brain transcript.jsonl
        let ag_dir = fake_home.join(".gemini/antigravity");
        let ag_conv_logs = ag_dir.join("brain/ag-cli-99/.system_generated/logs");
        fs::create_dir_all(&ag_conv_logs)?;
        let ag_db = ag_dir.join("conversation_summaries.db");
        let ag_sql = format!(
            "CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY, title TEXT, preview TEXT, step_count INTEGER, last_modified_time TEXT, workspace_uris TEXT, status TEXT, source TEXT, parent_conversation_id TEXT, not_fully_idle INTEGER, killed INTEGER);
             INSERT INTO conversation_summaries VALUES ('ag-cli-99', 'Standalone agy run', 'Checked metrics', 4, '{now_iso}', '[\"file:///tmp/ws/beta\"]', 'CASCADE_RUN_STATUS_IDLE', 'CORTEX_TRAJECTORY_SOURCE_CLI', 'parent-root-42', 0, 0);"
        );
        run_sql(&ag_db, &ag_sql)?;
        let ag_tr = [
            serde_json::json!({
                "type": "USER_INPUT",
                "created_at": old_iso,
                "text": "Check crates/core/src/metrics.rs"
            })
            .to_string(),
            serde_json::json!({
                "type": "PLANNER_RESPONSE",
                "created_at": now_iso,
                "model": "gemini-4-neon-xhigh",
                "input_tokens": 3100,
                "cache_read_tokens": 1100,
                "output_tokens": 280,
                "content": "Verified metrics collector.",
                "tool_calls": [
                    { "name": "read_file", "args": { "Path": "crates/core/src/metrics.rs" }, "result": "API_KEY=ZkAgyToolLeak55" }
                ]
            })
            .to_string(),
        ]
        .join("\n");
        fs::write(ag_conv_logs.join("transcript.jsonl"), format!("{ag_tr}\n"))?;

        let store = SessionStore::open_or_create(&store_dir)?;
        let stats = store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;
        assert!(
            stats.total_sessions >= 5,
            "expected all 5 runtimes indexed (claude, codex, droid, t3, antigravity), got {stats:?}"
        );

        // --- Feature B assertions on list_recent ---
        let all = store.list_recent(&SessionListRequest {
            limit: 20,
            ..Default::default()
        })?;
        let t3_hit = all
            .iter()
            .find(|h| h.session_id == "t3-thr-1")
            .expect("T3 session present");
        assert_eq!(t3_hit.branch.as_deref(), Some("feat/t3-worktree"));
        assert_eq!(t3_hit.worktree_path.as_deref(), Some("/tmp/wt/alpha-feat"));
        assert_eq!(t3_hit.cwd.as_deref(), Some("/tmp/wt/alpha-feat"));
        assert_eq!(t3_hit.model.as_deref(), Some("claude-opus-4-7"));
        assert_eq!(t3_hit.effort.as_deref(), Some("high"));
        assert_eq!(t3_hit.status.as_deref(), Some("awaiting_approval"));
        assert!(t3_hit.working);
        assert_eq!(t3_hit.tokens.as_ref().map(|t| t.input), Some(4000));
        assert_eq!(t3_hit.tokens.as_ref().map(|t| t.cache_read), Some(1500));

        let codex_hit = all
            .iter()
            .find(|h| h.session_id == "codex-child-1")
            .expect("Codex subagent present");
        assert_eq!(codex_hit.cwd.as_deref(), Some("/tmp/ws/alpha"));
        assert_eq!(codex_hit.branch.as_deref(), Some("feat/codex-sub"));
        assert_eq!(codex_hit.model.as_deref(), Some("gpt-5.3-codex"));
        assert_eq!(codex_hit.effort.as_deref(), Some("xhigh"));
        assert_eq!(
            codex_hit.parent_session_id.as_deref(),
            Some("parent-root-42")
        );
        assert_eq!(codex_hit.tokens.as_ref().map(|t| t.input), Some(5000));

        let droid_hit = all
            .iter()
            .find(|h| h.session_id == "droid-sub-1")
            .expect("Droid subagent present");
        assert_eq!(droid_hit.cwd.as_deref(), Some("/tmp/ws/alpha"));
        assert_eq!(droid_hit.branch.as_deref(), Some("feat/droid-branch"));
        assert_eq!(droid_hit.model.as_deref(), Some("droid-opus-1"));
        assert_eq!(droid_hit.effort.as_deref(), Some("medium"));
        assert_eq!(
            droid_hit.parent_session_id.as_deref(),
            Some("parent-root-42")
        );
        assert_eq!(droid_hit.tokens.as_ref().map(|t| t.output), Some(300));

        // --- Feature D assertions: standalone Antigravity appears under --agent antigravity ---
        let ag_list = store.list_recent(&SessionListRequest {
            agent: Some("antigravity".to_owned()),
            limit: 10,
            ..Default::default()
        })?;
        assert_eq!(ag_list.len(), 1, "expected standalone antigravity session");
        assert_eq!(ag_list[0].session_id, "ag-cli-99");
        assert_eq!(ag_list[0].cwd.as_deref(), Some("/tmp/ws/beta"));
        assert_eq!(ag_list[0].repo, "beta");
        assert_eq!(ag_list[0].model.as_deref(), Some("gemini-4-neon-xhigh"));
        assert_eq!(ag_list[0].effort.as_deref(), Some("xhigh"));
        assert_eq!(
            ag_list[0].parent_session_id.as_deref(),
            Some("parent-root-42")
        );
        assert_eq!(ag_list[0].tokens.as_ref().map(|t| t.input), Some(3100));

        // --- Feature C assertions: --since, --working, --parent ---
        let working_only = store.list_recent(&SessionListRequest {
            working_only: true,
            limit: 20,
            ..Default::default()
        })?;
        assert!(
            working_only.iter().any(|h| h.session_id == "t3-thr-1")
                && working_only.iter().all(|h| h.working),
            "Feature C --working must return only active sessions: {working_only:?}"
        );

        let children = store.list_recent(&SessionListRequest {
            parent: Some("parent-root-42".to_owned()),
            limit: 20,
            ..Default::default()
        })?;
        assert_eq!(
            children.len(),
            3,
            "Feature C --parent must return codex + droid + antigravity children: {:?}",
            children.iter().map(|h| &h.session_id).collect::<Vec<_>>()
        );

        let since_future = store.list_recent(&SessionListRequest {
            since: Some(now + 3600),
            limit: 20,
            ..Default::default()
        })?;
        assert!(
            since_future.is_empty(),
            "Feature C --since in future must return empty"
        );

        let since_recent = store.list_recent(&SessionListRequest {
            since: Some(now - 300),
            limit: 20,
            ..Default::default()
        })?;
        assert!(
            since_recent.len() >= 4,
            "Feature C --since recent must return updated sessions"
        );

        // --- Feature A assertions: sessions show (raw ID & full ID, pagination, tool calls, secrets redacted) ---
        let page1 = store
            .show(&SessionShowRequest {
                id: "claude-s1".to_owned(), // raw session_id lookup!
                after_turn: None,
                limit: 2,
                max_chars: None,
                ..Default::default()
            })?
            .expect("claude session found");
        assert_eq!(page1.total_turns, 3);
        assert_eq!(page1.returned_turns, 2);
        assert!(page1.has_more);
        assert_eq!(page1.next_after_turn, Some(2));
        assert_eq!(page1.turns[1].tool_calls.len(), 1);
        assert_eq!(page1.turns[1].tool_calls[0].name, "Read");
        assert!(page1.turns[1].tool_calls[0].is_error);
        let page1_json = serde_json::to_string(&page1)?;
        assert!(
            !page1_json.contains("ZkClaudeToolIn99") && !page1_json.contains("ZkClaudeToolOut88"),
            "Feature A: secrets inside tool calls must be redacted: {page1_json}"
        );

        let page2 = store
            .show(&SessionShowRequest {
                id: "claude::claude-s1".to_owned(), // full id lookup!
                after_turn: page1.next_after_turn,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("claude page 2");
        assert_eq!(page2.returned_turns, 1);
        assert_eq!(page2.turns[0].turn_index, 3);
        assert!(!page2.has_more);
        assert_eq!(page2.next_after_turn, None);

        // T3 show: verifies command_execution tool call + redaction + tokens
        let t3_show = store
            .show(&SessionShowRequest {
                id: "t3::t3-thr-1".to_owned(),
                after_turn: None,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("t3 show");
        assert_eq!(t3_show.total_turns, 2);
        assert_eq!(t3_show.turns[1].tool_calls.len(), 1);
        let t3_json = serde_json::to_string(&t3_show)?;
        assert!(
            !t3_json.contains("ZkT3CmdSecret66"),
            "Feature A: T3 tool command secret must be redacted: {t3_json}"
        );

        // Codex show: verifies tool call pairing + redaction
        let codex_show = store
            .show(&SessionShowRequest {
                id: "codex-child-1".to_owned(),
                after_turn: None,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("codex show");
        let codex_json = serde_json::to_string(&codex_show)?;
        assert!(
            codex_show.turns.iter().any(|t| !t.tool_calls.is_empty()),
            "Feature A: Codex show must include tool_calls"
        );
        assert!(
            !codex_json.contains("ZkCodexToolOut77"),
            "Feature A: Codex tool output secret must be redacted: {codex_json}"
        );

        // Antigravity show: verifies turns + tool calls + tokens + redaction
        let ag_show = store
            .show(&SessionShowRequest {
                id: "antigravity::ag-cli-99".to_owned(),
                after_turn: None,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("antigravity show");
        assert_eq!(ag_show.total_turns, 2);
        assert_eq!(ag_show.turns[1].tool_calls.len(), 1);
        assert_eq!(
            ag_show.turns[1].tokens.as_ref().map(|t| t.input),
            Some(3100)
        );
        let ag_json = serde_json::to_string(&ag_show)?;
        assert!(
            !ag_json.contains("ZkAgyToolLeak55"),
            "Feature D/A: Antigravity tool output secret must be redacted: {ag_json}"
        );

        Ok(())
    }

    #[test]
    fn tdd_0434_t3_filtered_by_agent_does_not_self_parent() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let t3_dir = fake_home.join(".t3").join("userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");
        let conn = rusqlite::Connection::open(&t3_db)?;
        let now_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
        conn.execute_batch(&format!(
            "CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, title TEXT, workspace_root TEXT);
             CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT PRIMARY KEY, project_id TEXT, title TEXT, default_provider TEXT, created_at TEXT, updated_at TEXT, archived_at TEXT, deleted_at TEXT, payload_json TEXT);
             CREATE TABLE orchestration_v2_projection_messages (message_id TEXT PRIMARY KEY, thread_id TEXT, run_id TEXT, role TEXT, streaming INTEGER, created_at TEXT, search_text TEXT, payload_json TEXT);
             CREATE TABLE orchestration_v2_projection_turn_items (turn_item_id TEXT PRIMARY KEY, thread_id TEXT, run_id TEXT, ordinal INTEGER, type TEXT, status TEXT, payload_json TEXT);
             CREATE TABLE orchestration_v2_projection_run_attempts (attempt_id TEXT PRIMARY KEY, thread_id TEXT, run_id TEXT);
             CREATE TABLE orchestration_v2_projection_provider_turns (provider_turn_id TEXT PRIMARY KEY, thread_id TEXT, run_attempt_id TEXT, payload_json TEXT);
             INSERT INTO projection_projects VALUES ('p1', 'proj', '/tmp/ws/proj');
             INSERT INTO orchestration_v2_projection_threads VALUES ('thr-self-1', 'p1', 'Top level T3 Antigravity', 'antigravity', '{now_iso}', '{now_iso}', NULL, NULL, '{{\"branch\":\"main\"}}');
             INSERT INTO orchestration_v2_projection_messages VALUES ('m1', 'thr-self-1', 'r1', 'user', 0, '{now_iso}', 'Check memory', NULL);
             INSERT INTO orchestration_v2_projection_messages VALUES ('m2', 'thr-self-1', 'r1', 'assistant', 0, '{now_iso}', 'Checked.', NULL);
             INSERT INTO orchestration_v2_projection_messages VALUES ('m3', 'thr-self-1', 'r2', 'user', 0, '{now_iso}', 'Second step', NULL);
             INSERT INTO orchestration_v2_projection_messages VALUES ('m4', 'thr-self-1', 'r2', 'assistant', 0, '{now_iso}', 'Done step 2.', NULL);
             INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti1', 'thr-self-1', 'r1', 1, 'command_execution', 'completed', '{{\"input\":\"ls\",\"output\":\"ok\"}}');
             INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti2', 'thr-self-1', 'r2', 2, 'command_execution', 'completed', '{{\"input\":\"echo DB_PASSWORD=ZkT3LazySec77\",\"output\":\"done\"}}');
             INSERT INTO orchestration_v2_projection_run_attempts VALUES ('att2', 'thr-self-1', 'r2');
             INSERT INTO orchestration_v2_projection_provider_turns VALUES ('pt2', 'thr-self-1', 'att2', '{{\"turnTokenUsage\":{{\"inputTokens\":500,\"outputTokens\":40}}}}');"
        ))?;
        drop(conn);

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        let filtered = store.list_recent(&SessionListRequest {
            agent: Some("antigravity".to_owned()),
            limit: 10,
            ..Default::default()
        })?;
        let t3_hit = filtered
            .iter()
            .find(|h| h.id == "t3::thr-self-1")
            .expect("t3/antigravity session must match --agent antigravity");
        assert_eq!(
            t3_hit.parent_session_id, None,
            "t3/antigravity top-level thread must NEVER self-parent when filtered by --agent antigravity"
        );

        // Also verify lazy page-2 T3 show fetches tool_calls + tokens + redacts secrets for r2
        let p2 = store
            .show(&SessionShowRequest {
                id: "t3::thr-self-1".to_owned(),
                after_turn: Some(2),
                limit: 2,
                max_chars: None,
                ..Default::default()
            })?
            .expect("t3 page 2");
        assert_eq!(p2.total_turns, 4);
        assert_eq!(p2.returned_turns, 2);
        assert_eq!(p2.turns[1].turn_index, 4);
        assert_eq!(p2.turns[1].tool_calls.len(), 1);
        assert_eq!(p2.turns[1].tokens.as_ref().map(|t| t.input), Some(500));
        let p2_json = serde_json::to_string(&p2)?;
        assert!(
            !p2_json.contains("ZkT3LazySec77") && p2_json.contains("[REDACTED_SECRET]"),
            "T3 lazy page 2 must redact command secrets: {p2_json}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0434_antigravity_unwraps_user_request_and_strips_metadata_and_lazy_paginates(
    ) -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let ag_home = fake_home.join(".gemini").join("antigravity-cli");
        let ag_logs = ag_home
            .join("brain")
            .join("ag-xml-1")
            .join(".system_generated")
            .join("logs");
        fs::create_dir_all(&ag_logs)?;

        // Build a 120-turn transcript where turn 1 wraps prompt in <USER_REQUEST> + <ADDITIONAL_METADATA>
        // + <USER_SETTINGS_CHANGE>, and turn 102 contains a secret inside tool output.
        let mut lines = Vec::new();
        lines.push(
            serde_json::json!({
                "type": "USER_INPUT",
                "created_at": "2026-12-29T07:17:04Z",
                "text": "<USER_REQUEST> A palavra combinada e jabuticaba. Responda so: ok. </USER_REQUEST> <ADDITIONAL_METADATA> The current local time is: 2026-12-29T04:17:04-03:00. </ADDITIONAL_METADATA> <USER_SETTINGS_CHANGE> The user changed setting `Model Selection` from None to Gemini. </USER_SETTINGS_CHANGE>"
            })
            .to_string(),
        );
        lines.push(
            serde_json::json!({
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-29T07:17:05Z",
                "model": "gemini-4-neon-high",
                "response": "ok",
                "input_tokens": 1000,
                "output_tokens": 10
            })
            .to_string(),
        );
        for i in 1..60 {
            lines.push(
                serde_json::json!({
                    "type": "USER_INPUT",
                    "created_at": "2026-12-29T07:18:00Z",
                    "text": format!("Step {i}: inspect module")
                })
                .to_string(),
            );
            let tool_out = if i == 50 {
                "DB_PASSWORD=ZkPage50Secret99 ok".to_owned()
            } else {
                format!("output {i}")
            };
            lines.push(
                serde_json::json!({
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-29T07:18:01Z",
                    "model": "gemini-4-neon-high",
                    "response": format!("Completed step {i}"),
                    "tool_calls": [{"name": "run_command", "args": {"CommandLine": "cargo test"}, "result": tool_out}],
                    "input_tokens": 200,
                    "output_tokens": 20
                })
                .to_string(),
            );
        }
        fs::write(ag_logs.join("transcript.jsonl"), lines.join("\n"))?;

        let ag_db = ag_home.join("conversation_summaries.db");
        let conn = rusqlite::Connection::open(&ag_db)?;
        let now_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
        conn.execute_batch(&format!(
            "CREATE TABLE conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                title TEXT,
                preview TEXT,
                step_count INTEGER,
                last_modified_time TEXT,
                workspace_uris TEXT,
                status TEXT,
                source TEXT,
                parent_conversation_id TEXT,
                not_fully_idle INTEGER,
                killed INTEGER
             );
             INSERT INTO conversation_summaries VALUES (
                'ag-xml-1',
                '<USER_REQUEST> A palavra combinada e jabuticaba. Responda so: ok. </USER_REQUEST> <ADDITIONAL_METADATA> The current local time is: 2026-12-29T04:17:04-03:00. </ADDITIONAL_METADATA>',
                'ok',
                120,
                '{now_iso}',
                '[\"file:///tmp/ws/parity\"]',
                'CASCADE_RUN_STATUS_IDLE',
                'CORTEX_TRAJECTORY_SOURCE_CLI',
                NULL,
                0,
                0
             );"
        ))?;
        drop(conn);

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        let hits = store.list_recent(&SessionListRequest {
            agent: Some("antigravity".to_owned()),
            limit: 5,
            ..Default::default()
        })?;
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].title, "A palavra combinada e jabuticaba. Responda so: ok.",
            "Antigravity title must unwrap <USER_REQUEST> and strip <ADDITIONAL_METADATA>"
        );
        assert!(
            !hits[0].summary.contains("<USER_REQUEST>")
                && !hits[0].summary.contains("<ADDITIONAL_METADATA>")
                && !hits[0].summary.contains("<USER_SETTINGS_CHANGE>"),
            "Antigravity summary must strip harness XML tags: {}",
            hits[0].summary
        );

        let p1 = store
            .show(&SessionShowRequest {
                id: "antigravity::ag-xml-1".to_owned(),
                after_turn: None,
                limit: 2,
                max_chars: None,
                ..Default::default()
            })?
            .expect("page 1");
        assert_eq!(p1.total_turns, 120);
        assert_eq!(p1.returned_turns, 2);
        assert_eq!(
            p1.turns[0].text,
            "A palavra combinada e jabuticaba. Responda so: ok."
        );

        // Fetch page around step 50 (turn_index 101 & 102) and ensure secret is redacted lazily!
        let p50 = store
            .show(&SessionShowRequest {
                id: "antigravity::ag-xml-1".to_owned(),
                after_turn: Some(100),
                limit: 2,
                max_chars: None,
                ..Default::default()
            })?
            .expect("page 50");
        assert_eq!(p50.total_turns, 120);
        assert_eq!(p50.turns.len(), 2);
        assert_eq!(p50.turns[1].turn_index, 102);
        let p50_json = serde_json::to_string(&p50)?;
        assert!(
            !p50_json.contains("ZkPage50Secret99"),
            "Secret on lazy page must still be redacted: {p50_json}"
        );
        assert!(
            p50_json.contains("[REDACTED_SECRET]"),
            "Redacted placeholder must appear on lazy page: {p50_json}"
        );
        Ok(())
    }

    #[test]
    fn tdd_0435_item4_and_7d_worktree_path_repo_and_git_branch_from_cwd() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");

        // 1) Real git worktree layout on disk: `<repo>/.claude/worktrees/feat-wt`
        let repo_root = dir.path().join("my-app");
        let wt_dir = repo_root.join(".claude").join("worktrees").join("feat-wt");
        let git_wt_dir = repo_root.join(".git").join("worktrees").join("feat-wt");
        fs::create_dir_all(&wt_dir)?;
        fs::create_dir_all(&git_wt_dir)?;
        fs::write(
            wt_dir.join(".git"),
            format!("gitdir: {}\n", git_wt_dir.display()),
        )?;
        fs::write(
            git_wt_dir.join("HEAD"),
            "ref: refs/heads/feat/worktree-ui\n",
        )?;
        fs::write(git_wt_dir.join("commondir"), "../..\n")?;

        // Also a deleted/non-existent `.claude/worktrees/gone-wt` path (must still detect by pattern!)
        let gone_wt = dir
            .path()
            .join("other-repo")
            .join(".claude")
            .join("worktrees")
            .join("gone-wt");

        // Also a normal git repo for Hermes & Droid (no explicit branch stored -> derive from git HEAD)
        let normal_repo = dir.path().join("normal-svc");
        fs::create_dir_all(normal_repo.join(".git"))?;
        fs::write(
            normal_repo.join(".git").join("HEAD"),
            "ref: refs/heads/release/2.0\n",
        )?;

        let now_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
        let now_ts = chrono::Utc::now().timestamp();

        // Claude session running inside `<my-app>/.claude/worktrees/feat-wt`
        let claude_proj = fake_home
            .join(".claude")
            .join("projects")
            .join("-tmp-my-app-claude-worktrees-feat-wt");
        fs::create_dir_all(&claude_proj)?;
        fs::write(
            claude_proj.join("claude-wt-1.jsonl"),
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "type": "user",
                    "cwd": wt_dir.display().to_string(),
                    "timestamp": now_iso,
                    "message": { "role": "user", "content": "Implement worktree support" }
                }),
                serde_json::json!({
                    "type": "assistant",
                    "timestamp": now_iso,
                    "message": { "role": "assistant", "content": [{ "type": "text", "text": "Done." }] }
                })
            ),
        )?;
        // Claude session in deleted worktree `<other-repo>/.claude/worktrees/gone-wt`
        fs::write(
            claude_proj.join("claude-wt-gone.jsonl"),
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "type": "user",
                    "cwd": gone_wt.display().to_string(),
                    "timestamp": now_iso,
                    "message": { "role": "user", "content": "Cleanup old worktree" }
                }),
                serde_json::json!({
                    "type": "assistant",
                    "timestamp": now_iso,
                    "message": { "role": "assistant", "content": [{ "type": "text", "text": "Cleaned." }] }
                })
            ),
        )?;

        // Droid session with cwd in `normal_repo` and NO gitBranch field in jsonl/settings
        let droid_dir = fake_home
            .join(".factory")
            .join("sessions")
            .join("normal-svc");
        fs::create_dir_all(&droid_dir)?;
        fs::write(
            droid_dir.join("droid-git-1.jsonl"),
            format!(
                "{}\n{}\n{}\n",
                serde_json::json!({ "type": "session_start", "id": "droid-git-1", "title": "Droid git check", "cwd": normal_repo.display().to_string() }),
                serde_json::json!({ "timestamp": now_iso, "message": { "role": "user", "content": "Check branch" } }),
                serde_json::json!({ "timestamp": now_iso, "message": { "role": "assistant", "content": "Checked." } })
            ),
        )?;

        // Hermes SQLite session with cwd in `normal_repo` and NO git_branch column
        let hermes_dir = fake_home.join(".hermes");
        fs::create_dir_all(&hermes_dir)?;
        let hermes_db = hermes_dir.join("state.db");
        let hconn = rusqlite::Connection::open(&hermes_db)?;
        hconn.execute_batch(&format!(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, title TEXT, cwd TEXT, started_at REAL, ended_at REAL, last_activity_at REAL, archived INTEGER DEFAULT 0);
             CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, timestamp REAL);
             INSERT INTO sessions VALUES ('h-git-1', 'local', 'Hermes git check', '{}', {now_ts}, {now_ts}, {now_ts}, 0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-git-1', 'user', 'Check hermes branch', {now_ts});
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-git-1', 'assistant', 'Done.', {now_ts});",
            normal_repo.display().to_string().replace('\'', "''")
        ))?;
        drop(hconn);

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;
        let all = store.list_recent(&SessionListRequest {
            limit: 20,
            ..Default::default()
        })?;

        let wt1 = all
            .iter()
            .find(|h| h.session_id == "claude-wt-1")
            .expect("claude-wt-1 indexed");
        assert_eq!(
            wt1.repo, "my-app",
            "Item 4: repo must be parent repo 'my-app', NOT worktree folder 'feat-wt': got {:?}",
            wt1.repo
        );
        assert_eq!(
            wt1.worktree_path.as_deref(),
            Some(wt_dir.to_string_lossy().as_ref()),
            "Item 4: worktree_path must be populated for git worktree cwd"
        );
        assert_eq!(
            wt1.branch.as_deref(),
            Some("feat/worktree-ui"),
            "Item 4/7d: branch must be derived from git worktree HEAD"
        );

        let wt_gone = all
            .iter()
            .find(|h| h.session_id == "claude-wt-gone")
            .expect("claude-wt-gone indexed");
        assert_eq!(
            wt_gone.repo, "other-repo",
            "Item 4: deleted .claude/worktrees/<name> must still resolve repo to 'other-repo'"
        );
        assert_eq!(
            wt_gone.worktree_path.as_deref(),
            Some(gone_wt.to_string_lossy().as_ref()),
            "Item 4: deleted .claude/worktrees/<name> must still set worktree_path"
        );

        let droid = all
            .iter()
            .find(|h| h.session_id == "droid-git-1")
            .expect("droid-git-1 indexed");
        assert_eq!(
            droid.branch.as_deref(),
            Some("release/2.0"),
            "Item 7d: Droid branch must be derived from git HEAD of cwd"
        );

        let hermes = all
            .iter()
            .find(|h| h.session_id == "h-git-1")
            .expect("h-git-1 indexed");
        assert_eq!(
            hermes.branch.as_deref(),
            Some("release/2.0"),
            "Item 7d: Hermes branch must be derived from git HEAD of cwd"
        );
        Ok(())
    }

    #[test]
    fn tdd_0435_item7_pi_aginus_pagination_search_filters_and_turn_count() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let now_ts = chrono::Utc::now().timestamp();
        let now_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
        let stale_ts = now_ts - 5 * 86_400; // 5 days ago!

        // Repo with git branch for Pi & Aginus
        let pi_repo = dir.path().join("SampleAudioApp");
        fs::create_dir_all(pi_repo.join(".git"))?;
        fs::write(
            pi_repo.join(".git").join("HEAD"),
            "ref: refs/heads/pi-dev\n",
        )?;

        let aginus_repo = dir.path().join("SampleProject");
        fs::create_dir_all(aginus_repo.join(".git"))?;
        fs::write(
            aginus_repo.join(".git").join("HEAD"),
            "ref: refs/heads/sample-main\n",
        )?;

        // 7b) Real Pi session format under `~/.pi/agent/sessions/--tmp-...--/*.jsonl`
        let pi_dir = fake_home
            .join(".pi")
            .join("agent")
            .join("sessions")
            .join("--tmp-SampleAudioApp--");
        fs::create_dir_all(&pi_dir)?;
        let pi_lines = [
            serde_json::json!({
                "type": "session",
                "version": 3,
                "id": "pi-sess-42",
                "timestamp": now_iso,
                "cwd": pi_repo.display().to_string()
            })
            .to_string(),
            serde_json::json!({
                "type": "thinking_level_change",
                "timestamp": now_iso,
                "thinkingLevel": "medium"
            })
            .to_string(),
            serde_json::json!({
                "type": "model_change",
                "timestamp": now_iso,
                "provider": "openai",
                "modelId": "demo-pi-model"
            })
            .to_string(),
            serde_json::json!({
                "type": "message",
                "timestamp": now_iso,
                "message": { "role": "user", "content": "Review SampleAudioApp audio pipeline" }
            })
            .to_string(),
            serde_json::json!({
                "type": "message",
                "timestamp": now_iso,
                "message": { "role": "assistant", "content": "Reviewed audio pipeline." }
            })
            .to_string(),
        ]
        .join("\n");
        fs::write(
            pi_dir.join("2026-12-29_pi-sess-42.jsonl"),
            format!("{pi_lines}\n"),
        )?;

        // 7c) Real Aginus sessions.sqlite schema (project_path, project_name, model_name, effort_level, stale 'active'!)
        let aginus_bot = fake_home.join("Aginus").join("demo-assistant");
        fs::create_dir_all(&aginus_bot)?;
        let aginus_db = aginus_bot.join("sessions.sqlite");
        let aconn = rusqlite::Connection::open(&aginus_db)?;
        let proj_path_sql = aginus_repo.display().to_string().replace('\'', "''");
        aconn.execute_batch(&format!(
            "CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                bot_id TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                parent_session_id TEXT NOT NULL DEFAULT '',
                provider_id TEXT NOT NULL DEFAULT 'local',
                model_name TEXT NOT NULL DEFAULT 'demo-local-model',
                effort_level TEXT NOT NULL DEFAULT 'medium',
                status TEXT NOT NULL DEFAULT 'active',
                project_name TEXT NOT NULL DEFAULT 'Vault',
                project_path TEXT NOT NULL DEFAULT '',
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0
             );
             CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                bot_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL
             );
             INSERT INTO sessions VALUES ('ag-stale-1', 'demo-assistant', 'Old snake game', '', {stale_ts}.0, {stale_ts}.0, '', 'local', 'demo-local-model', 'medium', 'active', 'SampleProject', '{proj_path_sql}', 1200, 300);
             INSERT INTO sessions VALUES ('ag-live-2', 'demo-assistant', 'Live audio pipeline fix', '', {now_ts}.0, {now_ts}.0, '', 'local', 'demo-local-model', 'high', 'active', 'SampleProject', '{proj_path_sql}', 500, 100);
             INSERT INTO messages VALUES ('am1', 'ag-stale-1', 'demo-assistant', 'user', 'Build snake game for audio pipeline', {stale_ts}.0);
             INSERT INTO messages VALUES ('am2', 'ag-stale-1', 'demo-assistant', 'assistant', 'Done.', {stale_ts}.0);
             INSERT INTO messages VALUES ('am3', 'ag-live-2', 'demo-assistant', 'user', 'Fix audio pipeline live now', {now_ts}.0);
             INSERT INTO messages VALUES ('am4', 'ag-live-2', 'demo-assistant', 'assistant', 'Working on it.', {now_ts}.0);"
        ))?;
        drop(aconn);

        // 7g) Claude session with 90 real turns (> MAX_TURNS_PER_SESSION=60) so turn_count MUST match total_turns=90!
        let claude_dir = fake_home
            .join(".claude")
            .join("projects")
            .join("-tmp-longproj");
        fs::create_dir_all(&claude_dir)?;
        let mut long_lines = Vec::new();
        for i in 0..45 {
            long_lines.push(
                serde_json::json!({
                    "type": "user",
                    "cwd": "/tmp/longproj",
                    "timestamp": now_iso,
                    "message": { "role": "user", "content": format!("Long audio pipeline question {i}") }
                })
                .to_string(),
            );
            long_lines.push(
                serde_json::json!({
                    "type": "assistant",
                    "timestamp": now_iso,
                    "message": { "role": "assistant", "content": [{ "type": "text", "text": format!("Long answer {i}") }] }
                })
                .to_string(),
            );
        }
        fs::write(
            claude_dir.join("claude-long-90.jsonl"),
            format!("{}\n", long_lines.join("\n")),
        )?;

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        // 7b assertions: Pi session labeled `pi` with cwd, model, effort, branch, and readable by `show`
        let pi_list = store.list_recent(&SessionListRequest {
            agent: Some("pi".to_owned()),
            limit: 10,
            ..Default::default()
        })?;
        assert_eq!(
            pi_list.len(),
            1,
            "Item 7b: Pi session must be indexed under agent='pi'"
        );
        assert_eq!(pi_list[0].agent, "pi");
        assert_eq!(
            pi_list[0].cwd.as_deref(),
            Some(pi_repo.to_string_lossy().as_ref())
        );
        assert_eq!(pi_list[0].repo, "SampleAudioApp");
        assert_eq!(pi_list[0].model.as_deref(), Some("demo-pi-model"));
        assert_eq!(pi_list[0].effort.as_deref(), Some("medium"));
        assert_eq!(pi_list[0].branch.as_deref(), Some("pi-dev"));
        let pi_show = store
            .show(&SessionShowRequest {
                id: pi_list[0].id.clone(),
                after_turn: None,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("Item 7b: Pi session must be readable via sessions show");
        assert_eq!(pi_show.total_turns, 2);

        // 7c assertions: Aginus cwd/branch/model/effort + stale 'active' is completed (working=false)
        let ag_list = store.list_recent(&SessionListRequest {
            agent: Some("aginus".to_owned()),
            limit: 10,
            ..Default::default()
        })?;
        let ag_stale = ag_list
            .iter()
            .find(|h| h.session_id == "ag-stale-1")
            .expect("ag-stale-1 indexed");
        assert_eq!(
            ag_stale.cwd.as_deref(),
            Some(aginus_repo.to_string_lossy().as_ref())
        );
        assert_eq!(ag_stale.branch.as_deref(), Some("sample-main"));
        assert_eq!(ag_stale.model.as_deref(), Some("demo-local-model"));
        assert_eq!(ag_stale.effort.as_deref(), Some("medium"));
        assert_eq!(
            ag_stale.status.as_deref(),
            Some("completed"),
            "Item 7c: 5-day-old Aginus 'active' session must NOT stay 'running'"
        );
        assert!(!ag_stale.working);

        let ag_live = ag_list
            .iter()
            .find(|h| h.session_id == "ag-live-2")
            .expect("ag-live-2 indexed");
        assert_eq!(ag_live.status.as_deref(), Some("running"));
        assert!(ag_live.working);

        // 7g assertion: turn_count matches total_turns (90, NOT capped at 60!)
        let claude_list = store.list_recent(&SessionListRequest {
            agent: Some("claude".to_owned()),
            limit: 10,
            ..Default::default()
        })?;
        let long_hit = claude_list
            .iter()
            .find(|h| h.session_id == "claude-long-90")
            .expect("claude-long-90 indexed");
        let long_show = store
            .show(&SessionShowRequest {
                id: long_hit.id.clone(),
                after_turn: None,
                limit: 5,
                max_chars: None,
                ..Default::default()
            })?
            .expect("claude-long-90 show");
        assert_eq!(
            long_hit.turn_count, long_show.total_turns,
            "Item 7g: indexed turn_count ({}) must equal show total_turns ({})",
            long_hit.turn_count, long_show.total_turns
        );
        assert_eq!(long_hit.turn_count, 90);

        // 7e assertion: list pagination (limit=2, offset=0 -> page 1, offset=2 -> page 2, total=4)
        let page1 = store.list_recent_page(&SessionListRequest {
            limit: 2,
            offset: 0,
            ..Default::default()
        })?;
        assert_eq!(page1.total, 4);
        assert_eq!(page1.sessions.len(), 2);
        assert!(page1.has_more);
        assert_eq!(page1.next_offset, Some(2));
        let page2 = store.list_recent_page(&SessionListRequest {
            limit: 2,
            offset: 2,
            ..Default::default()
        })?;
        assert_eq!(page2.total, 4);
        assert_eq!(page2.sessions.len(), 2);
        assert!(!page2.has_more);
        assert_eq!(page2.next_offset, None);
        assert_ne!(page1.sessions[0].id, page2.sessions[0].id);

        // 7f assertion: sessions search with --since and --working
        let since_hits = store.search_rich(
            &SessionSearchRequest {
                query: "audio pipeline".to_owned(),
                since: Some(now_ts - 3600),
                limit: 10,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            since_hits.hits.iter().all(|h| h.timestamp >= now_ts - 3600),
            "Item 7f: sessions search --since must exclude older sessions"
        );
        assert!(
            !since_hits.hits.iter().any(|h| h.session_id == "ag-stale-1"),
            "Item 7f: 5-day-old session must be excluded by --since"
        );
        let working_hits = store.search_rich(
            &SessionSearchRequest {
                query: "audio pipeline".to_owned(),
                working_only: true,
                limit: 10,
                ..Default::default()
            },
            &[],
        )?;
        assert!(
            !working_hits.hits.is_empty() && working_hits.hits.iter().all(|h| h.working),
            "Item 7f: sessions search --working must return only active sessions: {:?}",
            working_hits
                .hits
                .iter()
                .map(|h| (&h.id, h.working))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn tdd_0435_item8_sessions_show_caches_pages_and_invalidates_on_append() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let claude_dir = fake_home
            .join(".claude")
            .join("projects")
            .join("-tmp-bigsess");
        fs::create_dir_all(&claude_dir)?;
        let now_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);

        let log_path = claude_dir.join("claude-2400.jsonl");
        let mut lines = Vec::with_capacity(2400);
        for i in 0..1200 {
            lines.push(
                serde_json::json!({
                    "type": "user",
                    "cwd": "/tmp/bigsess",
                    "timestamp": now_iso,
                    "message": { "role": "user", "content": format!("User prompt {i} for cache pagination test") }
                })
                .to_string(),
            );
            lines.push(
                serde_json::json!({
                    "type": "assistant",
                    "timestamp": now_iso,
                    "message": { "role": "assistant", "content": [{ "type": "text", "text": format!("Assistant answer {i} with details") }] }
                })
                .to_string(),
            );
        }
        fs::write(&log_path, format!("{}\n", lines.join("\n")))?;

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        let (hits_before, misses_before) =
            turns::show_cache_stats_for_id_for_test("claude::claude-2400");
        let p1 = store
            .show(&SessionShowRequest {
                id: "claude::claude-2400".to_owned(),
                after_turn: None,
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("page 1");
        assert_eq!(p1.total_turns, 2400);
        assert_eq!(p1.returned_turns, 20);
        assert!(p1.has_more);
        assert_eq!(p1.next_after_turn, Some(20));

        // Subsequent pages MUST hit the in-memory cache without re-reading the 2400-turn file!
        let t0 = Instant::now();
        let p2 = store
            .show(&SessionShowRequest {
                id: "claude::claude-2400".to_owned(),
                after_turn: Some(20),
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("page 2");
        let p50 = store
            .show(&SessionShowRequest {
                id: "claude::claude-2400".to_owned(),
                after_turn: Some(1000),
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("page 50");
        let p_last = store
            .show(&SessionShowRequest {
                id: "claude::claude-2400".to_owned(),
                after_turn: Some(2380),
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("last page");
        let cached_elapsed = t0.elapsed();
        let (hits_after, misses_after) =
            turns::show_cache_stats_for_id_for_test("claude::claude-2400");

        assert_eq!(p2.turns[0].turn_index, 21);
        assert_eq!(p50.turns[0].turn_index, 1001);
        assert_eq!(p_last.turns[0].turn_index, 2381);
        assert!(!p_last.has_more);
        assert!(
            misses_after > misses_before,
            "page 1 must populate show turn cache"
        );
        assert!(
            hits_after >= hits_before + 3,
            "Item 8: pages 2, 50, and last MUST hit show turn cache (hits before={hits_before}, after={hits_after})"
        );
        assert!(
            cached_elapsed < Duration::from_millis(250),
            "Item 8: 3 cached pages on 2400-turn session must finish fast, took {cached_elapsed:?}"
        );

        // Appending new turns must immediately invalidate the cache entry via file stamp!
        use std::io::Write as _;
        let mut f = fs::OpenOptions::new().append(true).open(&log_path)?;
        writeln!(
            f,
            "{}",
            serde_json::json!({
                "type": "user",
                "cwd": "/tmp/bigsess",
                "timestamp": now_iso,
                "message": { "role": "user", "content": "Brand new appended turn 2401" }
            })
        )?;
        f.sync_all()?;
        drop(f);

        let p_new = store
            .show(&SessionShowRequest {
                id: "claude::claude-2400".to_owned(),
                after_turn: Some(2400),
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("appended page");
        assert_eq!(p_new.total_turns, 2401);
        assert_eq!(p_new.turns.len(), 1);
        assert_eq!(p_new.turns[0].turn_index, 2401);
        assert_eq!(p_new.turns[0].text, "Brand new appended turn 2401");
        Ok(())
    }

    #[test]
    fn tdd_0436_turn_count_matches_show_total_turns_with_tool_only_turns() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let now_ts = chrono::Utc::now().timestamp();
        let now_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);

        // 1) Claude session with tool_use-only assistant turns (no prose text)
        let claude_dir = fake_home
            .join(".claude")
            .join("projects")
            .join("-tmp-toolproj");
        fs::create_dir_all(&claude_dir)?;
        let claude_lines = [
            serde_json::json!({
                "type": "user",
                "cwd": "/tmp/toolproj",
                "timestamp": now_iso,
                "message": { "role": "user", "content": "Inspect config files" }
            }),
            serde_json::json!({
                "type": "assistant",
                "timestamp": now_iso,
                "message": {
                    "role": "assistant",
                    "content": [{ "type": "tool_use", "id": "tu_1", "name": "Read", "input": { "file_path": "Cargo.toml" } }]
                }
            }),
            serde_json::json!({
                "type": "user",
                "timestamp": now_iso,
                "message": {
                    "role": "user",
                    "content": [{ "type": "tool_result", "tool_use_id": "tu_1", "content": "ok" }]
                }
            }),
            serde_json::json!({
                "type": "assistant",
                "timestamp": now_iso,
                "message": {
                    "role": "assistant",
                    "content": [{ "type": "tool_use", "id": "tu_2", "name": "Bash", "input": { "command": "ls" } }]
                }
            }),
            serde_json::json!({
                "type": "assistant",
                "timestamp": now_iso,
                "message": { "role": "assistant", "content": [{ "type": "text", "text": "All done checking config." }] }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            claude_dir.join("claude-tools.jsonl"),
            format!("{claude_lines}\n"),
        )?;

        // 2) Droid session with tool_use-only assistant turn
        let droid_dir = fake_home.join(".factory").join("sessions");
        fs::create_dir_all(&droid_dir)?;
        let droid_lines = [
            serde_json::json!({
                "type": "session_start",
                "id": "droid-tools",
                "cwd": "/tmp/toolproj",
                "timestamp": now_iso
            }),
            serde_json::json!({
                "type": "message",
                "timestamp": now_iso,
                "message": { "role": "user", "content": "Run check" }
            }),
            serde_json::json!({
                "type": "message",
                "timestamp": now_iso,
                "message": {
                    "role": "assistant",
                    "content": [{ "type": "tool_use", "id": "dt_1", "name": "Read", "input": { "file_path": "src/main.rs" } }]
                }
            }),
            serde_json::json!({
                "type": "message",
                "timestamp": now_iso,
                "message": { "role": "assistant", "content": "Check finished." }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            droid_dir.join("droid-tools.jsonl"),
            format!("{droid_lines}\n"),
        )?;

        // 3) Codex session with function_call right after user turn (synthetic assistant turn)
        let codex_dir = fake_home.join(".codex").join("sessions");
        fs::create_dir_all(&codex_dir)?;
        let codex_lines = [
            serde_json::json!({
                "type": "session_meta",
                "timestamp": now_iso,
                "payload": { "id": "codex-tools", "cwd": "/tmp/toolproj" }
            }),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "user_message", "message": "Check tests" }
            }),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": { "type": "function_call", "name": "exec_command", "call_id": "c1", "arguments": "{\"cmd\":\"cargo test\"}" }
            }),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": { "type": "function_call_output", "call_id": "c1", "output": "ok" }
            }),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "agent_message", "message": "Tests passed." }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            codex_dir.join("rollout-codex-tools.jsonl"),
            format!("{codex_lines}\n"),
        )?;

        // 4) Hermes SQLite session with tool_calls-only assistant row
        let hermes_dir = fake_home.join(".hermes");
        fs::create_dir_all(&hermes_dir)?;
        let hdb = hermes_dir.join("state.db");
        let hconn = rusqlite::Connection::open(&hdb)?;
        hconn.execute_batch(&format!(
            "CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                source TEXT,
                title TEXT,
                cwd TEXT,
                started_at INTEGER,
                ended_at INTEGER
             );
             CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                tool_calls TEXT,
                tool_call_id TEXT,
                timestamp INTEGER
             );
             INSERT INTO sessions VALUES ('hermes-tools', 'cli', 'Check logs', '/tmp/toolproj', {now_ts}, {now_ts});
             INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, timestamp) VALUES
                ('hermes-tools', 'user', 'Check the logs please', '', '', {now_ts}),
                ('hermes-tools', 'assistant', '', '[{{\"id\":\"hc1\",\"function\":{{\"name\":\"shell\",\"arguments\":\"ls\"}}}}]', '', {now_ts}),
                ('hermes-tools', 'tool', 'done', '', 'hc1', {now_ts}),
                ('hermes-tools', 'assistant', 'Logs look clean.', '', '', {now_ts});"
        ))?;
        drop(hconn);

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        for expected_id in [
            "claude::claude-tools",
            "droid::droid-tools",
            "codex::codex-tools",
            "hermes::hermes-tools",
        ] {
            let list = store.list_recent(&SessionListRequest {
                limit: 20,
                ..Default::default()
            })?;
            let hit = list
                .iter()
                .find(|h| h.id == expected_id)
                .unwrap_or_else(|| panic!("session {expected_id} not indexed"));
            let show = store
                .show(&SessionShowRequest {
                    id: expected_id.to_owned(),
                    after_turn: None,
                    limit: 20,
                    max_chars: None,
                    ..Default::default()
                })?
                .unwrap_or_else(|| panic!("show failed for {expected_id}"));
            assert_eq!(
                hit.turn_count, show.total_turns,
                "{expected_id}: list turn_count ({}) MUST match show total_turns ({})",
                hit.turn_count, show.total_turns
            );
        }
        Ok(())
    }

    #[test]
    fn tdd_0437_item2_codex_fork_keeps_first_session_meta_and_item5_pi_tool_calls() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let now_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);

        // Item 2: Codex parent session + forked subagent file with TWO `session_meta` lines
        // (first is the child's own id + parent_thread_id; second repeats the parent's session_meta).
        let codex_dir = fake_home.join(".codex").join("sessions");
        fs::create_dir_all(&codex_dir)?;
        let parent_id = "01a267d8-4bbe-7961-927c-6ff90419db40";
        let child_id = "01a268ea-8eb1-7183-932c-c51b046bddc7";

        let parent_lines = [
            serde_json::json!({
                "type": "session_meta",
                "timestamp": now_iso,
                "payload": { "id": parent_id, "cwd": "/tmp/parentproj", "source": "vscode" }
            }),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "user_message", "message": "Parent main conversation prompt" }
            }),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "agent_message", "message": "Parent main answer" }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            codex_dir.join(format!("rollout-2026-12-12T03-00-00-{parent_id}.jsonl")),
            format!("{parent_lines}\n"),
        )?;

        let child_lines = [
            serde_json::json!({
                "type": "session_meta",
                "timestamp": now_iso,
                "payload": {
                    "id": child_id,
                    "cwd": "/tmp/parentproj",
                    "source": {
                        "subagent": {
                            "thread_spawn": {
                                "parent_thread_id": parent_id,
                                "depth": 1
                            }
                        }
                    }
                }
            }),
            // Second `session_meta` from the forked parent history — MUST NOT overwrite child id!
            serde_json::json!({
                "type": "session_meta",
                "timestamp": now_iso,
                "payload": { "id": parent_id, "cwd": "/tmp/parentproj", "source": "vscode" }
            }),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "user_message", "message": "Child subagent forked task" }
            }),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": {
                    "type": "function_call",
                    "name": "exec_command",
                    "call_id": "fc_esc_1",
                    "arguments": r#"{"cmd":"export GITHUB_TOKEN=\\\"FakeChildTok99\\\" && printf '-----BEGIN PRIVATE KEY-----\\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw'"}"#
                }
            }),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "agent_message", "message": "Child subagent done" }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            codex_dir.join(format!("rollout-2026-12-12T03-22-12-{child_id}.jsonl")),
            format!("{child_lines}\n"),
        )?;

        // Item 5: Pi session with `content: [{"type": "toolCall", ...}]` and `role: "toolResult"`
        let pi_dir = fake_home
            .join(".pi")
            .join("agent")
            .join("sessions")
            .join("--tmp-piproj--");
        fs::create_dir_all(&pi_dir)?;
        let pi_lines = [
            serde_json::json!({
                "type": "session",
                "version": 3,
                "id": "pi-tc-1",
                "timestamp": now_iso,
                "cwd": "/tmp/piproj"
            }),
            serde_json::json!({
                "type": "message",
                "timestamp": now_iso,
                "message": { "role": "user", "content": "Check git status" }
            }),
            serde_json::json!({
                "type": "message",
                "timestamp": now_iso,
                "message": {
                    "role": "assistant",
                    "content": [{
                        "type": "toolCall",
                        "id": "call_pi_1|fc_1",
                        "name": "bash",
                        "arguments": { "command": "DB_PASSWORD=\\\"PiSecretVal77\\\" git status" }
                    }]
                }
            }),
            serde_json::json!({
                "type": "message",
                "timestamp": now_iso,
                "message": {
                    "role": "toolResult",
                    "toolCallId": "call_pi_1|fc_1",
                    "toolName": "bash",
                    "content": [{ "type": "text", "text": "On branch main\nnothing to commit" }],
                    "isError": false
                }
            }),
            serde_json::json!({
                "type": "message",
                "timestamp": now_iso,
                "message": { "role": "assistant", "content": [{ "type": "text", "text": "Working tree is clean." }] }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            pi_dir.join("2026-12-29_pi-tc-1.jsonl"),
            format!("{pi_lines}\n"),
        )?;

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        // Item 2 assertions: NO duplicate parent ID, child keeps its own ID and parent_session_id != id
        let codex_list = store.list_recent(&SessionListRequest {
            agent: Some("codex".to_owned()),
            limit: 10,
            ..Default::default()
        })?;
        let parent_matches: Vec<_> = codex_list
            .iter()
            .filter(|h| h.session_id == parent_id)
            .collect();
        assert_eq!(
            parent_matches.len(),
            1,
            "Item 2: parent id must appear exactly once, got: {:?}",
            codex_list
                .iter()
                .map(|h| (&h.id, &h.parent_session_id))
                .collect::<Vec<_>>()
        );
        let child_hit = codex_list
            .iter()
            .find(|h| h.session_id == child_id)
            .expect("Item 2: forked child must keep its own session_id");
        assert_eq!(child_hit.parent_session_id.as_deref(), Some(parent_id));
        assert_ne!(
            child_hit.parent_session_id.as_deref(),
            Some(child_hit.session_id.as_str())
        );

        let show_parent = store
            .show(&SessionShowRequest {
                id: format!("codex::{parent_id}"),
                after_turn: None,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("Item 2: sessions show <parent> must succeed");
        assert!(
            show_parent
                .turns
                .iter()
                .any(|t| t.text.contains("Parent main conversation prompt")),
            "Item 2: sessions show <parent> must return parent turns, not child"
        );

        let show_child = store
            .show(&SessionShowRequest {
                id: format!("codex::{child_id}"),
                after_turn: None,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("Item 2: sessions show <child> must NOT 404");
        assert!(show_child
            .turns
            .iter()
            .any(|t| t.text.contains("Child subagent forked task")));
        // Item 1a check on Codex function_call.arguments with double-escaped quote + truncated PEM `\\n`
        let child_tcs: Vec<_> = show_child
            .turns
            .iter()
            .flat_map(|t| t.tool_calls.iter())
            .collect();
        assert!(!child_tcs.is_empty());
        let child_inp = child_tcs[0].input_summary.as_deref().unwrap_or("");
        assert!(
            !child_inp.contains("FakeChildTok99")
                && !child_inp.contains("MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw"),
            "Item 1a: Codex tool_calls.input_summary leaked multi-escaped secret or PEM: {child_inp:?}"
        );

        // Item 5 assertions: Pi toolCall + toolResult surface in sessions show, turn_count matches, and secrets redact!
        let pi_list = store.list_recent(&SessionListRequest {
            agent: Some("pi".to_owned()),
            limit: 10,
            ..Default::default()
        })?;
        assert_eq!(pi_list.len(), 1);
        let pi_show = store
            .show(&SessionShowRequest {
                id: "pi::pi-tc-1".to_owned(),
                after_turn: None,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("Item 5: Pi session show must succeed");
        assert_eq!(
            pi_list[0].turn_count, pi_show.total_turns,
            "Item 5/6: Pi list turn_count ({}) must match show total_turns ({})",
            pi_list[0].turn_count, pi_show.total_turns
        );
        let pi_tcs: Vec<_> = pi_show
            .turns
            .iter()
            .flat_map(|t| t.tool_calls.iter())
            .collect();
        assert_eq!(
            pi_tcs.len(),
            1,
            "Item 5: Pi toolCall must become tool_calls entry in sessions show, turns={:?}",
            pi_show.turns
        );
        assert_eq!(pi_tcs[0].name, "bash");
        assert!(
            pi_tcs[0]
                .output_summary
                .as_deref()
                .is_some_and(|o| o.contains("On branch main")),
            "Item 5: Pi toolResult must attach to matching toolCall output_summary: {:?}",
            pi_tcs[0]
        );
        assert!(
            !pi_tcs[0]
                .input_summary
                .as_deref()
                .unwrap_or("")
                .contains("PiSecretVal77"),
            "Item 1a/5: Pi toolCall arguments must redact double-escaped secret: {:?}",
            pi_tcs[0].input_summary
        );
        Ok(())
    }

    #[test]
    fn tdd_0437_item3_t3_long_thread_cache_and_item6_shared_turn_count() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let now_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);

        // 1) T3 SQLite DB with:
        //    a) `t3-oc-1` (`opencode` provider): user + empty "\n\n" assistant (with tool items) + user + assistant
        //    b) `t3-long-2420`: 2,420 messages sharing 1 big run_id with 400 tool items (testing Item 3 cache + speed!)
        let t3_dir = fake_home.join(".t3").join("userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");
        let conn = rusqlite::Connection::open(&t3_db)?;
        conn.execute_batch(
            "CREATE TABLE projection_projects (
                project_id TEXT PRIMARY KEY,
                title TEXT,
                workspace_root TEXT
             );
             CREATE TABLE orchestration_v2_projection_threads (
                thread_id TEXT PRIMARY KEY,
                project_id TEXT,
                title TEXT,
                default_provider TEXT,
                payload_json TEXT,
                created_at TEXT,
                updated_at TEXT,
                archived_at TEXT,
                deleted_at TEXT
             );
             CREATE TABLE orchestration_v2_projection_messages (
                message_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                run_id TEXT,
                role TEXT NOT NULL,
                streaming INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                search_text TEXT
             );
             CREATE TABLE orchestration_v2_projection_turn_items (
                turn_item_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                run_id TEXT,
                ordinal INTEGER NOT NULL,
                type TEXT NOT NULL,
                status TEXT,
                payload_json TEXT NOT NULL
             );
             CREATE INDEX idx_msgs_thread ON orchestration_v2_projection_messages(thread_id, created_at, message_id);
             CREATE INDEX idx_items_thread_run ON orchestration_v2_projection_turn_items(thread_id, run_id, ordinal);
             INSERT INTO projection_projects VALUES ('p1', 'demo', '/tmp/t3demo');",
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES (?1, 'p1', 'OpenCode loop', 'opencode', '{\"branch\":\"main\"}', ?2, ?2, NULL, NULL)",
            rusqlite::params!["t3-oc-1", &now_iso],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('om1', 't3-oc-1', 'run-oc-1', 'user', 0, '2026-12-29T01:00:01Z', '2026-12-29T01:00:01Z', '{\"text\":\"Check loop\"}', NULL)",
            [],
        )?;
        // Empty "\n\n" assistant messages belonging to a run that HAS tool items (reproduces t3/opencode +1 diff!)
        for k in 0..5 {
            conn.execute(
                "INSERT INTO orchestration_v2_projection_messages VALUES (?1, 't3-oc-1', 'run-oc-1', 'assistant', 0, ?2, ?2, '{\"text\":\"\\n\\n\"}', NULL)",
                rusqlite::params![format!("om_empty_{k}"), format!("2026-12-29T01:00:0{}Z", 2 + k)],
            )?;
        }
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('om2', 't3-oc-1', 'run-oc-1', 'user', 0, '2026-12-29T01:01:01Z', '2026-12-29T01:01:01Z', '{\"text\":\"Stop looping\"}', NULL)",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('om3', 't3-oc-1', 'run-oc-1', 'assistant', 0, '2026-12-29T01:01:02Z', '2026-12-29T01:01:02Z', '{\"text\":\"\\n\\nStopped looping now.\"}', NULL)",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('oi1', 't3-oc-1', 'run-oc-1', 1, 'command_execution', 'completed', '{\"input\":\"ls\",\"output\":\"ok\"}')",
            [],
        )?;

        // Long T3 thread (2,420 messages sharing 1 big run with 400 tool items)
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES (?1, 'p1', 'Long 2420 thread', 'codex', '{\"branch\":\"main\"}', ?2, ?2, NULL, NULL)",
            rusqlite::params!["t3-long-2420", &now_iso],
        )?;
        let tx = conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO orchestration_v2_projection_messages VALUES (?1, 't3-long-2420', 'run-big-1', ?2, 0, ?3, ?3, ?4, NULL)",
            )?;
            for i in 0..2420usize {
                let role = if i % 2 == 0 { "user" } else { "assistant" };
                let ts = format!(
                    "2026-12-29T{:02}:{:02}:{:02}Z",
                    (i / 3600) % 24,
                    (i / 60) % 60,
                    i % 60
                );
                let payload = serde_json::json!({ "text": format!("T3 turn message number {i}") })
                    .to_string();
                stmt.execute(rusqlite::params![format!("lm_{i:05}"), role, ts, payload])?;
            }
            let mut istmt = tx.prepare(
                "INSERT INTO orchestration_v2_projection_turn_items VALUES (?1, 't3-long-2420', 'run-big-1', ?2, 'command_execution', 'completed', ?3)",
            )?;
            let big_out = "x".repeat(1500);
            for j in 0..400usize {
                let ipay = serde_json::json!({ "input": format!("cmd {j}"), "output": &big_out })
                    .to_string();
                istmt.execute(rusqlite::params![format!("li_{j:04}"), j as i64, ipay])?;
            }
        }
        tx.commit()?;
        drop(conn);

        // 2) Old Codex session with assistant response_item + user message containing
        //    ONLY `# Context from my IDE setup` (whitespace/empty after stripping!) + function_call
        let codex_dir = fake_home.join(".codex").join("sessions");
        fs::create_dir_all(&codex_dir)?;
        let codex_lines = [
            serde_json::json!({
                "type": "session_meta",
                "timestamp": now_iso,
                "payload": { "id": "codex-old-ide", "cwd": "/tmp/codex-old-repo" }
            }),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Fix parser bug\n\nplease" }] }
            }),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "user_message", "message": "Fix parser bug please" }
            }),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Investigating now." }] }
            }),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{
                        "type": "input_text",
                        "text": "# Context from my IDE setup:\n\n## Active file: foo.rs\n\n## My request for Codex:\n   \n"
                    }]
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": { "type": "function_call", "name": "shell", "call_id": "c_ide_1", "arguments": "{\"cmd\":\"ls\"}" }
            }),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "agent_message", "message": "Fixed." }
            }),
            // Large 300 KiB turn line (between 256 KiB and 512 KiB) must be counted identically
            // by BOTH `parsers.rs` and `turns.rs` via shared `MAX_LINE_BYTES`.
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": { "type": "user_message", "message": format!("Large context {}", "x".repeat(300 * 1024)) }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            codex_dir.join("rollout-codex-old-ide.jsonl"),
            format!("{codex_lines}\n"),
        )?;

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        // Item 6a: t3/opencode list turn_count MUST equal show total_turns!
        let all_list = store.list_recent(&SessionListRequest {
            limit: 20,
            ..Default::default()
        })?;
        for sid in ["t3::t3-oc-1", "t3::t3-long-2420", "codex::codex-old-ide"] {
            let hit = all_list
                .iter()
                .find(|h| h.id == sid)
                .unwrap_or_else(|| panic!("{sid} not indexed"));
            let show = store
                .show(&SessionShowRequest {
                    id: sid.to_owned(),
                    after_turn: None,
                    limit: 20,
                    max_chars: None,
                    ..Default::default()
                })?
                .unwrap_or_else(|| panic!("show failed for {sid}"));
            assert_eq!(
                hit.turn_count, show.total_turns,
                "Item 6: {sid} list turn_count ({}) MUST match show total_turns ({})",
                hit.turn_count, show.total_turns
            );
        }

        // Item 3: On the 2,420-turn T3 thread, late page (after_turn=2400) MUST NOT re-attach the
        // 400 tool calls of run-big-1 (turn 2 already owns them!), and repeated late page MUST hit
        // cache and stay super fast (< 50 ms).
        let end_p1 = store
            .show(&SessionShowRequest {
                id: "t3::t3-long-2420".to_owned(),
                after_turn: Some(2400),
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("end page 1");
        assert_eq!(end_p1.total_turns, 2420);
        assert_eq!(
            end_p1.turns.len(),
            20,
            "Item 3: late page should return all 20 prose turns without being blown up by run-big-1's 400 tool calls!"
        );
        assert!(
            end_p1.turns.iter().all(|t| t.tool_calls.is_empty()),
            "Item 3: run-big-1's tool calls belong only to its owning turn, not repeated on page 120"
        );
        let (hits_before, _) = turns::show_cache_stats_for_id_for_test("t3::t3-long-2420");
        let t0 = Instant::now();
        let end_p2 = store
            .show(&SessionShowRequest {
                id: "t3::t3-long-2420".to_owned(),
                after_turn: Some(2400),
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("end page 2");
        let elapsed_repeat = t0.elapsed();
        let (hits_after, _) = turns::show_cache_stats_for_id_for_test("t3::t3-long-2420");
        assert_eq!(end_p2.turns.len(), 20);
        assert!(
            hits_after > hits_before,
            "Item 3: repeat T3 page must hit cache"
        );
        assert!(
            elapsed_repeat < Duration::from_millis(100),
            "Item 3: repeat T3 late page must be fast, took {elapsed_repeat:?}"
        );

        // Unrelated write to ANOTHER thread in the same SQLite DB must NOT break this thread's cache!
        {
            let conn2 = rusqlite::Connection::open(&t3_db)?;
            conn2.execute(
                "INSERT INTO orchestration_v2_projection_messages VALUES ('om4', 't3-oc-1', 'run-oc-1', 'user', 0, '2026-12-29T01:02:00Z', '2026-12-29T01:02:00Z', '{\"text\":\"Unrelated thread msg\"}', NULL)",
                [],
            )?;
        }
        let (hits_b2, misses_b2) = turns::show_cache_stats_for_id_for_test("t3::t3-long-2420");
        let end_p3 = store
            .show(&SessionShowRequest {
                id: "t3::t3-long-2420".to_owned(),
                after_turn: Some(2400),
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("end page 3 after unrelated thread edit");
        let (hits_a2, misses_a2) = turns::show_cache_stats_for_id_for_test("t3::t3-long-2420");
        assert_eq!(end_p3.total_turns, 2420);
        assert!(
            hits_a2 > hits_b2 && misses_a2 == misses_b2,
            "Item 3: editing another T3 thread must NOT evict t3-long-2420 from cache (hits {hits_b2}->{hits_a2}, misses {misses_b2}->{misses_a2})"
        );

        Ok(())
    }

    #[test]
    fn tdd_0437_item8_subfolder_uses_git_root_repo_and_removed_worktree_has_no_parent_branch(
    ) -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let now_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);

        // Git repo `my-platform` on branch `parent-main-branch` with subfolder `packages/web`
        let repo_root = dir.path().join("my-platform");
        let sub_dir = repo_root.join("packages").join("web");
        fs::create_dir_all(repo_root.join(".git"))?;
        fs::create_dir_all(&sub_dir)?;
        fs::write(
            repo_root.join(".git").join("HEAD"),
            "ref: refs/heads/parent-main-branch\n",
        )?;

        // Removed worktree path `<repo_root>/.claude/worktrees/deleted-wt` (directory does NOT exist!)
        let deleted_wt = repo_root
            .join(".claude")
            .join("worktrees")
            .join("deleted-wt");

        let claude_dir = fake_home.join(".claude").join("projects").join("-tmp-sub");
        fs::create_dir_all(&claude_dir)?;

        // 8a) Session started inside subfolder `my-platform/packages/web`
        let sub_lines = [
            serde_json::json!({
                "type": "user",
                "cwd": sub_dir.display().to_string(),
                "timestamp": now_iso,
                "message": { "role": "user", "content": "Inspect web frontend subfolder" }
            }),
            serde_json::json!({
                "type": "assistant",
                "timestamp": now_iso,
                "message": { "role": "assistant", "content": [{ "type": "text", "text": "Done." }] }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(claude_dir.join("sub-sess.jsonl"), format!("{sub_lines}\n"))?;

        // 8b) Session from a REMOVED worktree with NO recorded gitBranch — MUST NOT inherit `parent-main-branch`!
        let wt_lines = [
            serde_json::json!({
                "type": "user",
                "cwd": deleted_wt.display().to_string(),
                "timestamp": now_iso,
                "message": { "role": "user", "content": "Work inside deleted worktree" }
            }),
            serde_json::json!({
                "type": "assistant",
                "timestamp": now_iso,
                "message": { "role": "assistant", "content": [{ "type": "text", "text": "Finished." }] }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            claude_dir.join("deleted-wt-sess.jsonl"),
            format!("{wt_lines}\n"),
        )?;

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        let list = store.list_recent(&SessionListRequest {
            limit: 10,
            ..Default::default()
        })?;

        let sub_hit = list
            .iter()
            .find(|h| h.session_id == "sub-sess")
            .expect("sub-sess indexed");
        assert_eq!(
            sub_hit.repo, "my-platform",
            "Item 8a: session in git subfolder must use git repo root name, not subfolder 'web'"
        );
        assert_eq!(sub_hit.branch.as_deref(), Some("parent-main-branch"));
        assert_eq!(sub_hit.worktree_path, None);

        let wt_hit = list
            .iter()
            .find(|h| h.session_id == "deleted-wt-sess")
            .expect("deleted-wt-sess indexed");
        assert_eq!(wt_hit.repo, "my-platform");
        assert_eq!(
            wt_hit.worktree_path.as_deref(),
            Some(deleted_wt.to_string_lossy().as_ref())
        );
        assert_eq!(
            wt_hit.branch, None,
            "Item 8b: removed worktree with no recorded branch must NOT inherit parent's current branch"
        );
        Ok(())
    }

    #[test]
    fn tdd_0439_item2_and_item6_t3_tool_distribution_pagination_truncation_and_cache_stamp(
    ) -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let t3_dir = fake_home.join(".t3").join("userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");

        let now_iso = chrono::Utc::now().to_rfc3339();
        let conn = rusqlite::Connection::open(&t3_db)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, title TEXT, workspace_root TEXT);
             CREATE TABLE orchestration_v2_projection_threads (
                thread_id TEXT PRIMARY KEY,
                project_id TEXT,
                title TEXT,
                default_provider TEXT,
                payload_json TEXT,
                created_at TEXT,
                updated_at TEXT,
                archived_at TEXT,
                deleted_at TEXT
             );
             CREATE TABLE orchestration_v2_projection_messages (
                message_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                run_id TEXT,
                role TEXT NOT NULL,
                streaming INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                search_text TEXT
             );
             CREATE TABLE orchestration_v2_projection_turn_items (
                turn_item_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                run_id TEXT,
                ordinal INTEGER NOT NULL,
                type TEXT NOT NULL,
                status TEXT,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
             );
             CREATE INDEX idx_msgs_thread ON orchestration_v2_projection_messages(thread_id, created_at, message_id);
             CREATE INDEX idx_items_thread_ord ON orchestration_v2_projection_turn_items(thread_id, ordinal);
             INSERT INTO projection_projects VALUES ('p1', 'demo', '/tmp/t3dist');",
        )?;

        // Thread A (Item 2a/2b — real T3 schema with user_message/assistant_message ordinals):
        // Single run 'run-ordinal' with 1 user + 5 assistant messages and 100 tool items (20 after
        // each assistant message). All 100 tools MUST appear on their preceding turns (NO 64 cap!).
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('thr-ord', 'p1', 'Ordinal dist', 'codex', '{\"branch\":\"main\"}', ?1, ?1, NULL, NULL)",
            rusqlite::params![&now_iso],
        )?;
        let mut ord = 100i64;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('msg-u0', 'thr-ord', 'run-ordinal', 'user', 0, '2026-12-29T10:00:00Z', '2026-12-29T10:00:00Z', '{\"text\":\"Run 100 commands\"}', NULL)",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('turn-item:message:msg-u0', 'thr-ord', 'run-ordinal', ?1, 'user_message', 'completed', '2026-12-29T10:00:00Z', '{}')",
            rusqlite::params![ord],
        )?;
        ord += 1;
        for m in 0..5usize {
            let mid = format!("message:provider:codex:native-item:m{m}");
            let tid_item = format!("turn-item:provider:codex:native-item:m{m}");
            let ts = format!("2026-12-29T10:{:02}:00Z", m + 1);
            let mpay = serde_json::json!({ "text": format!("Batch step {m}") }).to_string();
            conn.execute(
                "INSERT INTO orchestration_v2_projection_messages VALUES (?1, 'thr-ord', 'run-ordinal', 'assistant', 0, ?2, ?2, ?3, NULL)",
                rusqlite::params![&mid, &ts, &mpay],
            )?;
            conn.execute(
                "INSERT INTO orchestration_v2_projection_turn_items VALUES (?1, 'thr-ord', 'run-ordinal', ?2, 'assistant_message', 'completed', ?3, '{}')",
                rusqlite::params![&tid_item, ord, &ts],
            )?;
            ord += 1;
            for k in 0..20usize {
                let tool_num = m * 20 + k;
                let t_ts = format!("2026-12-29T10:{:02}:{:02}Z", m + 1, k + 1);
                let ipay = serde_json::json!({ "input": format!("echo cmd_{tool_num}"), "output": format!("out_{tool_num}") }).to_string();
                conn.execute(
                    "INSERT INTO orchestration_v2_projection_turn_items VALUES (?1, 'thr-ord', 'run-ordinal', ?2, 'command_execution', 'completed', ?3, ?4)",
                    rusqlite::params![format!("ti-ord-{tool_num:03}"), ord, &t_ts, &ipay],
                )?;
                ord += 1;
            }
        }

        // Thread B (Item 2a timestamp fallback without *_message items in turn_items):
        // Single run 'run-ts' with 4 assistant messages and 80 tools interleaved by created_at/updated_at.
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('thr-ts', 'p1', 'Timestamp dist', 'codex', '{\"branch\":\"main\"}', ?1, ?1, NULL, NULL)",
            rusqlite::params![&now_iso],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('ts-u0', 'thr-ts', 'run-ts', 'user', 0, '2026-12-29T11:00:00Z', '2026-12-29T11:00:00Z', '{\"text\":\"Start ts test\"}', NULL)",
            [],
        )?;
        for m in 0..4usize {
            let ts = format!("2026-12-29T11:{:02}:00Z", m + 1);
            let mpay = serde_json::json!({ "text": format!("TS batch {m}") }).to_string();
            conn.execute(
                "INSERT INTO orchestration_v2_projection_messages VALUES (?1, 'thr-ts', 'run-ts', 'assistant', 0, ?2, ?2, ?3, NULL)",
                rusqlite::params![format!("ts-m{m}"), &ts, &mpay],
            )?;
            for k in 0..20usize {
                let tool_num = m * 20 + k;
                let t_ts = format!("2026-12-29T11:{:02}:{:02}Z", m + 1, k + 1);
                let ipay =
                    serde_json::json!({ "input": format!("ts_cmd_{tool_num}"), "output": "ok" })
                        .to_string();
                conn.execute(
                    "INSERT INTO orchestration_v2_projection_turn_items VALUES (?1, 'thr-ts', 'run-ts', ?2, 'command_execution', 'completed', ?3, ?4)",
                    rusqlite::params![format!("ti-ts-{tool_num:03}"), tool_num as i64 + 1, &t_ts, &ipay],
                )?;
            }
        }

        // Thread C (Item 2c: single turn with 100 tools MUST report tool_calls_total=100 & tool_calls_truncated=true)
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('thr-cap', 'p1', 'Single turn cap', 'codex', '{\"branch\":\"main\"}', ?1, ?1, NULL, NULL)",
            rusqlite::params![&now_iso],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('cap-u0', 'thr-cap', 'run-cap', 'user', 0, '2026-12-29T12:00:00Z', '2026-12-29T12:00:00Z', '{\"text\":\"Big burst\"}', NULL)",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('cap-a0', 'thr-cap', 'run-cap', 'assistant', 0, '2026-12-29T12:00:01Z', '2026-12-29T12:00:01Z', '{\"text\":\"Running 100 commands\"}', NULL)",
            [],
        )?;
        for j in 0..100usize {
            let t_ts = format!(
                "2026-12-29T12:00:{:02}.{:03}Z",
                2 + (j / 10),
                (j % 10) * 100
            );
            let ipay =
                serde_json::json!({ "input": format!("burst_{j}"), "output": "ok" }).to_string();
            conn.execute(
                "INSERT INTO orchestration_v2_projection_turn_items VALUES (?1, 'thr-cap', 'run-cap', ?2, 'command_execution', 'completed', ?3, ?4)",
                rusqlite::params![format!("ti-cap-{j:03}"), j as i64 + 1, &t_ts, &ipay],
            )?;
        }

        // Thread D (Item 6: in-place tool status running -> completed invalidates cache immediately)
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('thr-live', 'p1', 'Live tool update', 'codex', '{\"branch\":\"main\"}', ?1, ?1, NULL, NULL)",
            rusqlite::params![&now_iso],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('live-u0', 'thr-live', 'run-live', 'user', 0, '2026-12-29T13:00:00Z', '2026-12-29T13:00:00Z', '{\"text\":\"Run tests\"}', NULL)",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('live-a0', 'thr-live', 'run-live', 'assistant', 0, '2026-12-29T13:00:01Z', '2026-12-29T13:00:01Z', '{\"text\":\"Executing\"}', NULL)",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-live-1', 'thr-live', 'run-live', 1, 'command_execution', 'running', '2026-12-29T13:00:02Z', '{\"input\":\"cargo test\"}')",
            [],
        )?;
        drop(conn);

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        // Check Thread A: all 100 tools distributed (20 per assistant turn), NO 64-per-run cap!
        let show_ord = store
            .show(&SessionShowRequest {
                id: "t3::thr-ord".to_owned(),
                after_turn: None,
                limit: 20,
                max_chars: Some(128_000),
                ..Default::default()
            })?
            .expect("thr-ord show");
        assert_eq!(show_ord.total_turns, 6);
        assert!(show_ord.turns[0].tool_calls.is_empty());
        let mut total_ord_tools = 0usize;
        for m in 0..5usize {
            let turn = &show_ord.turns[m + 1];
            assert_eq!(
                turn.tool_calls.len(),
                20,
                "Item 2a: turn {} must have its exact 20 tools, got {}",
                turn.turn_index,
                turn.tool_calls.len()
            );
            assert_eq!(
                turn.tool_calls[0].input_summary.as_deref(),
                Some(format!("echo cmd_{}", m * 20).as_str())
            );
            assert_eq!(
                turn.tool_calls[19].input_summary.as_deref(),
                Some(format!("echo cmd_{}", m * 20 + 19).as_str())
            );
            assert_eq!(turn.tool_calls_truncated, None);
            total_ord_tools += turn.tool_calls.len();
        }
        assert_eq!(
            total_ord_tools, 100,
            "Item 2b: all 100 tools across the run must appear"
        );

        // Check Thread B: timestamp distribution without *_message items
        let show_ts = store
            .show(&SessionShowRequest {
                id: "t3::thr-ts".to_owned(),
                after_turn: None,
                limit: 20,
                max_chars: Some(128_000),
                ..Default::default()
            })?
            .expect("thr-ts show");
        assert_eq!(show_ts.total_turns, 5);
        let mut total_ts_tools = 0usize;
        for m in 0..4usize {
            let turn = &show_ts.turns[m + 1];
            assert_eq!(
                turn.tool_calls.len(),
                20,
                "Item 2a (ts fallback): turn {} must have 20 tools, got {}",
                turn.turn_index,
                turn.tool_calls.len()
            );
            assert_eq!(
                turn.tool_calls[0].input_summary.as_deref(),
                Some(format!("ts_cmd_{}", m * 20).as_str())
            );
            total_ts_tools += turn.tool_calls.len();
        }
        assert_eq!(total_ts_tools, 80);

        // Check Thread C: single turn exceeding per-turn cap MUST mark tool_calls_total & tool_calls_truncated
        let show_cap = store
            .show(&SessionShowRequest {
                id: "t3::thr-cap".to_owned(),
                after_turn: None,
                limit: 20,
                max_chars: Some(128_000),
                ..Default::default()
            })?
            .expect("thr-cap show");
        let cap_turn = &show_cap.turns[1];
        assert_eq!(cap_turn.tool_calls.len(), 64);
        assert_eq!(
            cap_turn.tool_calls_total,
            Some(100),
            "Item 2c: truncated turn must expose tool_calls_total"
        );
        assert_eq!(
            cap_turn.tool_calls_truncated,
            Some(true),
            "Item 2c: truncated turn must expose tool_calls_truncated=true"
        );

        // Check Thread D (Item 6): initial running state has no output
        let show_live_1 = store
            .show(&SessionShowRequest {
                id: "t3::thr-live".to_owned(),
                after_turn: None,
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("thr-live show 1");
        assert_eq!(show_live_1.turns[1].tool_calls.len(), 1);
        assert_eq!(show_live_1.turns[1].tool_calls[0].output_summary, None);
        assert!(!show_live_1.turns[1].tool_calls[0].is_error);

        // Update the SAME tool item row in-place from running -> completed with new updated_at
        {
            let conn2 = rusqlite::Connection::open(&t3_db)?;
            conn2.execute(
                "UPDATE orchestration_v2_projection_turn_items \
                 SET status = 'completed', updated_at = '2026-12-29T13:00:09Z', \
                     payload_json = '{\"input\":\"cargo test\",\"output\":\"FAILED 1 test\",\"exitCode\":1}' \
                 WHERE turn_item_id = 'ti-live-1'",
                [],
            )?;
        }
        let show_live_2 = store
            .show(&SessionShowRequest {
                id: "t3::thr-live".to_owned(),
                after_turn: None,
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("thr-live show 2");
        assert_eq!(
            show_live_2.turns[1].tool_calls[0].output_summary.as_deref(),
            Some("FAILED 1 test"),
            "Item 6: in-place tool item update must invalidate T3 cache immediately"
        );
        assert!(show_live_2.turns[1].tool_calls[0].is_error);

        // Updating an item in ANOTHER thread must NOT evict thr-live from cache!
        {
            let conn3 = rusqlite::Connection::open(&t3_db)?;
            conn3.execute(
                "UPDATE orchestration_v2_projection_turn_items \
                 SET updated_at = '2026-12-29T13:05:00Z' \
                 WHERE turn_item_id = 'ti-cap-000'",
                [],
            )?;
        }
        let (hits_before, misses_before) = turns::show_cache_stats_for_id_for_test("t3::thr-live");
        let show_live_3 = store
            .show(&SessionShowRequest {
                id: "t3::thr-live".to_owned(),
                after_turn: None,
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("thr-live show 3");
        let (hits_after, misses_after) = turns::show_cache_stats_for_id_for_test("t3::thr-live");
        assert_eq!(
            show_live_3.turns[1].tool_calls[0].output_summary.as_deref(),
            Some("FAILED 1 test")
        );
        assert!(
            hits_after > hits_before && misses_after == misses_before,
            "Item 6: updating another thread's item must NOT evict thr-live cache"
        );
        Ok(())
    }

    #[test]
    fn tdd_0439_item3_oversized_jsonl_lines_preserve_turns_strip_images_and_clip_tool_output(
    ) -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let codex_dir = fake_home.join(".codex").join("sessions");
        let claude_dir = fake_home.join(".claude").join("projects").join("demo");
        fs::create_dir_all(&codex_dir)?;
        fs::create_dir_all(&claude_dir)?;

        let now_iso = chrono::Utc::now().to_rfc3339();
        let big_img_b64 = format!("data:image/png;base64,{}", "A".repeat(620 * 1024));
        let big_assistant_text = format!("Detailed 520KB analysis: {}", "word ".repeat(108 * 1024));
        let big_tool_out = format!(
            "build stdout DB_PASSWORD=FakeBigOut99 {}",
            "z".repeat(620 * 1024)
        );

        let codex_lines = [
            serde_json::json!({
                "type": "session_meta",
                "timestamp": now_iso,
                "payload": { "id": "codex-img-600k", "cwd": "/tmp/img-demo" }
            }),
            // 600+ KiB user message with pasted screenshot (response_item + event_msg)
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        { "type": "input_text", "text": "Fix the broken alignment in this screenshot" },
                        { "type": "input_image", "image_url": big_img_b64 }
                    ]
                }
            }),
            serde_json::json!({
                "type": "event_msg",
                "timestamp": now_iso,
                "payload": {
                    "type": "user_message",
                    "message": "Fix the broken alignment in this screenshot",
                    "images": [big_img_b64]
                }
            }),
            // Tool call with 620 KiB output
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": {
                    "type": "function_call",
                    "name": "exec_command",
                    "call_id": "call-big-out",
                    "arguments": "{\"cmd\":\"cargo test\"}"
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": {
                    "type": "function_call_output",
                    "call_id": "call-big-out",
                    "output": big_tool_out
                }
            }),
            // 520+ KiB assistant reply
            serde_json::json!({
                "type": "response_item",
                "timestamp": now_iso,
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": big_assistant_text }]
                }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            codex_dir.join("rollout-codex-img-600k.jsonl"),
            format!("{codex_lines}\n"),
        )?;

        // Claude session with 620 KiB base64 image block + 620 KiB tool_result
        let raw_png_b64 = format!("iVBORw0KGgo{}", "B".repeat(620 * 1024));
        let claude_lines = [
            serde_json::json!({
                "type": "user",
                "timestamp": now_iso,
                "cwd": "/tmp/img-demo",
                "sessionId": "claude-img-600k",
                "message": {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Inspect this crash dialog screenshot" },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": raw_png_b64
                            }
                        }
                    ]
                }
            }),
            serde_json::json!({
                "type": "assistant",
                "timestamp": now_iso,
                "cwd": "/tmp/img-demo",
                "sessionId": "claude-img-600k",
                "message": {
                    "role": "assistant",
                    "content": [
                        { "type": "text", "text": "Checking logs now" },
                        { "type": "tool_use", "id": "tu-big", "name": "Bash", "input": { "command": "cat big.log" } }
                    ]
                }
            }),
            serde_json::json!({
                "type": "user",
                "timestamp": now_iso,
                "cwd": "/tmp/img-demo",
                "sessionId": "claude-img-600k",
                "message": {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "tu-big", "content": big_tool_out }
                    ]
                }
            }),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(
            claude_dir.join("claude-img-600k.jsonl"),
            format!("{claude_lines}\n"),
        )?;

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        let list = store.list_recent(&SessionListRequest {
            limit: 10,
            ..Default::default()
        })?;

        // Check Codex 600 KiB session
        let codex_hit = list
            .iter()
            .find(|h| h.session_id == "codex-img-600k")
            .expect("codex-img-600k indexed");
        let codex_show = store
            .show(&SessionShowRequest {
                id: codex_hit.id.clone(),
                after_turn: None,
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("codex-img-600k show");
        assert_eq!(
            codex_hit.turn_count, codex_show.total_turns,
            "Item 3: Codex list turn_count ({}) MUST match show total_turns ({})",
            codex_hit.turn_count, codex_show.total_turns
        );
        assert!(
            codex_show
                .turns
                .iter()
                .any(|t| t.role == "user" && t.text.contains("Fix the broken alignment")),
            "Item 3: 600 KiB Codex user turn with input_image must NOT be dropped: {:?}",
            codex_show.turns
        );
        assert!(
            codex_show
                .turns
                .iter()
                .any(|t| t.role == "assistant" && t.text.contains("Detailed 520KB analysis")),
            "Item 3: 520 KiB Codex assistant turn must NOT be dropped"
        );
        let big_tc = codex_show
            .turns
            .iter()
            .flat_map(|t| t.tool_calls.iter())
            .find(|tc| tc.name == "exec_command")
            .expect("exec_command tool call present");
        let tc_out = big_tc
            .output_summary
            .as_deref()
            .expect("Item 3: 620 KiB tool output must be kept and clipped, not dropped");
        assert!(tc_out.contains("build stdout"));
        assert!(
            !tc_out.contains("FakeBigOut99"),
            "secret in oversized output must be redacted"
        );
        assert!(tc_out.chars().count() <= 405);

        // Check Claude 600 KiB session
        let claude_hit = list
            .iter()
            .find(|h| h.session_id == "claude-img-600k")
            .expect("claude-img-600k indexed");
        let claude_show = store
            .show(&SessionShowRequest {
                id: claude_hit.id.clone(),
                after_turn: None,
                limit: 20,
                max_chars: None,
                ..Default::default()
            })?
            .expect("claude-img-600k show");
        assert_eq!(
            claude_hit.turn_count, claude_show.total_turns,
            "Item 3: Claude list turn_count ({}) MUST match show total_turns ({})",
            claude_hit.turn_count, claude_show.total_turns
        );
        assert!(
            claude_show
                .turns
                .iter()
                .any(|t| t.role == "user" && t.text.contains("Inspect this crash dialog")),
            "Item 3: 600 KiB Claude user turn with base64 image must NOT be dropped"
        );
        let claude_tc = claude_show
            .turns
            .iter()
            .flat_map(|t| t.tool_calls.iter())
            .find(|tc| tc.name == "Bash")
            .expect("Claude Bash tool call present");
        let claude_out = claude_tc
            .output_summary
            .as_deref()
            .expect("Item 3: 620 KiB Claude tool_result must be kept and clipped");
        assert!(claude_out.contains("build stdout"));
        assert!(!claude_out.contains("FakeBigOut99"));
        Ok(())
    }

    #[test]
    fn tdd_0439_item4_and_item5_unique_session_ids_and_exact_t3_fusion() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let now_ts = chrono::Utc::now().timestamp();
        let now_iso = chrono::DateTime::<chrono::Utc>::from_timestamp(now_ts - 20, 0)
            .unwrap()
            .to_rfc3339();
        let later_iso = chrono::DateTime::<chrono::Utc>::from_timestamp(now_ts - 10, 0)
            .unwrap()
            .to_rfc3339();

        // 4a) Two Claude Desktop local-agent-mode-sessions `audit.jsonl` files
        let desktop_a = fake_home.join(
            "Library/Application Support/Claude/local-agent-mode-sessions/org1/ws1/local_aaa111",
        );
        let desktop_b = fake_home.join(
            "Library/Application Support/Claude/local-agent-mode-sessions/org1/ws1/local_bbb222",
        );
        fs::create_dir_all(&desktop_a)?;
        fs::create_dir_all(&desktop_b)?;
        fs::write(
            desktop_a.join("audit.jsonl"),
            format!(
                "{{\"type\":\"system\",\"session_id\":\"desk-sid-1\",\"timestamp\":\"{now_iso}\"}}\n\
                 {{\"type\":\"user\",\"session_id\":\"desk-sid-1\",\"cwd\":\"/tmp/desk\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"Desktop session one\"}}}}\n\
                 {{\"type\":\"assistant\",\"session_id\":\"desk-sid-1\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"Answer one\"}}]}}}}\n"
            ),
        )?;
        // Second audit.jsonl has NO inner session_id -> must fall back to parent `local_bbb222` (not `audit`)
        fs::write(
            desktop_b.join("audit.jsonl"),
            format!(
                "{{\"type\":\"user\",\"cwd\":\"/tmp/desk\",\"timestamp\":\"{later_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"Desktop session two\"}}}}\n\
                 {{\"type\":\"assistant\",\"timestamp\":\"{later_iso}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"Answer two\"}}]}}}}\n"
            ),
        )?;

        // 4b) Duplicate Claude subagent `agent-dup77.jsonl` in TWO different subagents/ folders
        let sub_a = fake_home.join(".claude/projects/-tmp-dup/parent-1/subagents");
        let sub_b = fake_home.join(".claude/projects/-tmp-dup/parent-2/subagents");
        fs::create_dir_all(&sub_a)?;
        fs::create_dir_all(&sub_b)?;
        let dup_sub_content = format!(
            "{{\"type\":\"user\",\"isSidechain\":true,\"sessionId\":\"parent-1\",\"cwd\":\"/tmp/dup\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"Subagent task\"}}}}\n\
             {{\"type\":\"assistant\",\"isSidechain\":true,\"sessionId\":\"parent-1\",\"cwd\":\"/tmp/dup\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"Subagent done\"}}]}}}}\n"
        );
        fs::write(sub_a.join("agent-dup77.jsonl"), &dup_sub_content)?;
        fs::write(sub_b.join("agent-dup77.jsonl"), &dup_sub_content)?;

        // 4c) Same Antigravity conversation UUID in three roots (1, 1, and 3 turns -> keep 3-turn copy)
        let ag_conv = "99999999-aaaa-bbbb-cccc-111111111111";
        for (subdir, turns_n) in [
            (".gemini/antigravity", 1usize),
            (".gemini/antigravity-cli", 1usize),
            (".gemini/antigravity-ide", 3usize),
        ] {
            let root = fake_home.join(subdir);
            fs::create_dir_all(&root)?;
            let db = root.join("conversation_summaries.db");
            let conn = rusqlite::Connection::open(&db)?;
            conn.execute_batch(
                "CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY, title TEXT, preview TEXT, last_modified_time TEXT, step_count INTEGER, workspace_uris TEXT);
                 CREATE TABLE conversations_fts (conversation_id TEXT, chunk_index INTEGER, archived INTEGER, user_body TEXT, agent_body TEXT);",
            )?;
            conn.execute(
                "INSERT INTO conversation_summaries VALUES (?1, 'Shared AG conv', 'AG preview', ?2, ?3, '[\"file:///tmp/ag-repo\"]')",
                rusqlite::params![ag_conv, &now_iso, turns_n as i64],
            )?;
            let tr_dir = root
                .join("brain")
                .join(ag_conv)
                .join(".system_generated")
                .join("logs");
            fs::create_dir_all(&tr_dir)?;
            let mut tr_lines = Vec::new();
            for k in 0..turns_n {
                tr_lines.push(
                    serde_json::json!({
                        "type": if k % 2 == 0 { "USER_INPUT" } else { "PLANNER_RESPONSE" },
                        "created_at": now_iso,
                        "text": format!("AG turn {k} in {subdir}")
                    })
                    .to_string(),
                );
            }
            fs::write(
                tr_dir.join("transcript.jsonl"),
                format!("{}\n", tr_lines.join("\n")),
            )?;
        }

        // 5) Exact T3 <-> native session fusion vs independent CLI sessions in SAME repo at SAME second
        let t3_dir = fake_home.join(".t3/userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");
        let conn = rusqlite::Connection::open(&t3_db)?;
        conn.execute_batch(
            "CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, title TEXT, workspace_root TEXT);
             CREATE TABLE orchestration_v2_projection_threads (
                thread_id TEXT PRIMARY KEY, project_id TEXT, title TEXT, default_provider TEXT,
                payload_json TEXT, created_at TEXT, updated_at TEXT, archived_at TEXT, deleted_at TEXT
             );
             CREATE TABLE orchestration_v2_projection_runs (run_id TEXT PRIMARY KEY, thread_id TEXT, status TEXT);
             CREATE TABLE orchestration_v2_projection_messages (
                message_id TEXT PRIMARY KEY, thread_id TEXT, run_id TEXT, role TEXT,
                streaming INTEGER, created_at TEXT, updated_at TEXT, payload_json TEXT, search_text TEXT
             );
             CREATE TABLE orchestration_v2_projection_provider_threads (
                provider_thread_id TEXT PRIMARY KEY, thread_id TEXT, provider TEXT,
                provider_session_id TEXT, payload_json TEXT
             );
             INSERT INTO projection_projects VALUES ('pf1', 'fusion-repo', '/tmp/fusion-repo');",
        )?;
        // Two parallel T3 Codex threads in /tmp/fusion-repo (thr-a is running, thr-b is idle)
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('t3-thr-a', 'pf1', 'T3 Thread A', 'codex', '{}', ?1, ?1, NULL, NULL)",
            rusqlite::params![&now_iso],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_runs VALUES ('run-a', 't3-thr-a', 'running')",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('ma1', 't3-thr-a', 'run-a', 'user', 0, ?1, ?1, '{\"text\":\"Task A\"}', 'Task A')",
            rusqlite::params![&now_iso],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-a', 't3-thr-a', 'codex', 'ps-a', '{\"nativeThreadRef\":{\"driver\":\"codex\",\"nativeId\":\"codex-owned-a\",\"strength\":\"strong\"}}')",
            [],
        )?;

        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('t3-thr-b', 'pf1', 'T3 Thread B', 'codex', '{}', ?1, ?1, NULL, NULL)",
            rusqlite::params![&later_iso],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_runs VALUES ('run-b', 't3-thr-b', 'completed')",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('mb1', 't3-thr-b', 'run-b', 'user', 0, ?1, ?1, '{\"text\":\"Task B\"}', 'Task B')",
            rusqlite::params![&later_iso],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES ('pt-b', 't3-thr-b', 'codex', 'ps-b', '{\"nativeThreadRef\":{\"driver\":\"codex\",\"nativeId\":\"codex-owned-b\",\"strength\":\"strong\"}}')",
            [],
        )?;
        drop(conn);

        let codex_dir = fake_home.join(".codex/sessions");
        fs::create_dir_all(&codex_dir)?;
        // codex-owned-a has timestamp closer to thr-b (`later_iso`), but nativeId belongs to thr-a!
        fs::write(
            codex_dir.join("rollout-codex-owned-a.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{later_iso}\",\"payload\":{{\"id\":\"codex-owned-a\",\"cwd\":\"/tmp/fusion-repo\",\"originator\":\"T3 Code\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{later_iso}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Task A\"}}}}\n"
            ),
        )?;
        // codex-owned-b has timestamp closer to thr-a (`now_iso`), but nativeId belongs to thr-b!
        fs::write(
            codex_dir.join("rollout-codex-owned-b.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"id\":\"codex-owned-b\",\"cwd\":\"/tmp/fusion-repo\",\"originator\":\"T3 Code\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Task B\"}}}}\n"
            ),
        )?;
        // Independent CLI Codex session in the EXACT SAME repo at the EXACT SAME second!
        fs::write(
            codex_dir.join("rollout-codex-cli-indep.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"id\":\"codex-cli-indep\",\"cwd\":\"/tmp/fusion-repo\",\"originator\":\"codex_cli_rs\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Independent CLI work\"}}}}\n"
            ),
        )?;
        // Independent Codex session with NO originator field in the SAME repo & second!
        fs::write(
            codex_dir.join("rollout-codex-no-orig.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"id\":\"codex-no-orig\",\"cwd\":\"/tmp/fusion-repo\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Other standalone session\"}}}}\n"
            ),
        )?;

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        // Check general invariant: paginating to the end returns ZERO duplicate IDs for every agent!
        for ag in [
            None,
            Some("claude"),
            Some("codex"),
            Some("t3"),
            Some("antigravity"),
        ] {
            let mut offset = 0usize;
            let mut seen_ids = HashSet::new();
            loop {
                let page = store.list_recent_page(&SessionListRequest {
                    agent: ag.map(str::to_owned),
                    limit: 2,
                    offset,
                    ..Default::default()
                })?;
                for s in &page.sessions {
                    assert!(
                        seen_ids.insert(s.id.clone()),
                        "Item 4: duplicate session id {:?} in agent={ag:?} list",
                        s.id
                    );
                }
                if !page.has_more {
                    break;
                }
                offset = page.next_offset.unwrap();
            }
        }

        // Check 4a: Claude Desktop audit.jsonl sessions have distinct IDs (never `claude::audit`)
        let claude_list = store.list_recent(&SessionListRequest {
            agent: Some("claude".to_owned()),
            limit: 50,
            ..Default::default()
        })?;
        assert!(
            !claude_list.iter().any(|s| s.id == "claude::audit"),
            "Item 4a: must never emit generic id `claude::audit`: {:?}",
            claude_list.iter().map(|s| &s.id).collect::<Vec<_>>()
        );
        assert!(
            claude_list.iter().any(|s| s.id == "claude::desk-sid-1"),
            "Item 4a: audit.jsonl with inner session_id must use claude::desk-sid-1"
        );
        assert!(
            claude_list.iter().any(|s| s.id == "claude::local_bbb222"),
            "Item 4a: audit.jsonl without inner session_id must fall back to claude::local_bbb222"
        );
        let show_desk_1 = store
            .show(&SessionShowRequest {
                id: "claude::desk-sid-1".to_owned(),
                ..Default::default()
            })?
            .expect("show claude::desk-sid-1");
        assert!(show_desk_1.turns[0].text.contains("Desktop session one"));
        let show_desk_2 = store
            .show(&SessionShowRequest {
                id: "claude::local_bbb222".to_owned(),
                ..Default::default()
            })?
            .expect("show claude::local_bbb222");
        assert!(show_desk_2.turns[0].text.contains("Desktop session two"));

        // Check 4b: duplicate Claude subagent appears ONCE
        assert_eq!(
            claude_list
                .iter()
                .filter(|s| s.id == "claude::agent-dup77")
                .count(),
            1,
            "Item 4b: duplicate agent-dup77.jsonl must appear once"
        );

        // Check 4c: shared Antigravity conversation appears ONCE with the 3-turn copy
        let ag_list = store.list_recent(&SessionListRequest {
            agent: Some("antigravity".to_owned()),
            limit: 50,
            ..Default::default()
        })?;
        assert_eq!(
            ag_list.len(),
            1,
            "Item 4c: Antigravity conversation across 3 roots must appear once, got {:?}",
            ag_list
                .iter()
                .map(|s| (&s.id, s.turn_count))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            ag_list[0].turn_count, 3,
            "Item 4c: must keep the most complete Antigravity copy (3 turns)"
        );

        // Check 5: unfiltered list keeps independent CLI sessions & fuses owned sessions to EXACT T3 threads!
        let combined = store.list_recent(&SessionListRequest {
            repo: Some("fusion-repo".to_owned()),
            limit: 50,
            ..Default::default()
        })?;
        assert!(
            combined.iter().any(|s| s.session_id == "codex-cli-indep"),
            "Item 5: independent CLI Codex session must NOT be absorbed by T3 thread"
        );
        assert!(
            combined.iter().any(|s| s.session_id == "codex-no-orig"),
            "Item 5: non-T3 Codex session without originator must NOT be absorbed by T3 thread"
        );
        assert!(
            !combined.iter().any(|s| s.session_id == "codex-owned-a" || s.session_id == "codex-owned-b"),
            "Item 5: T3-owned Codex sessions matched by nativeId must be fused into their T3 threads"
        );
        let thr_a = combined
            .iter()
            .find(|s| s.session_id == "t3-thr-a")
            .expect("t3-thr-a");
        let thr_b = combined
            .iter()
            .find(|s| s.session_id == "t3-thr-b")
            .expect("t3-thr-b");
        assert!(
            thr_a
                .linked_session_ids
                .contains(&"codex-owned-a".to_owned())
                && !thr_a
                    .linked_session_ids
                    .contains(&"codex-owned-b".to_owned()),
            "Item 5: thr-a must fuse with codex-owned-a by nativeId (not closer timestamp b): {:?}",
            thr_a.linked_session_ids
        );
        assert!(
            thr_b
                .linked_session_ids
                .contains(&"codex-owned-b".to_owned())
                && !thr_b
                    .linked_session_ids
                    .contains(&"codex-owned-a".to_owned()),
            "Item 5: thr-b must fuse with codex-owned-b by nativeId: {:?}",
            thr_b.linked_session_ids
        );

        // Filtered --agent codex: independent sessions have NO fake parent_session_id and working=false,
        // while owned sessions get their EXACT T3 parent and working state!
        let codex_only = store.list_recent(&SessionListRequest {
            agent: Some("codex".to_owned()),
            repo: Some("fusion-repo".to_owned()),
            limit: 50,
            ..Default::default()
        })?;
        let indep = codex_only
            .iter()
            .find(|s| s.session_id == "codex-cli-indep")
            .expect("codex-cli-indep in --agent codex");
        assert_eq!(
            indep.parent_session_id, None,
            "Item 5: CLI session must not get fake T3 parent"
        );
        assert!(
            !indep.working,
            "Item 5: CLI session must not inherit fake working=true"
        );
        let no_orig = codex_only
            .iter()
            .find(|s| s.session_id == "codex-no-orig")
            .expect("codex-no-orig in --agent codex");
        assert_eq!(no_orig.parent_session_id, None);
        assert!(!no_orig.working);
        let owned_a = codex_only
            .iter()
            .find(|s| s.session_id == "codex-owned-a")
            .expect("codex-owned-a in --agent codex");
        assert_eq!(owned_a.parent_session_id.as_deref(), Some("t3-thr-a"));
        assert!(
            owned_a.working,
            "Item 5: codex-owned-a must inherit working=true from t3-thr-a"
        );
        let owned_b = codex_only
            .iter()
            .find(|s| s.session_id == "codex-owned-b")
            .expect("codex-owned-b in --agent codex");
        assert_eq!(owned_b.parent_session_id.as_deref(), Some("t3-thr-b"));
        assert!(
            !owned_b.working,
            "Item 5: codex-owned-b must stay working=false from t3-thr-b"
        );

        Ok(())
    }

    #[test]
    fn tdd_0440_item3_keyless_ambiguous_parallel_t3_threads_never_cross_link() -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let now_ts = chrono::Utc::now().timestamp();
        let iso = |delta: i64| {
            chrono::DateTime::<chrono::Utc>::from_timestamp(now_ts - delta, 0)
                .unwrap()
                .to_rfc3339()
        };

        let t3_dir = fake_home.join(".t3/userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");
        let conn = rusqlite::Connection::open(&t3_db)?;
        conn.execute_batch(
            "CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, title TEXT, workspace_root TEXT);
             CREATE TABLE orchestration_v2_projection_threads (
                thread_id TEXT PRIMARY KEY, project_id TEXT, title TEXT, default_provider TEXT,
                payload_json TEXT, created_at TEXT, updated_at TEXT, archived_at TEXT, deleted_at TEXT
             );
             CREATE TABLE orchestration_v2_projection_runs (run_id TEXT PRIMARY KEY, thread_id TEXT, status TEXT);
             CREATE TABLE orchestration_v2_projection_messages (
                message_id TEXT PRIMARY KEY, thread_id TEXT, run_id TEXT, role TEXT,
                streaming INTEGER, created_at TEXT, updated_at TEXT, payload_json TEXT, search_text TEXT
             );
             INSERT INTO projection_projects VALUES ('pa', 'ambig-repo', '/tmp/ambig-repo');
             INSERT INTO projection_projects VALUES ('pu', 'unique-repo', '/tmp/unique-repo');",
        )?;
        // Two parallel keyless T3 threads in `ambig-repo` (NO provider_threads table!)
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('t3-amb-1', 'pa', 'Parallel 1', 'codex', '{}', ?1, ?1, NULL, NULL)",
            rusqlite::params![iso(40)],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_runs VALUES ('ra1', 't3-amb-1', 'running')",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('ma1', 't3-amb-1', 'ra1', 'user', 0, ?1, ?1, '{\"text\":\"Work 1\"}', 'Work 1')",
            rusqlite::params![iso(40)],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('t3-amb-2', 'pa', 'Parallel 2', 'codex', '{}', ?1, ?1, NULL, NULL)",
            rusqlite::params![iso(20)],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_runs VALUES ('ra2', 't3-amb-2', 'completed')",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('ma2', 't3-amb-2', 'ra2', 'user', 0, ?1, ?1, '{\"text\":\"Work 2\"}', 'Work 2')",
            rusqlite::params![iso(20)],
        )?;
        // Single unique keyless T3 thread in `unique-repo`
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('t3-uniq-1', 'pu', 'Unique 1', 'codex', '{}', ?1, ?1, NULL, NULL)",
            rusqlite::params![iso(30)],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_runs VALUES ('ru1', 't3-uniq-1', 'running')",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('mu1', 't3-uniq-1', 'ru1', 'user', 0, ?1, ?1, '{\"text\":\"Solo work\"}', 'Solo work')",
            rusqlite::params![iso(30)],
        )?;
        drop(conn);

        let codex_dir = fake_home.join(".codex/sessions");
        fs::create_dir_all(&codex_dir)?;
        // Two T3-origin Codex sessions with crossed timestamps in `ambig-repo`
        fs::write(
            codex_dir.join("rollout-amb-x.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{}\",\"payload\":{{\"id\":\"codex-amb-x\",\"cwd\":\"/tmp/ambig-repo\",\"originator\":\"T3 Code\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Work 1\"}}}}\n",
                iso(22),
                iso(22)
            ),
        )?;
        fs::write(
            codex_dir.join("rollout-amb-y.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{}\",\"payload\":{{\"id\":\"codex-amb-y\",\"cwd\":\"/tmp/ambig-repo\",\"originator\":\"T3 Code\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Work 2\"}}}}\n",
                iso(38),
                iso(38)
            ),
        )?;
        // Single T3-origin Codex session in `unique-repo` (unambiguous single candidate!)
        fs::write(
            codex_dir.join("rollout-uniq-1.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{}\",\"payload\":{{\"id\":\"codex-uniq-1\",\"cwd\":\"/tmp/unique-repo\",\"originator\":\"T3 Code\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Solo work\"}}}}\n",
                iso(28),
                iso(28)
            ),
        )?;

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        // Ambiguous keyless parallel threads MUST NOT fuse or swap!
        let amb_combined = store.list_recent(&SessionListRequest {
            repo: Some("ambig-repo".to_owned()),
            limit: 20,
            ..Default::default()
        })?;
        assert!(
            amb_combined.iter().any(|s| s.session_id == "codex-amb-x")
                && amb_combined.iter().any(|s| s.session_id == "codex-amb-y"),
            "Item 3: ambiguous parallel keyless T3 sessions must NOT be fused by time proximity: {:?}",
            amb_combined.iter().map(|s| (&s.id, &s.linked_session_ids)).collect::<Vec<_>>()
        );
        let amb_codex = store.list_recent(&SessionListRequest {
            agent: Some("codex".to_owned()),
            repo: Some("ambig-repo".to_owned()),
            limit: 20,
            ..Default::default()
        })?;
        for sid in ["codex-amb-x", "codex-amb-y"] {
            let hit = amb_codex.iter().find(|s| s.session_id == sid).expect(sid);
            assert_eq!(
                hit.parent_session_id, None,
                "Item 3: ambiguous keyless {sid} must stay without parent_session_id"
            );
            assert!(!hit.working);
        }

        // Single unambiguous keyless T3 candidate in `unique-repo` STILL fuses cleanly!
        let uniq_combined = store.list_recent(&SessionListRequest {
            repo: Some("unique-repo".to_owned()),
            limit: 20,
            ..Default::default()
        })?;
        assert_eq!(uniq_combined.len(), 1);
        assert_eq!(uniq_combined[0].session_id, "t3-uniq-1");
        assert!(uniq_combined[0]
            .linked_session_ids
            .contains(&"codex-uniq-1".to_owned()));
        let uniq_codex = store.list_recent(&SessionListRequest {
            agent: Some("codex".to_owned()),
            repo: Some("unique-repo".to_owned()),
            limit: 20,
            ..Default::default()
        })?;
        assert_eq!(
            uniq_codex[0].parent_session_id.as_deref(),
            Some("t3-uniq-1")
        );
        assert!(uniq_codex[0].working);

        Ok(())
    }

    #[test]
    fn tdd_0440_item4_streaming_34mib_jsonl_line_preserves_turn_and_list_show_parity() -> Result<()>
    {
        use std::io::Write;

        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let codex_dir = fake_home.join(".codex/sessions");
        fs::create_dir_all(&codex_dir)?;

        let now_iso = chrono::Utc::now().to_rfc3339();
        let file_path = codex_dir.join("rollout-codex-34mb.jsonl");
        {
            let mut w = std::io::BufWriter::new(fs::File::create(&file_path)?);
            writeln!(
                w,
                "{{\"type\":\"session_meta\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"id\":\"codex-34mb\",\"cwd\":\"/tmp/big-img\"}}}}"
            )?;
            // Write a >34 MiB single JSONL line with input_image BEFORE input_text!
            write!(
                w,
                "{{\"type\":\"response_item\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,"
            )?;
            let chunk = vec![b'A'; 1024 * 1024];
            for _ in 0..34 {
                w.write_all(&chunk)?;
            }
            writeln!(
                w,
                "\"}},{{\"type\":\"input_text\",\"text\":\"Inspect this 34MiB pasted screenshot\"}}]}}}}"
            )?;
            writeln!(
                w,
                "{{\"type\":\"response_item\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"Screenshot analyzed cleanly.\"}}]}}}}"
            )?;
            w.flush()?;
        }
        assert!(fs::metadata(&file_path)?.len() > 34 * 1024 * 1024);

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        let list = store.list_recent(&SessionListRequest {
            agent: Some("codex".to_owned()),
            limit: 10,
            ..Default::default()
        })?;
        let hit = list
            .iter()
            .find(|h| h.session_id == "codex-34mb")
            .expect("Item 4: 34 MiB line session must be indexed");
        let show = store
            .show(&SessionShowRequest {
                id: hit.id.clone(),
                after_turn: None,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("Item 4: 34 MiB session show");
        assert_eq!(
            hit.turn_count, 2,
            "Item 4: 34 MiB user turn must be counted in list"
        );
        assert_eq!(
            hit.turn_count, show.total_turns,
            "Item 4: list turn_count ({}) must match show total_turns ({})",
            hit.turn_count, show.total_turns
        );
        assert!(
            show.turns[0]
                .text
                .contains("Inspect this 34MiB pasted screenshot"),
            "Item 4: user text after 34 MiB image must be preserved: {:?}",
            show.turns[0].text
        );
        assert!(show.turns[1].text.contains("Screenshot analyzed cleanly"));
        Ok(())
    }

    #[test]
    fn tdd_0440_item6_t3_web_search_subagent_pre_assistant_tools_and_truncation_markers(
    ) -> Result<()> {
        let dir = tempdir()?;
        let data_dir = dir.path().join("data");
        let fake_home = dir.path().join("home");
        let t3_dir = fake_home.join(".t3").join("userdata");
        fs::create_dir_all(&t3_dir)?;
        let t3_db = t3_dir.join("statev2.sqlite");

        let now_iso = chrono::Utc::now().to_rfc3339();
        let conn = rusqlite::Connection::open(&t3_db)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE projection_projects (project_id TEXT PRIMARY KEY, title TEXT, workspace_root TEXT);
             CREATE TABLE orchestration_v2_projection_threads (
                thread_id TEXT PRIMARY KEY,
                project_id TEXT,
                title TEXT,
                default_provider TEXT,
                payload_json TEXT,
                created_at TEXT,
                updated_at TEXT,
                archived_at TEXT,
                deleted_at TEXT
             );
             CREATE TABLE orchestration_v2_projection_messages (
                message_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                run_id TEXT,
                role TEXT NOT NULL,
                streaming INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                search_text TEXT
             );
             CREATE TABLE orchestration_v2_projection_turn_items (
                turn_item_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                run_id TEXT,
                ordinal INTEGER NOT NULL,
                type TEXT NOT NULL,
                status TEXT,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
             );
             INSERT INTO projection_projects VALUES ('p1', 'demo', '/tmp/t3ux');",
        )?;

        // Build a T3 thread with:
        //  - user_message at ordinal 1
        //  - pre-reply command_execution + web_search + subagent at ordinals 2..4 (BEFORE first assistant message!)
        //  - assistant_message at ordinal 5 with >4,500 chars of text (triggering text_truncated + text_chars)
        //  - second run with empty-text assistant_message + only a web_search item (must keep turn_count == total_turns)
        conn.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES ('thr-ux', 'p1', 'UX polish thread', 'codex', '{\"branch\":\"main\"}', ?1, ?1, NULL, NULL)",
            rusqlite::params![&now_iso],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('ux-u1', 'thr-ux', 'run-1', 'user', 0, '2026-12-30T08:00:00Z', '2026-12-30T08:00:00Z', '{\"text\":\"Check web docs and delegate research\"}', NULL)",
            [],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('turn-item:message:ux-u1', 'thr-ux', 'run-1', 1, 'user_message', 'completed', '2026-12-30T08:00:00Z', '{}')",
            [],
        )?;
        let long_cmd = format!("echo {}", "a".repeat(520));
        let long_out = "b".repeat(520);
        let cmd_payload = serde_json::json!({ "input": long_cmd, "output": long_out }).to_string();
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-cmd-pre', 'thr-ux', 'run-1', 2, 'command_execution', 'completed', '2026-12-30T08:00:01Z', ?1)",
            rusqlite::params![&cmd_payload],
        )?;
        let ws_payload = serde_json::json!({
            "title": "Search RFC docs",
            "patterns": ["rust tantivy segment merge"],
            "results": ["https://example.invalid/tantivy-docs"]
        })
        .to_string();
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-web-pre', 'thr-ux', 'run-1', 3, 'web_search', 'completed', '2026-12-30T08:00:02Z', ?1)",
            rusqlite::params![&ws_payload],
        )?;
        let sub_payload = serde_json::json!({
            "title": "Codebase Researcher",
            "prompt": "Audit parser invariants with DB_PASSWORD=FakeSubSecret99",
            "result": "Found 2 candidate files"
        })
        .to_string();
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-sub-pre', 'thr-ux', 'run-1', 4, 'subagent', 'completed', '2026-12-30T08:00:03Z', ?1)",
            rusqlite::params![&sub_payload],
        )?;
        let long_assistant = format!("Summary: {}", "word ".repeat(900)); // > 4,500 chars
        let a1_payload = serde_json::json!({ "text": long_assistant }).to_string();
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('ux-a1', 'thr-ux', 'run-1', 'assistant', 0, '2026-12-30T08:00:05Z', '2026-12-30T08:00:05Z', ?1, NULL)",
            rusqlite::params![&a1_payload],
        )?;
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('turn-item:message:ux-a1', 'thr-ux', 'run-1', 5, 'assistant_message', 'completed', '2026-12-30T08:00:05Z', '{}')",
            [],
        )?;

        // Run 2: assistant message with empty text + only a web_search item
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('ux-a2', 'thr-ux', 'run-2', 'assistant', 0, '2026-12-30T08:01:00Z', '2026-12-30T08:01:00Z', '{\"text\":\"\"}', NULL)",
            [],
        )?;
        let ws2_payload = serde_json::json!({
            "patterns": ["follow-up lookup"],
            "results": ["hit"]
        })
        .to_string();
        conn.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES ('ti-web-r2', 'thr-ux', 'run-2', 6, 'web_search', 'completed', '2026-12-30T08:01:01Z', ?1)",
            rusqlite::params![&ws2_payload],
        )?;
        drop(conn);

        let store = SessionStore::open_or_create(&data_dir)?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        let list = store.list_recent(&SessionListRequest {
            agent: Some("t3".to_owned()),
            limit: 10,
            ..Default::default()
        })?;
        let hit = list
            .iter()
            .find(|h| h.session_id == "thr-ux")
            .expect("thr-ux indexed");
        let show = store
            .show(&SessionShowRequest {
                id: hit.id.clone(),
                after_turn: None,
                limit: 10,
                max_chars: None,
                ..Default::default()
            })?
            .expect("thr-ux show");

        assert_eq!(
            hit.turn_count, show.total_turns,
            "Item 6a: list turn_count ({}) must match show total_turns ({}) with web_search-only turn",
            hit.turn_count, show.total_turns
        );
        assert_eq!(
            show.total_turns, 3,
            "user + assistant1 + web_search-only assistant2"
        );

        // Item 6b: user turn must have ZERO tool_calls; all 3 pre-reply tools belong on assistant turn 1!
        assert!(
            show.turns[0].tool_calls.is_empty(),
            "Item 6b: pre-assistant tools must NOT attach to user turn: {:?}",
            show.turns[0].tool_calls
        );
        let a1_tools = &show.turns[1].tool_calls;
        let tool_names: Vec<&str> = a1_tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            tool_names,
            vec!["command_execution", "web_search", "subagent"],
            "Item 6a+6b: assistant turn 1 must hold command_execution, web_search, and subagent"
        );
        assert!(a1_tools[1]
            .input_summary
            .as_deref()
            .is_some_and(|s| s.contains("tantivy segment merge")));
        assert!(
            a1_tools[2]
                .input_summary
                .as_deref()
                .is_some_and(|s| !s.contains("FakeSubSecret99") && s.contains("[REDACTED_SECRET]")),
            "Item 6a: subagent prompt secrets must be redacted: {:?}",
            a1_tools[2].input_summary
        );
        assert_eq!(show.turns[2].tool_calls.len(), 1);
        assert_eq!(show.turns[2].tool_calls[0].name, "web_search");

        // Item 6d: truncation markers on turn text (>4000 chars) and tool summaries (>400 chars),
        // omitted on non-truncated turns/tools!
        let show_json = serde_json::to_value(&show)?;
        assert!(
            show_json["turns"][0].get("text_truncated").is_none(),
            "short user turn must omit text_truncated"
        );
        assert!(
            show_json["turns"][0].get("text_chars").is_none(),
            "short user turn must omit text_chars"
        );
        assert_eq!(
            show_json["turns"][1]["text_truncated"],
            serde_json::json!(true),
            "long assistant turn must emit text_truncated: true"
        );
        assert!(
            show_json["turns"][1]["text_chars"]
                .as_u64()
                .is_some_and(|n| n > 4_000),
            "long assistant turn must emit text_chars > 4000: {:?}",
            show_json["turns"][1]["text_chars"]
        );
        assert_eq!(
            show_json["turns"][1]["tool_calls"][0]["input_truncated"],
            serde_json::json!(true),
            ">400-char tool input must emit input_truncated: true"
        );
        assert_eq!(
            show_json["turns"][1]["tool_calls"][0]["output_truncated"],
            serde_json::json!(true),
            ">400-char tool output must emit output_truncated: true"
        );
        assert!(
            show_json["turns"][1]["tool_calls"][1]
                .get("input_truncated")
                .is_none(),
            "short tool input must omit input_truncated"
        );
        assert!(
            show_json["turns"][1]["tool_calls"][1]
                .get("output_truncated")
                .is_none(),
            "short tool output must omit output_truncated"
        );

        // Also test single-turn max_chars clipping marks text_truncated + text_chars
        let clipped = store
            .show(&SessionShowRequest {
                id: hit.id.clone(),
                after_turn: Some(1),
                limit: 1,
                max_chars: Some(2_000),
                ..Default::default()
            })?
            .expect("clipped page");
        let clipped_json = serde_json::to_value(&clipped)?;
        assert_eq!(
            clipped_json["turns"][0]["text_truncated"],
            serde_json::json!(true)
        );
        assert!(clipped_json["turns"][0]["text_chars"]
            .as_u64()
            .is_some_and(|n| n > 4_000));
        Ok(())
    }

    #[test]
    fn tdd_0500_files_touched_filters_dirty_mentions_and_keeps_valid_paths() -> Result<()> {
        let dir = tempdir()?;
        let fake_home = dir.path().join("home");
        let claude_dir = fake_home.join(".claude/projects/-tmp-cleanpaths");
        fs::create_dir_all(&claude_dir)?;
        let now_iso = chrono::Utc::now().to_rfc3339();
        let prose = "Check regex python3?|scripts/contracts/\\S+\\.sh and glob $S/*.sh and url dev.meta.ai/install.sh and braces ~/.hermes/profiles/<perfil>/{SOUL.md and HAR/DeveloperTools.swift and RT/bots/secrets.rs and .txt/.md/.rs and MEMENTO_0_4_38/39_VALIDATION.md plus real file crates/app-runtime/src/bridge.rs";
        let line1 = serde_json::json!({
            "type": "user",
            "uuid": "u-clean-1",
            "cwd": "/Users/demo/cleanpaths",
            "timestamp": now_iso,
            "message": { "role": "user", "content": prose }
        });
        let line2 = serde_json::json!({
            "type": "assistant",
            "uuid": "a-clean-1",
            "parentUuid": "u-clean-1",
            "cwd": "/Users/demo/cleanpaths",
            "timestamp": now_iso,
            "message": {
                "role": "assistant",
                "stop_reason": "end_turn",
                "content": [
                    { "type": "tool_use", "id": "tu-1", "name": "Read", "input": { "file_path": "libmemento/src/ops_memory/redact.rs" } },
                    { "type": "text", "text": "Done inspecting." }
                ]
            }
        });
        fs::write(
            claude_dir.join("clean-paths-sess.jsonl"),
            format!("{line1}\n{line2}\n"),
        )?;

        let store = SessionStore::open_or_create(&dir.path().join("sessions"))?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;
        let list = store.list_recent(&SessionListRequest::default())?;
        let hit = list
            .iter()
            .find(|s| s.session_id == "clean-paths-sess")
            .expect("indexed claude session");

        for dirty in [
            "python3?|scripts/contracts/\\S+\\.sh",
            "$S/*.sh",
            "dev.meta.ai/install.sh",
            "~/.hermes/profiles/<perfil>/{SOUL.md",
            "HAR/DeveloperTools.swift",
            "RT/bots/secrets.rs",
            ".txt/.md/.rs",
            "MEMENTO_0_4_38/39_VALIDATION.md",
        ] {
            assert!(
                !hit.files_touched
                    .iter()
                    .any(|f| f.contains(dirty) || f == dirty),
                "v0.5.0 P0: dirty entry {dirty:?} leaked into files_touched: {:?}",
                hit.files_touched
            );
        }
        assert!(
            hit.files_touched
                .iter()
                .any(|f| f == "libmemento/src/ops_memory/redact.rs"),
            "valid tool-call path must be kept: {:?}",
            hit.files_touched
        );
        assert!(
            hit.files_touched
                .iter()
                .any(|f| f == "crates/app-runtime/src/bridge.rs"),
            "valid relative path mention must be kept: {:?}",
            hit.files_touched
        );
        Ok(())
    }

    #[test]
    fn tdd_0500_oversized_520kib_jsonl_reports_real_text_chars_and_preclipped() -> Result<()> {
        let dir = tempdir()?;
        let fake_home = dir.path().join("home");
        let codex_dir = fake_home.join(".codex/sessions/2026/12/31");
        fs::create_dir_all(&codex_dir)?;
        let now_iso = chrono::Utc::now().to_rfc3339();
        let huge_text = "x".repeat(530_000);
        let l1 = serde_json::json!({
            "type": "session_meta",
            "timestamp": now_iso,
            "payload": { "id": "codex-520k", "cwd": "/Users/demo/bigproj" }
        });
        let l2 = serde_json::json!({
            "type": "event_msg",
            "timestamp": now_iso,
            "payload": { "type": "user_message", "message": "Summarize giant payload" }
        });
        let l3 = serde_json::json!({
            "type": "event_msg",
            "timestamp": now_iso,
            "payload": { "type": "agent_message", "message": huge_text }
        });
        fs::write(
            codex_dir.join("rollout-2026-12-31T10-00-00-codex-520k.jsonl"),
            format!("{l1}\n{l2}\n{l3}\n"),
        )?;

        let store = SessionStore::open_or_create(&dir.path().join("sessions"))?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;
        let shown = store
            .show(&SessionShowRequest {
                id: "codex::codex-520k".to_owned(),
                ..Default::default()
            })?
            .expect("show codex-520k");
        assert_eq!(shown.total_turns, 2);
        let big_turn = &shown.turns[1];
        assert_eq!(big_turn.text_truncated, Some(true));
        assert_eq!(big_turn.text_preclipped, Some(true));
        assert!(
            big_turn.text_chars.is_some_and(|n| n >= 520_000),
            "v0.5.0 P0: text_chars must report real original size (~530k), NOT 32768; got {:?}",
            big_turn.text_chars
        );
        assert!(
            !big_turn.text.contains("MEMENTO_PRECLIP"),
            "internal preclip marker must never leak into output text"
        );
        Ok(())
    }

    #[test]
    fn tdd_0500_server_side_exclusion_policy_enforced_on_index_list_search_show() -> Result<()> {
        let dir = tempdir()?;
        let fake_home = dir.path().join("home");
        let claude_keep = fake_home.join(".claude/projects/-Users-demo-realapp");
        let claude_tmp = fake_home.join(".claude/projects/-private-tmp-smoke");
        let codex_dir = fake_home.join(".codex/sessions/2026/12/31");
        fs::create_dir_all(&claude_keep)?;
        fs::create_dir_all(&claude_tmp)?;
        fs::create_dir_all(&codex_dir)?;
        let now_iso = chrono::Utc::now().to_rfc3339();

        fs::write(
            claude_keep.join("keep-1.jsonl"),
            format!(
                "{{\"type\":\"user\",\"uuid\":\"u1\",\"cwd\":\"/Users/demo/realapp\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"UniqueTokenRealWork in realapp workspace\"}}}}\n\
                 {{\"type\":\"assistant\",\"uuid\":\"a1\",\"parentUuid\":\"u1\",\"cwd\":\"/Users/demo/realapp\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"assistant\",\"stop_reason\":\"end_turn\",\"content\":[{{\"type\":\"text\",\"text\":\"Completed work in realapp.\"}}]}}}}\n"
            ),
        )?;
        fs::write(
            claude_tmp.join("tmp-1.jsonl"),
            format!(
                "{{\"type\":\"user\",\"uuid\":\"u2\",\"cwd\":\"/private/tmp/smoke-run\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"UniqueTokenRealWork in ephemeral tmp\"}}}}\n\
                 {{\"type\":\"assistant\",\"uuid\":\"a2\",\"parentUuid\":\"u2\",\"cwd\":\"/private/tmp/smoke-run\",\"timestamp\":\"{now_iso}\",\"message\":{{\"role\":\"assistant\",\"stop_reason\":\"end_turn\",\"content\":[{{\"type\":\"text\",\"text\":\"Completed smoke run.\"}}]}}}}\n"
            ),
        )?;
        fs::write(
            codex_dir.join("rollout-2026-12-31T10-00-00-codex-exc.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"id\":\"codex-exc\",\"cwd\":\"/Users/demo/realapp\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"UniqueTokenRealWork in excluded agent\"}}}}\n"
            ),
        )?;

        let store = SessionStore::open_or_create(&dir.path().join("sessions"))?;
        // First index WITHOUT policy to simulate pre-existing records in Tantivy, then enable policy
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;
        assert_eq!(store.list_recent(&SessionListRequest::default())?.len(), 3);

        // Enable server-side policy excluding agent "codex" and default ephemeral tmp paths
        store.set_exclusion_policy(SessionExclusionPolicy {
            exclude_agents: vec!["codex".to_owned()],
            exclude_paths: SessionExclusionPolicy::default_ephemeral_paths(),
            exclude_source_patterns: Vec::new(),
        });

        // Defense-in-depth at read time: list, search (even with explicit --agent codex!), and show MUST hide excluded sessions!
        let listed = store.list_recent(&SessionListRequest::default())?;
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].session_id, "keep-1");

        let bypass_list = store.list_recent(&SessionListRequest {
            agent: Some("codex".to_owned()),
            ..Default::default()
        })?;
        assert!(
            bypass_list.is_empty(),
            "client --agent must NOT bypass server-side exclude_agents"
        );

        let searched = store.search_rich(
            &SessionSearchRequest {
                query: "UniqueTokenRealWork".to_owned(),
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(searched.hits.len(), 1);
        assert_eq!(searched.hits[0].session_id, "keep-1");

        assert!(
            store
                .show(&SessionShowRequest {
                    id: "codex::codex-exc".to_owned(),
                    ..Default::default()
                })?
                .is_none(),
            "show must refuse excluded agent"
        );
        assert!(
            store
                .show(&SessionShowRequest {
                    id: "claude::tmp-1".to_owned(),
                    ..Default::default()
                })?
                .is_none(),
            "show must refuse excluded /private/tmp path"
        );

        // Re-indexing under policy must also avoid writing excluded records to Tantivy
        let store2 = SessionStore::open_or_create(&dir.path().join("sessions2"))?;
        store2.set_exclusion_policy(SessionExclusionPolicy {
            exclude_agents: vec!["codex".to_owned()],
            exclude_paths: SessionExclusionPolicy::default_ephemeral_paths(),
            exclude_source_patterns: Vec::new(),
        });
        let idx_stats = store2.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;
        assert_eq!(
            idx_stats.sessions_indexed, 1,
            "excluded sessions must not be indexed"
        );
        Ok(())
    }

    #[test]
    fn tdd_0500_sessions_show_tail_author_kind_native_ids_and_stop_reason() -> Result<()> {
        let dir = tempdir()?;
        let fake_home = dir.path().join("home");
        let claude_dir = fake_home.join(".claude/projects/-Users-demo-director");
        fs::create_dir_all(&claude_dir)?;
        let now_iso = chrono::Utc::now().to_rfc3339();

        let lines = [
            serde_json::json!({
                "type": "user", "uuid": "msg-u1", "cwd": "/Users/demo/director", "timestamp": now_iso,
                "message": { "role": "user", "content": "First genuine human request" }
            }),
            serde_json::json!({
                "type": "assistant", "uuid": "msg-a1", "parentUuid": "msg-u1", "cwd": "/Users/demo/director", "timestamp": now_iso,
                "message": { "role": "assistant", "stop_reason": "end_turn", "content": [{ "type": "text", "text": "First assistant reply" }] }
            }),
            serde_json::json!({
                "type": "user", "uuid": "msg-syn", "parentUuid": "msg-a1", "cwd": "/Users/demo/director", "timestamp": now_iso,
                "message": { "role": "user", "content": "Background task completed." }
            }),
            serde_json::json!({
                "type": "user", "uuid": "msg-u2", "parentUuid": "msg-syn", "cwd": "/Users/demo/director", "timestamp": now_iso,
                "message": { "role": "user", "content": "Second genuine human request" }
            }),
            serde_json::json!({
                "type": "assistant", "uuid": "msg-a2", "parentUuid": "msg-u2", "cwd": "/Users/demo/director", "timestamp": now_iso,
                "message": { "role": "assistant", "stop_reason": "end_turn", "content": [{ "type": "text", "text": "Second assistant reply" }] }
            }),
        ];
        fs::write(
            claude_dir.join("director-sess.jsonl"),
            lines
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )?;

        let store = SessionStore::open_or_create(&dir.path().join("sessions"))?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        // 1) Full show verifies native_message_id, parent_message_id, synthetic vs human classification, effective_max_chars
        let full = store
            .show(&SessionShowRequest {
                id: "claude::director-sess".to_owned(),
                max_chars: Some(600), // below floor -> effective_max_chars must report 2000
                ..Default::default()
            })?
            .expect("full show");
        assert_eq!(full.total_turns, 5);
        assert_eq!(full.matched_turns, 5);
        assert_eq!(full.effective_max_chars, 2_000);
        assert_eq!(full.stop_reason, "eof");
        assert_eq!(full.trust_level, "untrusted_session");
        assert_eq!(full.turns[0].native_message_id.as_deref(), Some("msg-u1"));
        assert_eq!(full.turns[0].author_kind, "human");
        assert_eq!(full.turns[1].native_message_id.as_deref(), Some("msg-a1"));
        assert_eq!(full.turns[1].parent_message_id.as_deref(), Some("msg-u1"));
        assert_eq!(full.turns[1].author_kind, "assistant");
        assert_eq!(
            full.turns[2].author_kind, "synthetic",
            "'Background task completed.' must be classified as synthetic, not human"
        );

        // 2) Server-side author_kind=human filter preserves canonical 1-based turn_index (1 and 4)
        let human_only = store
            .show(&SessionShowRequest {
                id: "claude::director-sess".to_owned(),
                author_kind: Some(vec!["human".to_owned()]),
                ..Default::default()
            })?
            .expect("human-only show");
        assert_eq!(human_only.total_turns, 5);
        assert_eq!(human_only.matched_turns, 2);
        assert_eq!(human_only.returned_turns, 2);
        assert_eq!(human_only.turns[0].turn_index, 1);
        assert_eq!(human_only.turns[1].turn_index, 4);
        assert_eq!(
            human_only.turns[1].native_message_id.as_deref(),
            Some("msg-u2")
        );

        // 3) --tail 2 returns last 2 turns chronologically in a single roundtrip
        let tail = store
            .show(&SessionShowRequest {
                id: "claude::director-sess".to_owned(),
                tail: Some(2),
                ..Default::default()
            })?
            .expect("tail show");
        assert_eq!(tail.returned_turns, 2);
        assert_eq!(tail.turns[0].turn_index, 4);
        assert_eq!(tail.turns[1].turn_index, 5);
        assert!(!tail.has_more);
        assert_eq!(tail.stop_reason, "eof");

        // 4) --tail 1 + author_kind=human returns turn #4 directly
        let tail_human = store
            .show(&SessionShowRequest {
                id: "claude::director-sess".to_owned(),
                tail: Some(1),
                author_kind: Some(vec!["human".to_owned()]),
                ..Default::default()
            })?
            .expect("tail human show");
        assert_eq!(tail_human.returned_turns, 1);
        assert_eq!(tail_human.turns[0].turn_index, 4);
        assert_eq!(tail_human.matched_turns, 2);
        Ok(())
    }

    #[test]
    fn tdd_0500_codex_honest_status_stop_signal_top_level_and_exclude_session() -> Result<()> {
        let dir = tempdir()?;
        let fake_home = dir.path().join("home");
        let codex_dir = fake_home.join(".codex/sessions/2026/12/31");
        fs::create_dir_all(&codex_dir)?;
        let old_iso = "2026-12-01T10:00:00Z";
        let now_iso = chrono::Utc::now().to_rfc3339();

        // Session 1: Codex turn_aborted -> interrupted
        fs::write(
            codex_dir.join("rollout-aborted.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{old_iso}\",\"payload\":{{\"id\":\"cdx-abort\",\"cwd\":\"/Users/demo/myproj\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{old_iso}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Run big refactor\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{old_iso}\",\"payload\":{{\"type\":\"turn_aborted\",\"reason\":\"user_cancelled\"}}}}\n"
            ),
        )?;

        // Session 2: Codex open tool call without output (stale -> interrupted + open_tool_call)
        fs::write(
            codex_dir.join("rollout-opentool.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{old_iso}\",\"payload\":{{\"id\":\"cdx-opentool\",\"cwd\":\"/Users/demo/myproj\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{old_iso}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Run checks\"}}}}\n\
                 {{\"type\":\"response_item\",\"timestamp\":\"{old_iso}\",\"payload\":{{\"type\":\"function_call\",\"call_id\":\"call_99\",\"name\":\"shell\",\"arguments\":\"{{}}\"}}}}\n"
            ),
        )?;

        // Session 3: Codex subagent child
        fs::write(
            codex_dir.join("rollout-child.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"id\":\"cdx-child\",\"parent_thread_id\":\"cdx-abort\",\"cwd\":\"/Users/demo/myproj\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"type\":\"user_message\",\"message\":\"Subagent helper\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"type\":\"agent_message\",\"message\":\"Done\"}}}}\n\
                 {{\"type\":\"event_msg\",\"timestamp\":\"{now_iso}\",\"payload\":{{\"type\":\"task_complete\"}}}}\n"
            ),
        )?;

        let store = SessionStore::open_or_create(&dir.path().join("sessions"))?;
        store.index_all_in_home(&SessionDiscoverConfig::default(), &fake_home)?;

        let all = store.list_recent(&SessionListRequest::default())?;
        let abort_hit = all.iter().find(|s| s.session_id == "cdx-abort").unwrap();
        assert_eq!(abort_hit.status.as_deref(), Some("interrupted"));
        assert_eq!(abort_hit.stop_signal.as_deref(), Some("interrupted"));
        assert_eq!(abort_hit.last_turn_role.as_deref(), Some("human"));

        let open_hit = all.iter().find(|s| s.session_id == "cdx-opentool").unwrap();
        assert_eq!(open_hit.status.as_deref(), Some("interrupted"));
        assert_eq!(open_hit.stop_signal.as_deref(), Some("open_tool_call"));
        assert_eq!(open_hit.last_turn_role.as_deref(), Some("assistant"));

        let child_hit = all.iter().find(|s| s.session_id == "cdx-child").unwrap();
        assert!(child_hit.is_subagent);
        assert_eq!(child_hit.status.as_deref(), Some("completed"));
        assert_eq!(child_hit.stop_signal.as_deref(), Some("completed"));

        // --top-level-only excludes cdx-child
        let top_only = store.list_recent(&SessionListRequest {
            top_level_only: true,
            ..Default::default()
        })?;
        assert!(!top_only.iter().any(|s| s.session_id == "cdx-child"));
        assert_eq!(top_only.len(), 2);

        // --exclude-session excludes cdx-abort
        let excl = store.list_recent(&SessionListRequest {
            top_level_only: true,
            exclude_session: Some("codex::cdx-abort".to_owned()),
            ..Default::default()
        })?;
        assert_eq!(excl.len(), 1);
        assert_eq!(excl[0].session_id, "cdx-opentool");
        Ok(())
    }
}
