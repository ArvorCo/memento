//! Zero-RAM mmap Tantivy Session Memory (`~/.memento/sessions/`).
//!
//! Indexes agent & bot session traces directly from their native locations
//! (T3 Code, Aginus, Entire commit-linked checkpoints, Claude Code, Codex,
//! Factory Droid, OpenClaw) without ever copying raw transcripts into the Vault.

pub mod parsers;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use chrono::NaiveDate;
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
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy};
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

pub use parsers::{SessionDiscoverConfig, SessionRecord};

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
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default = "default_true_val")]
    pub include_archived: bool,
    #[serde(default = "default_session_list_limit")]
    pub limit: usize,
}

impl Default for SessionListRequest {
    fn default() -> Self {
        Self {
            recent_days: None,
            repo: None,
            agent: None,
            include_archived: true,
            limit: default_session_list_limit(),
        }
    }
}

fn default_true_val() -> bool {
    true
}

fn default_session_list_limit() -> usize {
    50
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub score: f64,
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
    inner: Mutex<SessionStoreInner>,
    last_auto_refresh: Mutex<Option<Instant>>,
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

        Ok(Self {
            dir: dir.to_path_buf(),
            inner: Mutex::new(SessionStoreInner {
                meta,
                index,
                reader,
                fields,
            }),
            last_auto_refresh: Mutex::new(None),
        })
    }

    /// Unix timestamp (seconds UTC) of the most recent session index pass (0 if never indexed).
    pub fn last_indexed_at(&self) -> i64 {
        self.inner
            .lock()
            .map(|g| g.meta.last_indexed_at)
            .unwrap_or(0)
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

        let prev_fp = {
            let guard = self
                .inner
                .lock()
                .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
            guard.meta.fingerprints.clone()
        };

        // Track stale keys that should be purged (e.g. previously indexed private `wa_*` OpenClaw
        // agents or Antigravity artifacts mistakenly indexed under `openclaw`).
        let explicit_antigravity = cfg
            .sources
            .iter()
            .any(|s| s.eq_ignore_ascii_case("antigravity"));
        let purge_keys: Vec<String> = prev_fp
            .keys()
            .filter(|k| {
                is_private_openclaw_source_key(k)
                    || (!explicit_antigravity && k.starts_with("antigravity::"))
            })
            .cloned()
            .collect();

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
                path: PathBuf,
                stamp: String,
            },
            OpenClawMd {
                key: String,
                agent: String,
                path: PathBuf,
                stamp: String,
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
                    let wal_path = PathBuf::from(format!("{}-wal", hermes_db.display()));
                    let wal_stamp = fs::metadata(&wal_path)
                        .ok()
                        .map(|wm| parsers::file_stamp(&wm))
                        .unwrap_or_default();
                    let stamp = format!("v2|{}|{wal_stamp}", parsers::file_stamp(&m));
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
                // Include WAL mtime if present so live updates are caught immediately!
                let wal_stamp = fs::metadata(home.join(".t3/userdata/statev2.sqlite-wal"))
                    .ok()
                    .map(|wm| parsers::file_stamp(&wm))
                    .unwrap_or_default();
                let stamp = format!("v3|{}|{wal_stamp}", parsers::file_stamp(&m));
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
                    let wal_path = PathBuf::from(format!("{}-wal", canon.display()));
                    let wal_stamp = fs::metadata(&wal_path)
                        .ok()
                        .map(|wm| parsers::file_stamp(&wm))
                        .unwrap_or_default();
                    let stamp = format!("{}|{wal_stamp}", parsers::file_stamp(&m));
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
                    let stamp = format!("v2|{}", parsers::file_stamp(&m));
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
                        "v2|{}:arch={}",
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
                    let stamp = parsers::file_stamp(&m);
                    if prev_fp.get(&key).map(String::as_str) == Some(stamp.as_str()) {
                        sources_unchanged += 1;
                    } else {
                        jobs.push(PendingJob::DroidJsonl {
                            key,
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
                            let wal_path = PathBuf::from(format!("{}-wal", oc_db.display()));
                            let wal_stamp = fs::metadata(&wal_path)
                                .ok()
                                .map(|wm| parsers::file_stamp(&wm))
                                .unwrap_or_default();
                            let stamp = format!("v2|{}|{wal_stamp}", parsers::file_stamp(&m));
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
                                sources_scanned += 1;
                                let key = format!("openclaw::{}", p.display());
                                let stamp = parsers::file_stamp(&m);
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
                                    jobs.push(PendingJob::DroidJsonl {
                                        key,
                                        path: p.to_path_buf(),
                                        stamp,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        // Only index standalone Antigravity brain markdown artifacts when explicitly opted in
        // (real Antigravity sessions are already indexed via T3 SQLite, and brain `.md` artifacts
        // otherwise pollute OpenClaw/session searches).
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

        let sources_updated = jobs.len();
        if sources_updated == 0 && purge_keys.is_empty() {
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
        let chunk_size = jobs.len().div_ceil(worker_count);

        type ParsedJob = (String, String, Vec<SessionRecord>);
        let parsed_batches: Vec<Vec<ParsedJob>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in jobs.chunks(chunk_size) {
                let repos_ref = &known_repos;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for job in chunk {
                        match job {
                            PendingJob::T3Sqlite { key, path, stamp } => {
                                let recs =
                                    parsers::parse_t3_sqlite(path, repos_ref).unwrap_or_default();
                                local.push((key.clone(), stamp.clone(), recs));
                            }
                            PendingJob::AginusSqlite { key, path, stamp } => {
                                let recs = parsers::parse_aginus_sqlite(path).unwrap_or_default();
                                local.push((key.clone(), stamp.clone(), recs));
                            }
                            PendingJob::EntireRepo {
                                key,
                                repo,
                                root,
                                stamp,
                            } => {
                                let recs =
                                    parsers::parse_entire_repo(repo, root).unwrap_or_default();
                                local.push((key.clone(), stamp.clone(), recs));
                            }
                            PendingJob::ClaudeJsonl { key, path, stamp } => {
                                let recs = parsers::parse_claude_jsonl(path, repos_ref)
                                    .ok()
                                    .flatten()
                                    .into_iter()
                                    .collect();
                                local.push((key.clone(), stamp.clone(), recs));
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
                                local.push((key.clone(), stamp.clone(), recs));
                            }
                            PendingJob::DroidJsonl { key, path, stamp } => {
                                let recs = parsers::parse_droid_jsonl(path, repos_ref)
                                    .ok()
                                    .flatten()
                                    .into_iter()
                                    .collect();
                                local.push((key.clone(), stamp.clone(), recs));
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
                                local.push((key.clone(), stamp.clone(), recs));
                            }
                            PendingJob::OpenClawSqlite {
                                key,
                                agent,
                                path,
                                stamp,
                            } => {
                                let recs = parsers::parse_openclaw_sqlite(path, agent, repos_ref)
                                    .unwrap_or_default();
                                local.push((key.clone(), stamp.clone(), recs));
                            }
                            PendingJob::HermesSqlite {
                                key,
                                profile,
                                path,
                                stamp,
                            } => {
                                let recs = parsers::parse_hermes_sqlite(
                                    path,
                                    profile.as_deref(),
                                    repos_ref,
                                )
                                .unwrap_or_default();
                                local.push((key.clone(), stamp.clone(), recs));
                            }
                        }
                    }
                    local
                }));
            }
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
        let fields = guard.fields;
        let mut writer: IndexWriter = guard.index.writer_with_num_threads(1, 32_000_000)?;
        for stale_key in &purge_keys {
            writer.delete_term(Term::from_field_text(fields.source_key, stale_key));
            guard.meta.fingerprints.remove(stale_key);
            guard.meta.source_counts.remove(stale_key);
        }
        let mut sessions_indexed = 0usize;

        for batch in parsed_batches {
            for (key, stamp, recs) in batch {
                writer.delete_term(Term::from_field_text(fields.source_key, &key));
                let count = recs.len();
                for rec in recs {
                    let agent_bucket = rec.agent.split('/').next().unwrap_or(&rec.agent).to_owned();
                    writer.add_document(session_to_doc(&rec, &key, fields))?;
                    sessions_indexed += 1;
                    *guard.meta.by_agent.entry(agent_bucket).or_default() += 1;
                }
                guard.meta.fingerprints.insert(key.clone(), stamp);
                guard.meta.source_counts.insert(key, count);
            }
        }

        writer.commit()?;
        drop(writer);
        guard.reader.reload()?;
        recompute_agent_counts_from_sources(&mut guard.meta);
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

        let after_ts = req.after.as_deref().and_then(|s| parse_date_ts(s, false));
        let before_ts = req.before.as_deref().and_then(|s| parse_date_ts(s, true));

        let primary_q = build_query(&base_filters, true, true);
        let mut top = searcher.search(
            primary_q.as_ref(),
            &TopDocs::with_limit(limit.saturating_mul(6).max(48)).order_by_score(),
        )?;
        let mut used_semantic_fallback = false;
        if top.is_empty() && !tokens.is_empty() && !semantic_terms.is_empty() {
            let fallback_q = build_query(&base_filters, false, true);
            top = searcher.search(
                fallback_q.as_ref(),
                &TopDocs::with_limit(limit.saturating_mul(4).max(32)).order_by_score(),
            )?;
            used_semantic_fallback = !top.is_empty();
        }
        if top.is_empty() {
            return Ok(SessionSearchOutcome {
                hits: Vec::new(),
                low_confidence: has_query,
                notice: if has_query {
                    Some("baixa confiança: nenhuma sessão correspondente".to_owned())
                } else {
                    None
                },
            });
        }
        let max_raw = top.first().map(|(s, _)| *s as f64).unwrap_or(1.0).max(1e-6);

        let mut scored: Vec<(SessionHit, usize, f64)> = Vec::new();
        for (raw, addr) in top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(payload) = doc.get_first(fields.payload).and_then(|v| v.as_str()) else {
                continue;
            };
            let Ok(rec) = serde_json::from_str::<SessionRecord>(payload) else {
                continue;
            };
            if is_whatsapp_session_record(&rec) {
                continue;
            }
            if after_ts.is_some_and(|a| rec.timestamp < a)
                || before_ts.is_some_and(|b| rec.timestamp > b)
            {
                continue;
            }
            let hay_folded = fold_text(&format!(
                "{} {} {} {} {} {}",
                rec.agent,
                rec.repo,
                rec.title,
                rec.summary,
                rec.checkpoint_id.as_deref().unwrap_or(""),
                rec.files_touched.join(" ")
            ));
            let matched_tokens = if tokens.is_empty() {
                0
            } else {
                tokens
                    .iter()
                    .filter(|tok| hay_folded.contains(String::as_str(tok)))
                    .count()
            };
            let cov = if tokens.is_empty() {
                1.0
            } else {
                matched_tokens as f64 / tokens.len() as f64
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
            let score = if !has_query {
                0.5
            } else if tokens.len() >= 2 {
                // Blend BM25 with lexical query-term coverage so single-word coincidences drop cleanly.
                (0.50 * bm25 + 0.50 * cov + entire_bonus).clamp(0.0, 1.0)
            } else {
                (0.75 * bm25 + 0.25 * cov + entire_bonus).clamp(0.0, 1.0)
            };

            scored.push((
                SessionHit {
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
                    parent_session_id: None,
                    linked_session_ids: Vec::new(),
                    score,
                },
                matched_tokens,
                raw as f64,
            ));
        }

        if has_query {
            scored.sort_by(|a, b| {
                b.0.score
                    .total_cmp(&a.0.score)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.0.timestamp.cmp(&a.0.timestamp))
            });
        } else {
            scored.sort_by_key(|b| std::cmp::Reverse(b.0.timestamp));
        }

        // Item 6: Score cutoff + low_confidence signaling so unrelated tail hits don't pad results.
        let mut low_confidence = used_semantic_fallback;
        let mut notice = None;
        let filtered_hits: Vec<SessionHit> = if has_query && !scored.is_empty() {
            let top_score = scored[0].0.score;
            let top_matched = scored[0].1;
            let multi_term = tokens.len() >= 2;
            let min_abs = 0.50;
            let min_rel = top_score * 0.65;

            let strong: Vec<SessionHit> = scored
                .iter()
                .filter(|(hit, matched, _raw)| {
                    if hit.score < min_abs || hit.score < min_rel {
                        return false;
                    }
                    if multi_term && top_matched >= 2 && *matched < 2 && hit.score < 0.72 {
                        return false;
                    }
                    if tokens.len() >= 3 && *matched <= 1 && hit.score < 0.75 {
                        return false;
                    }
                    true
                })
                .map(|(h, _, _)| h.clone())
                .collect();

            if strong.is_empty() || (multi_term && top_matched == 0 && !used_semantic_fallback) {
                low_confidence = true;
                notice = Some(
                    "baixa confiança: nenhuma correspondência forte; exibindo melhores candidatos"
                        .to_owned(),
                );
                scored
                    .into_iter()
                    .filter(|(_, matched, raw)| *matched > 0 || *raw >= 4.0)
                    .take(3)
                    .map(|(h, _, _)| h)
                    .collect()
            } else {
                strong
            }
        } else {
            scored.into_iter().map(|(h, _, _)| h).collect()
        };

        let mut deduped = if req.agent.as_deref().map(str::trim).unwrap_or("").is_empty() {
            dedupe_t3_and_provider_sessions(filtered_hits)
        } else {
            let mut list = filtered_hits;
            if let Some(af) = req
                .agent
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                propagate_t3_state_to_filtered(&searcher, fields, &mut list, af);
            }
            list
        };
        deduped.truncate(limit);

        Ok(SessionSearchOutcome {
            hits: deduped,
            low_confidence,
            notice,
        })
    }

    /// List sessions ordered by most recent timestamp (for sidebar UIs like Aginus),
    /// with optional `--recent <days>`, `--repo`, `--agent`, and `include_archived` filters.
    pub fn list_recent(&self, req: &SessionListRequest) -> Result<Vec<SessionHit>> {
        let limit = req.limit.clamp(1, 500);
        let guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("session store lock poisoned"))?;
        if guard.meta.source_counts.values().sum::<usize>() == 0 {
            return Ok(Vec::new());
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

        let fetch_limit = limit.saturating_mul(4).max(200);
        let top = searcher.search(
            q.as_ref(),
            &TopDocs::with_limit(fetch_limit)
                .order_by_fast_field::<i64>("timestamp", tantivy::Order::Desc),
        )?;
        let min_ts = req
            .recent_days
            .map(|days| chrono::Utc::now().timestamp() - (days as i64).saturating_mul(86_400));

        let mut out = Vec::with_capacity(limit.min(top.len()));
        for (_ts_val, addr) in top {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let Some(payload) = doc.get_first(fields.payload).and_then(|v| v.as_str()) else {
                continue;
            };
            let Ok(rec) = serde_json::from_str::<SessionRecord>(payload) else {
                continue;
            };
            if is_whatsapp_session_record(&rec) {
                continue;
            }
            if min_ts.is_some_and(|cut| rec.timestamp < cut) {
                continue;
            }
            if !req.include_archived && rec.archived {
                continue;
            }
            out.push(SessionHit {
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
                parent_session_id: None,
                linked_session_ids: Vec::new(),
                score: 1.0,
            });
            if out.len() >= limit.saturating_mul(2) {
                break;
            }
        }
        let mut final_list = if agent_filter.is_none() {
            dedupe_t3_and_provider_sessions(out)
        } else {
            if let Some(af) = agent_filter {
                propagate_t3_state_to_filtered(&searcher, fields, &mut out, af);
            }
            out
        };
        final_list.sort_by_key(|b| std::cmp::Reverse(b.timestamp));
        final_list.truncate(limit);
        Ok(final_list)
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

/// Item 4: Merge duplicate T3 Code + underlying provider CLI sessions (e.g. `t3/claudeAgent` + `claude`)
/// matched by underlying agent, repository, subagent parity, and timestamp proximity (<= 10 min),
/// propagating `working` across both sides.
fn dedupe_t3_and_provider_sessions(hits: Vec<SessionHit>) -> Vec<SessionHit> {
    let mut t3_indices: Vec<usize> = Vec::new();
    let mut merged = hits;
    for (idx, h) in merged.iter().enumerate() {
        if t3_underlying_agent(&h.agent).is_some() {
            t3_indices.push(idx);
        }
    }
    if t3_indices.is_empty() {
        return merged;
    }

    let mut dropped: HashSet<usize> = HashSet::new();
    for ci in 0..merged.len() {
        if t3_underlying_agent(&merged[ci].agent).is_some() {
            continue;
        }
        let c_base = base_provider_agent(&merged[ci].agent).to_ascii_lowercase();
        if !matches!(c_base.as_str(), "claude" | "codex" | "antigravity") {
            continue;
        }
        let mut best_t3: Option<(i64, usize)> = None;
        for &ti in &t3_indices {
            if t3_underlying_agent(&merged[ti].agent) != Some(c_base.as_str()) {
                continue;
            }
            if merged[ti].is_subagent != merged[ci].is_subagent {
                continue;
            }
            if !merged[ti].repo.eq_ignore_ascii_case(&merged[ci].repo) {
                continue;
            }
            let diff = (merged[ti].timestamp - merged[ci].timestamp).abs();
            if diff <= 600 && best_t3.is_none_or(|(best_diff, _)| diff < best_diff) {
                best_t3 = Some((diff, ti));
            }
        }
        if let Some((_, ti)) = best_t3 {
            let child = merged[ci].clone();
            let parent = &mut merged[ti];
            parent.working = parent.working || child.working;
            parent.archived = parent.archived && child.archived;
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
/// matching T3 parent threads so `working=true` and `parent_session_id` still propagate!
fn propagate_t3_state_to_filtered(
    searcher: &tantivy::Searcher,
    fields: SessionFields,
    hits: &mut [SessionHit],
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
        &TopDocs::with_limit(200).order_by_fast_field::<i64>("timestamp", tantivy::Order::Desc),
    ) else {
        return;
    };
    let mut t3_recs: Vec<SessionRecord> = Vec::new();
    for (_ts, addr) in top {
        if let Ok(doc) = searcher.doc::<TantivyDocument>(addr) {
            if let Some(payload) = doc.get_first(fields.payload).and_then(|v| v.as_str()) {
                if let Ok(rec) = serde_json::from_str::<SessionRecord>(payload) {
                    if t3_underlying_agent(&rec.agent) == Some(norm.as_str()) {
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
        let mut best: Option<(i64, &SessionRecord)> = None;
        for t3 in &t3_recs {
            if t3.is_subagent != hit.is_subagent || !t3.repo.eq_ignore_ascii_case(&hit.repo) {
                continue;
            }
            let diff = (t3.timestamp - hit.timestamp).abs();
            if diff <= 600 && best.is_none_or(|(bd, _)| diff < bd) {
                best = Some((diff, t3));
            }
        }
        if let Some((_, t3)) = best {
            hit.working = hit.working || t3.working;
            hit.parent_session_id = Some(t3.session_id.clone());
        }
    }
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
        assert!(std::process::Command::new("sqlite3")
            .args([&apollo_db.display().to_string(), &init_apollo])
            .status()?
            .success());

        let hermes_legacy = fake_home.path().join(".hermes/profiles/legacy");
        fs::create_dir_all(&hermes_legacy)?;
        let legacy_db = hermes_legacy.join("state.db");
        let init_legacy = format!(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, title TEXT, display_name TEXT, cwd TEXT, git_repo_root TEXT, git_branch TEXT, started_at REAL, ended_at REAL, last_activity_at REAL, archived INTEGER DEFAULT 0);
             CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, timestamp REAL);
             INSERT INTO sessions VALUES ('h-leg', 'cli', 'Legacy profile check', NULL, '/tmp/aginus', '/tmp/aginus', 'main', {recent_ts}, {recent_ts}, {recent_ts}, 0);
             INSERT INTO messages (session_id, role, content, timestamp) VALUES ('h-leg', 'user', 'Check legacy hermes schema without auto_archived', {recent_ts});"
        );
        assert!(std::process::Command::new("sqlite3")
            .args([&legacy_db.display().to_string(), &init_legacy])
            .status()?
            .success());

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
        assert!(std::process::Command::new("sqlite3")
            .args([&eleven_db.display().to_string(), &init_eleven])
            .status()?
            .success());

        let oc_wa = fake_home.path().join(".openclaw/agents/wa_551199999/agent");
        fs::create_dir_all(&oc_wa)?;
        let wa_db = oc_wa.join("openclaw-agent.sqlite");
        let init_wa = format!(
            "CREATE TABLE session_nodes (session_key TEXT, current_session_id TEXT, display_name TEXT, label TEXT, project_id TEXT, status TEXT, archived_at INTEGER, updated_at INTEGER, last_activity_at INTEGER);
             CREATE TABLE session_transcript_fts_content (id INTEGER PRIMARY KEY, c0 TEXT, c1 TEXT, c2 TEXT, c3 TEXT, c4 REAL);
             INSERT INTO session_nodes VALUES ('agent:wa:1', 'wa-priv-1', 'Private WhatsApp', NULL, '', 'done', NULL, {recent_ms}, {recent_ms});
             INSERT INTO session_transcript_fts_content VALUES (1, 'Private secret whatsapp message', 'wa-priv-1', 'm1', 'user', {recent_ms});"
        );
        assert!(std::process::Command::new("sqlite3")
            .args([&wa_db.display().to_string(), &init_wa])
            .status()?
            .success());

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
            };
            writer.add_document(session_to_doc(&r1, "t3::db", f))?;
            writer.add_document(session_to_doc(&r2, "entire::pnad", f))?;
            writer.commit()?;
            drop(writer);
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
        use std::process::Command;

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
        let status = Command::new("sqlite3")
            .arg(&db_path)
            .arg(format!(
                "CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT, archived INTEGER, title TEXT);
                 INSERT INTO threads VALUES ('codex-sql-arch', '{}', 1, 'Refactor Mac pairing flow');",
                active_rollout.display()
            ))
            .status()?;
        assert!(
            status.success(),
            "sqlite3 must create test Codex state_5.sqlite"
        );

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
        assert!(std::process::Command::new("sqlite3")
            .args([&t3_db.display().to_string(), &sql])
            .status()?
            .success());

        // 2) Underlying Claude Code JSONL created by T3 in the same repo 50s later (`working=false`)
        let claude_proj = fake_home.path().join(".claude/projects/-tmp-aginus");
        fs::create_dir_all(&claude_proj)?;
        fs::write(
            claude_proj.join("claude-child-uuid.jsonl"),
            format!(
                "{{\"type\":\"user\",\"cwd\":\"/tmp/aginus\",\"gitBranch\":\"main\",\"timestamp\":\"{claude_iso}\",\"message\":{{\"role\":\"user\",\"content\":\"Refatorar sidebar nativa do aginus\"}}}}\n\
                 {{\"type\":\"assistant\",\"timestamp\":\"{claude_iso}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"Atualizei SidebarView.swift\"}}]}}}}\n"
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
        assert!(std::process::Command::new("sqlite3")
            .args([&t3_db.display().to_string(), &sql])
            .status()?
            .success());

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
                source_path: format!("/tmp/{id}.jsonl"),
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
            drop(writer);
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
        assert!(std::process::Command::new("sqlite3")
            .args([&hermes_db.display().to_string(), &init_hermes])
            .status()?
            .success());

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
        assert!(std::process::Command::new("sqlite3")
            .args([&main_db.display().to_string(), &init_main])
            .status()?
            .success());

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
        assert!(std::process::Command::new("sqlite3")
            .args([&wa_db.display().to_string(), &init_wa])
            .status()?
            .success());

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
}
