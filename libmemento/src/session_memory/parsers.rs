//! Streaming, read-only session parsers for all major AI agent & bot runtimes:
//! - T3 Code (`~/.t3/userdata/statev2.sqlite`)
//! - Aginus native bots (`~/Aginus/*/sessions.sqlite`, `~/.agnus/bots/*/sessions.sqlite`)
//! - Entire commit-linked checkpoints (`entire/checkpoints/v1` git branch)
//! - Claude Code (`~/.claude/projects/*/*.jsonl`)
//! - OpenAI Codex (`~/.codex/sessions/**/*.jsonl`)
//! - Factory Droid (`~/.factory/sessions/**/*.jsonl`)
//! - OpenClaw agents (`~/.openclaw/agents/*/qmd/sessions/*.md`, `*/sessions/*.jsonl`)
//!
//! All parsers redact secrets via `ops_memory::redact_secrets` and bound extracted
//! text so multi-gigabyte raw JSONL logs distill down to compact, high-signal traces.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, UNIX_EPOCH};

use anyhow::Result;
use chrono::{DateTime, SecondsFormat, Utc};
use rusqlite::{types::ValueRef, Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ops_memory::redact_secrets;

const MAX_DISTILLED_CHARS: usize = 12_000;
const MAX_LINE_BYTES: usize = 256 * 1024;
const MAX_TURNS_PER_SESSION: usize = 60;
/// How long to wait for the program that owns a database to finish writing to it.
const SQLITE_BUSY_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub id: String,
    pub session_id: String,
    pub agent: String,
    pub repo: String,
    pub title: String,
    pub summary: String,
    pub transcript: String,
    #[serde(default)]
    pub source_path: String,
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    #[serde(default)]
    pub branch: Option<String>,
    #[serde(default)]
    pub files_touched: Vec<String>,
    /// Unix timestamp in seconds (UTC)
    pub timestamp: i64,
    pub timestamp_iso: String,
    pub turn_count: usize,
    pub redacted: bool,
    #[serde(default)]
    pub archived: bool,
    #[serde(default)]
    pub working: bool,
    #[serde(default)]
    pub is_subagent: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionDiscoverConfig {
    #[serde(default)]
    pub project_roots: Vec<PathBuf>,
    #[serde(default)]
    pub vault_roots: Vec<PathBuf>,
    #[serde(default)]
    pub sources: Vec<String>,
}

impl SessionDiscoverConfig {
    pub fn allows(&self, source: &str) -> bool {
        self.sources.is_empty()
            || self
                .sources
                .iter()
                .any(|s| s.eq_ignore_ascii_case(source) || s.eq_ignore_ascii_case("all"))
    }
}

pub fn file_stamp(meta: &fs::Metadata) -> String {
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{mtime_ns}:{}", meta.len())
}

/// Infer a canonical short repository/project name from a working directory path
/// or Claude Code's dash-encoded project folder name (e.g. `-Users-alice-dev-memento`).
pub fn infer_repo_from_path(raw: &str, known_repos: &HashMap<String, String>) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "global".to_owned();
    }
    // Check known workspace repo names first (longest match wins)
    let lower = trimmed.to_lowercase();
    let mut best: Option<(usize, &str)> = None;
    for (k_lower, canonical) in known_repos {
        if k_lower.len() >= 3
            && (lower.ends_with(&format!("/{k_lower}"))
                || lower.ends_with(&format!("-{k_lower}"))
                || lower.contains(&format!("/{k_lower}/")))
            && best.is_none_or(|(len, _)| k_lower.len() > len)
        {
            best = Some((k_lower.len(), canonical.as_str()));
        }
    }
    if let Some((_, name)) = best {
        return name.to_owned();
    }
    if let Some(last) = Path::new(trimmed).file_name().and_then(|s| s.to_str()) {
        if !last.is_empty() && !last.starts_with('-') {
            return last.to_owned();
        }
        // Claude's `-Users-foo-projects-myrepo` folder name: take last non-empty dash component
        if last.starts_with('-') {
            if let Some(tail) = last.rsplit('-').find(|seg| !seg.is_empty()) {
                return tail.to_owned();
            }
        }
    }
    "global".to_owned()
}

/// Parse a Claude Code `.jsonl` session file by streaming line-by-line (safe on 100 MB+ logs).
pub fn parse_claude_jsonl(
    path: &Path,
    known_repos: &HashMap<String, String>,
) -> Result<Option<SessionRecord>> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    let reader = BufReader::with_capacity(64 * 1024, file);

    let session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("claude-session")
        .to_owned();
    let parent_dir = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let mut repo = infer_repo_from_path(parent_dir, known_repos);
    let mut branch: Option<String> = None;
    let mut is_subagent =
        session_id.starts_with("agent-") || path.components().any(|c| c.as_os_str() == "subagents");
    let mut parent_session_id: Option<String> = if path
        .parent()
        .and_then(Path::file_name)
        .and_then(|s| s.to_str())
        == Some("subagents")
    {
        path.parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && *s != session_id)
            .map(str::to_owned)
    } else {
        None
    };
    let mut first_user = String::new();
    let mut turns: Vec<String> = Vec::new();
    let mut files_touched: BTreeSet<String> = BTreeSet::new();
    let mut parsed_ts: Option<i64> = None;
    let mut total_chars = 0usize;

    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue };
        if line.is_empty() || line.len() > MAX_LINE_BYTES {
            continue;
        }
        // Fast byte prefilter: skip 90%+ of progress/snapshot/hook noise before JSON parsing!
        let maybe_turn = line.contains("\"type\":\"user\"")
            || line.contains("\"type\":\"assistant\"")
            || line.contains("\"type\": \"user\"")
            || line.contains("\"type\": \"assistant\"");
        if !maybe_turn {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if val
            .get("isSidechain")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            is_subagent = true;
        }
        if is_subagent {
            if let Some(parent_sid) = val.get("sessionId").and_then(Value::as_str) {
                let trimmed = parent_sid.trim();
                if !trimmed.is_empty() && trimmed != session_id {
                    parent_session_id = Some(trimmed.to_owned());
                }
            }
        }
        if let Some(cwd) = val.get("cwd").and_then(Value::as_str) {
            repo = infer_repo_from_path(cwd, known_repos);
        }
        if branch.is_none() {
            if let Some(b) = val.get("gitBranch").and_then(Value::as_str) {
                if !b.is_empty() {
                    branch = Some(b.to_owned());
                }
            }
        }
        if let Some(ts_str) = val.get("timestamp").and_then(Value::as_str) {
            if let Ok(dt) = DateTime::parse_from_rfc3339(ts_str) {
                let ts = dt.timestamp();
                parsed_ts = Some(parsed_ts.map_or(ts, |cur| cur.max(ts)));
            }
        }
        // Skip Claude local-command caveat / meta injection records completely.
        if val.get("isMeta").and_then(Value::as_bool).unwrap_or(false) {
            continue;
        }

        let msg_type = val.get("type").and_then(Value::as_str).unwrap_or("");
        let Some(msg) = val.get("message") else {
            continue;
        };
        let (text, touched) = extract_anthropic_message_content(msg);
        for f in touched {
            files_touched.insert(f);
        }
        let clean_turn = clean_turn_text(&text);
        if clean_turn.is_empty() {
            continue;
        }
        if msg_type == "user" && first_user.is_empty() {
            first_user = truncate_chars(&clean_turn, 140);
        }
        if turns.len() < MAX_TURNS_PER_SESSION && total_chars < MAX_DISTILLED_CHARS {
            let role_tag = if msg_type == "user" { "U" } else { "A" };
            let clipped = truncate_chars(&clean_turn, 500);
            total_chars += clipped.len();
            turns.push(format!("{role_tag}: {clipped}"));
            if turns.len() >= MAX_TURNS_PER_SESSION || total_chars >= MAX_DISTILLED_CHARS {
                break;
            }
        }
    }

    if turns.is_empty() {
        return Ok(None);
    }

    let raw_title = if first_user.is_empty() {
        format!("Claude session {session_id}")
    } else {
        first_user
    };
    let mut rec = finalize_record(
        format!("claude::{session_id}"),
        session_id,
        "claude".to_owned(),
        repo,
        raw_title,
        turns,
        path.display().to_string(),
        None,
        branch,
        files_touched.into_iter().take(40).collect(),
        parsed_ts.unwrap_or_else(|| meta_unix_secs(&meta)),
    );
    rec.is_subagent = is_subagent || parent_session_id.is_some();
    rec.parent_session_id = parent_session_id;
    Ok(Some(rec))
}

/// Load the set of Codex thread IDs and rollout paths marked `archived != 0` in
/// `~/.codex/state_5.sqlite` (and any future `state_*.sqlite`), read-only.
pub fn load_codex_archived_set(home: &Path) -> (HashSet<String>, HashSet<String>) {
    let mut archived_ids = HashSet::new();
    let mut archived_paths = HashSet::new();
    let codex_dir = home.join(".codex");
    let mut dbs: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = fs::read_dir(&codex_dir) {
        for e in entries.flatten() {
            let p = e.path();
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if name.starts_with("state_") && name.ends_with(".sqlite") && p.is_file() {
                    dbs.push(p);
                }
            }
        }
    }
    dbs.sort();
    for db_path in dbs {
        let cols = sqlite_table_columns(&db_path, "threads");
        if !cols.iter().any(|c| c == "archived") {
            continue;
        }
        let has_rollout = cols.iter().any(|c| c == "rollout_path");
        let sql = if has_rollout {
            "SELECT id, COALESCE(rollout_path, '') AS rollout_path FROM threads WHERE archived != 0;"
        } else {
            "SELECT id, '' AS rollout_path FROM threads WHERE archived != 0;"
        };
        if let Ok(Some(rows)) = run_sqlite_json(&db_path, sql) {
            for row in rows {
                if let Some(id) = row.get("id").and_then(Value::as_str) {
                    let trimmed = id.trim();
                    if !trimmed.is_empty() {
                        archived_ids.insert(trimmed.to_owned());
                    }
                }
                if let Some(rp) = row.get("rollout_path").and_then(Value::as_str) {
                    let trimmed = rp.trim();
                    if !trimmed.is_empty() {
                        archived_paths.insert(trimmed.to_owned());
                        if let Some(stripped) = trimmed.strip_suffix(".zst") {
                            archived_paths.insert(stripped.to_owned());
                        }
                        if let Some(fname) = Path::new(trimmed).file_name().and_then(|s| s.to_str())
                        {
                            archived_paths.insert(fname.to_owned());
                            if let Some(stripped) = fname.strip_suffix(".zst") {
                                archived_paths.insert(stripped.to_owned());
                            }
                        }
                    }
                }
            }
        }
    }
    (archived_ids, archived_paths)
}

/// Parse an OpenAI Codex `.jsonl` (or `.jsonl.zst`) session file by streaming line-by-line.
pub fn parse_codex_jsonl(
    path: &Path,
    known_repos: &HashMap<String, String>,
) -> Result<Option<SessionRecord>> {
    parse_codex_jsonl_with_archived(path, known_repos, false)
}

/// Parse an OpenAI Codex `.jsonl` or `.jsonl.zst` session file, marking it archived when either
/// `archived_override` is true (e.g. from `~/.codex/state_5.sqlite`) or the file lives under
/// `archived_sessions`.
pub fn parse_codex_jsonl_with_archived(
    path: &Path,
    known_repos: &HashMap<String, String>,
    archived_override: bool,
) -> Result<Option<SessionRecord>> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    let is_zst = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zst"));
    let boxed_read: Box<dyn Read> = if is_zst {
        Box::new(zstd::stream::Decoder::new(file)?)
    } else {
        Box::new(file)
    };
    let reader = BufReader::with_capacity(64 * 1024, boxed_read);

    let mut session_id = extract_codex_conversation_id_from_filename(path).unwrap_or_else(|| {
        path.file_name()
            .and_then(|s| s.to_str())
            .map(|s| {
                s.trim_end_matches(".zst")
                    .trim_end_matches(".jsonl")
                    .to_owned()
            })
            .unwrap_or_else(|| "codex-session".to_owned())
    });
    let mut repo = "global".to_owned();
    let mut branch: Option<String> = None;
    let mut is_subagent = false;
    let mut parent_session_id: Option<String> = None;
    let mut first_user = String::new();
    let mut turns: Vec<String> = Vec::new();
    let mut files_touched: BTreeSet<String> = BTreeSet::new();
    let mut parsed_ts: Option<i64> = None;
    let mut total_chars = 0usize;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let Ok(line) = line_res else { continue };
        if line.is_empty() || line.len() > MAX_LINE_BYTES {
            continue;
        }
        let is_meta = line_idx < 5 || line.contains("\"session_meta\"") || line.contains("\"cwd\"");
        let maybe_msg = line.contains("\"role\":\"user\"")
            || line.contains("\"role\":\"assistant\"")
            || line.contains("\"user_message\"")
            || line.contains("\"agent_message\"")
            || line.contains("\"type\":\"message\"");
        if !is_meta && !maybe_msg {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let top_type = val.get("type").and_then(Value::as_str).unwrap_or("");
        if line_idx == 0 && top_type != "response_item" {
            if let Some(id) = val.get("id").and_then(Value::as_str) {
                if !id.is_empty() && !id.starts_with("msg_") {
                    session_id = id.to_owned();
                }
            }
        }
        if let Some(ts_str) = val.get("timestamp").and_then(Value::as_str) {
            if let Ok(dt) = DateTime::parse_from_rfc3339(ts_str) {
                let ts = dt.timestamp();
                parsed_ts = Some(parsed_ts.map_or(ts, |cur| cur.max(ts)));
            }
        }
        // Codex v2 `session_meta` payload (NEVER overwrite session_id with `response_item` `msg_...` IDs!)
        if let Some(payload) = val.get("payload") {
            if top_type == "session_meta" {
                if let Some(id) = payload.get("id").and_then(Value::as_str) {
                    if !id.is_empty() && !id.starts_with("msg_") {
                        session_id = id.to_owned();
                    }
                }
                if payload.get("parent_thread_id").is_some()
                    || payload.get("agent_role").is_some()
                    || payload
                        .get("source")
                        .and_then(Value::as_str)
                        .is_some_and(|s| s.to_ascii_lowercase().contains("subagent"))
                    || payload
                        .get("source")
                        .and_then(Value::as_object)
                        .is_some_and(|o| o.contains_key("subagent"))
                {
                    is_subagent = true;
                }
                let extracted_parent = payload
                    .get("parent_thread_id")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        payload
                            .get("source")
                            .and_then(|s| s.get("subagent"))
                            .and_then(|s| s.get("thread_spawn"))
                            .and_then(|s| s.get("parent_thread_id"))
                            .and_then(Value::as_str)
                    })
                    .or_else(|| {
                        if is_subagent {
                            payload.get("session_id").and_then(Value::as_str)
                        } else {
                            None
                        }
                    });
                if let Some(pid) = extracted_parent.map(str::trim).filter(|s| !s.is_empty()) {
                    if pid != session_id {
                        parent_session_id = Some(pid.to_owned());
                        is_subagent = true;
                    }
                }
            }
            if let Some(cwd) = payload.get("cwd").and_then(Value::as_str) {
                repo = infer_repo_from_path(cwd, known_repos);
            }
            if let Some(b) = payload
                .get("git")
                .and_then(|g| g.get("branch"))
                .and_then(Value::as_str)
            {
                branch = Some(b.to_owned());
            }
        }
        if let Some(cwd) = val.get("cwd").and_then(Value::as_str) {
            repo = infer_repo_from_path(cwd, known_repos);
        }

        // Extract user/assistant text across both legacy Codex (`type=message`) and v2 (`response_item`/`event_msg`)
        let target = val.get("payload").unwrap_or(&val);
        let role = target.get("role").and_then(Value::as_str).or_else(|| {
            match target.get("type").and_then(Value::as_str) {
                Some("user_message") => Some("user"),
                Some("agent_message") => Some("assistant"),
                _ => None,
            }
        });
        let Some(role) = role else { continue };
        if role != "user" && role != "assistant" {
            continue;
        }
        let mut text = String::new();
        if let Some(msg) = target.get("message").and_then(Value::as_str) {
            text.push_str(msg);
        } else if let Some(arr) = target.get("content").and_then(Value::as_array) {
            for item in arr {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(t);
                }
            }
        } else if let Some(s) = target.get("content").and_then(Value::as_str) {
            text.push_str(s);
        }

        // Skip giant boilerplate `<user_instructions>` / `AGENTS.md` injections
        if text.trim_start().starts_with("<user_instructions>")
            || text.trim_start().starts_with("<environment_context>")
        {
            continue;
        }
        collect_path_mentions(&text, &mut files_touched);
        let clean = clean_turn_text(&text);
        if clean.is_empty() {
            continue;
        }
        if role == "user" && first_user.is_empty() {
            first_user = truncate_chars(&clean, 140);
        }
        if turns.len() < MAX_TURNS_PER_SESSION && total_chars < MAX_DISTILLED_CHARS {
            let tag = if role == "user" { "U" } else { "A" };
            let clipped = truncate_chars(&clean, 500);
            total_chars += clipped.len();
            turns.push(format!("{tag}: {clipped}"));
            if turns.len() >= MAX_TURNS_PER_SESSION || total_chars >= MAX_DISTILLED_CHARS {
                break;
            }
        }
    }

    if turns.is_empty() {
        return Ok(None);
    }
    let title = if first_user.is_empty() {
        format!("Codex session {session_id}")
    } else {
        first_user
    };
    let archived = archived_override
        || path
            .components()
            .any(|c| c.as_os_str() == "archived_sessions");
    let mut rec = finalize_record(
        format!("codex::{session_id}"),
        session_id,
        "codex".to_owned(),
        repo,
        title,
        turns,
        path.display().to_string(),
        None,
        branch,
        files_touched.into_iter().take(40).collect(),
        parsed_ts.unwrap_or_else(|| meta_unix_secs(&meta)),
    );
    rec.archived = archived;
    rec.is_subagent = is_subagent || parent_session_id.is_some();
    rec.parent_session_id = parent_session_id;
    Ok(Some(rec))
}

/// Parse a Factory Droid `.jsonl` session file.
pub fn parse_droid_jsonl(
    path: &Path,
    known_repos: &HashMap<String, String>,
) -> Result<Option<SessionRecord>> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    let reader = BufReader::with_capacity(32 * 1024, file);

    let mut session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("droid-session")
        .to_owned();
    let parent_dir = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let mut repo = infer_repo_from_path(parent_dir, known_repos);
    let mut title = String::new();
    let mut turns: Vec<String> = Vec::new();
    let mut files_touched: BTreeSet<String> = BTreeSet::new();
    let mut parsed_ts: Option<i64> = None;
    let mut total_chars = 0usize;

    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue };
        if line.is_empty() || line.len() > MAX_LINE_BYTES {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if val.get("type").and_then(Value::as_str) == Some("session_start") {
            if let Some(id) = val.get("id").and_then(Value::as_str) {
                session_id = id.to_owned();
            }
            if let Some(t) = val.get("title").and_then(Value::as_str) {
                if !t.is_empty() && t != "New Session" {
                    title = t.to_owned();
                }
            }
            if let Some(cwd) = val.get("cwd").and_then(Value::as_str) {
                repo = infer_repo_from_path(cwd, known_repos);
            }
            continue;
        }
        if let Some(ts_str) = val.get("timestamp").and_then(Value::as_str) {
            if let Ok(dt) = DateTime::parse_from_rfc3339(ts_str) {
                let ts = dt.timestamp();
                parsed_ts = Some(parsed_ts.map_or(ts, |cur| cur.max(ts)));
            }
        }
        let msg = val.get("message").unwrap_or(&val);
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "user" && role != "assistant" {
            continue;
        }
        let (text, touched) = extract_anthropic_message_content(msg);
        for f in touched {
            files_touched.insert(f);
        }
        let clean = clean_turn_text(&text);
        if clean.is_empty() {
            continue;
        }
        if role == "user" && title.is_empty() {
            title = truncate_chars(&clean, 140);
        }
        if turns.len() < MAX_TURNS_PER_SESSION && total_chars < MAX_DISTILLED_CHARS {
            let tag = if role == "user" { "U" } else { "A" };
            let clipped = truncate_chars(&clean, 500);
            total_chars += clipped.len();
            turns.push(format!("{tag}: {clipped}"));
            if turns.len() >= MAX_TURNS_PER_SESSION || total_chars >= MAX_DISTILLED_CHARS {
                break;
            }
        }
    }

    if turns.is_empty() {
        return Ok(None);
    }
    if title.is_empty() {
        title = format!("Droid session {session_id}");
    }
    let rec = finalize_record(
        format!("droid::{session_id}"),
        session_id,
        "droid".to_owned(),
        repo,
        title,
        turns,
        path.display().to_string(),
        None,
        None,
        files_touched.into_iter().take(40).collect(),
        parsed_ts.unwrap_or_else(|| meta_unix_secs(&meta)),
    );
    Ok(Some(rec))
}

#[derive(Debug, Clone, Default)]
pub struct LegacyOpenClawSessionMeta {
    pub session_key: String,
    pub is_whatsapp: bool,
    pub title: Option<String>,
    pub is_subagent: bool,
    pub parent_session_id: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct LegacyOpenClawManifest {
    pub by_session_id: HashMap<String, LegacyOpenClawSessionMeta>,
    pub by_filename: HashMap<String, LegacyOpenClawSessionMeta>,
}

impl LegacyOpenClawManifest {
    pub fn lookup(&self, path: &Path) -> Option<&LegacyOpenClawSessionMeta> {
        if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
            if let Some(m) = self.by_filename.get(fname) {
                return Some(m);
            }
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            if let Some(m) = self.by_session_id.get(stem) {
                return Some(m);
            }
        }
        None
    }
}

/// Load legacy OpenClaw `sessions.json` metadata (`~/.openclaw/agents/<agent>/sessions/sessions.json`)
/// so `:whatsapp:` keys / `channel: "whatsapp"` entries are excluded and titles/parent links are kept.
pub fn load_openclaw_legacy_manifest(sessions_dir: &Path) -> LegacyOpenClawManifest {
    let mut manifest = LegacyOpenClawManifest::default();
    let manifest_path = sessions_dir.join("sessions.json");
    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return manifest;
    };
    let Ok(root) = serde_json::from_str::<Value>(&raw) else {
        return manifest;
    };

    let mut raw_entries: Vec<(String, &Value)> = Vec::new();
    match &root {
        Value::Object(map) => {
            if let Some(arr) = map.get("sessions").and_then(Value::as_array) {
                for item in arr {
                    let key = item
                        .get("sessionKey")
                        .or_else(|| item.get("key"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    raw_entries.push((key, item));
                }
            } else {
                for (k, v) in map {
                    if v.is_object() {
                        raw_entries.push((k.clone(), v));
                    }
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                let key = item
                    .get("sessionKey")
                    .or_else(|| item.get("key"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                raw_entries.push((key, item));
            }
        }
        _ => {}
    }

    // First pass: map session_key -> sessionId so `parentSessionKey` / `spawnedBy` resolve to IDs.
    let mut key_to_sid: HashMap<String, String> = HashMap::new();
    for (skey, val) in &raw_entries {
        if let Some(sid) = val
            .get("sessionId")
            .or_else(|| val.get("session_id"))
            .or_else(|| val.get("id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !skey.is_empty() {
                key_to_sid.insert(skey.clone(), sid.to_owned());
            }
        }
    }

    for (skey, val) in raw_entries {
        let skey_l = skey.to_ascii_lowercase();
        let chan_fields = [
            val.get("channel").and_then(Value::as_str),
            val.get("lastChannel").and_then(Value::as_str),
            val.get("origin")
                .and_then(|o| o.get("provider"))
                .and_then(Value::as_str),
            val.get("origin")
                .and_then(|o| o.get("surface"))
                .and_then(Value::as_str),
            val.get("deliveryContext")
                .and_then(|o| o.get("channel"))
                .and_then(Value::as_str),
        ];
        let is_whatsapp = skey_l.contains(":whatsapp:")
            || chan_fields
                .into_iter()
                .flatten()
                .any(|c| c.trim().to_ascii_lowercase().starts_with("whatsapp"));

        let sid = val
            .get("sessionId")
            .or_else(|| val.get("session_id"))
            .or_else(|| val.get("id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let fname = val
            .get("sessionFile")
            .or_else(|| val.get("session_file"))
            .and_then(Value::as_str)
            .and_then(|p| Path::new(p).file_name())
            .and_then(|s| s.to_str())
            .map(str::to_owned);
        let title = val
            .get("displayName")
            .or_else(|| val.get("label"))
            .or_else(|| val.get("title"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let parent_raw = val
            .get("parentSessionKey")
            .or_else(|| val.get("parent_session_key"))
            .or_else(|| val.get("spawnedBy"))
            .or_else(|| val.get("spawned_by"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let parent_session_id = parent_raw
            .map(|p| key_to_sid.get(p).cloned().unwrap_or_else(|| p.to_owned()))
            .filter(|p| sid.as_deref() != Some(p.as_str()));
        let is_subagent = skey_l.contains(":subagent:") || parent_session_id.is_some();

        let meta = LegacyOpenClawSessionMeta {
            session_key: skey,
            is_whatsapp,
            title,
            is_subagent,
            parent_session_id,
        };
        if let Some(id) = sid {
            manifest.by_session_id.insert(id, meta.clone());
        }
        if let Some(f) = fname {
            manifest.by_filename.insert(f, meta);
        }
    }
    manifest
}

/// Parse a legacy OpenClaw `.jsonl` session file (`~/.openclaw/agents/<agent>/sessions/*.jsonl`),
/// excluding WhatsApp sessions and tagging the record under `openclaw/<agent>` (never `droid`).
pub fn parse_openclaw_legacy_jsonl(
    path: &Path,
    agent_name: &str,
    meta_opt: Option<&LegacyOpenClawSessionMeta>,
    known_repos: &HashMap<String, String>,
) -> Result<Option<SessionRecord>> {
    if agent_name.to_ascii_lowercase().starts_with("wa_") || meta_opt.is_some_and(|m| m.is_whatsapp)
    {
        return Ok(None);
    }
    let file = File::open(path)?;
    let fmeta = file.metadata()?;
    let reader = BufReader::with_capacity(32 * 1024, file);

    let mut session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("openclaw-session")
        .to_owned();
    let mut repo = "vault".to_owned();
    let mut title = meta_opt.and_then(|m| m.title.clone()).unwrap_or_default();
    let mut is_subagent = meta_opt.is_some_and(|m| m.is_subagent);
    let mut parent_session_id = meta_opt.and_then(|m| m.parent_session_id.clone());
    let mut turns: Vec<String> = Vec::new();
    let mut files_touched: BTreeSet<String> = BTreeSet::new();
    let mut parsed_ts: Option<i64> = None;
    let mut total_chars = 0usize;

    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue };
        if line.is_empty() || line.len() > MAX_LINE_BYTES {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        // Defense in depth: if the JSONL itself carries a `:whatsapp:` key or `whatsapp` channel, skip it!
        for k in ["sessionKey", "session_key", "key"] {
            if let Some(s) = val.get(k).and_then(Value::as_str) {
                let sl = s.to_ascii_lowercase();
                if sl.contains(":whatsapp:") {
                    return Ok(None);
                }
                if sl.contains(":subagent:") {
                    is_subagent = true;
                }
            }
        }
        for k in ["channel", "provider", "source"] {
            if let Some(s) = val.get(k).and_then(Value::as_str) {
                if s.trim().to_ascii_lowercase().starts_with("whatsapp") {
                    return Ok(None);
                }
            }
        }
        if matches!(
            val.get("type").and_then(Value::as_str),
            Some("session_start" | "session")
        ) {
            if let Some(id) = val.get("id").and_then(Value::as_str) {
                if !id.trim().is_empty() {
                    session_id = id.trim().to_owned();
                }
            }
            if title.is_empty() {
                if let Some(t) = val.get("title").and_then(Value::as_str) {
                    if !t.is_empty() && t != "New Session" {
                        title = t.to_owned();
                    }
                }
            }
            if let Some(cwd) = val.get("cwd").and_then(Value::as_str) {
                repo = infer_repo_from_path(cwd, known_repos);
            }
            if parent_session_id.is_none() {
                if let Some(p) = val
                    .get("parentSessionId")
                    .or_else(|| val.get("parent_session_id"))
                    .or_else(|| val.get("spawnedBy"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && *s != session_id)
                {
                    parent_session_id = Some(p.to_owned());
                    is_subagent = true;
                }
            }
            continue;
        }
        if let Some(ts_str) = val.get("timestamp").and_then(Value::as_str) {
            if let Ok(dt) = DateTime::parse_from_rfc3339(ts_str) {
                let ts = dt.timestamp();
                parsed_ts = Some(parsed_ts.map_or(ts, |cur| cur.max(ts)));
            }
        }
        let msg = val.get("message").unwrap_or(&val);
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "user" && role != "assistant" {
            continue;
        }
        let (text, touched) = extract_anthropic_message_content(msg);
        if text.contains("[Subagent Context]") {
            is_subagent = true;
        }
        for f in touched {
            files_touched.insert(f);
        }
        let clean = clean_turn_text(&text);
        if clean.is_empty() {
            continue;
        }
        if role == "user" && title.is_empty() {
            title = truncate_chars(&clean, 140);
        }
        if turns.len() < MAX_TURNS_PER_SESSION && total_chars < MAX_DISTILLED_CHARS {
            let tag = if role == "user" { "U" } else { "A" };
            let clipped = truncate_chars(&clean, 500);
            total_chars += clipped.len();
            turns.push(format!("{tag}: {clipped}"));
            if turns.len() >= MAX_TURNS_PER_SESSION || total_chars >= MAX_DISTILLED_CHARS {
                break;
            }
        }
    }

    if turns.is_empty() {
        return Ok(None);
    }
    let clean_title = clean_turn_text(&title);
    let final_title = if clean_title.is_empty() {
        format!("OpenClaw {agent_name} session {session_id}")
    } else {
        clean_title
    };
    let mut rec = finalize_record(
        format!("openclaw-jsonl::{agent_name}::{session_id}"),
        session_id,
        format!("openclaw/{agent_name}"),
        repo,
        truncate_chars(&final_title, 140),
        turns,
        path.display().to_string(),
        None,
        None,
        files_touched.into_iter().take(40).collect(),
        parsed_ts.unwrap_or_else(|| meta_unix_secs(&fmeta)),
    );
    rec.is_subagent = is_subagent || parent_session_id.is_some();
    rec.parent_session_id = parent_session_id;
    Ok(Some(rec))
}

/// Parse an OpenClaw session markdown export (`~/.openclaw/agents/<name>/qmd/sessions/*.md`).
pub fn parse_openclaw_markdown(path: &Path, agent_name: &str) -> Result<Option<SessionRecord>> {
    let meta = fs::metadata(path)?;
    if meta.len() == 0 || meta.len() > 2 * 1024 * 1024 {
        return Ok(None);
    }
    let raw = fs::read_to_string(path)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("openclaw-session")
        .to_owned();
    let title = truncate_chars(
        trimmed
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with("---"))
            .map(|l| l.trim_start_matches('#').trim())
            .unwrap_or(&session_id),
        140,
    );
    let mut files_touched = BTreeSet::new();
    collect_path_mentions(trimmed, &mut files_touched);
    let ts = meta_unix_secs(&meta);

    let (id_prefix, agent_label) = if agent_name.eq_ignore_ascii_case("antigravity") {
        ("antigravity".to_owned(), "antigravity".to_owned())
    } else {
        (
            format!("openclaw::{agent_name}"),
            format!("openclaw/{agent_name}"),
        )
    };
    Ok(Some(finalize_record(
        format!("{id_prefix}::{session_id}"),
        session_id,
        agent_label,
        "vault".to_owned(),
        title,
        vec![truncate_chars(trimmed, MAX_DISTILLED_CHARS)],
        path.display().to_string(),
        None,
        None,
        files_touched.into_iter().take(30).collect(),
        ts,
    )))
}

/// Parse commit-linked **Entire** checkpoints from a Git repository's `entire/checkpoints/v1` branch.
pub fn parse_entire_repo(repo_name: &str, repo_root: &Path) -> Result<Vec<SessionRecord>> {
    let check = Command::new("git")
        .args([
            "-C",
            &repo_root.display().to_string(),
            "rev-parse",
            "--verify",
            "entire/checkpoints/v1",
        ])
        .output();
    let Ok(check) = check else {
        return Ok(Vec::new());
    };
    if !check.status.success() {
        return Ok(Vec::new());
    }

    let ls = Command::new("git")
        .args([
            "-C",
            &repo_root.display().to_string(),
            "ls-tree",
            "-r",
            "--name-only",
            "entire/checkpoints/v1",
        ])
        .output()?;
    if !ls.status.success() {
        return Ok(Vec::new());
    }

    let tree_files = String::from_utf8_lossy(&ls.stdout);
    let mut checkpoint_prefixes: BTreeSet<String> = BTreeSet::new();
    for line in tree_files.lines() {
        if let Some(prefix) = line.strip_suffix("/metadata.json") {
            // Only leaf checkpoint folders like `01/12ab0fae9f/0`
            if prefix.matches('/').count() >= 2 {
                checkpoint_prefixes.insert(prefix.to_owned());
            }
        }
    }

    let mut out = Vec::new();
    for prefix in checkpoint_prefixes {
        let meta_spec = format!("entire/checkpoints/v1:{prefix}/metadata.json");
        let Ok(meta_out) = Command::new("git")
            .args(["-C", &repo_root.display().to_string(), "show", &meta_spec])
            .output()
        else {
            continue;
        };
        if !meta_out.status.success() {
            continue;
        }
        let Ok(meta_val) = serde_json::from_slice::<Value>(&meta_out.stdout) else {
            continue;
        };

        let checkpoint_id = meta_val
            .get("checkpoint_id")
            .and_then(Value::as_str)
            .unwrap_or(&prefix)
            .to_owned();
        let session_id = meta_val
            .get("session_id")
            .and_then(Value::as_str)
            .unwrap_or(&checkpoint_id)
            .to_owned();
        let branch = meta_val
            .get("branch")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let created_ts = meta_val
            .get("created_at")
            .and_then(Value::as_str)
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.timestamp())
            .unwrap_or(0);
        let files_touched: Vec<String> = meta_val
            .get("files_touched")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .take(40)
            .collect();

        // Read distilled `context.md` (and fallback to `prompt.txt`)
        let ctx_spec = format!("entire/checkpoints/v1:{prefix}/context.md");
        let ctx_text = Command::new("git")
            .args(["-C", &repo_root.display().to_string(), "show", &ctx_spec])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();

        let prompt_spec = format!("entire/checkpoints/v1:{prefix}/prompt.txt");
        let prompt_text = if ctx_text.trim().is_empty() {
            Command::new("git")
                .args(["-C", &repo_root.display().to_string(), "show", &prompt_spec])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                .unwrap_or_default()
        } else {
            String::new()
        };

        let body = if !ctx_text.trim().is_empty() {
            ctx_text
        } else {
            prompt_text
        };
        if body.trim().is_empty() && files_touched.is_empty() {
            continue;
        }
        let first_prompt = body
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#'))
            .unwrap_or(&checkpoint_id);

        out.push(finalize_record(
            format!("entire::{repo_name}::{checkpoint_id}::{prefix}"),
            session_id,
            "entire".to_owned(),
            repo_name.to_owned(),
            truncate_chars(first_prompt, 140),
            vec![truncate_chars(&body, MAX_DISTILLED_CHARS)],
            format!("{}#entire:{checkpoint_id}", repo_root.display()),
            Some(checkpoint_id),
            branch,
            files_touched,
            created_ts,
        ));
    }
    Ok(out)
}

#[derive(Debug, Default)]
pub struct IncrementalDbBatch {
    /// When `true`, caller replaces all previously indexed docs for this DB (`source_key`).
    /// When `false`, caller deletes only `deleted_ids` + updated `records` by `id` and inserts `records`.
    pub full_replace: bool,
    pub records: Vec<SessionRecord>,
    pub deleted_ids: Vec<String>,
    /// Highest observed Unix timestamp (seconds UTC) across active rows for the next watermark.
    pub max_ts: i64,
    /// Per-record lightweight stamp (`record_id -> updated_at|archived|working`) for exact
    /// row-level delta detection on subsequent refreshes without re-reading unchanged rows.
    pub row_stamps: HashMap<String, String>,
}

fn sql_quote_literal(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn sql_in_list(ids: &[String]) -> String {
    ids.iter()
        .map(|s| sql_quote_literal(s))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Parse **T3 Code** threads & messages read-only from `~/.t3/userdata/statev2.sqlite`.
pub fn parse_t3_sqlite(
    db_path: &Path,
    known_repos: &HashMap<String, String>,
) -> Result<Vec<SessionRecord>> {
    Ok(parse_t3_sqlite_incremental(db_path, known_repos, None, None)?.records)
}

/// Row-level incremental **T3 Code** parser: inspects lightweight thread metadata first
/// (`updated_at`, `archived_at`, running state) and only scans heavy message rows for threads
/// whose row stamp actually changed since the previous index pass.
pub fn parse_t3_sqlite_incremental(
    db_path: &Path,
    known_repos: &HashMap<String, String>,
    since_ts: Option<i64>,
    prev_row_stamps: Option<&HashMap<String, String>>,
) -> Result<IncrementalDbBatch> {
    if !db_path.is_file() {
        return Ok(IncrementalDbBatch::default());
    }
    let thread_cols = sqlite_table_columns(db_path, "orchestration_v2_projection_threads");
    if thread_cols.is_empty() {
        return Ok(IncrementalDbBatch::default());
    }
    let has_archived_at = thread_cols.iter().any(|c| c == "archived_at");
    let has_payload_json = thread_cols.iter().any(|c| c == "payload_json");
    let run_cols = sqlite_table_columns(db_path, "orchestration_v2_projection_runs");
    let has_runs = !run_cols.is_empty();
    let has_run_completed = run_cols.iter().any(|c| c == "completed_at");
    let has_run_requested = run_cols.iter().any(|c| c == "requested_at");
    let _ = (has_run_completed, has_run_requested);

    let archived_stamp_expr = if has_archived_at {
        "COALESCE(t.archived_at, '')"
    } else {
        "''"
    };
    let working_stamp_expr = if has_runs {
        "CASE WHEN EXISTS (SELECT 1 FROM orchestration_v2_projection_runs r WHERE r.thread_id = t.thread_id AND r.status = 'running') THEN '1' ELSE '0' END"
    } else {
        "'0'"
    };
    let meta_sql = format!(
        "SELECT t.thread_id, COALESCE(t.updated_at, t.created_at, '') AS upd, {archived_stamp_expr} AS arch, {working_stamp_expr} AS wrk FROM orchestration_v2_projection_threads t WHERE t.deleted_at IS NULL;"
    );

    let mut full_replace = true;
    let mut deleted_ids: Vec<String> = Vec::new();
    let mut target_thread_ids: Option<Vec<String>> = None;
    let mut row_stamps: HashMap<String, String> = HashMap::new();

    if let Some(meta_rows) = run_sqlite_json(db_path, &meta_sql)? {
        let mut changed: Vec<String> = Vec::new();
        for r in meta_rows {
            let Some(tid) = r.get("thread_id").and_then(Value::as_str) else {
                continue;
            };
            let upd = r.get("upd").and_then(Value::as_str).unwrap_or("");
            let arch = r.get("arch").and_then(Value::as_str).unwrap_or("");
            let wrk = r.get("wrk").and_then(Value::as_str).unwrap_or("0");
            let rec_id = format!("t3::{tid}");
            let stamp = format!("{upd}|{arch}|{wrk}");
            if let Some(prev) = prev_row_stamps {
                if prev.get(&rec_id).map(String::as_str) != Some(stamp.as_str()) {
                    changed.push(tid.to_owned());
                }
            }
            row_stamps.insert(rec_id, stamp);
        }
        if let Some(prev) = prev_row_stamps {
            for pid in prev.keys() {
                if !row_stamps.contains_key(pid) {
                    deleted_ids.push(pid.clone());
                }
            }
            if changed.is_empty() {
                return Ok(IncrementalDbBatch {
                    full_replace: false,
                    records: Vec::new(),
                    deleted_ids,
                    max_ts: since_ts.unwrap_or(0),
                    row_stamps,
                });
            }
            if changed.len() <= 200 {
                full_replace = false;
                target_thread_ids = Some(changed);
            }
        }
    }

    let subagent_cols = sqlite_table_columns(db_path, "orchestration_v2_projection_subagents");
    let mut subagent_parent_map: HashMap<String, String> = HashMap::new();
    if subagent_cols.iter().any(|c| c == "child_thread_id")
        && subagent_cols.iter().any(|c| c == "thread_id")
    {
        let sub_sql = "SELECT child_thread_id, thread_id FROM orchestration_v2_projection_subagents WHERE child_thread_id IS NOT NULL AND thread_id IS NOT NULL;";
        if let Some(sub_rows) = run_sqlite_json(db_path, sub_sql)? {
            for r in sub_rows {
                if let (Some(child), Some(parent)) = (
                    r.get("child_thread_id").and_then(Value::as_str),
                    r.get("thread_id").and_then(Value::as_str),
                ) {
                    let c = child.trim();
                    let p = parent.trim();
                    if !c.is_empty() && !p.is_empty() && c != p {
                        subagent_parent_map.insert(c.to_owned(), p.to_owned());
                    }
                }
            }
        }
    }
    let parent_payload_expr = if has_payload_json {
        "COALESCE(json_extract(t.payload_json, '$.parentThreadId'), json_extract(t.payload_json, '$.parent_thread_id'), '')"
    } else {
        "''"
    };
    let archived_expr = if has_archived_at {
        "CASE WHEN t.archived_at IS NOT NULL THEN 1 ELSE 0 END"
    } else {
        "0"
    };
    let working_expr = if has_runs {
        "CASE WHEN EXISTS (SELECT 1 FROM orchestration_v2_projection_runs r WHERE r.thread_id = t.thread_id AND r.status = 'running') THEN 1 ELSE 0 END"
    } else {
        "0"
    };
    let thread_filter = match &target_thread_ids {
        Some(ids) => format!("AND t.thread_id IN ({})", sql_in_list(ids)),
        None => String::new(),
    };
    let sql = format!(
        r#"
SELECT
  t.thread_id,
  COALESCE(t.title, '') AS title,
  COALESCE(t.default_provider, 't3') AS provider,
  COALESCE(t.updated_at, t.created_at, '') AS updated_at,
  {archived_expr} AS is_archived,
  {working_expr} AS is_working,
  {parent_payload_expr} AS parent_thread_id,
  COALESCE(p.title, '') AS project_title,
  COALESCE(p.workspace_root, '') AS workspace_root,
  m.role,
  COALESCE(m.search_text, json_extract(m.payload_json, '$.text'), '') AS msg_text
FROM orchestration_v2_projection_threads t
LEFT JOIN projection_projects p ON p.project_id = t.project_id
JOIN orchestration_v2_projection_messages m ON m.thread_id = t.thread_id
WHERE t.deleted_at IS NULL
  {thread_filter}
  AND m.streaming = 0
  AND m.role IN ('user', 'assistant')
ORDER BY t.thread_id, m.created_at;
"#
    );
    let Some(rows) = run_sqlite_json(db_path, &sql)? else {
        return Ok(IncrementalDbBatch {
            full_replace,
            records: Vec::new(),
            deleted_ids,
            max_ts: since_ts.unwrap_or(0),
            row_stamps,
        });
    };

    struct Acc {
        title: String,
        provider: String,
        repo: String,
        updated_at: i64,
        archived: bool,
        working: bool,
        parent_thread_id: Option<String>,
        turns: Vec<String>,
        files: BTreeSet<String>,
        chars: usize,
    }
    let mut by_thread: HashMap<String, Acc> = HashMap::new();

    for row in rows {
        let Some(tid) = row.get("thread_id").and_then(Value::as_str) else {
            continue;
        };
        let role = row.get("role").and_then(Value::as_str).unwrap_or("");
        let msg = row.get("msg_text").and_then(Value::as_str).unwrap_or("");
        let clean = clean_turn_text(msg);
        if clean.is_empty() {
            continue;
        }
        let acc = by_thread.entry(tid.to_owned()).or_insert_with(|| {
            let ws = row
                .get("workspace_root")
                .and_then(Value::as_str)
                .unwrap_or("");
            let proj_title = row
                .get("project_title")
                .and_then(Value::as_str)
                .unwrap_or("");
            let repo = if !ws.is_empty() {
                infer_repo_from_path(ws, known_repos)
            } else if !proj_title.is_empty() {
                proj_title.to_owned()
            } else {
                "global".to_owned()
            };
            let ts = row
                .get("updated_at")
                .and_then(Value::as_str)
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.timestamp())
                .unwrap_or(0);
            let archived = row.get("is_archived").and_then(Value::as_i64).unwrap_or(0) != 0;
            let working =
                !archived && row.get("is_working").and_then(Value::as_i64).unwrap_or(0) != 0;
            let parent_thread_id = subagent_parent_map.get(tid).cloned().or_else(|| {
                row.get("parent_thread_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && *s != tid)
                    .map(str::to_owned)
            });
            Acc {
                title: row
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or(tid)
                    .to_owned(),
                provider: row
                    .get("provider")
                    .and_then(Value::as_str)
                    .unwrap_or("t3")
                    .to_owned(),
                repo,
                updated_at: ts,
                archived,
                working,
                parent_thread_id,
                turns: Vec::new(),
                files: BTreeSet::new(),
                chars: 0,
            }
        });
        collect_path_mentions(&clean, &mut acc.files);
        if acc.turns.len() < MAX_TURNS_PER_SESSION && acc.chars < MAX_DISTILLED_CHARS {
            let tag = if role == "user" { "U" } else { "A" };
            let clipped = truncate_chars(&clean, 500);
            acc.chars += clipped.len();
            acc.turns.push(format!("{tag}: {clipped}"));
        }
    }

    let mut out = Vec::with_capacity(by_thread.len());
    for (tid, acc) in by_thread {
        if acc.turns.is_empty() {
            continue;
        }
        let title_clean = clean_turn_text(&acc.title);
        let title = if title_clean.is_empty() {
            acc.turns[0]
                .trim_start_matches("U: ")
                .trim_start_matches("A: ")
                .to_owned()
        } else {
            title_clean
        };
        let is_subagent = acc.parent_thread_id.is_some()
            || tid.starts_with("thread:delegated-task:")
            || tid.starts_with("thread:subagent:");
        let mut rec = finalize_record(
            format!("t3::{tid}"),
            tid.clone(),
            format!("t3/{}", acc.provider),
            acc.repo,
            truncate_chars(&title, 140),
            acc.turns,
            format!("{}#thread:{tid}", db_path.display()),
            None,
            None,
            acc.files.into_iter().take(40).collect(),
            acc.updated_at,
        );
        rec.archived = acc.archived;
        rec.working = acc.working;
        rec.is_subagent = is_subagent;
        rec.parent_session_id = acc.parent_thread_id;
        out.push(rec);
    }
    let max_ts = out
        .iter()
        .map(|r| r.timestamp)
        .max()
        .unwrap_or(0)
        .max(since_ts.unwrap_or(0));
    Ok(IncrementalDbBatch {
        full_replace,
        records: out,
        deleted_ids,
        max_ts,
        row_stamps,
    })
}

/// Parse **Hermes** native SQLite sessions read-only from `~/.hermes/state.db` or
/// `~/.hermes/profiles/<profile>/state.db` (adapting cleanly to older/newer Hermes schemas).
pub fn parse_hermes_sqlite(
    db_path: &Path,
    profile: Option<&str>,
    known_repos: &HashMap<String, String>,
) -> Result<Vec<SessionRecord>> {
    Ok(parse_hermes_sqlite_incremental(db_path, profile, known_repos, None, None)?.records)
}

/// Row-level incremental **Hermes** SQLite parser.
pub fn parse_hermes_sqlite_incremental(
    db_path: &Path,
    profile: Option<&str>,
    known_repos: &HashMap<String, String>,
    since_ts: Option<i64>,
    prev_row_stamps: Option<&HashMap<String, String>>,
) -> Result<IncrementalDbBatch> {
    if !db_path.is_file() {
        return Ok(IncrementalDbBatch::default());
    }
    let cols = sqlite_table_columns(db_path, "sessions");
    if cols.is_empty() {
        return Ok(IncrementalDbBatch::default());
    }
    let has = |name: &str| cols.iter().any(|c| c == name);
    let title_expr = match (has("title"), has("display_name")) {
        (true, true) => "COALESCE(s.title, s.display_name, '')",
        (true, false) => "COALESCE(s.title, '')",
        (false, true) => "COALESCE(s.display_name, '')",
        (false, false) => "''",
    };
    let repo_expr = match (has("git_repo_root"), has("cwd")) {
        (true, true) => "COALESCE(s.git_repo_root, s.cwd, '')",
        (true, false) => "COALESCE(s.git_repo_root, '')",
        (false, true) => "COALESCE(s.cwd, '')",
        (false, false) => "''",
    };
    let branch_expr = if has("git_branch") {
        "COALESCE(s.git_branch, '')"
    } else {
        "''"
    };
    let ts_expr = if has("last_activity_at") {
        "CAST(COALESCE(s.last_activity_at, s.started_at, 0) AS INTEGER)"
    } else {
        "CAST(COALESCE(s.started_at, 0) AS INTEGER)"
    };
    let archived_expr = match (has("archived"), has("auto_archived")) {
        (true, true) => "CASE WHEN COALESCE(s.archived, 0) != 0 OR COALESCE(s.auto_archived, 0) != 0 THEN 1 ELSE 0 END",
        (true, false) => "CASE WHEN COALESCE(s.archived, 0) != 0 THEN 1 ELSE 0 END",
        (false, true) => "CASE WHEN COALESCE(s.auto_archived, 0) != 0 THEN 1 ELSE 0 END",
        (false, false) => "0",
    };
    let ended_null_expr = if has("ended_at") {
        "CASE WHEN s.ended_at IS NULL THEN 1 ELSE 0 END"
    } else {
        "0"
    };
    let src_expr = if has("source") {
        "COALESCE(s.source, 'hermes')"
    } else {
        "'hermes'"
    };
    let parent_expr = if has("parent_session_id") {
        "COALESCE(s.parent_session_id, '')"
    } else {
        "''"
    };
    let whatsapp_filter = if has("source") {
        "AND LOWER(COALESCE(s.source, '')) NOT LIKE 'whatsapp%'"
    } else {
        ""
    };

    let mut full_replace = true;
    let mut deleted_ids: Vec<String> = Vec::new();
    let mut target_sids: Option<Vec<String>> = None;
    let mut row_stamps: HashMap<String, String> = HashMap::new();

    let meta_sql = format!(
        "SELECT s.id AS session_id, {ts_expr} AS updated_at, {archived_expr} AS is_archived, {ended_null_expr} AS is_open FROM sessions s WHERE 1=1 {whatsapp_filter};"
    );
    if let Some(meta_rows) = run_sqlite_json(db_path, &meta_sql)? {
        let mut changed: Vec<String> = Vec::new();
        for r in meta_rows {
            let Some(sid) = r.get("session_id").and_then(Value::as_str) else {
                continue;
            };
            let rec_id = match profile {
                Some(p) => format!("hermes::{p}::{sid}"),
                None => format!("hermes::{sid}"),
            };
            let raw_ts = r.get("updated_at").and_then(Value::as_i64).unwrap_or(0);
            let arch = r.get("is_archived").and_then(Value::as_i64).unwrap_or(0);
            let is_open = r.get("is_open").and_then(Value::as_i64).unwrap_or(0);
            let stamp = format!("{raw_ts}|{arch}|{is_open}");
            if let Some(prev) = prev_row_stamps {
                if prev.get(&rec_id).map(String::as_str) != Some(stamp.as_str()) {
                    changed.push(sid.to_owned());
                }
            }
            row_stamps.insert(rec_id, stamp);
        }
        if let Some(prev) = prev_row_stamps {
            for pid in prev.keys() {
                if !row_stamps.contains_key(pid) {
                    deleted_ids.push(pid.clone());
                }
            }
            if changed.is_empty() {
                return Ok(IncrementalDbBatch {
                    full_replace: false,
                    records: Vec::new(),
                    deleted_ids,
                    max_ts: since_ts.unwrap_or(0),
                    row_stamps,
                });
            }
            if changed.len() <= 200 {
                full_replace = false;
                target_sids = Some(changed);
            }
        }
    }

    let sid_filter = match &target_sids {
        Some(ids) => format!("AND s.id IN ({})", sql_in_list(ids)),
        None => String::new(),
    };
    let sql = format!(
        r#"
SELECT
  s.id AS session_id,
  {src_expr} AS src,
  {parent_expr} AS parent_session_id,
  {title_expr} AS title,
  {repo_expr} AS repo_path,
  {branch_expr} AS branch,
  {ts_expr} AS updated_at,
  {archived_expr} AS is_archived,
  {ended_null_expr} AS is_open,
  COALESCE(m.role, '') AS role,
  COALESCE(m.content, '') AS msg_text
FROM sessions s
JOIN messages m ON m.session_id = s.id
WHERE m.role IN ('user', 'assistant')
  {whatsapp_filter}
  {sid_filter}
ORDER BY s.id, m.id;
"#
    );
    let Some(rows) = run_sqlite_json(db_path, &sql)? else {
        return Ok(IncrementalDbBatch {
            full_replace,
            records: Vec::new(),
            deleted_ids,
            max_ts: since_ts.unwrap_or(0),
            row_stamps,
        });
    };

    struct Acc {
        src: String,
        parent_session_id: Option<String>,
        title: String,
        repo: String,
        branch: Option<String>,
        updated_at: i64,
        archived: bool,
        is_open: bool,
        turns: Vec<String>,
        files: BTreeSet<String>,
        chars: usize,
    }
    let mut by_session: HashMap<String, Acc> = HashMap::new();

    for row in rows {
        let Some(sid) = row.get("session_id").and_then(Value::as_str) else {
            continue;
        };
        let role = row.get("role").and_then(Value::as_str).unwrap_or("");
        let msg = row.get("msg_text").and_then(Value::as_str).unwrap_or("");
        let clean = clean_turn_text(msg);
        if clean.is_empty() {
            continue;
        }
        let acc = by_session.entry(sid.to_owned()).or_insert_with(|| {
            let rp = row.get("repo_path").and_then(Value::as_str).unwrap_or("");
            let repo = if !rp.is_empty() {
                infer_repo_from_path(rp, known_repos)
            } else {
                "global".to_owned()
            };
            let b = row
                .get("branch")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let raw_ts = row.get("updated_at").and_then(Value::as_i64).unwrap_or(0);
            let ts = if raw_ts > 10_000_000_000 {
                raw_ts / 1000
            } else {
                raw_ts
            };
            let archived = row.get("is_archived").and_then(Value::as_i64).unwrap_or(0) != 0;
            let is_open = row.get("is_open").and_then(Value::as_i64).unwrap_or(0) != 0;
            let parent_session_id = row
                .get("parent_session_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && *s != sid)
                .map(str::to_owned);
            Acc {
                src: row
                    .get("src")
                    .and_then(Value::as_str)
                    .unwrap_or("local")
                    .to_owned(),
                parent_session_id,
                title: row
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                repo,
                branch: b,
                updated_at: ts,
                archived,
                is_open,
                turns: Vec::new(),
                files: BTreeSet::new(),
                chars: 0,
            }
        });
        if acc.title.is_empty() && role == "user" {
            acc.title = truncate_chars(&clean, 140);
        }
        collect_path_mentions(&clean, &mut acc.files);
        if acc.turns.len() < MAX_TURNS_PER_SESSION && acc.chars < MAX_DISTILLED_CHARS {
            let tag = if role == "user" { "U" } else { "A" };
            let clipped = truncate_chars(&clean, 500);
            acc.chars += clipped.len();
            acc.turns.push(format!("{tag}: {clipped}"));
        }
    }

    let now_ts = Utc::now().timestamp();
    let mut out = Vec::with_capacity(by_session.len());
    for (sid, acc) in by_session {
        if acc.turns.is_empty() || acc.src.to_ascii_lowercase().starts_with("whatsapp") {
            continue;
        }
        let title_clean = clean_turn_text(&acc.title);
        let title = if title_clean.is_empty() {
            match profile {
                Some(p) => format!("Hermes {p} session {sid}"),
                None => format!("Hermes session {sid}"),
            }
        } else {
            title_clean
        };
        let (rec_id, agent_label) = match profile {
            Some(p) => (format!("hermes::{p}::{sid}"), format!("hermes/{p}")),
            None => (format!("hermes::{sid}"), format!("hermes/{}", acc.src)),
        };
        let working = !acc.archived && acc.is_open && (now_ts - acc.updated_at).abs() <= 900;
        let is_subagent =
            acc.parent_session_id.is_some() || acc.src.to_ascii_lowercase().contains("subagent");
        let mut rec = finalize_record(
            rec_id,
            sid.clone(),
            agent_label,
            acc.repo,
            truncate_chars(&title, 140),
            acc.turns,
            format!("{}#session:{sid}", db_path.display()),
            None,
            acc.branch,
            acc.files.into_iter().take(40).collect(),
            acc.updated_at,
        );
        rec.archived = acc.archived;
        rec.working = working;
        rec.is_subagent = is_subagent;
        rec.parent_session_id = acc.parent_session_id;
        out.push(rec);
    }
    let max_ts = out
        .iter()
        .map(|r| r.timestamp)
        .max()
        .unwrap_or(0)
        .max(since_ts.unwrap_or(0));
    Ok(IncrementalDbBatch {
        full_replace,
        records: out,
        deleted_ids,
        max_ts,
        row_stamps,
    })
}

/// Parse **OpenClaw** native SQLite agent sessions (`~/.openclaw/agents/<agent>/agent/openclaw-agent.sqlite`).
/// Combines `session_nodes` metadata (`archived_at`, `status`, `display_name`),
/// `session_transcript_fts_content` backing rows, `transcript_events` JSON messages, and
/// `session_windows` previews so sessions are indexed even when FTS is empty.
pub fn parse_openclaw_sqlite(
    db_path: &Path,
    agent_name: &str,
    known_repos: &HashMap<String, String>,
) -> Result<Vec<SessionRecord>> {
    Ok(parse_openclaw_sqlite_incremental(db_path, agent_name, known_repos, None, None)?.records)
}

/// Row-level incremental **OpenClaw** SQLite parser: inspects only lightweight
/// `session_nodes`/`session_windows` metadata first and pulls heavy FTS/event blobs
/// ONLY for sessions whose timestamp or state stamp changed since the previous index pass
/// (turns 1.3 GB DB re-reads from 30-48s down to <5 ms).
pub fn parse_openclaw_sqlite_incremental(
    db_path: &Path,
    agent_name: &str,
    known_repos: &HashMap<String, String>,
    since_ts: Option<i64>,
    prev_row_stamps: Option<&HashMap<String, String>>,
) -> Result<IncrementalDbBatch> {
    if !db_path.is_file() || agent_name.to_ascii_lowercase().starts_with("wa_") {
        return Ok(IncrementalDbBatch::default());
    }

    struct NodeMeta {
        title: String,
        repo: String,
        archived: bool,
        working: bool,
        is_subagent: bool,
        parent_session_id: Option<String>,
        updated_at: i64,
    }
    let mut node_meta: HashMap<String, NodeMeta> = HashMap::new();
    let mut key_to_sid: HashMap<String, String> = HashMap::new();
    let mut blocked_whatsapp_sids: HashSet<String> = HashSet::new();
    let node_cols = sqlite_table_columns(db_path, "session_nodes");
    if !node_cols.is_empty() {
        let has = |c: &str| node_cols.iter().any(|x| x == c);
        let key_expr = if has("session_key") {
            "COALESCE(session_key, '')"
        } else {
            "''"
        };
        let chan_expr = if has("channel") {
            "COALESCE(channel, '')"
        } else {
            "''"
        };
        let parent_key_expr = if has("parent_session_key") {
            "COALESCE(parent_session_key, '')"
        } else {
            "''"
        };
        let spawned_expr = if has("spawned_by") {
            "COALESCE(spawned_by, '')"
        } else {
            "''"
        };
        let title_expr = match (has("display_name"), has("label")) {
            (true, true) => "COALESCE(display_name, label, '')",
            (true, false) => "COALESCE(display_name, '')",
            (false, true) => "COALESCE(label, '')",
            (false, false) => "''",
        };
        let proj_expr = if has("project_id") {
            "COALESCE(project_id, '')"
        } else {
            "''"
        };
        let status_expr = if has("status") {
            "COALESCE(status, '')"
        } else {
            "''"
        };
        let arch_expr = if has("archived_at") {
            "CASE WHEN archived_at IS NOT NULL THEN 1 ELSE 0 END"
        } else {
            "0"
        };
        let ts_expr = match (has("last_activity_at"), has("updated_at")) {
            (true, true) => "CAST(COALESCE(last_activity_at, updated_at, 0) AS INTEGER)",
            (false, true) => "CAST(COALESCE(updated_at, 0) AS INTEGER)",
            (true, false) => "CAST(COALESCE(last_activity_at, 0) AS INTEGER)",
            (false, false) => "0",
        };
        let sql_nodes = format!(
            "SELECT current_session_id AS session_id, {key_expr} AS session_key, {chan_expr} AS channel, {parent_key_expr} AS parent_session_key, {spawned_expr} AS spawned_by, {title_expr} AS title, {proj_expr} AS project_id, {status_expr} AS status, {arch_expr} AS is_archived, {ts_expr} AS updated_at FROM session_nodes WHERE current_session_id IS NOT NULL;"
        );
        if let Some(rows) = run_sqlite_json(db_path, &sql_nodes)? {
            for r in &rows {
                if let (Some(k), Some(sid)) = (
                    r.get("session_key").and_then(Value::as_str).map(str::trim),
                    r.get("session_id").and_then(Value::as_str).map(str::trim),
                ) {
                    if !k.is_empty() && !sid.is_empty() {
                        key_to_sid.insert(k.to_owned(), sid.to_owned());
                    }
                }
            }
            for r in rows {
                let Some(sid) = r.get("session_id").and_then(Value::as_str) else {
                    continue;
                };
                let skey = r
                    .get("session_key")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let chan = r
                    .get("channel")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if skey.contains(":whatsapp:") || chan.starts_with("whatsapp") {
                    blocked_whatsapp_sids.insert(sid.to_owned());
                    continue;
                }
                let proj = r.get("project_id").and_then(Value::as_str).unwrap_or("");
                let repo = if !proj.is_empty() {
                    infer_repo_from_path(proj, known_repos)
                } else {
                    "vault".to_owned()
                };
                let status = r
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let archived = r.get("is_archived").and_then(Value::as_i64).unwrap_or(0) != 0;
                let working = !archived
                    && matches!(
                        status.as_str(),
                        "running" | "working" | "active" | "in_progress" | "streaming"
                    );
                let pkey = r
                    .get("parent_session_key")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let spawned = r
                    .get("spawned_by")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let parent_session_id = pkey
                    .and_then(|pk| key_to_sid.get(pk).cloned())
                    .or_else(|| {
                        spawned
                            .map(|sp| key_to_sid.get(sp).cloned().unwrap_or_else(|| sp.to_owned()))
                    })
                    .or_else(|| pkey.map(str::to_owned))
                    .filter(|p| p != sid);
                let is_subagent = skey.contains(":subagent:") || parent_session_id.is_some();
                let raw_ts = r.get("updated_at").and_then(Value::as_i64).unwrap_or(0);
                let ts = if raw_ts > 10_000_000_000 {
                    raw_ts / 1000
                } else {
                    raw_ts
                };
                node_meta.insert(
                    sid.to_owned(),
                    NodeMeta {
                        title: r
                            .get("title")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        repo,
                        archived,
                        working,
                        is_subagent,
                        parent_session_id,
                        updated_at: ts,
                    },
                );
            }
        }
    }

    // Collect WhatsApp session IDs from `session_windows` BEFORE scanning FTS / transcript_events
    // so windows with `channel LIKE 'whatsapp%'` or `session_key LIKE '%:whatsapp:%'` are excluded
    // across ALL tables!
    let win_cols = sqlite_table_columns(db_path, "session_windows");
    if !win_cols.is_empty() {
        let has_w = |c: &str| win_cols.iter().any(|x| x == c);
        let w_key = if has_w("session_key") {
            "COALESCE(session_key, '')"
        } else {
            "''"
        };
        let w_chan = if has_w("channel") {
            "COALESCE(channel, '')"
        } else {
            "''"
        };
        let sql_wa_win = format!(
            "SELECT session_id FROM session_windows WHERE session_id IS NOT NULL AND (LOWER({w_chan}) LIKE 'whatsapp%' OR LOWER({w_key}) LIKE '%:whatsapp:%');"
        );
        if let Some(rows) = run_sqlite_json(db_path, &sql_wa_win)? {
            for r in rows {
                if let Some(sid) = r.get("session_id").and_then(Value::as_str) {
                    blocked_whatsapp_sids.insert(sid.to_owned());
                    node_meta.remove(sid);
                }
            }
        }
    }

    // Incremental row-level filter: build exact per-session stamp (`raw_ts|archived|working|win_ts`)
    // from lightweight `session_nodes`/`session_windows` metadata and pull heavy FTS/event blobs
    // ONLY for sessions whose stamp actually changed (turns 1.3 GB DB re-reads from 30-48s -> <5ms).
    let mut full_replace = true;
    let mut deleted_ids: Vec<String> = Vec::new();
    let mut target_sids: Option<Vec<String>> = None;
    let mut row_stamps: HashMap<String, String> = HashMap::new();
    let mut win_stamps: HashMap<String, (i64, bool)> = HashMap::new();
    if !win_cols.is_empty() {
        let has_w = |c: &str| win_cols.iter().any(|x| x == c);
        let ts_w = match (
            has_w("transcript_updated_at"),
            has_w("updated_at"),
            has_w("created_at"),
        ) {
            (true, true, _) => "CAST(COALESCE(transcript_updated_at, updated_at, 0) AS INTEGER)",
            (false, true, true) => "CAST(COALESCE(updated_at, created_at, 0) AS INTEGER)",
            (false, true, false) => "CAST(COALESCE(updated_at, 0) AS INTEGER)",
            _ => "0",
        };
        let st_w = if has_w("status") {
            "COALESCE(status, '')"
        } else {
            "''"
        };
        let sql_win_meta = format!(
            "SELECT session_id, {ts_w} AS ts, {st_w} AS status FROM session_windows WHERE session_id IS NOT NULL;"
        );
        if let Some(wrows) = run_sqlite_json(db_path, &sql_win_meta)? {
            for r in wrows {
                let Some(sid) = r.get("session_id").and_then(Value::as_str) else {
                    continue;
                };
                if blocked_whatsapp_sids.contains(sid) {
                    continue;
                }
                let raw_ts = r.get("ts").and_then(Value::as_i64).unwrap_or(0);
                let st = r
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let active = matches!(
                    st.as_str(),
                    "running" | "working" | "active" | "in_progress" | "streaming"
                );
                let entry = win_stamps.entry(sid.to_owned()).or_insert((0, false));
                entry.0 = entry.0.max(raw_ts);
                entry.1 |= active;
            }
        }
    }
    let all_meta_sids: HashSet<String> =
        node_meta.keys().chain(win_stamps.keys()).cloned().collect();
    for sid in &all_meta_sids {
        let rec_id = format!("openclaw-sqlite::{agent_name}::{sid}");
        let (n_ts, n_arch, n_wrk) = node_meta
            .get(sid)
            .map(|m| (m.updated_at, m.archived as u8, m.working as u8))
            .unwrap_or((0, 0, 0));
        let (w_ts, w_wrk) = win_stamps.get(sid).copied().unwrap_or((0, false));
        row_stamps.insert(
            rec_id,
            format!("{n_ts}|{n_arch}|{n_wrk}|{w_ts}|{}", w_wrk as u8),
        );
    }

    if let Some(prev) = prev_row_stamps {
        // Only engage fast incremental mode when the DB has node/window metadata tables
        // (test fixtures with ONLY `transcript_events` fall back safely).
        if !all_meta_sids.is_empty() || !node_cols.is_empty() || !win_cols.is_empty() {
            for pid in prev.keys() {
                if !row_stamps.contains_key(pid) {
                    deleted_ids.push(pid.clone());
                }
            }
            let prefix = format!("openclaw-sqlite::{agent_name}::");
            let mut changed: Vec<String> = Vec::new();
            for (rec_id, stamp) in &row_stamps {
                if prev.get(rec_id).map(String::as_str) != Some(stamp.as_str()) {
                    if let Some(sid) = rec_id.strip_prefix(&prefix) {
                        changed.push(sid.to_owned());
                    }
                }
            }
            if changed.is_empty() {
                return Ok(IncrementalDbBatch {
                    full_replace: false,
                    records: Vec::new(),
                    deleted_ids,
                    max_ts: since_ts.unwrap_or(0),
                    row_stamps,
                });
            }
            if changed.len() <= 200 {
                full_replace = false;
                target_sids = Some(changed);
            }
        }
    }

    struct Acc {
        title: String,
        repo: String,
        archived: bool,
        working: bool,
        is_subagent: bool,
        parent_session_id: Option<String>,
        latest_ts: i64,
        turns: Vec<String>,
        files: BTreeSet<String>,
        chars: usize,
    }
    let mut by_session: HashMap<String, Acc> = HashMap::new();
    let make_acc = |sid: &str, ts: i64, meta_map: &HashMap<String, NodeMeta>| -> Acc {
        if let Some(m) = meta_map.get(sid) {
            Acc {
                title: m.title.clone(),
                repo: m.repo.clone(),
                archived: m.archived,
                working: m.working,
                is_subagent: m.is_subagent,
                parent_session_id: m.parent_session_id.clone(),
                latest_ts: ts.max(m.updated_at),
                turns: Vec::new(),
                files: BTreeSet::new(),
                chars: 0,
            }
        } else {
            Acc {
                title: String::new(),
                repo: "vault".to_owned(),
                archived: false,
                working: false,
                is_subagent: false,
                parent_session_id: None,
                latest_ts: ts,
                turns: Vec::new(),
                files: BTreeSet::new(),
                chars: 0,
            }
        }
    };

    // Pass 1: plain FTS backing table (fast, unzstd-ed)
    if !sqlite_table_columns(db_path, "session_transcript_fts_content").is_empty() {
        let fts_filter = match &target_sids {
            Some(ids) => format!("AND c1 IN ({})", sql_in_list(ids)),
            None => String::new(),
        };
        let sql_fts = format!(
            r#"
SELECT
  c1 AS session_id,
  COALESCE(c3, '') AS role,
  CAST(COALESCE(c4, 0) AS INTEGER) AS ts,
  COALESCE(c0, '') AS msg_text
FROM session_transcript_fts_content
WHERE c1 IS NOT NULL AND c0 IS NOT NULL {fts_filter}
ORDER BY c1, c4;
"#
        );
        if let Some(rows) = run_sqlite_json(db_path, &sql_fts)? {
            for row in rows {
                let Some(sid) = row.get("session_id").and_then(Value::as_str) else {
                    continue;
                };
                if blocked_whatsapp_sids.contains(sid) {
                    continue;
                }
                let role = row.get("role").and_then(Value::as_str).unwrap_or("");
                let msg = row.get("msg_text").and_then(Value::as_str).unwrap_or("");
                let msg_is_subagent = msg.contains("[Subagent Context]");
                let clean = clean_turn_text(msg);
                if clean.is_empty() {
                    continue;
                }
                let raw_ts = row.get("ts").and_then(Value::as_i64).unwrap_or(0);
                let ts = if raw_ts > 10_000_000_000 {
                    raw_ts / 1000
                } else {
                    raw_ts
                };
                let acc = by_session
                    .entry(sid.to_owned())
                    .or_insert_with(|| make_acc(sid, ts, &node_meta));
                if msg_is_subagent {
                    acc.is_subagent = true;
                }
                acc.latest_ts = acc.latest_ts.max(ts);
                if acc.title.is_empty() && role == "user" {
                    acc.title = truncate_chars(&clean, 140);
                }
                collect_path_mentions(&clean, &mut acc.files);
                if acc.turns.len() < MAX_TURNS_PER_SESSION && acc.chars < MAX_DISTILLED_CHARS {
                    let tag = if role == "user" { "U" } else { "A" };
                    let clipped = truncate_chars(&clean, 500);
                    acc.chars += clipped.len();
                    acc.turns.push(format!("{tag}: {clipped}"));
                }
            }
        }
    }

    // Pass 2: `transcript_events` JSON messages for sessions that weren't in FTS
    let ev_cols = sqlite_table_columns(db_path, "transcript_events");
    if ev_cols.iter().any(|c| c == "event_json") && ev_cols.iter().any(|c| c == "message_role") {
        let ev_filter = match &target_sids {
            Some(ids) => format!("AND session_id IN ({})", sql_in_list(ids)),
            None => String::new(),
        };
        let sql_ev = format!(
            r#"
SELECT
  session_id,
  COALESCE(message_role, '') AS role,
  CAST(COALESCE(created_at, 0) AS INTEGER) AS ts,
  event_json
FROM transcript_events
WHERE event_json IS NOT NULL
  AND message_role IN ('user', 'assistant')
  {ev_filter}
ORDER BY session_id, seq;
"#
        );
        let already_have_fts: HashSet<String> = by_session.keys().cloned().collect();
        if let Some(rows) = run_sqlite_json(db_path, &sql_ev)? {
            for row in rows {
                let Some(sid) = row.get("session_id").and_then(Value::as_str) else {
                    continue;
                };
                if blocked_whatsapp_sids.contains(sid) || already_have_fts.contains(sid) {
                    continue;
                }
                let role = row.get("role").and_then(Value::as_str).unwrap_or("");
                let raw_json = row.get("event_json").and_then(Value::as_str).unwrap_or("");
                let Ok(ev_val) = serde_json::from_str::<Value>(raw_json) else {
                    continue;
                };
                let msg_val = ev_val.get("message").unwrap_or(&ev_val);
                let (text, touched) = extract_anthropic_message_content(msg_val);
                let msg_is_subagent = text.contains("[Subagent Context]");
                let clean = clean_turn_text(&text);
                if clean.is_empty() {
                    continue;
                }
                let raw_ts = row.get("ts").and_then(Value::as_i64).unwrap_or(0);
                let ts = if raw_ts > 10_000_000_000 {
                    raw_ts / 1000
                } else {
                    raw_ts
                };
                let acc = by_session
                    .entry(sid.to_owned())
                    .or_insert_with(|| make_acc(sid, ts, &node_meta));
                if msg_is_subagent {
                    acc.is_subagent = true;
                }
                acc.latest_ts = acc.latest_ts.max(ts);
                for f in touched {
                    acc.files.insert(f);
                }
                if acc.title.is_empty() && role == "user" {
                    acc.title = truncate_chars(&clean, 140);
                }
                collect_path_mentions(&clean, &mut acc.files);
                if acc.turns.len() < MAX_TURNS_PER_SESSION && acc.chars < MAX_DISTILLED_CHARS {
                    let tag = if role == "user" { "U" } else { "A" };
                    let clipped = truncate_chars(&clean, 500);
                    acc.chars += clipped.len();
                    acc.turns.push(format!("{tag}: {clipped}"));
                }
            }
        }
    }

    // Pass 3: `session_windows` preview fallback for sessions whose events were zstd-compressed/archived
    if win_cols.iter().any(|c| c == "row_transcript_json") {
        let has_w = |c: &str| win_cols.iter().any(|x| x == c);
        let w_key = if has_w("session_key") {
            "COALESCE(session_key, '')"
        } else {
            "''"
        };
        let w_chan = if has_w("channel") {
            "COALESCE(channel, '')"
        } else {
            "''"
        };
        let win_filter = match &target_sids {
            Some(ids) => format!("AND session_id IN ({})", sql_in_list(ids)),
            None => String::new(),
        };
        let sql_win = format!(
            r#"
SELECT
  session_id,
  {w_key} AS session_key,
  {w_chan} AS channel,
  COALESCE(display_name, session_key, '') AS title,
  COALESCE(status, '') AS status,
  CAST(COALESCE(updated_at, created_at, 0) AS INTEGER) AS ts,
  COALESCE(row_transcript_json, '') AS preview_json
FROM session_windows
WHERE session_id IS NOT NULL {win_filter};
"#
        );
        if let Some(rows) = run_sqlite_json(db_path, &sql_win)? {
            for row in rows {
                let Some(sid) = row.get("session_id").and_then(Value::as_str) else {
                    continue;
                };
                let skey = row
                    .get("session_key")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let chan = row
                    .get("channel")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if blocked_whatsapp_sids.contains(sid)
                    || skey.contains(":whatsapp:")
                    || chan.starts_with("whatsapp")
                    || by_session.contains_key(sid)
                {
                    continue;
                }
                let raw_prev = row
                    .get("preview_json")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let preview = serde_json::from_str::<Value>(raw_prev)
                    .ok()
                    .and_then(|v| {
                        v.get("lastMessagePreview")
                            .and_then(Value::as_str)
                            .or_else(|| {
                                v.get("lastAssistantMessage")
                                    .and_then(|m| m.get("text"))
                                    .and_then(Value::as_str)
                            })
                            .map(str::to_owned)
                    })
                    .unwrap_or_default();
                let clean = clean_turn_text(&preview);
                let title_raw = row.get("title").and_then(Value::as_str).unwrap_or("");
                if clean.is_empty() && title_raw.trim().is_empty() {
                    continue;
                }
                let raw_ts = row.get("ts").and_then(Value::as_i64).unwrap_or(0);
                let ts = if raw_ts > 10_000_000_000 {
                    raw_ts / 1000
                } else {
                    raw_ts
                };
                let mut acc = make_acc(sid, ts, &node_meta);
                if skey.contains(":subagent:") {
                    acc.is_subagent = true;
                }
                if acc.title.is_empty() {
                    acc.title = title_raw.to_owned();
                }
                let status = row
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !acc.archived
                    && matches!(
                        status.as_str(),
                        "running" | "working" | "active" | "in_progress" | "streaming"
                    )
                {
                    acc.working = true;
                }
                let turn_text = if clean.is_empty() {
                    title_raw.to_owned()
                } else {
                    clean
                };
                acc.turns
                    .push(format!("A: {}", truncate_chars(&turn_text, 400)));
                by_session.insert(sid.to_owned(), acc);
            }
        }
    }

    let mut out = Vec::with_capacity(by_session.len());
    for (sid, acc) in by_session {
        if acc.turns.is_empty() || blocked_whatsapp_sids.contains(&sid) {
            continue;
        }
        let title_clean = clean_turn_text(&acc.title);
        let title = if title_clean.is_empty() {
            format!("OpenClaw {agent_name} session {sid}")
        } else {
            title_clean
        };
        let mut rec = finalize_record(
            format!("openclaw-sqlite::{agent_name}::{sid}"),
            sid.clone(),
            format!("openclaw/{agent_name}"),
            acc.repo,
            truncate_chars(&title, 140),
            acc.turns,
            format!("{}#session:{sid}", db_path.display()),
            None,
            None,
            acc.files.into_iter().take(30).collect(),
            acc.latest_ts,
        );
        rec.archived = acc.archived;
        rec.working = acc.working;
        rec.is_subagent = acc.is_subagent || acc.parent_session_id.is_some();
        rec.parent_session_id = acc.parent_session_id;
        out.push(rec);
    }
    let max_ts = out
        .iter()
        .map(|r| r.timestamp)
        .max()
        .unwrap_or(0)
        .max(since_ts.unwrap_or(0));
    Ok(IncrementalDbBatch {
        full_replace,
        records: out,
        deleted_ids,
        max_ts,
        row_stamps,
    })
}

/// Parse **Aginus** native bot sessions read-only from `<bot>/sessions.sqlite`.
pub fn parse_aginus_sqlite(db_path: &Path) -> Result<Vec<SessionRecord>> {
    Ok(parse_aginus_sqlite_incremental(db_path, None, None)?.records)
}

/// Row-level incremental **Aginus** SQLite parser.
pub fn parse_aginus_sqlite_incremental(
    db_path: &Path,
    since_ts: Option<i64>,
    prev_row_stamps: Option<&HashMap<String, String>>,
) -> Result<IncrementalDbBatch> {
    if !db_path.is_file() {
        return Ok(IncrementalDbBatch::default());
    }
    let cols = sqlite_table_columns(db_path, "sessions");
    if cols.is_empty() {
        return Ok(IncrementalDbBatch::default());
    }
    let status_expr = if cols.iter().any(|c| c == "status") {
        "COALESCE(s.status, '')"
    } else {
        "''"
    };
    let mut full_replace = true;
    let mut deleted_ids: Vec<String> = Vec::new();
    let mut target_sids: Option<Vec<String>> = None;
    let mut row_stamps: HashMap<String, String> = HashMap::new();

    let meta_sql = format!(
        "SELECT s.id AS session_id, COALESCE(s.bot_id, 'aginus') AS bot_id, {status_expr} AS status, CAST(COALESCE(s.updated_at, s.created_at, 0) AS INTEGER) AS updated_at FROM sessions s;"
    );
    if let Some(mrows) = run_sqlite_json(db_path, &meta_sql)? {
        let mut changed: Vec<String> = Vec::new();
        for r in mrows {
            let Some(sid) = r.get("session_id").and_then(Value::as_str) else {
                continue;
            };
            let bot = r.get("bot_id").and_then(Value::as_str).unwrap_or("aginus");
            let rec_id = format!("aginus::{bot}::{sid}");
            let raw_ts = r.get("updated_at").and_then(Value::as_i64).unwrap_or(0);
            let st = r.get("status").and_then(Value::as_str).unwrap_or("");
            let stamp = format!("{raw_ts}|{st}");
            if let Some(prev) = prev_row_stamps {
                if prev.get(&rec_id).map(String::as_str) != Some(stamp.as_str()) {
                    changed.push(sid.to_owned());
                }
            }
            row_stamps.insert(rec_id, stamp);
        }
        if let Some(prev) = prev_row_stamps {
            for pid in prev.keys() {
                if !row_stamps.contains_key(pid) {
                    deleted_ids.push(pid.clone());
                }
            }
            if changed.is_empty() {
                return Ok(IncrementalDbBatch {
                    full_replace: false,
                    records: Vec::new(),
                    deleted_ids,
                    max_ts: since_ts.unwrap_or(0),
                    row_stamps,
                });
            }
            if changed.len() <= 200 {
                full_replace = false;
                target_sids = Some(changed);
            }
        }
    }

    let sid_filter = match &target_sids {
        Some(ids) => format!("WHERE s.id IN ({})", sql_in_list(ids)),
        None => String::new(),
    };
    let sql = format!(
        r#"
SELECT
  s.id AS session_id,
  COALESCE(s.bot_id, 'aginus') AS bot_id,
  COALESCE(s.title, '') AS title,
  COALESCE(s.summary, '') AS summary,
  {status_expr} AS status,
  CAST(COALESCE(s.updated_at, s.created_at, 0) AS INTEGER) AS updated_at,
  COALESCE(m.role, '') AS role,
  COALESCE(m.content, '') AS msg_text
FROM sessions s
LEFT JOIN messages m ON m.session_id = s.id
{sid_filter}
ORDER BY s.id, m.created_at;
"#
    );
    let Some(rows) = run_sqlite_json(db_path, &sql)? else {
        return Ok(IncrementalDbBatch {
            full_replace,
            records: Vec::new(),
            deleted_ids,
            max_ts: since_ts.unwrap_or(0),
            row_stamps,
        });
    };

    struct Acc {
        bot_id: String,
        title: String,
        summary: String,
        archived: bool,
        working: bool,
        updated_at: i64,
        turns: Vec<String>,
        files: BTreeSet<String>,
        chars: usize,
    }
    let mut by_session: HashMap<String, Acc> = HashMap::new();

    for row in rows {
        let Some(sid) = row.get("session_id").and_then(Value::as_str) else {
            continue;
        };
        let acc = by_session.entry(sid.to_owned()).or_insert_with(|| {
            let status = row
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let archived = matches!(status.as_str(), "archived" | "deleted" | "closed");
            let working = !archived
                && matches!(
                    status.as_str(),
                    "running" | "working" | "streaming" | "in_progress"
                );
            Acc {
                bot_id: row
                    .get("bot_id")
                    .and_then(Value::as_str)
                    .unwrap_or("aginus")
                    .to_owned(),
                title: row
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or(sid)
                    .to_owned(),
                summary: row
                    .get("summary")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                archived,
                working,
                updated_at: row.get("updated_at").and_then(Value::as_i64).unwrap_or(0),
                turns: Vec::new(),
                files: BTreeSet::new(),
                chars: 0,
            }
        });
        let role = row.get("role").and_then(Value::as_str).unwrap_or("");
        let msg = row.get("msg_text").and_then(Value::as_str).unwrap_or("");
        let clean = clean_turn_text(msg);
        if !clean.is_empty()
            && acc.turns.len() < MAX_TURNS_PER_SESSION
            && acc.chars < MAX_DISTILLED_CHARS
        {
            collect_path_mentions(&clean, &mut acc.files);
            let tag = if role == "user" { "U" } else { "A" };
            let clipped = truncate_chars(&clean, 500);
            acc.chars += clipped.len();
            acc.turns.push(format!("{tag}: {clipped}"));
        }
    }

    let mut out = Vec::with_capacity(by_session.len());
    for (sid, mut acc) in by_session {
        if !acc.summary.trim().is_empty() {
            acc.turns
                .insert(0, format!("Summary: {}", acc.summary.trim()));
        }
        if acc.turns.is_empty() {
            continue;
        }
        // Normalize timestamps (Aginus may store Unix seconds or Unix milliseconds)
        let ts = if acc.updated_at > 10_000_000_000 {
            acc.updated_at / 1000
        } else {
            acc.updated_at
        };
        let mut rec = finalize_record(
            format!("aginus::{}::{sid}", acc.bot_id),
            sid.clone(),
            format!("aginus/{}", acc.bot_id),
            "aginus".to_owned(),
            truncate_chars(&acc.title, 140),
            acc.turns,
            format!("{}#session:{sid}", db_path.display()),
            None,
            None,
            acc.files.into_iter().take(30).collect(),
            ts,
        );
        rec.archived = acc.archived;
        rec.working = acc.working;
        out.push(rec);
    }
    let max_ts = out
        .iter()
        .map(|r| r.timestamp)
        .max()
        .unwrap_or(0)
        .max(since_ts.unwrap_or(0));
    Ok(IncrementalDbBatch {
        full_replace,
        records: out,
        deleted_ids,
        max_ts,
        row_stamps,
    })
}

fn sqlite_table_columns(db_path: &Path, table: &str) -> Vec<String> {
    let sql = format!("PRAGMA table_info({table});");
    run_sqlite_json(db_path, &sql)
        .ok()
        .flatten()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|v| v.get("name").and_then(Value::as_str).map(str::to_owned))
        .collect()
}

/// Rows of a read-only query, as JSON objects. `None` when nothing matches or when the database
/// cannot be read, which is common: it belongs to another program and may have another schema.
fn run_sqlite_json(db_path: &Path, sql: &str) -> Result<Option<Vec<Value>>> {
    let rows = query_sqlite(db_path, sql).unwrap_or_default();
    Ok((!rows.is_empty()).then_some(rows))
}

fn query_sqlite(db_path: &Path, sql: &str) -> rusqlite::Result<Vec<Value>> {
    let db = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    db.busy_timeout(SQLITE_BUSY_TIMEOUT)?;
    let mut statement = db.prepare(sql)?;
    let columns: Vec<String> = statement.column_names().map(str::to_owned).collect();
    let mut rows = statement.query([])?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let mut record = serde_json::Map::with_capacity(columns.len());
        for (at, column) in columns.iter().enumerate() {
            let value = match row.get_ref(at)? {
                ValueRef::Null => Value::Null,
                ValueRef::Integer(number) => Value::from(number),
                ValueRef::Real(number) => Value::from(number),
                ValueRef::Text(bytes) | ValueRef::Blob(bytes) => {
                    Value::from(String::from_utf8_lossy(bytes))
                }
            };
            record.insert(column.clone(), value);
        }
        out.push(Value::Object(record));
    }
    Ok(out)
}

fn extract_anthropic_message_content(msg: &Value) -> (String, Vec<String>) {
    let mut text = String::new();
    let mut files = Vec::new();
    match msg.get("content") {
        Some(Value::String(s)) => text.push_str(s),
        Some(Value::Array(blocks)) => {
            for b in blocks {
                let kind = b.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "text" => {
                        if let Some(t) = b.get("text").and_then(Value::as_str) {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(t);
                        }
                    }
                    "tool_use" => {
                        if let Some(inp) = b.get("input") {
                            for key in ["file_path", "path", "Path", "target_file"] {
                                if let Some(fp) = inp.get(key).and_then(Value::as_str) {
                                    if !fp.is_empty() && fp.len() <= 200 {
                                        files.push(fp.to_owned());
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    (text, files)
}

/// Extract the Codex conversation UUID from a rollout filename like
/// `rollout-2026-12-24T22-22-50-01a2aacb-288a-7c93-847b-31f947db2b77.jsonl[.zst]`
/// so `session_id` works directly with `codex resume <id>`.
fn extract_codex_conversation_id_from_filename(path: &Path) -> Option<String> {
    let fname = path.file_name()?.to_str()?;
    let stem = fname
        .strip_suffix(".zst")
        .unwrap_or(fname)
        .strip_suffix(".jsonl")
        .unwrap_or(fname);
    if stem.len() >= 36 {
        let tail = &stem[stem.len() - 36..];
        let parts: Vec<&str> = tail.split('-').collect();
        if parts.len() == 5
            && parts[0].len() == 8
            && parts[1].len() == 4
            && parts[2].len() == 4
            && parts[3].len() == 4
            && parts[4].len() == 12
            && parts
                .iter()
                .all(|p| p.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Some(tail.to_owned());
        }
    }
    None
}

fn strip_xml_section(input: &str, open_tag: &str, close_tag: &str) -> String {
    let mut cur = input.to_owned();
    while let Some(start) = cur.find(open_tag) {
        if let Some(rel_end) = cur[start..].find(close_tag) {
            let end = start + rel_end + close_tag.len();
            cur.replace_range(start..end, " ");
        } else {
            cur.truncate(start);
            break;
        }
    }
    cur
}

/// Strip opening or closing XML-like wrapper tags with optional attributes
/// (e.g. `<pasted_content id="b637">` and `</pasted_content id="b637">`),
/// preserving the user text inside.
fn strip_tag_with_attrs(input: &str, tag_prefix: &str) -> String {
    let mut cur = input.to_owned();
    let mut search_from = 0usize;
    while search_from < cur.len() {
        let Some(rel_start) = cur[search_from..].find(tag_prefix) else {
            break;
        };
        let start = search_from + rel_start;
        let after_prefix = start + tag_prefix.len();
        let valid_boundary = cur[after_prefix..]
            .chars()
            .next()
            .is_some_and(|c| c == '>' || c.is_ascii_whitespace() || c == '/');
        if !valid_boundary {
            search_from = after_prefix;
            continue;
        }
        if let Some(rel_end) = cur[after_prefix..].find('>') {
            let end = after_prefix + rel_end + 1;
            cur.replace_range(start..end, " ");
            search_from = start + 1;
        } else {
            break;
        }
    }
    cur
}

fn clean_turn_text(raw: &str) -> String {
    // 1) If wrapped in `<user_request>...</user_request>`, prefer the inner user request.
    let mut text = if let Some(idx) = raw.find("<user_request>") {
        let after = &raw[idx + "<user_request>".len()..];
        after
            .split("</user_request>")
            .next()
            .unwrap_or(after)
            .to_owned()
    } else {
        raw.to_owned()
    };

    // 1b) Unwrap Claude `<pasted_content id="...">...</pasted_content ...>` wrapper tags,
    // preserving the real user prompt inside (Item 6a).
    if text.contains("<pasted_content") {
        text = strip_tag_with_attrs(&text, "<pasted_content");
    }
    if text.contains("</pasted_content") {
        text = strip_tag_with_attrs(&text, "</pasted_content");
    }

    // 2) Handle Claude slash-command XML wrappers (`<command-name>/goal</command-name> ... <command-args>...</command-args>`).
    if text.contains("<command-name>") || text.contains("<command-message>") {
        if let Some(args_start) = text.find("<command-args>") {
            let after = &text[args_start + "<command-args>".len()..];
            let args = after
                .split("</command-args>")
                .next()
                .unwrap_or(after)
                .trim();
            if args.is_empty() {
                // Bare slash commands like `/clear` or `/compact` carry no user request text!
                return String::new();
            }
            text = args.to_owned();
        } else {
            text = strip_xml_section(&text, "<command-name>", "</command-name>");
            text = strip_xml_section(&text, "<command-message>", "</command-message>");
            if text.trim().is_empty() {
                return String::new();
            }
        }
    }

    // 3) Strip system/harness/IDE instruction blocks completely.
    for (open, close) in [
        ("<t3_code_instructions>", "</t3_code_instructions>"),
        ("<runtime_info>", "</runtime_info>"),
        ("<assistant_citations>", "</assistant_citations>"),
        ("<system-reminder>", "</system-reminder>"),
        ("<local-command-caveat>", "</local-command-caveat>"),
        ("<local-command-stdout>", "</local-command-stdout>"),
        ("<local-command-stderr>", "</local-command-stderr>"),
        ("<INSTRUCTIONS>", "</INSTRUCTIONS>"),
        ("<user_instructions>", "</user_instructions>"),
        ("<environment_context>", "</environment_context>"),
        ("<recommended_plugins>", "</recommended_plugins>"),
        ("<permissions instructions>", "</permissions instructions>"),
        ("<collaboration_mode>", "</collaboration_mode>"),
        ("<CONTEXT_SUMMARY>", "</CONTEXT_SUMMARY>"),
        ("<user_action>", "</user_action>"),
    ] {
        if text.contains(open) {
            text = strip_xml_section(&text, open, close);
        }
    }

    // 4) Unwrap Codex IDE setup wrapper (`# Context from my IDE setup: ... ## My request for Codex:\n<real prompt>`)
    let mut trimmed_slice = text.trim();
    if trimmed_slice
        .to_ascii_lowercase()
        .starts_with("# context from my ide setup")
    {
        let lower = trimmed_slice.to_ascii_lowercase();
        let extracted = [
            "## my request for codex:",
            "## my request for codex",
            "## my request:",
            "## request:",
        ]
        .iter()
        .find_map(|marker| {
            lower
                .find(marker)
                .map(|idx| trimmed_slice[idx + marker.len()..].trim())
        });
        match extracted {
            Some(req) if !req.is_empty() => trimmed_slice = req,
            _ => return String::new(),
        }
    }

    // 5) Unwrap AGINUS complementary-guidance wrapper (`Original request\n<real prompt>\n\nAGINUS · Complementary guidance...`)
    if let Some(rest) = trimmed_slice
        .strip_prefix("Original request:\r\n")
        .or_else(|| trimmed_slice.strip_prefix("Original request:\n"))
        .or_else(|| trimmed_slice.strip_prefix("Original request\r\n"))
        .or_else(|| trimmed_slice.strip_prefix("Original request\n"))
        .or_else(|| trimmed_slice.strip_prefix("## Original request\r\n"))
        .or_else(|| trimmed_slice.strip_prefix("## Original request\n"))
    {
        trimmed_slice = rest.trim();
    }
    if let Some(guide_idx) = trimmed_slice
        .find("\nAGINUS · Complementary guidance")
        .or_else(|| trimmed_slice.find("\nAGINUS · "))
    {
        trimmed_slice = trimmed_slice[..guide_idx].trim();
    }

    let trimmed = trimmed_slice;
    let trimmed_lower = trimmed.to_ascii_lowercase();
    if trimmed.is_empty()
        || trimmed.starts_with("# AGENTS.md instructions")
        || trimmed.starts_with("<local-command-")
        || trimmed.starts_with("<system-reminder>")
        || trimmed.starts_with("<t3_code_instructions>")
        || trimmed.starts_with("<user_action>")
        || trimmed_lower.starts_with(
            "caveat: the messages below were generated by the user while running local",
        )
    {
        return String::new();
    }
    // Mask credentials BEFORE collapsing newlines so multi-line Markdown tables in sessions
    // keep their row/column structure during redaction (Item 1a).
    let (masked, _) = redact_secrets(trimmed);
    masked.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn collect_path_mentions(text: &str, out: &mut BTreeSet<String>) {
    for token in text
        .split(|c: char| c.is_whitespace() || matches!(c, '`' | '\'' | '"' | '(' | ')' | ',' | ';'))
    {
        if out.len() >= 40 {
            break;
        }
        if token.contains('/')
            && token.len() >= 5
            && token.len() <= 140
            && !token.starts_with("http")
            && [
                ".rs", ".ts", ".tsx", ".js", ".py", ".swift", ".md", ".toml", ".json", ".sql",
                ".sh",
            ]
            .iter()
            .any(|ext| token.ends_with(ext))
        {
            out.insert(token.trim_start_matches("./").to_owned());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_record(
    id: String,
    session_id: String,
    agent: String,
    repo: String,
    raw_title: String,
    turns: Vec<String>,
    source_path: String,
    checkpoint_id: Option<String>,
    branch: Option<String>,
    files_touched: Vec<String>,
    timestamp: i64,
) -> SessionRecord {
    let turn_count = turns.len();
    let joined = turns.join("\n");
    let (clean_title, r1) = redact_secrets(&raw_title);
    let (clean_body, r2) = redact_secrets(&truncate_chars(&joined, MAX_DISTILLED_CHARS));
    let was_redacted = r1
        || r2
        || clean_title.contains("[REDACTED_SECRET]")
        || clean_body.contains("[REDACTED_SECRET]");
    // Use ` · ` (not ` | `) to join lines in `summary` so Markdown tables inside one turn
    // never bleed into adjacent turns during downstream display or secondary redaction.
    let summary = truncate_chars(&clean_body.replace('\n', " · "), 320);
    let dt = DateTime::<Utc>::from_timestamp(timestamp, 0).unwrap_or_else(Utc::now);
    let timestamp_iso = dt.to_rfc3339_opts(SecondsFormat::Secs, true);

    SessionRecord {
        id,
        session_id,
        agent,
        repo,
        title: truncate_chars(&clean_title, 160),
        summary,
        transcript: clean_body,
        source_path,
        checkpoint_id,
        branch,
        files_touched,
        timestamp,
        timestamp_iso,
        turn_count,
        redacted: was_redacted,
        archived: false,
        working: false,
        is_subagent: false,
        parent_session_id: None,
    }
}

fn meta_unix_secs(meta: &fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_owned()
    } else {
        let mut s: String = text.chars().take(max.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn sqlite_rows_keep_their_types_and_unreadable_databases_yield_nothing() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("state.db");
        Connection::open(&path)?.execute_batch(
            "CREATE TABLE t (n INTEGER, r REAL, s TEXT, b BLOB, x TEXT);
             INSERT INTO t VALUES (7, 1.5, 'sessão \"um\"', X'6F6B', NULL);",
        )?;
        let rows = run_sqlite_json(&path, "SELECT n, r, s, b, x FROM t;")?;
        assert_eq!(
            rows,
            Some(vec![serde_json::json!({
                "n": 7, "r": 1.5, "s": "sessão \"um\"", "b": "ok", "x": null
            })])
        );
        assert_eq!(sqlite_table_columns(&path, "t"), ["n", "r", "s", "b", "x"]);
        assert_eq!(
            run_sqlite_json(&path, "SELECT n FROM t WHERE n = 8;")?,
            None
        );
        assert_eq!(run_sqlite_json(&path, "SELECT missing FROM t;")?, None);
        assert_eq!(run_sqlite_json(&path, "DELETE FROM t;")?, None);
        assert!(run_sqlite_json(&path, "SELECT n FROM t;")?.is_some());

        let absent = dir.path().join("absent.db");
        assert_eq!(run_sqlite_json(&absent, "SELECT 1;")?, None);
        assert!(!absent.exists());
        Ok(())
    }

    #[test]
    fn parses_claude_and_codex_sessions_with_secret_redaction() -> Result<()> {
        let dir = tempdir()?;
        let claude_dir = dir.path().join("-Users-dev-projects-memento");
        fs::create_dir_all(&claude_dir)?;
        let claude_file = claude_dir.join("sess-123.jsonl");
        fs::write(
            &claude_file,
            concat!(
                r#"{"type":"user","cwd":"/tmp/memento","gitBranch":"main","timestamp":"2026-12-23T10:00:00Z","message":{"role":"user","content":"Fix Tantivy ranking bug with key sk-ant-secret1234567890abcdef"}}"#,
                "\n",
                r#"{"type":"assistant","timestamp":"2026-12-23T10:01:00Z","message":{"role":"assistant","content":[{"type":"text","text":"Updated libmemento/src/vault_search/mod.rs"},{"type":"tool_use","name":"edit_file","input":{"file_path":"libmemento/src/vault_search/mod.rs"}}]}}"#,
                "\n",
            ),
        )?;

        let mut known = HashMap::new();
        known.insert("memento".to_owned(), "memento".to_owned());

        let rec = parse_claude_jsonl(&claude_file, &known)?.expect("claude session parsed");
        assert_eq!(rec.repo, "memento");
        assert_eq!(rec.agent, "claude");
        assert_eq!(rec.branch.as_deref(), Some("main"));
        assert!(rec.redacted);
        assert!(!rec.transcript.contains("sk-ant-secret"));
        assert!(rec
            .files_touched
            .iter()
            .any(|f| f == "libmemento/src/vault_search/mod.rs"));

        let codex_file = dir.path().join("rollout-2026.jsonl");
        fs::write(
            &codex_file,
            concat!(
                r#"{"type":"session_meta","payload":{"id":"cdx-1","cwd":"/tmp/aginus","git":{"branch":"feat/vault"}}}"#,
                "\n",
                r#"{"type":"event_msg","payload":{"type":"user_message","message":"Inspect MementoBridge in crates/aginus-runtime/src/memento.rs"}}"#,
                "\n",
                r#"{"type":"event_msg","payload":{"type":"agent_message","message":"Verified vault graph parity."}}"#,
                "\n",
            ),
        )?;
        known.insert("aginus".to_owned(), "aginus".to_owned());
        let crecord = parse_codex_jsonl(&codex_file, &known)?.expect("codex session parsed");
        assert_eq!(crecord.session_id, "cdx-1");
        assert_eq!(crecord.repo, "aginus");
        assert_eq!(crecord.branch.as_deref(), Some("feat/vault"));
        assert!(crecord.transcript.contains("MementoBridge"));
        Ok(())
    }
}
