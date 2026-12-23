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

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::UNIX_EPOCH;

use anyhow::Result;
use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ops_memory::redact_secrets;

const MAX_DISTILLED_CHARS: usize = 12_000;
const MAX_LINE_BYTES: usize = 256 * 1024;
const MAX_TURNS_PER_SESSION: usize = 60;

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
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{mtime}:{}", meta.len())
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
    let mut first_user = String::new();
    let mut turns: Vec<String> = Vec::new();
    let mut files_touched: BTreeSet<String> = BTreeSet::new();
    let mut latest_ts = meta_unix_secs(&meta);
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
                latest_ts = latest_ts.max(dt.timestamp());
            }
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
    Ok(Some(finalize_record(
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
        latest_ts,
    )))
}

/// Parse an OpenAI Codex `.jsonl` session file by streaming line-by-line.
pub fn parse_codex_jsonl(
    path: &Path,
    known_repos: &HashMap<String, String>,
) -> Result<Option<SessionRecord>> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    let reader = BufReader::with_capacity(64 * 1024, file);

    let mut session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("codex-session")
        .to_owned();
    let mut repo = "global".to_owned();
    let mut branch: Option<String> = None;
    let mut first_user = String::new();
    let mut turns: Vec<String> = Vec::new();
    let mut files_touched: BTreeSet<String> = BTreeSet::new();
    let mut latest_ts = meta_unix_secs(&meta);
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
        if let Some(id) = val.get("id").and_then(Value::as_str) {
            if line_idx == 0 && !id.is_empty() {
                session_id = id.to_owned();
            }
        }
        if let Some(ts_str) = val.get("timestamp").and_then(Value::as_str) {
            if let Ok(dt) = DateTime::parse_from_rfc3339(ts_str) {
                latest_ts = latest_ts.max(dt.timestamp());
            }
        }
        // Codex v2 `session_meta` payload
        if let Some(payload) = val.get("payload") {
            if let Some(id) = payload.get("id").and_then(Value::as_str) {
                if !id.is_empty() {
                    session_id = id.to_owned();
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
    Ok(Some(finalize_record(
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
        latest_ts,
    )))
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
    let mut latest_ts = meta_unix_secs(&meta);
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
                latest_ts = latest_ts.max(dt.timestamp());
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
    Ok(Some(finalize_record(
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
        latest_ts,
    )))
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

    Ok(Some(finalize_record(
        format!("openclaw::{agent_name}::{session_id}"),
        session_id,
        format!("openclaw/{agent_name}"),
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

/// Parse **T3 Code** threads & messages read-only from `~/.t3/userdata/statev2.sqlite`.
pub fn parse_t3_sqlite(
    db_path: &Path,
    known_repos: &HashMap<String, String>,
) -> Result<Vec<SessionRecord>> {
    if !db_path.is_file() {
        return Ok(Vec::new());
    }
    let sql = r#"
SELECT
  t.thread_id,
  COALESCE(t.title, '') AS title,
  COALESCE(t.default_provider, 't3') AS provider,
  COALESCE(t.updated_at, t.created_at, '') AS updated_at,
  COALESCE(p.title, '') AS project_title,
  COALESCE(p.workspace_root, '') AS workspace_root,
  m.role,
  COALESCE(m.search_text, json_extract(m.payload_json, '$.text'), '') AS msg_text
FROM orchestration_v2_projection_threads t
LEFT JOIN projection_projects p ON p.project_id = t.project_id
JOIN orchestration_v2_projection_messages m ON m.thread_id = t.thread_id
WHERE t.deleted_at IS NULL
  AND m.streaming = 0
  AND m.role IN ('user', 'assistant')
ORDER BY t.thread_id, m.created_at;
"#;
    let Some(rows) = run_sqlite_json(db_path, sql)? else {
        return Ok(Vec::new());
    };

    struct Acc {
        title: String,
        provider: String,
        repo: String,
        updated_at: i64,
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
        let title = if acc.title.trim().is_empty() {
            acc.turns[0].clone()
        } else {
            acc.title
        };
        out.push(finalize_record(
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
        ));
    }
    Ok(out)
}

/// Parse **Hermes** native SQLite sessions read-only from `~/.hermes/state.db`.
pub fn parse_hermes_sqlite(
    db_path: &Path,
    known_repos: &HashMap<String, String>,
) -> Result<Vec<SessionRecord>> {
    if !db_path.is_file() {
        return Ok(Vec::new());
    }
    let sql = r#"
SELECT
  s.id AS session_id,
  COALESCE(s.source, 'hermes') AS src,
  COALESCE(s.title, s.display_name, '') AS title,
  COALESCE(s.git_repo_root, s.cwd, '') AS repo_path,
  COALESCE(s.git_branch, '') AS branch,
  CAST(COALESCE(s.last_activity_at, s.started_at, 0) AS INTEGER) AS updated_at,
  COALESCE(m.role, '') AS role,
  COALESCE(m.content, '') AS msg_text
FROM sessions s
JOIN messages m ON m.session_id = s.id
WHERE m.role IN ('user', 'assistant')
ORDER BY s.id, m.id;
"#;
    let Some(rows) = run_sqlite_json(db_path, sql)? else {
        return Ok(Vec::new());
    };

    struct Acc {
        src: String,
        title: String,
        repo: String,
        branch: Option<String>,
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
            Acc {
                src: row
                    .get("src")
                    .and_then(Value::as_str)
                    .unwrap_or("local")
                    .to_owned(),
                title: row
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                repo,
                branch: b,
                updated_at: ts,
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

    let mut out = Vec::with_capacity(by_session.len());
    for (sid, acc) in by_session {
        if acc.turns.is_empty() {
            continue;
        }
        let title = if acc.title.trim().is_empty() {
            format!("Hermes session {sid}")
        } else {
            acc.title
        };
        out.push(finalize_record(
            format!("hermes::{sid}"),
            sid.clone(),
            format!("hermes/{}", acc.src),
            acc.repo,
            truncate_chars(&title, 140),
            acc.turns,
            format!("{}#session:{sid}", db_path.display()),
            None,
            acc.branch,
            acc.files.into_iter().take(40).collect(),
            acc.updated_at,
        ));
    }
    Ok(out)
}

/// Parse **OpenClaw** native SQLite agent sessions (`~/.openclaw/agents/<agent>/agent/openclaw-agent.sqlite`).
/// Reads the plain `session_transcript_fts_content` backing table directly (works even when system `sqlite3`
/// lacks the `fts5` loadable module) and joins `session_nodes` for labels/display names.
pub fn parse_openclaw_sqlite(
    db_path: &Path,
    agent_name: &str,
    known_repos: &HashMap<String, String>,
) -> Result<Vec<SessionRecord>> {
    if !db_path.is_file() {
        return Ok(Vec::new());
    }
    let sql = r#"
SELECT
  f.c1 AS session_id,
  COALESCE(f.c3, '') AS role,
  CAST(COALESCE(f.c4, 0) AS INTEGER) AS ts,
  COALESCE(f.c0, '') AS msg_text,
  COALESCE(n.display_name, n.label, '') AS title,
  COALESCE(n.project_id, '') AS project_id
FROM session_transcript_fts_content f
LEFT JOIN session_nodes n ON n.current_session_id = f.c1
WHERE f.c1 IS NOT NULL AND f.c0 IS NOT NULL
ORDER BY f.c1, f.c4;
"#;
    let Some(rows) = run_sqlite_json(db_path, sql)? else {
        return Ok(Vec::new());
    };

    struct Acc {
        title: String,
        repo: String,
        latest_ts: i64,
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
        let raw_ts = row.get("ts").and_then(Value::as_i64).unwrap_or(0);
        let ts = if raw_ts > 10_000_000_000 {
            raw_ts / 1000
        } else {
            raw_ts
        };
        let acc = by_session.entry(sid.to_owned()).or_insert_with(|| {
            let proj = row.get("project_id").and_then(Value::as_str).unwrap_or("");
            let repo = if !proj.is_empty() {
                infer_repo_from_path(proj, known_repos)
            } else {
                "vault".to_owned()
            };
            Acc {
                title: row
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                repo,
                latest_ts: ts,
                turns: Vec::new(),
                files: BTreeSet::new(),
                chars: 0,
            }
        });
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

    let mut out = Vec::with_capacity(by_session.len());
    for (sid, acc) in by_session {
        if acc.turns.is_empty() {
            continue;
        }
        let title = if acc.title.trim().is_empty() {
            format!("OpenClaw {agent_name} session {sid}")
        } else {
            acc.title
        };
        out.push(finalize_record(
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
        ));
    }
    Ok(out)
}

/// Parse **Aginus** native bot sessions read-only from `<bot>/sessions.sqlite`.
pub fn parse_aginus_sqlite(db_path: &Path) -> Result<Vec<SessionRecord>> {
    if !db_path.is_file() {
        return Ok(Vec::new());
    }
    let sql = r#"
SELECT
  s.id AS session_id,
  COALESCE(s.bot_id, 'aginus') AS bot_id,
  COALESCE(s.title, '') AS title,
  COALESCE(s.summary, '') AS summary,
  CAST(COALESCE(s.updated_at, s.created_at, 0) AS INTEGER) AS updated_at,
  COALESCE(m.role, '') AS role,
  COALESCE(m.content, '') AS msg_text
FROM sessions s
LEFT JOIN messages m ON m.session_id = s.id
ORDER BY s.id, m.created_at;
"#;
    let Some(rows) = run_sqlite_json(db_path, sql)? else {
        return Ok(Vec::new());
    };

    struct Acc {
        bot_id: String,
        title: String,
        summary: String,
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
        let acc = by_session.entry(sid.to_owned()).or_insert_with(|| Acc {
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
            updated_at: row.get("updated_at").and_then(Value::as_i64).unwrap_or(0),
            turns: Vec::new(),
            files: BTreeSet::new(),
            chars: 0,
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
        out.push(finalize_record(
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
        ));
    }
    Ok(out)
}

fn run_sqlite_json(db_path: &Path, sql: &str) -> Result<Option<Vec<Value>>> {
    let out = Command::new("sqlite3")
        .args(["-readonly", "-json", &db_path.display().to_string(), sql])
        .output();
    let Ok(out) = out else {
        return Ok(None);
    };
    if !out.status.success() || out.stdout.is_empty() {
        return Ok(None);
    }
    let parsed: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap_or_default();
    Ok(Some(parsed))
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

fn clean_turn_text(raw: &str) -> String {
    // Strip verbose T3 / Claude harness instruction wrappers if present
    let stripped = if let Some(idx) = raw.find("<user_request>") {
        let after = &raw[idx + "<user_request>".len()..];
        after.split("</user_request>").next().unwrap_or(after)
    } else {
        raw
    };
    let trimmed = stripped.trim();
    if trimmed.starts_with("<local-command-caveat>")
        || trimmed.starts_with("<system-reminder>")
        || trimmed.starts_with("<t3_code_instructions>")
    {
        return String::new();
    }
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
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
    let summary = truncate_chars(&clean_body.replace('\n', " | "), 320);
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
        redacted: r1 || r2,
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
