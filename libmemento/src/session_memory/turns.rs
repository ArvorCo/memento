//! Unified, paginated, secret-redacted turn reader for `memento sessions show`.
//!
//! Reads the live native session source (`source_path`) across every supported agent runtime
//! (Claude Code, Codex, Factory Droid, T3 Code, Hermes, Aginus, OpenClaw, Antigravity) and
//! projects conversation history into a single normalized turn schema with tool calls,
//! per-turn touched files, timestamps, and token usage.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ops_memory::redact_secrets;

use super::parsers::{
    clean_turn_text_unredacted_pub, collect_path_mentions_pub, file_stamp, query_sqlite_json_pub,
    sqlite_table_columns_pub, SessionRecord, SessionTokens,
};
use super::SessionHit;

const DEFAULT_SHOW_LIMIT: usize = 20;
const MAX_SHOW_LIMIT: usize = 100;
const DEFAULT_SHOW_MAX_CHARS: usize = 32_000;
const MIN_SHOW_MAX_CHARS: usize = 2_000;
const MAX_SHOW_MAX_CHARS: usize = 128_000;
const MAX_TURN_TEXT_CHARS: usize = 4_000;
const MAX_TOOL_SUMMARY_CHARS: usize = 400;
const MAX_LINE_BYTES: usize = 512 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionToolCall {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_summary: Option<String>,
    #[serde(default)]
    pub is_error: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionTurn {
    /// 1-based monotonic turn index within the full session.
    pub turn_index: usize,
    /// Normalized role: `"user"`, `"assistant"`, `"system"`, or `"tool"`.
    pub role: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<SessionToolCall>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_touched: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_iso: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<SessionTokens>,
}

fn default_show_limit() -> usize {
    DEFAULT_SHOW_LIMIT
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionShowRequest {
    /// Full session record `id` (e.g. `t3::<id>`, `codex::<id>`) or raw `session_id`.
    pub id: String,
    /// Return only turns with `turn_index > after_turn` (for live tailing without re-reading).
    #[serde(default)]
    pub after_turn: Option<usize>,
    /// Maximum turns to return in this page (default 20, clamped 1..=100).
    #[serde(default = "default_show_limit")]
    pub limit: usize,
    /// Optional character budget ceiling for the returned turns (default 32,000).
    #[serde(default)]
    pub max_chars: Option<usize>,
}

impl Default for SessionShowRequest {
    fn default() -> Self {
        Self {
            id: String::new(),
            after_turn: None,
            limit: DEFAULT_SHOW_LIMIT,
            max_chars: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionShowResponse {
    pub session: SessionHit,
    pub turns: Vec<SessionTurn>,
    pub total_turns: usize,
    pub returned_turns: usize,
    pub has_more: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_after_turn: Option<usize>,
    #[serde(default)]
    pub truncated: bool,
    pub took_ms: f64,
}

#[derive(Clone)]
struct RawTurn {
    role: String,
    text: String,
    tool_calls: Vec<SessionToolCall>,
    files_touched: BTreeSet<String>,
    timestamp: Option<i64>,
    tokens: Option<SessionTokens>,
}

#[derive(Clone)]
struct T3MsgStub {
    role: String,
    run_id: String,
    clean: String,
    ts: Option<i64>,
}

type T3RunCacheValue = (
    Vec<SessionToolCall>,
    BTreeSet<String>,
    Option<SessionTokens>,
);

struct T3CachedSession {
    db_path: PathBuf,
    thread_id: String,
    has_items_table: bool,
    stubs: Vec<T3MsgStub>,
    run_cache: Mutex<HashMap<String, T3RunCacheValue>>,
}

enum CachedTurnsEntry {
    Flat(Arc<Vec<RawTurn>>),
    T3(Arc<T3CachedSession>),
}

const SHOW_CACHE_MAX_ENTRIES: usize = 16;

struct ShowTurnCache {
    order: VecDeque<(String, String)>,
    entries: HashMap<(String, String), CachedTurnsEntry>,
}

impl ShowTurnCache {
    fn new() -> Self {
        Self {
            order: VecDeque::with_capacity(SHOW_CACHE_MAX_ENTRIES + 1),
            entries: HashMap::with_capacity(SHOW_CACHE_MAX_ENTRIES + 1),
        }
    }

    fn get(&mut self, key: &(String, String)) -> Option<CachedTurnsEntry> {
        let entry = self.entries.get(key)?;
        let cloned = match entry {
            CachedTurnsEntry::Flat(v) => CachedTurnsEntry::Flat(Arc::clone(v)),
            CachedTurnsEntry::T3(v) => CachedTurnsEntry::T3(Arc::clone(v)),
        };
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            if let Some(k) = self.order.remove(pos) {
                self.order.push_back(k);
            }
        }
        Some(cloned)
    }

    fn insert(&mut self, key: (String, String), value: CachedTurnsEntry) {
        let src = key.0.clone();
        self.order.retain(|k| {
            if k.0 == src && k != &key {
                self.entries.remove(k);
                false
            } else {
                true
            }
        });
        if let Some(pos) = self.order.iter().position(|k| k == &key) {
            self.order.remove(pos);
        }
        self.entries.insert(key.clone(), value);
        self.order.push_back(key);
        while self.order.len() > SHOW_CACHE_MAX_ENTRIES {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
    }
}

static SHOW_TURN_CACHE: OnceLock<Mutex<ShowTurnCache>> = OnceLock::new();
static SHOW_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static SHOW_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn show_cache_stats_for_test() -> (u64, u64) {
    (
        SHOW_CACHE_HITS.load(Ordering::Relaxed),
        SHOW_CACHE_MISSES.load(Ordering::Relaxed),
    )
}

fn path_stamp_str(path: &Path) -> String {
    fs::metadata(path)
        .map(|m| file_stamp(&m))
        .unwrap_or_else(|_| "missing".to_owned())
}

fn compute_source_stamp(rec: &SessionRecord) -> Option<String> {
    if let Some((db_str, frag)) = rec.source_path.split_once('#') {
        let db_path = Path::new(db_str);
        if !db_path.is_file() {
            return None;
        }
        let wal_path = PathBuf::from(format!("{db_str}-wal"));
        let mut stamp = format!(
            "{}|wal:{}",
            path_stamp_str(db_path),
            path_stamp_str(&wal_path)
        );
        if let Some(cid) = frag.strip_prefix("conv:") {
            let tr = antigravity_transcript_path(db_path, cid);
            stamp.push_str("|tr:");
            stamp.push_str(&path_stamp_str(&tr));
        }
        Some(stamp)
    } else {
        let p = Path::new(&rec.source_path);
        p.is_file().then(|| path_stamp_str(p))
    }
}

fn clip_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_owned()
    } else {
        let mut s: String = text.chars().take(max.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

fn redact_and_clip(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let (masked, _) = redact_secrets(trimmed);
    clip_chars(masked.trim(), max)
}

fn redact_collapse_and_clip(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // Mask credentials BEFORE collapsing newlines so multi-line tables keep structure,
    // and BEFORE clipping so secrets near the boundary are never left half-exposed.
    let (masked, _) = redact_secrets(trimmed);
    let collapsed = masked.split_whitespace().collect::<Vec<_>>().join(" ");
    clip_chars(&collapsed, max)
}

fn format_iso(ts: Option<i64>) -> Option<String> {
    ts.filter(|&t| t > 0).and_then(|t| {
        DateTime::<Utc>::from_timestamp(t, 0)
            .map(|dt| dt.to_rfc3339_opts(SecondsFormat::Secs, true))
    })
}

fn parse_rfc3339_secs(raw: Option<&str>) -> Option<i64> {
    raw.and_then(|s| DateTime::parse_from_rfc3339(s.trim()).ok())
        .map(|dt| dt.timestamp())
}

fn normalize_unix_secs(raw: i64) -> Option<i64> {
    if raw <= 0 {
        None
    } else if raw > 10_000_000_000 {
        Some(raw / 1000)
    } else {
        Some(raw)
    }
}

fn raw_json_value(v: &Value) -> Option<String> {
    let raw = match v {
        Value::Null => return None,
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    };
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn extract_paths_from_tool_input_raw(v: &Value, out: &mut BTreeSet<String>) {
    match v {
        Value::Object(map) => {
            for k in [
                "file_path",
                "filePath",
                "path",
                "Path",
                "target_file",
                "TargetFile",
                "fileName",
                "filename",
            ] {
                if let Some(p) = map.get(k).and_then(Value::as_str) {
                    let trimmed = p.trim();
                    if !trimmed.is_empty()
                        && !trimmed.contains("://")
                        && !trimmed.contains('@')
                        && trimmed.len() <= 200
                    {
                        out.insert(trimmed.to_owned());
                    }
                }
            }
            for k in ["command", "CommandLine", "cmd"] {
                if let Some(cmd) = map.get(k).and_then(Value::as_str) {
                    collect_path_mentions_pub(cmd, out);
                }
            }
        }
        Value::String(s) => {
            collect_path_mentions_pub(s, out);
        }
        _ => {}
    }
}

fn sanitize_turn(raw: RawTurn, turn_index: usize) -> SessionTurn {
    let text = redact_collapse_and_clip(&raw.text, MAX_TURN_TEXT_CHARS);
    let mut files = BTreeSet::new();
    collect_path_mentions_pub(&text, &mut files);
    for raw_file in raw.files_touched {
        let (masked, _) = redact_secrets(&raw_file);
        if !masked.contains("://") && !masked.contains('@') && !masked.is_empty() {
            files.insert(masked);
        }
    }
    let tool_calls: Vec<SessionToolCall> = raw
        .tool_calls
        .into_iter()
        .map(|tc| {
            let input_summary = tc
                .input_summary
                .map(|s| redact_and_clip(&s, MAX_TOOL_SUMMARY_CHARS))
                .filter(|s| !s.is_empty());
            if let Some(ref inp) = input_summary {
                collect_path_mentions_pub(inp, &mut files);
            }
            SessionToolCall {
                name: redact_and_clip(&tc.name, 120),
                input_summary,
                output_summary: tc
                    .output_summary
                    .map(|s| redact_and_clip(&s, MAX_TOOL_SUMMARY_CHARS))
                    .filter(|s| !s.is_empty()),
                is_error: tc.is_error,
            }
        })
        .collect();
    let files_touched: Vec<String> = files
        .into_iter()
        .filter(|p| !p.contains("://") && !p.contains('@'))
        .map(|p| redact_secrets(&p).0)
        .filter(|p| !p.is_empty())
        .take(30)
        .collect();
    let tokens = raw.tokens.filter(|t| !t.is_empty());
    SessionTurn {
        turn_index,
        role: raw.role,
        text,
        tool_calls,
        files_touched,
        timestamp: raw.timestamp,
        timestamp_iso: format_iso(raw.timestamp),
        tokens,
    }
}

fn estimate_turn_chars(turn: &SessionTurn) -> usize {
    let mut n = turn.text.len() + 32;
    for tc in &turn.tool_calls {
        n += tc.name.len()
            + tc.input_summary.as_ref().map_or(0, String::len)
            + tc.output_summary.as_ref().map_or(0, String::len)
            + 24;
    }
    for f in &turn.files_touched {
        n += f.len() + 4;
    }
    n
}

/// Read, sanitize, paginate, and size-cap turns for an indexed session record.
///
/// Performance (Item 8): parsed unredacted turns are cached in a bounded LRU cache keyed by
/// `(source_path, file/wal mtime+size)` so paginating across large 2,400+ turn sessions never
/// re-reads or re-parses the full backing file/DB, while any append invalidates immediately.
/// Sanitization (secret redaction) runs lazily ONLY for the `<= limit` turns on the returned page.
pub fn load_session_turns(
    rec: &SessionRecord,
    after_turn: Option<usize>,
    limit: usize,
    max_chars: Option<usize>,
) -> (Vec<SessionTurn>, usize, bool, Option<usize>, bool) {
    let eff_limit = limit.clamp(1, MAX_SHOW_LIMIT);
    let eff_max_chars = max_chars
        .unwrap_or(DEFAULT_SHOW_MAX_CHARS)
        .clamp(MIN_SHOW_MAX_CHARS, MAX_SHOW_MAX_CHARS);
    let cursor = after_turn.unwrap_or(0);

    let cached_entry = load_or_cache_entry(rec);
    let (total_turns, page_raw): (usize, Vec<(usize, RawTurn)>) = match cached_entry {
        Some(CachedTurnsEntry::Flat(all)) => {
            let total = all.len();
            let slice = all
                .iter()
                .enumerate()
                .skip(cursor)
                .take(eff_limit)
                .map(|(i, rt)| (i + 1, rt.clone()))
                .collect();
            (total, slice)
        }
        Some(CachedTurnsEntry::T3(t3)) => {
            let total = t3.stubs.len();
            let slice = materialize_t3_page(&t3, cursor, eff_limit);
            (total, slice)
        }
        None => {
            let fallback = fallback_turns_from_transcript(rec);
            let total = fallback.len();
            let slice = fallback
                .into_iter()
                .enumerate()
                .skip(cursor)
                .take(eff_limit)
                .map(|(i, rt)| (i + 1, rt))
                .collect();
            (total, slice)
        }
    };

    let mut selected: Vec<SessionTurn> = Vec::with_capacity(page_raw.len());
    let mut used_chars = 0usize;
    let mut truncated = false;

    for (turn_index, rt) in page_raw {
        let mut turn = sanitize_turn(rt, turn_index);
        let cost = estimate_turn_chars(&turn);
        if !selected.is_empty() && used_chars + cost > eff_max_chars {
            truncated = true;
            break;
        }
        if selected.is_empty() && cost > eff_max_chars {
            turn.text = clip_chars(&turn.text, eff_max_chars.saturating_sub(256).max(256));
            truncated = true;
        }
        used_chars += estimate_turn_chars(&turn);
        selected.push(turn);
    }

    let last_returned = selected.last().map(|t| t.turn_index);
    let has_more = last_returned.is_some_and(|last| last < total_turns);
    let next_after_turn = if has_more { last_returned } else { None };
    (selected, total_turns, has_more, next_after_turn, truncated)
}

fn load_or_cache_entry(rec: &SessionRecord) -> Option<CachedTurnsEntry> {
    let stamp = compute_source_stamp(rec)?;
    let key = (rec.source_path.clone(), stamp);
    let cache = SHOW_TURN_CACHE.get_or_init(|| Mutex::new(ShowTurnCache::new()));
    if let Ok(mut guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            SHOW_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(hit);
        }
    }

    SHOW_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
    let built = build_native_entry(rec)?;
    if let Ok(mut guard) = cache.lock() {
        let to_store = match &built {
            CachedTurnsEntry::Flat(v) => CachedTurnsEntry::Flat(Arc::clone(v)),
            CachedTurnsEntry::T3(v) => CachedTurnsEntry::T3(Arc::clone(v)),
        };
        guard.insert(key, to_store);
    }
    Some(built)
}

fn build_native_entry(rec: &SessionRecord) -> Option<CachedTurnsEntry> {
    let agent_l = rec.agent.to_ascii_lowercase();
    if let Some((db_str, frag)) = rec.source_path.split_once('#') {
        let db_path = Path::new(db_str);
        if !db_path.is_file() {
            return None;
        }
        if let Some(tid) = frag.strip_prefix("thread:") {
            let cached = load_t3_stubs(db_path, tid)?;
            return Some(CachedTurnsEntry::T3(Arc::new(cached)));
        }
        let raw = if let Some(cid) = frag.strip_prefix("conv:") {
            read_antigravity_turns(db_path, cid)
        } else if let Some(sid) = frag.strip_prefix("session:") {
            if agent_l.starts_with("hermes") {
                read_hermes_turns(db_path, sid)
            } else if agent_l.starts_with("aginus") {
                read_aginus_turns(db_path, sid)
            } else if agent_l.starts_with("openclaw") {
                read_openclaw_sqlite_turns(db_path, sid)
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        return (!raw.is_empty()).then(|| CachedTurnsEntry::Flat(Arc::new(raw)));
    }

    let path = Path::new(&rec.source_path);
    if !path.is_file() {
        return None;
    }
    let raw = if agent_l == "claude" {
        read_claude_or_droid_turns(path, false)
    } else if agent_l == "droid" || agent_l == "pi" {
        read_claude_or_droid_turns(path, true)
    } else if agent_l == "codex" {
        read_codex_turns(path)
    } else if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("md"))
    {
        read_markdown_turns(path)
    } else if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"))
    {
        read_openclaw_legacy_turns(path)
    } else {
        Vec::new()
    };
    (!raw.is_empty()).then(|| CachedTurnsEntry::Flat(Arc::new(raw)))
}

fn read_claude_or_droid_turns(path: &Path, is_droid: bool) -> Vec<RawTurn> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut turns: Vec<RawTurn> = Vec::new();
    // tool_use_id -> (turn_idx, tool_call_idx) for pairing tool_result blocks
    let mut tool_index: HashMap<String, (usize, usize)> = HashMap::new();

    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue };
        if line.is_empty() || line.len() > MAX_LINE_BYTES {
            continue;
        }
        if !is_droid
            && !line.contains("\"type\":\"user\"")
            && !line.contains("\"type\":\"assistant\"")
            && !line.contains("\"type\": \"user\"")
            && !line.contains("\"type\": \"assistant\"")
        {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if !is_droid && val.get("isMeta").and_then(Value::as_bool).unwrap_or(false) {
            continue;
        }
        let top_type = val.get("type").and_then(Value::as_str).unwrap_or("");
        if is_droid
            && matches!(
                top_type,
                "session_start" | "session" | "model_change" | "thinking_level_change"
            )
        {
            continue;
        }
        let msg = val.get("message").unwrap_or(&val);
        let role = if !is_droid && matches!(top_type, "user" | "assistant") {
            top_type
        } else {
            msg.get("role").and_then(Value::as_str).unwrap_or("")
        };
        if role != "user" && role != "assistant" {
            continue;
        }

        let ts = parse_rfc3339_secs(val.get("timestamp").and_then(Value::as_str));
        let mut text_parts: Vec<String> = Vec::new();
        let mut tool_calls: Vec<SessionToolCall> = Vec::new();
        let mut pending_ids: Vec<(String, usize)> = Vec::new();
        let mut files: BTreeSet<String> = BTreeSet::new();

        match msg.get("content") {
            Some(Value::String(s)) => {
                let clean = clean_turn_text_unredacted_pub(s);
                if !clean.is_empty() {
                    text_parts.push(clean);
                }
            }
            Some(Value::Array(arr)) => {
                for item in arr {
                    let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
                    match kind {
                        "text" => {
                            if let Some(t) = item.get("text").and_then(Value::as_str) {
                                let clean = clean_turn_text_unredacted_pub(t);
                                if !clean.is_empty() {
                                    text_parts.push(clean);
                                }
                            }
                        }
                        "tool_use" => {
                            let name = item
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("tool")
                                .to_owned();
                            let input_val = item.get("input").unwrap_or(&Value::Null);
                            extract_paths_from_tool_input_raw(input_val, &mut files);
                            let input_summary = raw_json_value(input_val);
                            let tc_idx = tool_calls.len();
                            tool_calls.push(SessionToolCall {
                                name,
                                input_summary,
                                output_summary: None,
                                is_error: false,
                            });
                            if let Some(tid) = item.get("id").and_then(Value::as_str) {
                                pending_ids.push((tid.to_owned(), tc_idx));
                            }
                        }
                        "tool_result" => {
                            let is_error = item
                                .get("is_error")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let output_summary = extract_tool_result_text_raw(item.get("content"));
                            if let Some(tid) = item.get("tool_use_id").and_then(Value::as_str) {
                                if let Some(&(ti, ci)) = tool_index.get(tid) {
                                    if let Some(tc) =
                                        turns.get_mut(ti).and_then(|t| t.tool_calls.get_mut(ci))
                                    {
                                        tc.output_summary = output_summary;
                                        tc.is_error = is_error;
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

        let tokens = msg.get("usage").and_then(extract_usage_tokens);
        let text = text_parts.join("\n");
        if text.is_empty() && tool_calls.is_empty() {
            continue;
        }
        let turn_idx = turns.len();
        for (tid, ci) in pending_ids {
            tool_index.insert(tid, (turn_idx, ci));
        }
        turns.push(RawTurn {
            role: role.to_owned(),
            text,
            tool_calls,
            files_touched: files,
            timestamp: ts,
            tokens,
        });
    }
    turns
}

fn extract_tool_result_text_raw(content: Option<&Value>) -> Option<String> {
    let val = content?;
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Value::Array(arr) => {
            let mut joined = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    if !joined.is_empty() {
                        joined.push(' ');
                    }
                    joined.push_str(t);
                }
            }
            let trimmed = joined.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        other => raw_json_value(other),
    }
}

fn extract_usage_tokens(usage: &Value) -> Option<SessionTokens> {
    let input = usage
        .get("input_tokens")
        .or_else(|| usage.get("inputTokens"))
        .or_else(|| usage.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_read = usage
        .get("cache_read_input_tokens")
        .or_else(|| usage.get("cached_input_tokens"))
        .or_else(|| usage.get("cachedInputTokens"))
        .or_else(|| usage.get("cache_read_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = usage
        .get("cache_creation_input_tokens")
        .or_else(|| usage.get("cache_write_tokens"))
        .or_else(|| usage.get("cacheCreationTokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = usage
        .get("output_tokens")
        .or_else(|| usage.get("outputTokens"))
        .or_else(|| usage.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let tok = SessionTokens {
        input,
        cache_read,
        cache_write,
        output,
    };
    (!tok.is_empty()).then_some(tok)
}

fn read_codex_turns(path: &Path) -> Vec<RawTurn> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let is_zst = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zst"));
    let boxed: Box<dyn Read> = if is_zst {
        match zstd::stream::Decoder::new(file) {
            Ok(dec) => Box::new(dec),
            Err(_) => return Vec::new(),
        }
    } else {
        Box::new(file)
    };
    let reader = BufReader::with_capacity(64 * 1024, boxed);
    let mut turns: Vec<RawTurn> = Vec::new();
    let mut tool_index: HashMap<String, (usize, usize)> = HashMap::new();

    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue };
        if line.is_empty() || line.len() > MAX_LINE_BYTES {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let top_type = val.get("type").and_then(Value::as_str).unwrap_or("");
        let ts = parse_rfc3339_secs(val.get("timestamp").and_then(Value::as_str));

        // Attach per-turn token usage to the most recent assistant turn
        if top_type == "token_usage_record" {
            let tok = val
                .get("turn_token_usage")
                .or_else(|| val.get("usage"))
                .and_then(extract_usage_tokens);
            if let Some(tok) = tok {
                if let Some(last) = turns.iter_mut().rev().find(|t| t.role == "assistant") {
                    last.tokens = Some(tok);
                }
            }
            continue;
        }

        let target = val.get("payload").unwrap_or(&val);
        let target_type = target.get("type").and_then(Value::as_str).unwrap_or("");

        // Tool calls (function_call / custom_tool_call)
        if matches!(target_type, "function_call" | "custom_tool_call") {
            let name = target
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            let raw_arg = target
                .get("arguments")
                .or_else(|| target.get("input"))
                .cloned()
                .unwrap_or(Value::Null);
            let parsed_arg = match &raw_arg {
                Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or(raw_arg.clone()),
                other => other.clone(),
            };
            let mut files = BTreeSet::new();
            extract_paths_from_tool_input_raw(&parsed_arg, &mut files);
            let input_summary = raw_json_value(&parsed_arg);
            let call_id = target
                .get("call_id")
                .and_then(Value::as_str)
                .map(str::to_owned);

            // Attach to trailing assistant turn or start a new assistant turn
            let attach_last = turns.last().is_some_and(|t| t.role == "assistant");
            if !attach_last {
                turns.push(RawTurn {
                    role: "assistant".to_owned(),
                    text: String::new(),
                    tool_calls: Vec::new(),
                    files_touched: BTreeSet::new(),
                    timestamp: ts,
                    tokens: None,
                });
            }
            let ti = turns.len() - 1;
            let ci = turns[ti].tool_calls.len();
            turns[ti].files_touched.extend(files);
            turns[ti].tool_calls.push(SessionToolCall {
                name,
                input_summary,
                output_summary: None,
                is_error: false,
            });
            if let Some(cid) = call_id {
                tool_index.insert(cid, (ti, ci));
            }
            continue;
        }

        // Tool outputs (function_call_output / custom_tool_call_output)
        if matches!(
            target_type,
            "function_call_output" | "custom_tool_call_output"
        ) {
            if let Some(cid) = target.get("call_id").and_then(Value::as_str) {
                if let Some(&(ti, ci)) = tool_index.get(cid) {
                    let out_str = target.get("output").and_then(raw_json_value);
                    let is_err = out_str.as_deref().is_some_and(|s| {
                        let l = s.to_ascii_lowercase();
                        l.contains("exit code: 1")
                            || l.contains("exited with code 1")
                            || l.starts_with("error:")
                    });
                    if let Some(tc) = turns.get_mut(ti).and_then(|t| t.tool_calls.get_mut(ci)) {
                        tc.output_summary = out_str;
                        tc.is_error = is_err;
                    }
                }
            }
            continue;
        }

        // User / assistant messages
        let role = target
            .get("role")
            .and_then(Value::as_str)
            .or(match target_type {
                "user_message" => Some("user"),
                "agent_message" => Some("assistant"),
                _ => None,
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
        if text.trim_start().starts_with("<user_instructions>")
            || text.trim_start().starts_with("<environment_context>")
        {
            continue;
        }
        let clean = clean_turn_text_unredacted_pub(&text);
        if clean.is_empty() {
            continue;
        }
        // Avoid duplicating adjacent identical user/assistant message emitted by both event_msg and response_item
        if turns
            .last()
            .is_some_and(|prev| prev.role == role && prev.text == clean)
        {
            continue;
        }
        turns.push(RawTurn {
            role: role.to_owned(),
            text: clean,
            tool_calls: Vec::new(),
            files_touched: BTreeSet::new(),
            timestamp: ts,
            tokens: None,
        });
    }
    turns
}

fn sql_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn load_t3_stubs(db_path: &Path, thread_id: &str) -> Option<T3CachedSession> {
    let tid_q = sql_quote(thread_id);
    let msg_sql = format!(
        "SELECT COALESCE(run_id, '') AS run_id, role, COALESCE(created_at, '') AS created_at, \
         COALESCE(search_text, json_extract(payload_json, '$.text'), '') AS msg_text \
         FROM orchestration_v2_projection_messages \
         WHERE thread_id = {tid_q} AND role IN ('user', 'assistant') \
         ORDER BY created_at, rowid;"
    );
    let Ok(Some(msg_rows)) = query_sqlite_json_pub(db_path, &msg_sql) else {
        return None;
    };

    // Lightweight check of which run_ids have tool items (NO payload_json scanned!) so we know
    // exact turn count even for tool-only assistant turns.
    let item_cols = sqlite_table_columns_pub(db_path, "orchestration_v2_projection_turn_items");
    let has_items_table = !item_cols.is_empty();
    let mut runs_with_items: BTreeSet<String> = BTreeSet::new();
    if has_items_table {
        let distinct_sql = format!(
            "SELECT DISTINCT COALESCE(run_id, '') AS run_id \
             FROM orchestration_v2_projection_turn_items \
             WHERE thread_id = {tid_q} \
               AND type IN ('command_execution', 'dynamic_tool', 'file_change', 'file_search', 'error');"
        );
        if let Ok(Some(rows)) = query_sqlite_json_pub(db_path, &distinct_sql) {
            for r in rows {
                if let Some(rid) = r.get("run_id").and_then(Value::as_str) {
                    if !rid.is_empty() {
                        runs_with_items.insert(rid.to_owned());
                    }
                }
            }
        }
    }

    let mut stubs: Vec<T3MsgStub> = Vec::with_capacity(msg_rows.len());
    let mut seen_tool_runs: BTreeSet<String> = BTreeSet::new();
    for row in msg_rows {
        let role = row.get("role").and_then(Value::as_str).unwrap_or("");
        let run_id = row.get("run_id").and_then(Value::as_str).unwrap_or("");
        let msg_text = row.get("msg_text").and_then(Value::as_str).unwrap_or("");
        let ts = parse_rfc3339_secs(row.get("created_at").and_then(Value::as_str));
        let clean = clean_turn_text_unredacted_pub(msg_text);
        let has_tools = role == "assistant"
            && !run_id.is_empty()
            && runs_with_items.contains(run_id)
            && !seen_tool_runs.contains(run_id);
        if clean.is_empty() && !has_tools {
            continue;
        }
        if has_tools {
            seen_tool_runs.insert(run_id.to_owned());
        }
        stubs.push(T3MsgStub {
            role: role.to_owned(),
            run_id: run_id.to_owned(),
            clean,
            ts,
        });
    }
    if stubs.is_empty() {
        return None;
    }
    Some(T3CachedSession {
        db_path: db_path.to_path_buf(),
        thread_id: thread_id.to_owned(),
        has_items_table,
        stubs,
        run_cache: Mutex::new(HashMap::new()),
    })
}

fn materialize_t3_page(
    t3: &T3CachedSession,
    cursor: usize,
    eff_limit: usize,
) -> Vec<(usize, RawTurn)> {
    let page_slice: Vec<(usize, &T3MsgStub)> = t3
        .stubs
        .iter()
        .enumerate()
        .skip(cursor)
        .take(eff_limit)
        .collect();
    if page_slice.is_empty() {
        return Vec::new();
    }

    let missing_runs: BTreeSet<String> = {
        let guard = t3.run_cache.lock().ok();
        page_slice
            .iter()
            .filter(|(_, s)| s.role == "assistant" && !s.run_id.is_empty())
            .filter(|(_, s)| {
                guard
                    .as_ref()
                    .is_none_or(|cache| !cache.contains_key(&s.run_id))
            })
            .map(|(_, s)| s.run_id.clone())
            .collect()
    };

    if !missing_runs.is_empty() {
        let tid_q = sql_quote(&t3.thread_id);
        let in_clause = missing_runs
            .iter()
            .map(|rid| sql_quote(rid))
            .collect::<Vec<_>>()
            .join(", ");
        let mut tools_by_run: HashMap<String, (Vec<SessionToolCall>, BTreeSet<String>)> =
            HashMap::new();
        let mut tokens_by_run: HashMap<String, SessionTokens> = HashMap::new();

        if t3.has_items_table {
            let item_sql = format!(
                "SELECT COALESCE(run_id, '') AS run_id, type, status, payload_json \
                 FROM orchestration_v2_projection_turn_items \
                 WHERE thread_id = {tid_q} \
                   AND run_id IN ({in_clause}) \
                   AND type IN ('command_execution', 'dynamic_tool', 'file_change', 'file_search', 'error') \
                 ORDER BY ordinal;"
            );
            if let Ok(Some(items)) = query_sqlite_json_pub(&t3.db_path, &item_sql) {
                for item in items {
                    let run_id = item
                        .get("run_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                    let status = item.get("status").and_then(Value::as_str).unwrap_or("");
                    let payload_str = item
                        .get("payload_json")
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    let payload: Value = serde_json::from_str(payload_str).unwrap_or(Value::Null);
                    let entry = tools_by_run.entry(run_id).or_default();
                    let mut is_error = matches!(status, "failed" | "error") || item_type == "error";
                    match item_type {
                        "command_execution" => {
                            if payload
                                .get("exitCode")
                                .and_then(Value::as_i64)
                                .is_some_and(|c| c != 0)
                            {
                                is_error = true;
                            }
                            if let Some(cmd) = payload.get("input").and_then(Value::as_str) {
                                collect_path_mentions_pub(cmd, &mut entry.1);
                            }
                            entry.0.push(SessionToolCall {
                                name: "command_execution".to_owned(),
                                input_summary: payload.get("input").and_then(raw_json_value),
                                output_summary: payload.get("output").and_then(raw_json_value),
                                is_error,
                            });
                        }
                        "dynamic_tool" => {
                            let name = payload
                                .get("toolName")
                                .or_else(|| payload.get("title"))
                                .and_then(Value::as_str)
                                .unwrap_or("tool")
                                .to_owned();
                            if let Some(inp) = payload.get("input") {
                                extract_paths_from_tool_input_raw(inp, &mut entry.1);
                            }
                            entry.0.push(SessionToolCall {
                                name,
                                input_summary: payload.get("input").and_then(raw_json_value),
                                output_summary: payload.get("output").and_then(raw_json_value),
                                is_error,
                            });
                        }
                        "file_change" => {
                            if let Some(fname) = payload.get("fileName").and_then(Value::as_str) {
                                let trimmed = fname.trim();
                                if !trimmed.is_empty()
                                    && !trimmed.contains("://")
                                    && !trimmed.contains('@')
                                {
                                    entry.1.insert(trimmed.to_owned());
                                }
                            }
                            entry.0.push(SessionToolCall {
                                name: "file_change".to_owned(),
                                input_summary: payload.get("fileName").and_then(raw_json_value),
                                output_summary: None,
                                is_error,
                            });
                        }
                        "file_search" => {
                            entry.0.push(SessionToolCall {
                                name: "file_search".to_owned(),
                                input_summary: payload
                                    .get("title")
                                    .or_else(|| payload.get("input"))
                                    .and_then(raw_json_value),
                                output_summary: None,
                                is_error,
                            });
                        }
                        "error" => {
                            entry.0.push(SessionToolCall {
                                name: "error".to_owned(),
                                input_summary: None,
                                output_summary: payload
                                    .get("text")
                                    .or_else(|| payload.get("title"))
                                    .and_then(raw_json_value),
                                is_error: true,
                            });
                        }
                        _ => {}
                    }
                }
            }
        }

        let pt_cols =
            sqlite_table_columns_pub(&t3.db_path, "orchestration_v2_projection_provider_turns");
        let ra_cols =
            sqlite_table_columns_pub(&t3.db_path, "orchestration_v2_projection_run_attempts");
        if !pt_cols.is_empty() && !ra_cols.is_empty() {
            let tok_sql = format!(
                "SELECT COALESCE(ra.run_id, '') AS run_id, \
                 COALESCE(json_extract(pt.payload_json, '$.turnTokenUsage'), '') AS tok_json \
                 FROM orchestration_v2_projection_provider_turns pt \
                 INNER JOIN orchestration_v2_projection_run_attempts ra ON ra.attempt_id = pt.run_attempt_id \
                 WHERE pt.thread_id = {tid_q} AND ra.run_id IN ({in_clause});"
            );
            if let Ok(Some(trows)) = query_sqlite_json_pub(&t3.db_path, &tok_sql) {
                for r in trows {
                    let rid = r
                        .get("run_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let tj = r.get("tok_json").and_then(Value::as_str).unwrap_or("");
                    if !rid.is_empty() && !tj.is_empty() {
                        if let Ok(v) = serde_json::from_str::<Value>(tj) {
                            if let Some(tok) = extract_usage_tokens(&v) {
                                tokens_by_run.entry(rid).or_default().add_assign(&tok);
                            }
                        }
                    }
                }
            }
        }

        if let Ok(mut cache) = t3.run_cache.lock() {
            for rid in missing_runs {
                let (tcs, files) = tools_by_run.remove(&rid).unwrap_or_default();
                let tok = tokens_by_run.remove(&rid);
                cache.insert(rid, (tcs, files, tok));
            }
        }
    }

    let mut attached_runs: BTreeSet<&str> = BTreeSet::new();
    let cache_guard = t3.run_cache.lock().ok();
    page_slice
        .into_iter()
        .map(|(idx, s)| {
            let (tool_calls, files, tokens) = if s.role == "assistant"
                && !s.run_id.is_empty()
                && attached_runs.insert(s.run_id.as_str())
            {
                cache_guard
                    .as_ref()
                    .and_then(|c| c.get(&s.run_id))
                    .cloned()
                    .unwrap_or_else(|| (Vec::new(), BTreeSet::new(), None))
            } else {
                (Vec::new(), BTreeSet::new(), None)
            };
            (
                idx + 1,
                RawTurn {
                    role: s.role.clone(),
                    text: s.clean.clone(),
                    tool_calls,
                    files_touched: files,
                    timestamp: s.ts,
                    tokens,
                },
            )
        })
        .collect()
}

fn read_hermes_turns(db_path: &Path, session_id: &str) -> Vec<RawTurn> {
    let cols = sqlite_table_columns_pub(db_path, "messages");
    if cols.is_empty() {
        return Vec::new();
    }
    let has = |c: &str| cols.iter().any(|x| x == c);
    let tc_expr = if has("tool_calls") {
        "COALESCE(tool_calls, '')"
    } else {
        "''"
    };
    let tcid_expr = if has("tool_call_id") {
        "COALESCE(tool_call_id, '')"
    } else {
        "''"
    };
    let ts_expr = if has("timestamp") {
        "CAST(COALESCE(timestamp, 0) AS INTEGER)"
    } else if has("created_at") {
        "CAST(COALESCE(created_at, 0) AS INTEGER)"
    } else {
        "0"
    };
    let sql = format!(
        "SELECT COALESCE(role, '') AS role, COALESCE(content, '') AS content, \
         {tc_expr} AS tool_calls, {tcid_expr} AS tool_call_id, {ts_expr} AS ts \
         FROM messages WHERE session_id = {} ORDER BY id;",
        sql_quote(session_id)
    );
    let Ok(Some(rows)) = query_sqlite_json_pub(db_path, &sql) else {
        return Vec::new();
    };
    let mut turns: Vec<RawTurn> = Vec::new();
    let mut tool_index: HashMap<String, (usize, usize)> = HashMap::new();

    for row in rows {
        let role = row
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let content = row.get("content").and_then(Value::as_str).unwrap_or("");
        let ts = row
            .get("ts")
            .and_then(Value::as_i64)
            .and_then(normalize_unix_secs);

        if role == "tool" {
            let tcid = row
                .get("tool_call_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            if let Some(&(ti, ci)) = tool_index.get(tcid) {
                let trimmed = content.trim();
                let is_err = trimmed.to_ascii_lowercase().starts_with("error:")
                    || trimmed.to_ascii_lowercase().contains("\"error\":");
                if let Some(tc) = turns.get_mut(ti).and_then(|t| t.tool_calls.get_mut(ci)) {
                    tc.output_summary = (!trimmed.is_empty()).then(|| trimmed.to_owned());
                    tc.is_error = is_err;
                }
            }
            continue;
        }
        if role != "user" && role != "assistant" {
            continue;
        }
        let clean = clean_turn_text_unredacted_pub(content);
        let mut tool_calls = Vec::new();
        let mut pending_ids = Vec::new();
        let mut files = BTreeSet::new();
        let tc_raw = row.get("tool_calls").and_then(Value::as_str).unwrap_or("");
        if !tc_raw.is_empty() {
            if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(tc_raw) {
                for item in arr {
                    let func = item.get("function").unwrap_or(&item);
                    let name = func
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("tool")
                        .to_owned();
                    let args_val = func
                        .get("arguments")
                        .or_else(|| item.get("input"))
                        .cloned()
                        .unwrap_or(Value::Null);
                    let parsed_args = match &args_val {
                        Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or(args_val),
                        other => other.clone(),
                    };
                    extract_paths_from_tool_input_raw(&parsed_args, &mut files);
                    let ci = tool_calls.len();
                    tool_calls.push(SessionToolCall {
                        name,
                        input_summary: raw_json_value(&parsed_args),
                        output_summary: None,
                        is_error: false,
                    });
                    if let Some(id) = item.get("id").and_then(Value::as_str) {
                        pending_ids.push((id.to_owned(), ci));
                    }
                }
            }
        }
        if clean.is_empty() && tool_calls.is_empty() {
            continue;
        }
        let ti = turns.len();
        for (id, ci) in pending_ids {
            tool_index.insert(id, (ti, ci));
        }
        turns.push(RawTurn {
            role,
            text: clean,
            tool_calls,
            files_touched: files,
            timestamp: ts,
            tokens: None,
        });
    }
    turns
}

fn read_aginus_turns(db_path: &Path, session_id: &str) -> Vec<RawTurn> {
    let cols = sqlite_table_columns_pub(db_path, "messages");
    if cols.is_empty() {
        return Vec::new();
    }
    let has = |c: &str| cols.iter().any(|x| x == c);
    let ts_expr = if has("created_at") {
        "CAST(COALESCE(created_at, 0) AS INTEGER)"
    } else {
        "0"
    };
    let sql = format!(
        "SELECT COALESCE(role, '') AS role, COALESCE(content, '') AS content, {ts_expr} AS ts \
         FROM messages WHERE session_id = {} ORDER BY created_at, rowid;",
        sql_quote(session_id)
    );
    let Ok(Some(rows)) = query_sqlite_json_pub(db_path, &sql) else {
        return Vec::new();
    };
    let mut turns = Vec::new();
    for row in rows {
        let role = row
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(role.as_str(), "user" | "assistant" | "system") {
            continue;
        }
        let content = row.get("content").and_then(Value::as_str).unwrap_or("");
        let clean = clean_turn_text_unredacted_pub(content);
        if clean.is_empty() {
            continue;
        }
        let ts = row
            .get("ts")
            .and_then(Value::as_i64)
            .and_then(normalize_unix_secs);
        turns.push(RawTurn {
            role,
            text: clean,
            tool_calls: Vec::new(),
            files_touched: BTreeSet::new(),
            timestamp: ts,
            tokens: None,
        });
    }
    turns
}

fn read_openclaw_sqlite_turns(db_path: &Path, session_id: &str) -> Vec<RawTurn> {
    let ev_cols = sqlite_table_columns_pub(db_path, "transcript_events");
    if !ev_cols.is_empty() {
        let sql = format!(
            "SELECT payload_json, CAST(COALESCE(created_at, 0) AS INTEGER) AS ts \
             FROM transcript_events WHERE session_id = {} ORDER BY rowid;",
            sql_quote(session_id)
        );
        if let Ok(Some(rows)) = query_sqlite_json_pub(db_path, &sql) {
            let mut turns = Vec::new();
            for row in rows {
                let raw_json = row
                    .get("payload_json")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let Ok(v) = serde_json::from_str::<Value>(raw_json) else {
                    continue;
                };
                let msg = v.get("message").unwrap_or(&v);
                let role = msg
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if role != "user" && role != "assistant" {
                    continue;
                }
                let text = extract_text_from_value(msg.get("content"));
                let clean = clean_turn_text_unredacted_pub(&text);
                if clean.is_empty() {
                    continue;
                }
                let ts = row
                    .get("ts")
                    .and_then(Value::as_i64)
                    .and_then(normalize_unix_secs);
                turns.push(RawTurn {
                    role,
                    text: clean,
                    tool_calls: Vec::new(),
                    files_touched: BTreeSet::new(),
                    timestamp: ts,
                    tokens: None,
                });
            }
            if !turns.is_empty() {
                return turns;
            }
        }
    }

    let fts_cols = sqlite_table_columns_pub(db_path, "session_transcript_fts_content");
    if !fts_cols.is_empty() {
        let sql = format!(
            "SELECT COALESCE(c0, '') AS content, COALESCE(c3, '') AS role, \
             CAST(COALESCE(c4, 0) AS INTEGER) AS ts \
             FROM session_transcript_fts_content WHERE c1 = {} ORDER BY id;",
            sql_quote(session_id)
        );
        if let Ok(Some(rows)) = query_sqlite_json_pub(db_path, &sql) {
            let mut turns = Vec::new();
            for row in rows {
                let role = row
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if role != "user" && role != "assistant" {
                    continue;
                }
                let clean = clean_turn_text_unredacted_pub(
                    row.get("content").and_then(Value::as_str).unwrap_or(""),
                );
                if clean.is_empty() {
                    continue;
                }
                let ts = row
                    .get("ts")
                    .and_then(Value::as_i64)
                    .and_then(normalize_unix_secs);
                turns.push(RawTurn {
                    role,
                    text: clean,
                    tool_calls: Vec::new(),
                    files_touched: BTreeSet::new(),
                    timestamp: ts,
                    tokens: None,
                });
            }
            return turns;
        }
    }
    Vec::new()
}

fn read_openclaw_legacy_turns(path: &Path) -> Vec<RawTurn> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let reader = BufReader::with_capacity(32 * 1024, file);
    let mut turns = Vec::new();
    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue };
        if line.is_empty() || line.len() > MAX_LINE_BYTES {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let msg = val.get("message").unwrap_or(&val);
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if role != "user" && role != "assistant" {
            continue;
        }
        let clean = clean_turn_text_unredacted_pub(&extract_text_from_value(msg.get("content")));
        if clean.is_empty() {
            continue;
        }
        let ts = parse_rfc3339_secs(val.get("timestamp").and_then(Value::as_str));
        turns.push(RawTurn {
            role,
            text: clean,
            tool_calls: Vec::new(),
            files_touched: BTreeSet::new(),
            timestamp: ts,
            tokens: None,
        });
    }
    turns
}

fn read_markdown_turns(path: &Path) -> Vec<RawTurn> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    vec![RawTurn {
        role: "assistant".to_owned(),
        text: trimmed.to_owned(),
        tool_calls: Vec::new(),
        files_touched: BTreeSet::new(),
        timestamp: None,
        tokens: None,
    }]
}

/// Read structured turns for a standalone Antigravity (`agy` / app) conversation from
/// `<db_dir>/brain/<conv_id>/.system_generated/logs/transcript.jsonl`, falling back to
/// `conversations_fts` inside `conversation_summaries.db`.
pub(crate) fn antigravity_transcript_path(db_path: &Path, conv_id: &str) -> PathBuf {
    db_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("brain")
        .join(conv_id)
        .join(".system_generated")
        .join("logs")
        .join("transcript.jsonl")
}

fn read_antigravity_turns(db_path: &Path, conv_id: &str) -> Vec<RawTurn> {
    let tr_path = antigravity_transcript_path(db_path, conv_id);
    if tr_path.is_file() {
        let turns = read_antigravity_transcript_jsonl(&tr_path);
        if !turns.is_empty() {
            return turns;
        }
    }
    // Fallback to conversations_fts (user_body / agent_body chunks) when transcript.jsonl is absent
    let fts_cols = sqlite_table_columns_pub(db_path, "conversations_fts");
    if !fts_cols.is_empty() {
        let sql = format!(
            "SELECT COALESCE(user_body, '') AS user_body, COALESCE(agent_body, '') AS agent_body \
             FROM conversations_fts WHERE conversation_id = {} ORDER BY chunk_index;",
            sql_quote(conv_id)
        );
        if let Ok(Some(rows)) = query_sqlite_json_pub(db_path, &sql) {
            let mut turns = Vec::new();
            for row in rows {
                let u = clean_turn_text_unredacted_pub(
                    row.get("user_body").and_then(Value::as_str).unwrap_or(""),
                );
                if !u.is_empty() {
                    turns.push(RawTurn {
                        role: "user".to_owned(),
                        text: u,
                        tool_calls: Vec::new(),
                        files_touched: BTreeSet::new(),
                        timestamp: None,
                        tokens: None,
                    });
                }
                let a = clean_turn_text_unredacted_pub(
                    row.get("agent_body").and_then(Value::as_str).unwrap_or(""),
                );
                if !a.is_empty() {
                    turns.push(RawTurn {
                        role: "assistant".to_owned(),
                        text: a,
                        tool_calls: Vec::new(),
                        files_touched: BTreeSet::new(),
                        timestamp: None,
                        tokens: None,
                    });
                }
            }
            return turns;
        }
    }
    Vec::new()
}

fn read_antigravity_transcript_jsonl(tr_path: &Path) -> Vec<RawTurn> {
    let Ok(file) = File::open(tr_path) else {
        return Vec::new();
    };
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut turns: Vec<RawTurn> = Vec::new();

    for line_res in reader.lines() {
        let Ok(line) = line_res else { continue };
        if line.is_empty()
            || line.len() > MAX_LINE_BYTES
            || (!line.contains("USER_INPUT") && !line.contains("PLANNER_RESPONSE"))
        {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let step_type = val.get("type").and_then(Value::as_str).unwrap_or("");
        let ts = parse_rfc3339_secs(val.get("created_at").and_then(Value::as_str));

        match step_type {
            "USER_INPUT" => {
                let raw = val
                    .get("text")
                    .or_else(|| val.get("content"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let clean = clean_turn_text_unredacted_pub(raw);
                if !clean.is_empty() {
                    turns.push(RawTurn {
                        role: "user".to_owned(),
                        text: clean,
                        tool_calls: Vec::new(),
                        files_touched: BTreeSet::new(),
                        timestamp: ts,
                        tokens: None,
                    });
                }
            }
            "PLANNER_RESPONSE" => {
                let raw_text = val
                    .get("response")
                    .or_else(|| val.get("content"))
                    .or_else(|| val.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let clean = clean_turn_text_unredacted_pub(raw_text);
                let mut tool_calls = Vec::new();
                let mut files = BTreeSet::new();
                if let Some(arr) = val.get("tool_calls").and_then(Value::as_array) {
                    for tc in arr {
                        let name = tc
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("tool")
                            .to_owned();
                        let args_val = tc
                            .get("args")
                            .or_else(|| tc.get("arguments"))
                            .unwrap_or(&Value::Null);
                        extract_paths_from_tool_input_raw(args_val, &mut files);
                        let is_error =
                            tc.get("status").and_then(Value::as_str).is_some_and(|s| {
                                s.eq_ignore_ascii_case("error") || s.eq_ignore_ascii_case("failed")
                            }) || tc.get("is_error").and_then(Value::as_bool).unwrap_or(false);
                        tool_calls.push(SessionToolCall {
                            name,
                            input_summary: raw_json_value(args_val),
                            output_summary: tc
                                .get("result")
                                .or_else(|| tc.get("output"))
                                .and_then(raw_json_value),
                            is_error,
                        });
                    }
                }
                let tok = SessionTokens {
                    input: val.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
                    cache_read: val
                        .get("cache_read_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    cache_write: val
                        .get("cache_write_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    output: val
                        .get("output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                };
                if clean.is_empty() && tool_calls.is_empty() {
                    continue;
                }
                turns.push(RawTurn {
                    role: "assistant".to_owned(),
                    text: clean,
                    tool_calls,
                    files_touched: files,
                    timestamp: ts,
                    tokens: (!tok.is_empty()).then_some(tok),
                });
            }
            _ => {}
        }
    }
    turns
}

fn extract_text_from_value(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn fallback_turns_from_transcript(rec: &SessionRecord) -> Vec<RawTurn> {
    let mut turns = Vec::new();
    for line in rec.transcript.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (role, text) = if let Some(rest) = trimmed.strip_prefix("U: ") {
            ("user", rest)
        } else if let Some(rest) = trimmed.strip_prefix("A: ") {
            ("assistant", rest)
        } else {
            ("assistant", trimmed)
        };
        turns.push(RawTurn {
            role: role.to_owned(),
            text: text.to_owned(),
            tool_calls: Vec::new(),
            files_touched: BTreeSet::new(),
            timestamp: Some(rec.timestamp),
            tokens: None,
        });
    }
    turns
}
