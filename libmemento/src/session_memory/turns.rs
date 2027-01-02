//! Unified, paginated, secret-redacted turn reader for `memento sessions show`.
//!
//! Reads the live native session source (`source_path`) across every supported agent runtime
//! (Claude Code, Codex, Factory Droid, T3 Code, Hermes, Aginus, OpenClaw, Antigravity) and
//! projects conversation history into a single normalized turn schema with tool calls,
//! per-turn touched files, timestamps, and token usage.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ops_memory::{redact_secrets, sanitize_untrusted_text};

use super::parsers::{
    classify_author_kind, clean_turn_text_unredacted_pub, collect_path_mentions_pub,
    extract_preclip_marker, file_stamp, is_valid_session_file_path, parse_jsonl_line,
    query_sqlite_json_pub, read_bounded_jsonl_line, sqlite_table_columns_pub, t3_keep_message_turn,
    CodexTurnEvent, CodexTurnReducer, SessionRecord, SessionTokens, T3_TOOL_ITEM_TYPES_SQL,
};
use super::SessionHit;

const DEFAULT_SHOW_LIMIT: usize = 20;
const MAX_SHOW_LIMIT: usize = 100;
const DEFAULT_SHOW_MAX_CHARS: usize = 32_000;
const MIN_SHOW_MAX_CHARS: usize = 2_000;
const MAX_SHOW_MAX_CHARS: usize = 128_000;
const MAX_TURN_TEXT_CHARS: usize = 4_000;
const MAX_TOOL_SUMMARY_CHARS: usize = 400;
/// Bound per-turn T3 tool items materialized in a single `SessionTurn` (tools are distributed
/// across turns by ordinal/timestamp and loaded per page, NOT capped per run). If a single turn
/// exceeds this cap, `tool_calls_total` and `tool_calls_truncated: true` are emitted on that turn.
const MAX_T3_TOOLS_PER_TURN: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionToolCall {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_truncated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_truncated: Option<bool>,
    #[serde(default)]
    pub is_error: bool,
}

fn default_untrusted_session_trust() -> String {
    "untrusted_session".to_owned()
}

fn default_author_kind_human() -> String {
    "human".to_owned()
}

/// Accept either a single string (`"human"`) or an array (`["human", "assistant"]`) for `author_kind`.
pub fn deserialize_opt_string_or_vec<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    let opt = Option::<OneOrMany>::deserialize(deserializer)?;
    Ok(opt.map(|v| match v {
        OneOrMany::One(s) => s
            .split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(|x| x.to_ascii_lowercase())
            .collect(),
        OneOrMany::Many(list) => list
            .into_iter()
            .flat_map(|s| {
                s.split(',')
                    .map(str::trim)
                    .filter(|x| !x.is_empty())
                    .map(|x| x.to_ascii_lowercase())
                    .collect::<Vec<_>>()
            })
            .collect(),
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionTurn {
    /// 1-based monotonic turn index within the full session.
    pub turn_index: usize,
    /// Native message identifier from the underlying runtime (e.g. Claude `uuid`, T3 `message_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_message_id: Option<String>,
    /// Native parent message identifier when recorded (e.g. Claude `parentUuid`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_message_id: Option<String>,
    /// Normalized role: `"user"`, `"assistant"`, `"system"`, or `"tool"`.
    pub role: String,
    /// Factual authorship kind: `"human"`, `"assistant"`, `"tool"`, `"system"`, or `"synthetic"`.
    #[serde(default = "default_author_kind_human")]
    pub author_kind: String,
    /// Provenance trust boundary for downstream models (`"untrusted_session"`).
    #[serde(default = "default_untrusted_session_trust")]
    pub trust_level: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_chars: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_truncated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_preclipped: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<SessionToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls_total: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls_truncated: Option<bool>,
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
    /// Return the last `N` matching turns in chronological order without a second roundtrip.
    #[serde(default, alias = "last")]
    pub tail: Option<usize>,
    /// Optional server-side filter by `author_kind` (`"human"`, `"assistant"`, `"tool"`, `"system"`, `"synthetic"`).
    #[serde(default, deserialize_with = "deserialize_opt_string_or_vec")]
    pub author_kind: Option<Vec<String>>,
    /// Maximum turns to return in this page (default 20, clamped 1..=100).
    #[serde(default = "default_show_limit")]
    pub limit: usize,
    /// Optional character budget ceiling for the returned turns (default 32,000, floor 2,000).
    #[serde(default)]
    pub max_chars: Option<usize>,
}

impl Default for SessionShowRequest {
    fn default() -> Self {
        Self {
            id: String::new(),
            after_turn: None,
            tail: None,
            author_kind: None,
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
    /// Number of turns matching the active `author_kind` filter (equals `total_turns` when unfiltered).
    pub matched_turns: usize,
    pub returned_turns: usize,
    pub has_more: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_after_turn: Option<usize>,
    #[serde(default)]
    pub truncated: bool,
    /// Actual character budget applied after clamping `max_chars` into `[2_000, 128_000]`.
    pub effective_max_chars: usize,
    /// Why pagination stopped: `"eof"`, `"limit"`, or `"max_chars"`.
    pub stop_reason: String,
    #[serde(default = "default_untrusted_session_trust")]
    pub trust_level: String,
    pub took_ms: f64,
}

#[derive(Clone, Default)]
struct RawTurn {
    role: String,
    native_message_id: Option<String>,
    parent_message_id: Option<String>,
    author_kind: Option<String>,
    text: String,
    tool_calls: Vec<SessionToolCall>,
    files_touched: BTreeSet<String>,
    timestamp: Option<i64>,
    tokens: Option<SessionTokens>,
}

#[derive(Clone)]
struct T3MsgStub {
    message_id: Option<String>,
    parent_message_id: Option<String>,
    role: String,
    author_kind: &'static str,
    run_id: String,
    clean: String,
    ts: Option<i64>,
    created_at_ms: Option<i64>,
    owns_run_tokens: bool,
    tool_item_ids: Vec<String>,
}

struct T3CachedSession {
    db_path: PathBuf,
    thread_id: String,
    thread_stamp: String,
    has_items_table: bool,
    has_items_updated_at: bool,
    has_turn_item_id: bool,
    has_provider_turns_tables: bool,
    stubs: Vec<T3MsgStub>,
    run_tokens_cache: Mutex<HashMap<String, Option<SessionTokens>>>,
    turn_cache: Mutex<HashMap<usize, SessionTurn>>,
}

enum CachedTurnsEntry {
    Flat(Arc<Vec<RawTurn>>),
    T3(Arc<T3CachedSession>),
}

const SHOW_CACHE_MAX_ENTRIES: usize = 64;

struct ShowTurnCache {
    order: VecDeque<String>,
    entries: HashMap<String, (String, CachedTurnsEntry)>,
}

impl ShowTurnCache {
    fn new() -> Self {
        Self {
            order: VecDeque::with_capacity(SHOW_CACHE_MAX_ENTRIES + 1),
            entries: HashMap::with_capacity(SHOW_CACHE_MAX_ENTRIES + 1),
        }
    }

    fn clone_entry(entry: &CachedTurnsEntry) -> CachedTurnsEntry {
        match entry {
            CachedTurnsEntry::Flat(v) => CachedTurnsEntry::Flat(Arc::clone(v)),
            CachedTurnsEntry::T3(v) => CachedTurnsEntry::T3(Arc::clone(v)),
        }
    }

    fn touch(&mut self, src: &str) {
        if let Some(pos) = self.order.iter().position(|k| k == src) {
            if let Some(k) = self.order.remove(pos) {
                self.order.push_back(k);
            }
        }
    }

    fn get_with_stamp(&mut self, src: &str) -> Option<(String, CachedTurnsEntry)> {
        let (st, entry) = self.entries.get(src)?;
        let res = (st.clone(), Self::clone_entry(entry));
        self.touch(src);
        Some(res)
    }

    fn update_stamp(&mut self, src: &str, new_stamp: String) {
        if let Some((st, _)) = self.entries.get_mut(src) {
            *st = new_stamp;
        }
        self.touch(src);
    }

    fn insert(&mut self, src: String, stamp: String, value: CachedTurnsEntry) {
        if let Some(pos) = self.order.iter().position(|k| k == &src) {
            self.order.remove(pos);
        }
        self.entries.insert(src.clone(), (stamp, value));
        self.order.push_back(src);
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
static SHOW_CACHE_STATS_BY_ID: OnceLock<Mutex<HashMap<String, (u64, u64)>>> = OnceLock::new();

#[cfg(test)]
fn record_cache_hit_for_test(session_id: &str) {
    if let Ok(mut g) = SHOW_CACHE_STATS_BY_ID
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
    {
        g.entry(session_id.to_owned()).or_default().0 += 1;
    }
}

#[cfg(test)]
fn record_cache_miss_for_test(session_id: &str) {
    if let Ok(mut g) = SHOW_CACHE_STATS_BY_ID
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
    {
        g.entry(session_id.to_owned()).or_default().1 += 1;
    }
}

#[cfg(test)]
pub(crate) fn show_cache_stats_for_id_for_test(session_id: &str) -> (u64, u64) {
    SHOW_CACHE_STATS_BY_ID
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .ok()
        .and_then(|g| g.get(session_id).copied())
        .unwrap_or((0, 0))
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

fn clip_chars_tracked(text: &str, max: usize) -> (String, usize, bool) {
    let total = text.chars().count();
    if total <= max {
        (text.to_owned(), total, false)
    } else {
        let mut s: String = text.chars().take(max.saturating_sub(1)).collect();
        s.push('…');
        (s, total, true)
    }
}

fn redact_and_clip(text: &str, max: usize) -> String {
    redact_and_clip_tracked(text, max).0
}

fn redact_and_clip_tracked(text: &str, max: usize) -> (String, usize, bool) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return (String::new(), 0, false);
    }
    let (masked, _) = redact_secrets(trimmed);
    clip_chars_tracked(masked.trim(), max)
}

fn redact_collapse_and_clip_tracked(text: &str, max: usize) -> (String, usize, bool) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return (String::new(), 0, false);
    }
    // Mask credentials BEFORE collapsing newlines so multi-line tables keep structure,
    // and BEFORE clipping so secrets near the boundary are never left half-exposed.
    let (masked, _) = redact_secrets(trimmed);
    let collapsed = masked.split_whitespace().collect::<Vec<_>>().join(" ");
    clip_chars_tracked(&collapsed, max)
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

fn parse_rfc3339_millis(raw: Option<&str>) -> Option<i64> {
    raw.and_then(|s| DateTime::parse_from_rfc3339(s.trim()).ok())
        .map(|dt| dt.timestamp_millis())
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

/// Clear the in-memory session turn LRU cache (used by `POST /v1/runtime/unload-models`
/// and OS memory-pressure listeners). Returns the number of cached sessions evicted.
pub fn clear_show_turn_cache() -> usize {
    if let Some(cache) = SHOW_TURN_CACHE.get() {
        if let Ok(mut guard) = cache.lock() {
            let count = guard.entries.len();
            guard.entries.clear();
            guard.order.clear();
            return count;
        }
    }
    0
}

fn sanitize_turn(raw: RawTurn, turn_index: usize) -> SessionTurn {
    let (clean_raw, preclipped_orig) = extract_preclip_marker(&raw.text);
    let clean_raw = sanitize_untrusted_text(&clean_raw);
    let (text, orig_text_chars_raw, text_was_truncated_raw) =
        redact_collapse_and_clip_tracked(&clean_raw, MAX_TURN_TEXT_CHARS);
    let text_preclipped = preclipped_orig.is_some();
    let orig_text_chars =
        preclipped_orig.map_or(orig_text_chars_raw, |orig| orig.max(orig_text_chars_raw));
    let text_was_truncated = text_was_truncated_raw || text_preclipped;
    let author_kind = raw
        .author_kind
        .unwrap_or_else(|| classify_author_kind(&raw.role, &text).to_owned());

    let mut files = BTreeSet::new();
    for raw_file in raw.files_touched {
        if is_valid_session_file_path(&raw_file, true) {
            let (masked, _) = redact_secrets(&sanitize_untrusted_text(&raw_file));
            if is_valid_session_file_path(&masked, true) {
                files.insert(masked);
            }
        }
    }
    collect_path_mentions_pub(&text, &mut files);
    let tool_calls: Vec<SessionToolCall> = raw
        .tool_calls
        .into_iter()
        .map(|tc| {
            let (input_summary, input_truncated) = match tc.input_summary {
                Some(s) => {
                    let (stripped, _) = extract_preclip_marker(&s);
                    let (clipped, _, trunc) = redact_and_clip_tracked(
                        &sanitize_untrusted_text(&stripped),
                        MAX_TOOL_SUMMARY_CHARS,
                    );
                    if clipped.is_empty() {
                        (None, None)
                    } else {
                        (Some(clipped), trunc.then_some(true))
                    }
                }
                None => (None, None),
            };
            if let Some(ref inp) = input_summary {
                collect_path_mentions_pub(inp, &mut files);
            }
            let (output_summary, output_truncated) = match tc.output_summary {
                Some(s) => {
                    let (stripped, _) = extract_preclip_marker(&s);
                    let (clipped, _, trunc) = redact_and_clip_tracked(
                        &sanitize_untrusted_text(&stripped),
                        MAX_TOOL_SUMMARY_CHARS,
                    );
                    if clipped.is_empty() {
                        (None, None)
                    } else {
                        (Some(clipped), trunc.then_some(true))
                    }
                }
                None => (None, None),
            };
            SessionToolCall {
                name: redact_and_clip(&sanitize_untrusted_text(&tc.name), 120),
                input_summary,
                output_summary,
                input_truncated,
                output_truncated,
                is_error: tc.is_error,
            }
        })
        .collect();
    let files_touched: Vec<String> = files
        .into_iter()
        .filter(|p| is_valid_session_file_path(p, true))
        .map(|p| redact_secrets(&p).0)
        .filter(|p| !p.is_empty())
        .take(30)
        .collect();
    let tokens = raw.tokens.filter(|t| !t.is_empty());
    SessionTurn {
        turn_index,
        native_message_id: raw.native_message_id,
        parent_message_id: raw.parent_message_id,
        role: raw.role,
        author_kind,
        trust_level: default_untrusted_session_trust(),
        text,
        text_chars: text_was_truncated.then_some(orig_text_chars),
        text_truncated: text_was_truncated.then_some(true),
        text_preclipped: text_preclipped.then_some(true),
        tool_calls,
        tool_calls_total: None,
        tool_calls_truncated: None,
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

pub struct LoadedTurnsPage {
    pub turns: Vec<SessionTurn>,
    pub total_turns: usize,
    pub matched_turns: usize,
    pub has_more: bool,
    pub next_after_turn: Option<usize>,
    pub truncated: bool,
    pub effective_max_chars: usize,
    pub stop_reason: String,
}

fn author_kind_matches_filter(kind: &str, filter: Option<&[String]>) -> bool {
    match filter {
        None | Some([]) => true,
        Some(allowed) => allowed.iter().any(|a| a.eq_ignore_ascii_case(kind)),
    }
}

fn raw_turn_author_kind(rt: &RawTurn) -> &str {
    rt.author_kind
        .as_deref()
        .unwrap_or_else(|| classify_author_kind(&rt.role, &rt.text))
}

fn clip_single_turn_to_budget(turn: &mut SessionTurn, eff_max_chars: usize) {
    let cap = eff_max_chars.saturating_sub(256).max(256);
    let orig_chars = turn.text_chars.unwrap_or_else(|| turn.text.chars().count());
    let (clipped, _, did_clip) = clip_chars_tracked(&turn.text, cap);
    turn.text = clipped;
    if did_clip {
        turn.text_chars = Some(orig_chars);
        turn.text_truncated = Some(true);
    }
    if estimate_turn_chars(turn) > eff_max_chars && turn.tool_calls.len() > 1 {
        let orig_total = turn.tool_calls_total.unwrap_or(turn.tool_calls.len());
        while turn.tool_calls.len() > 1 && estimate_turn_chars(turn) > eff_max_chars {
            turn.tool_calls.pop();
        }
        turn.tool_calls_total = Some(orig_total);
        turn.tool_calls_truncated = Some(true);
    }
}

/// Read, sanitize, filter, paginate (forward or `--tail`), and size-cap turns for an indexed session.
pub fn load_session_turns(
    rec: &SessionRecord,
    after_turn: Option<usize>,
    tail: Option<usize>,
    author_kind_filter: Option<&[String]>,
    limit: usize,
    max_chars: Option<usize>,
) -> LoadedTurnsPage {
    let eff_limit = tail.unwrap_or(limit).clamp(1, MAX_SHOW_LIMIT);
    let eff_max_chars = max_chars
        .unwrap_or(DEFAULT_SHOW_MAX_CHARS)
        .clamp(MIN_SHOW_MAX_CHARS, MAX_SHOW_MAX_CHARS);
    let cursor = after_turn.unwrap_or(0);
    let is_tail = tail.is_some() && after_turn.is_none();

    let cached_entry = load_or_cache_entry(rec);
    if let Some(CachedTurnsEntry::T3(t3)) = cached_entry {
        return materialize_t3_page_sanitized(
            &t3,
            cursor,
            is_tail,
            author_kind_filter,
            eff_limit,
            eff_max_chars,
        );
    }

    let all_turns: Vec<RawTurn> = match cached_entry {
        Some(CachedTurnsEntry::Flat(all)) => (*all).clone(),
        Some(CachedTurnsEntry::T3(_)) => unreachable!(),
        None => fallback_turns_from_transcript(rec),
    };
    let total_turns = all_turns.len();
    let matching: Vec<(usize, &RawTurn)> = all_turns
        .iter()
        .enumerate()
        .filter(|(_, rt)| author_kind_matches_filter(raw_turn_author_kind(rt), author_kind_filter))
        .map(|(idx, rt)| (idx + 1, rt))
        .collect();
    let matched_turns = matching.len();

    let mut selected: Vec<SessionTurn> = Vec::new();
    let mut used_chars = 0usize;
    let mut truncated = false;
    let mut hit_max_chars = false;
    let mut has_more_after_page = false;

    if is_tail {
        let start = matching.len().saturating_sub(eff_limit);
        let tail_slice = &matching[start..];
        for &(turn_index, rt) in tail_slice.iter().rev() {
            let mut turn = sanitize_turn(rt.clone(), turn_index);
            let cost = estimate_turn_chars(&turn);
            if !selected.is_empty() && used_chars + cost > eff_max_chars {
                truncated = true;
                hit_max_chars = true;
                break;
            }
            if selected.is_empty() && cost > eff_max_chars {
                clip_single_turn_to_budget(&mut turn, eff_max_chars);
                truncated = true;
                hit_max_chars = true;
            }
            used_chars += estimate_turn_chars(&turn);
            selected.push(turn);
        }
        selected.reverse();
    } else {
        let after_slice: Vec<(usize, &RawTurn)> = matching
            .into_iter()
            .filter(|&(turn_index, _)| turn_index > cursor)
            .collect();
        let last_matching_turn = after_slice.last().map(|&(ti, _)| ti);
        for &(turn_index, rt) in after_slice.iter().take(eff_limit) {
            let mut turn = sanitize_turn(rt.clone(), turn_index);
            let cost = estimate_turn_chars(&turn);
            if !selected.is_empty() && used_chars + cost > eff_max_chars {
                truncated = true;
                hit_max_chars = true;
                break;
            }
            if selected.is_empty() && cost > eff_max_chars {
                clip_single_turn_to_budget(&mut turn, eff_max_chars);
                truncated = true;
                hit_max_chars = true;
            }
            used_chars += estimate_turn_chars(&turn);
            selected.push(turn);
        }
        let last_returned = selected.last().map(|t| t.turn_index);
        has_more_after_page = match (last_returned, last_matching_turn) {
            (Some(lr), Some(lm)) => lr < lm,
            _ => false,
        };
    }

    let next_after_turn = if has_more_after_page {
        selected.last().map(|t| t.turn_index)
    } else {
        None
    };
    let stop_reason = if hit_max_chars {
        "max_chars"
    } else if has_more_after_page {
        "limit"
    } else {
        "eof"
    }
    .to_owned();

    LoadedTurnsPage {
        turns: selected,
        total_turns,
        matched_turns,
        has_more: has_more_after_page,
        next_after_turn,
        truncated,
        effective_max_chars: eff_max_chars,
        stop_reason,
    }
}

fn load_or_cache_entry(rec: &SessionRecord) -> Option<CachedTurnsEntry> {
    let stamp = compute_source_stamp(rec)?;
    let src = rec.source_path.clone();
    let cache = SHOW_TURN_CACHE.get_or_init(|| Mutex::new(ShowTurnCache::new()));
    let existing = cache.lock().ok().and_then(|mut g| g.get_with_stamp(&src));
    if let Some((cached_stamp, entry)) = existing {
        if cached_stamp == stamp {
            SHOW_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            record_cache_hit_for_test(&rec.id);
            return Some(entry);
        }
        // For T3 SQLite, the shared WAL changes whenever ANY other T3 thread runs; validate this
        // thread's own indexed message/item stamp (<0.5 ms) before invalidating its cached turns.
        if let CachedTurnsEntry::T3(ref t3) = entry {
            let live_thread_stamp = compute_t3_thread_stamp(
                &t3.db_path,
                &t3.thread_id,
                t3.has_items_table,
                t3.has_items_updated_at,
            );
            if !live_thread_stamp.is_empty() && live_thread_stamp == t3.thread_stamp {
                if let Ok(mut guard) = cache.lock() {
                    guard.update_stamp(&src, stamp);
                }
                SHOW_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                #[cfg(test)]
                record_cache_hit_for_test(&rec.id);
                return Some(entry);
            }
        }
    }

    SHOW_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    record_cache_miss_for_test(&rec.id);
    let built = build_native_entry(rec)?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(src, stamp, ShowTurnCache::clone_entry(&built));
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
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = Vec::with_capacity(8 * 1024);
    let mut turns: Vec<RawTurn> = Vec::new();
    // tool_use_id -> (turn_idx, tool_call_idx) for pairing tool_result blocks
    let mut tool_index: HashMap<String, (usize, usize)> = HashMap::new();

    while let Ok(Some(ok_len)) = read_bounded_jsonl_line(&mut reader, &mut line_buf) {
        if !ok_len || line_buf.is_empty() {
            continue;
        }
        let line = String::from_utf8_lossy(&line_buf);
        if !is_droid
            && !line.contains("\"type\":\"user\"")
            && !line.contains("\"type\":\"assistant\"")
            && !line.contains("\"type\": \"user\"")
            && !line.contains("\"type\": \"assistant\"")
        {
            continue;
        }
        let Some(val) = parse_jsonl_line(&line) else {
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
        // Pi emits standalone `role: "toolResult"` messages pairing with assistant `toolCall` blocks.
        if is_droid && role == "toolResult" {
            let is_error = msg
                .get("isError")
                .or_else(|| msg.get("is_error"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let output_summary = extract_tool_result_text_raw(msg.get("content"));
            if let Some(tid) = msg
                .get("toolCallId")
                .or_else(|| msg.get("tool_call_id"))
                .and_then(Value::as_str)
            {
                if let Some(&(ti, ci)) = tool_index.get(tid) {
                    if let Some(tc) = turns.get_mut(ti).and_then(|t| t.tool_calls.get_mut(ci)) {
                        tc.output_summary = output_summary;
                        tc.is_error = is_error;
                    }
                }
            }
            continue;
        }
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
                        "tool_use" | "toolCall" => {
                            let name = item
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("tool")
                                .to_owned();
                            let raw_input = item
                                .get("input")
                                .or_else(|| item.get("arguments"))
                                .unwrap_or(&Value::Null);
                            let parsed_input = match raw_input {
                                Value::String(s) => serde_json::from_str::<Value>(s)
                                    .unwrap_or_else(|_| raw_input.clone()),
                                other => other.clone(),
                            };
                            extract_paths_from_tool_input_raw(&parsed_input, &mut files);
                            let input_summary = raw_json_value(&parsed_input);
                            let tc_idx = tool_calls.len();
                            tool_calls.push(SessionToolCall {
                                name,
                                input_summary,
                                output_summary: None,
                                input_truncated: None,
                                output_truncated: None,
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

        let native_message_id = val
            .get("uuid")
            .or_else(|| val.get("id"))
            .or_else(|| msg.get("id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let parent_message_id = val
            .get("parentUuid")
            .or_else(|| val.get("parentId"))
            .or_else(|| val.get("parent_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let tokens = msg.get("usage").and_then(extract_usage_tokens);
        let text = text_parts.join("\n");
        if text.is_empty() && tool_calls.is_empty() {
            continue;
        }
        let author_kind = Some(classify_author_kind(role, &text).to_owned());
        let turn_idx = turns.len();
        for (tid, ci) in pending_ids {
            tool_index.insert(tid, (turn_idx, ci));
        }
        turns.push(RawTurn {
            role: role.to_owned(),
            native_message_id,
            parent_message_id,
            author_kind,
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
    let mut reader = BufReader::with_capacity(64 * 1024, boxed);
    let mut line_buf = Vec::with_capacity(8 * 1024);
    let mut turns: Vec<RawTurn> = Vec::new();
    let mut tool_index: HashMap<String, (usize, usize)> = HashMap::new();
    let mut reducer = CodexTurnReducer::default();

    while let Ok(Some(ok_len)) = read_bounded_jsonl_line(&mut reader, &mut line_buf) {
        if !ok_len || line_buf.is_empty() {
            continue;
        }
        let line = String::from_utf8_lossy(&line_buf);
        let Some(val) = parse_jsonl_line(&line) else {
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
        match reducer.step_target(target) {
            CodexTurnEvent::ToolCall {
                starts_new_assistant_turn,
            } => {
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

                if starts_new_assistant_turn || turns.is_empty() {
                    turns.push(RawTurn {
                        role: "assistant".to_owned(),
                        author_kind: Some("assistant".to_owned()),
                        timestamp: ts,
                        ..Default::default()
                    });
                }
                let ti = turns.len() - 1;
                let ci = turns[ti].tool_calls.len();
                turns[ti].files_touched.extend(files);
                turns[ti].tool_calls.push(SessionToolCall {
                    name,
                    input_summary,
                    output_summary: None,
                    input_truncated: None,
                    output_truncated: None,
                    is_error: false,
                });
                if let Some(cid) = call_id {
                    tool_index.insert(cid, (ti, ci));
                }
            }
            CodexTurnEvent::ToolOutput => {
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
            }
            CodexTurnEvent::Message {
                role,
                clean_multiline,
            } => {
                let native_message_id = target
                    .get("id")
                    .or_else(|| val.get("id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let author_kind = Some(classify_author_kind(role, &clean_multiline).to_owned());
                turns.push(RawTurn {
                    role: role.to_owned(),
                    native_message_id,
                    author_kind,
                    text: clean_multiline,
                    timestamp: ts,
                    ..Default::default()
                });
            }
            CodexTurnEvent::Ignore => {}
        }
    }
    turns
}

fn sql_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

/// Fast per-thread freshness fingerprint (`msg_count|max_msg_ts|item_count|max_item_updated_at`)
/// using indexed lookups so edits to OTHER threads in the same SQLite WAL never evict this thread's
/// cache, while in-place tool item updates (`running` -> `completed`) invalidate immediately.
fn compute_t3_thread_stamp(
    db_path: &Path,
    thread_id: &str,
    has_items_table: bool,
    has_items_updated_at: bool,
) -> String {
    let tid_q = sql_quote(thread_id);
    let msg_sql = format!(
        "SELECT COUNT(*) AS cnt, COALESCE(MAX(updated_at), MAX(created_at), '') AS max_ts \
         FROM orchestration_v2_projection_messages WHERE thread_id = {tid_q};"
    );
    let (mcnt, mts) = query_sqlite_json_pub(db_path, &msg_sql)
        .ok()
        .flatten()
        .and_then(|rows| rows.into_iter().next())
        .map(|r| {
            let c = r.get("cnt").and_then(Value::as_i64).unwrap_or(0);
            let t = r
                .get("max_ts")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            (c, t)
        })
        .unwrap_or((0, String::new()));
    let (icnt, imax_ts) = if has_items_table {
        let item_sql = if has_items_updated_at {
            format!(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(updated_at), '') AS max_ts \
                 FROM orchestration_v2_projection_turn_items WHERE thread_id = {tid_q};"
            )
        } else {
            format!(
                "SELECT COUNT(*) AS cnt, '' AS max_ts \
                 FROM orchestration_v2_projection_turn_items WHERE thread_id = {tid_q};"
            )
        };
        query_sqlite_json_pub(db_path, &item_sql)
            .ok()
            .flatten()
            .and_then(|rows| rows.into_iter().next())
            .map(|r| {
                let c = r.get("cnt").and_then(Value::as_i64).unwrap_or(0);
                let t = r
                    .get("max_ts")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                (c, t)
            })
            .unwrap_or((0, String::new()))
    } else {
        (0, String::new())
    };
    format!("{mcnt}|{mts}|{icnt}|{imax_ts}")
}

fn load_t3_stubs(db_path: &Path, thread_id: &str) -> Option<T3CachedSession> {
    let tid_q = sql_quote(thread_id);
    let msg_cols = sqlite_table_columns_pub(db_path, "orchestration_v2_projection_messages");
    let streaming_filter = if msg_cols.iter().any(|c| c == "streaming") {
        "AND streaming = 0"
    } else {
        ""
    };
    let run_id_expr = if msg_cols.iter().any(|c| c == "run_id") {
        "COALESCE(run_id, '')"
    } else {
        "''"
    };
    let msg_id_expr = if msg_cols.iter().any(|c| c == "message_id") {
        "COALESCE(message_id, '')"
    } else {
        "''"
    };
    let msg_sql = format!(
        "SELECT {msg_id_expr} AS message_id, {run_id_expr} AS run_id, role, \
         COALESCE(created_at, '') AS created_at, \
         COALESCE(search_text, json_extract(payload_json, '$.text'), '') AS msg_text \
         FROM orchestration_v2_projection_messages \
         WHERE thread_id = {tid_q} {streaming_filter} AND role IN ('user', 'assistant') \
         ORDER BY created_at, rowid;"
    );
    let Ok(Some(msg_rows)) = query_sqlite_json_pub(db_path, &msg_sql) else {
        return None;
    };

    // Lightweight metadata pass over `orchestration_v2_projection_turn_items` (NO payload_json!).
    // Serves two purposes in one scan:
    //  1) builds `runs_with_items` using the exact predicate as `parse_t3_sqlite_incremental`
    //     so `turn_count == total_turns` stays 100% invariant;
    //  2) distributes each tool item to the turn that preceded it by `ordinal` (matching
    //     `user_message`/`assistant_message` rows) or `updated_at` vs `created_at` fallback.
    let item_cols = sqlite_table_columns_pub(db_path, "orchestration_v2_projection_turn_items");
    let has_items_table = !item_cols.is_empty();
    let has_items_updated_at = item_cols.iter().any(|c| c == "updated_at");
    let has_turn_item_id = item_cols.iter().any(|c| c == "turn_item_id");
    let pt_cols = sqlite_table_columns_pub(db_path, "orchestration_v2_projection_provider_turns");
    let ra_cols = sqlite_table_columns_pub(db_path, "orchestration_v2_projection_run_attempts");
    let has_provider_turns_tables = !pt_cols.is_empty() && !ra_cols.is_empty();

    struct ItemMeta {
        item_id: String,
        run_id: String,
        item_type: String,
        updated_at_ms: Option<i64>,
    }

    let mut runs_with_items: HashSet<String> = HashSet::new();
    let mut item_metas: Vec<ItemMeta> = Vec::new();
    if has_items_table {
        let id_expr = if has_turn_item_id {
            "COALESCE(turn_item_id, CAST(rowid AS TEXT))"
        } else {
            "CAST(rowid AS TEXT)"
        };
        let upd_expr = if has_items_updated_at {
            "COALESCE(updated_at, '')"
        } else {
            "''"
        };
        let ord_expr = if item_cols.iter().any(|c| c == "ordinal") {
            "ordinal, rowid"
        } else {
            "rowid"
        };
        let meta_sql = format!(
            "SELECT {id_expr} AS item_id, COALESCE(run_id, '') AS run_id, \
             COALESCE(type, '') AS item_type, {upd_expr} AS updated_at \
             FROM orchestration_v2_projection_turn_items \
             WHERE thread_id = {tid_q} \
               AND type IN ({T3_TOOL_ITEM_TYPES_SQL}, 'user_message', 'assistant_message') \
             ORDER BY {ord_expr};"
        );
        if let Ok(Some(rows)) = query_sqlite_json_pub(db_path, &meta_sql) {
            item_metas.reserve(rows.len());
            for r in rows {
                let item_id = r
                    .get("item_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let run_id = r
                    .get("run_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let item_type = r
                    .get("item_type")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let updated_at_ms =
                    parse_rfc3339_millis(r.get("updated_at").and_then(Value::as_str));
                if item_type != "user_message"
                    && item_type != "assistant_message"
                    && !run_id.is_empty()
                {
                    runs_with_items.insert(run_id.clone());
                }
                if !item_id.is_empty() {
                    item_metas.push(ItemMeta {
                        item_id,
                        run_id,
                        item_type,
                        updated_at_ms,
                    });
                }
            }
        }
    }

    let mut stubs: Vec<T3MsgStub> = Vec::with_capacity(msg_rows.len());
    let mut seen_tool_runs: HashSet<String> = HashSet::new();
    let mut msg_id_to_stub: HashMap<String, usize> = HashMap::with_capacity(msg_rows.len() * 2);
    let mut run_stubs: HashMap<String, Vec<usize>> = HashMap::new();
    let mut run_first_assistant: HashMap<String, usize> = HashMap::new();

    for row in msg_rows {
        let msg_id = row.get("message_id").and_then(Value::as_str).unwrap_or("");
        let role = row.get("role").and_then(Value::as_str).unwrap_or("");
        let run_id = row.get("run_id").and_then(Value::as_str).unwrap_or("");
        let msg_text = row.get("msg_text").and_then(Value::as_str).unwrap_or("");
        let created_raw = row.get("created_at").and_then(Value::as_str);
        let ts = parse_rfc3339_secs(created_raw);
        let created_at_ms = parse_rfc3339_millis(created_raw);
        let Some((clean, owns_run_tokens)) = t3_keep_message_turn(
            role,
            run_id,
            msg_text,
            &runs_with_items,
            &mut seen_tool_runs,
        ) else {
            continue;
        };
        let stub_idx = stubs.len();
        if !msg_id.is_empty() {
            msg_id_to_stub.insert(msg_id.to_owned(), stub_idx);
            if let Some(stripped) = msg_id.strip_prefix("message:") {
                msg_id_to_stub.insert(stripped.to_owned(), stub_idx);
            }
        }
        if !run_id.is_empty() {
            run_stubs
                .entry(run_id.to_owned())
                .or_default()
                .push(stub_idx);
            if role == "assistant" {
                run_first_assistant
                    .entry(run_id.to_owned())
                    .or_insert(stub_idx);
            }
        }
        let author_kind = classify_author_kind(role, &clean);
        let parent_message_id = stubs.last().and_then(|prev| prev.message_id.clone());
        stubs.push(T3MsgStub {
            message_id: (!msg_id.is_empty()).then(|| msg_id.to_owned()),
            parent_message_id,
            role: role.to_owned(),
            author_kind,
            run_id: run_id.to_owned(),
            clean,
            ts,
            created_at_ms,
            owns_run_tokens,
            tool_item_ids: Vec::new(),
        });
    }
    if stubs.is_empty() {
        return None;
    }

    // Distribute tool items across assistant message stubs in ordinal order so each tool appears
    // after the assistant message that preceded it (Item 6b: tool items emitted between
    // `user_message` and the first `assistant_message` of a run belong to the first assistant
    // turn, never the user turn!). Falls back to assistant timestamp order, then
    // `run_first_assistant`, and only attaches to a user stub if a run has no assistant turns.
    let mut current_assistant_by_run: HashMap<String, usize> = HashMap::new();
    let mut last_matched_assistant: Option<usize> = None;
    let mut last_matched_any: Option<usize> = None;

    for meta in item_metas {
        if meta.item_type == "user_message" || meta.item_type == "assistant_message" {
            let matched = msg_id_to_stub
                .get(&meta.item_id)
                .copied()
                .or_else(|| {
                    meta.item_id
                        .strip_prefix("turn-item:message:")
                        .and_then(|k| msg_id_to_stub.get(k).copied())
                })
                .or_else(|| {
                    meta.item_id
                        .strip_prefix("turn-item:")
                        .and_then(|k| msg_id_to_stub.get(k).copied())
                });
            if let Some(sidx) = matched {
                last_matched_any = Some(sidx);
                if meta.item_type == "assistant_message" {
                    if !meta.run_id.is_empty() {
                        current_assistant_by_run.insert(meta.run_id, sidx);
                    }
                    last_matched_assistant = Some(sidx);
                }
            }
            continue;
        }

        let target_stub = current_assistant_by_run
            .get(&meta.run_id)
            .copied()
            .or(if meta.run_id.is_empty() {
                last_matched_assistant
            } else {
                None
            })
            .or_else(|| {
                let item_ms = meta.updated_at_ms?;
                if !meta.run_id.is_empty() {
                    if let Some(candidates) = run_stubs.get(&meta.run_id) {
                        let by_ts = candidates.iter().copied().rfind(|&idx| {
                            stubs[idx].role == "assistant"
                                && stubs[idx].created_at_ms.is_some_and(|m| m <= item_ms)
                        });
                        if by_ts.is_some() {
                            return by_ts;
                        }
                    }
                } else {
                    let by_ts = stubs
                        .iter()
                        .enumerate()
                        .rfind(|(_, s)| {
                            s.role == "assistant" && s.created_at_ms.is_some_and(|m| m <= item_ms)
                        })
                        .map(|(i, _)| i);
                    if by_ts.is_some() {
                        return by_ts;
                    }
                }
                None
            })
            .or_else(|| run_first_assistant.get(&meta.run_id).copied())
            .or_else(|| run_stubs.get(&meta.run_id).and_then(|v| v.first().copied()))
            .or(last_matched_assistant)
            .or(last_matched_any)
            .unwrap_or(0);

        stubs[target_stub].tool_item_ids.push(meta.item_id);
    }

    let thread_stamp =
        compute_t3_thread_stamp(db_path, thread_id, has_items_table, has_items_updated_at);
    Some(T3CachedSession {
        db_path: db_path.to_path_buf(),
        thread_id: thread_id.to_owned(),
        thread_stamp,
        has_items_table,
        has_items_updated_at,
        has_turn_item_id,
        has_provider_turns_tables,
        stubs,
        run_tokens_cache: Mutex::new(HashMap::new()),
        turn_cache: Mutex::new(HashMap::new()),
    })
}

fn parse_raw_t3_item(item: &Value, raw_files: &mut BTreeSet<String>) -> Option<SessionToolCall> {
    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
    let status = item.get("status").and_then(Value::as_str).unwrap_or("");
    let payload_str = item
        .get("payload_json")
        .and_then(Value::as_str)
        .unwrap_or("{}");
    let payload: Value = serde_json::from_str(payload_str).unwrap_or(Value::Null);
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
                collect_path_mentions_pub(cmd, raw_files);
            }
            Some(SessionToolCall {
                name: "command_execution".to_owned(),
                input_summary: payload.get("input").and_then(raw_json_value),
                output_summary: payload.get("output").and_then(raw_json_value),
                input_truncated: None,
                output_truncated: None,
                is_error,
            })
        }
        "dynamic_tool" => {
            let name = payload
                .get("toolName")
                .or_else(|| payload.get("title"))
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            if let Some(inp) = payload.get("input") {
                extract_paths_from_tool_input_raw(inp, raw_files);
            }
            Some(SessionToolCall {
                name,
                input_summary: payload.get("input").and_then(raw_json_value),
                output_summary: payload.get("output").and_then(raw_json_value),
                input_truncated: None,
                output_truncated: None,
                is_error,
            })
        }
        "file_change" => {
            if let Some(fname) = payload.get("fileName").and_then(Value::as_str) {
                let trimmed = fname.trim();
                if !trimmed.is_empty() && !trimmed.contains("://") && !trimmed.contains('@') {
                    raw_files.insert(trimmed.to_owned());
                }
            }
            Some(SessionToolCall {
                name: "file_change".to_owned(),
                input_summary: payload.get("fileName").and_then(raw_json_value),
                output_summary: None,
                input_truncated: None,
                output_truncated: None,
                is_error,
            })
        }
        "file_search" => Some(SessionToolCall {
            name: "file_search".to_owned(),
            input_summary: payload
                .get("title")
                .or_else(|| payload.get("input"))
                .and_then(raw_json_value),
            output_summary: None,
            input_truncated: None,
            output_truncated: None,
            is_error,
        }),
        "web_search" => Some(SessionToolCall {
            name: "web_search".to_owned(),
            input_summary: payload
                .get("patterns")
                .and_then(raw_json_value)
                .or_else(|| payload.get("query").and_then(raw_json_value))
                .or_else(|| payload.get("title").and_then(raw_json_value))
                .or_else(|| payload.get("input").and_then(raw_json_value)),
            output_summary: payload
                .get("results")
                .and_then(raw_json_value)
                .or_else(|| payload.get("output").and_then(raw_json_value)),
            input_truncated: None,
            output_truncated: None,
            is_error,
        }),
        "subagent" => Some(SessionToolCall {
            name: "subagent".to_owned(),
            input_summary: payload
                .get("prompt")
                .and_then(raw_json_value)
                .or_else(|| payload.get("input").and_then(raw_json_value))
                .or_else(|| payload.get("title").and_then(raw_json_value)),
            output_summary: payload
                .get("result")
                .and_then(raw_json_value)
                .or_else(|| payload.get("output").and_then(raw_json_value)),
            input_truncated: None,
            output_truncated: None,
            is_error,
        }),
        "error" => Some(SessionToolCall {
            name: "error".to_owned(),
            input_summary: None,
            output_summary: payload
                .get("text")
                .or_else(|| payload.get("title"))
                .and_then(raw_json_value),
            input_truncated: None,
            output_truncated: None,
            is_error: true,
        }),
        _ => None,
    }
}

fn fetch_t3_items_batch(t3: &T3CachedSession, ids: &[String]) -> HashMap<String, Value> {
    let mut out = HashMap::new();
    if !t3.has_items_table || ids.is_empty() {
        return out;
    }
    let tid_q = sql_quote(&t3.thread_id);
    for chunk in ids.chunks(250) {
        let sql = if t3.has_turn_item_id {
            let in_list = chunk
                .iter()
                .map(|id| sql_quote(id))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "SELECT turn_item_id AS item_id, type, status, payload_json \
                 FROM orchestration_v2_projection_turn_items \
                 WHERE thread_id = {tid_q} AND turn_item_id IN ({in_list});"
            )
        } else {
            let in_list = chunk
                .iter()
                .filter_map(|id| id.parse::<i64>().ok().map(|n| n.to_string()))
                .collect::<Vec<_>>()
                .join(",");
            if in_list.is_empty() {
                continue;
            }
            format!(
                "SELECT CAST(rowid AS TEXT) AS item_id, type, status, payload_json \
                 FROM orchestration_v2_projection_turn_items \
                 WHERE thread_id = {tid_q} AND rowid IN ({in_list});"
            )
        };
        if let Ok(Some(rows)) = query_sqlite_json_pub(&t3.db_path, &sql) {
            for r in rows {
                if let Some(id) = r.get("item_id").and_then(Value::as_str) {
                    out.insert(id.to_owned(), r);
                }
            }
        }
    }
    out
}

fn fetch_t3_run_tokens(t3: &T3CachedSession, run_id: &str) -> Option<SessionTokens> {
    if !t3.has_provider_turns_tables || run_id.is_empty() {
        return None;
    }
    if let Ok(guard) = t3.run_tokens_cache.lock() {
        if let Some(hit) = guard.get(run_id) {
            return hit.clone();
        }
    }
    let tid_q = sql_quote(&t3.thread_id);
    let rid_q = sql_quote(run_id);
    let tok_sql = format!(
        "SELECT COALESCE(json_extract(pt.payload_json, '$.turnTokenUsage'), '') AS tok_json \
         FROM orchestration_v2_projection_provider_turns pt \
         INNER JOIN orchestration_v2_projection_run_attempts ra ON ra.attempt_id = pt.run_attempt_id \
         WHERE pt.thread_id = {tid_q} AND ra.run_id = {rid_q};"
    );
    let mut acc = SessionTokens::default();
    if let Ok(Some(trows)) = query_sqlite_json_pub(&t3.db_path, &tok_sql) {
        for r in trows {
            let tj = r.get("tok_json").and_then(Value::as_str).unwrap_or("");
            if !tj.is_empty() {
                if let Ok(v) = serde_json::from_str::<Value>(tj) {
                    if let Some(tok) = extract_usage_tokens(&v) {
                        acc.add_assign(&tok);
                    }
                }
            }
        }
    }
    let built = (!acc.is_empty()).then_some(acc);
    if let Ok(mut guard) = t3.run_tokens_cache.lock() {
        guard.insert(run_id.to_owned(), built.clone());
    }
    built
}

fn materialize_t3_page_sanitized(
    t3: &T3CachedSession,
    cursor: usize,
    is_tail: bool,
    author_kind_filter: Option<&[String]>,
    eff_limit: usize,
    eff_max_chars: usize,
) -> LoadedTurnsPage {
    let total_turns = t3.stubs.len();
    let matching_indices: Vec<usize> = t3
        .stubs
        .iter()
        .enumerate()
        .filter(|(_, stub)| author_kind_matches_filter(stub.author_kind, author_kind_filter))
        .map(|(idx, _)| idx)
        .collect();
    let matched_turns = matching_indices.len();

    let (page_indices, last_matching_turn): (Vec<usize>, Option<usize>) = if is_tail {
        let start = matching_indices.len().saturating_sub(eff_limit);
        let mut idxs: Vec<usize> = matching_indices[start..].to_vec();
        idxs.reverse();
        (idxs, matching_indices.last().map(|&i| i + 1))
    } else {
        let after_idxs: Vec<usize> = matching_indices
            .into_iter()
            .filter(|&idx| idx + 1 > cursor)
            .collect();
        let last_m = after_idxs.last().map(|&i| i + 1);
        (after_idxs.into_iter().take(eff_limit).collect(), last_m)
    };

    let mut selected: Vec<SessionTurn> = Vec::with_capacity(page_indices.len().min(32));
    let mut used_chars = 0usize;
    let mut truncated = false;
    let mut hit_max_chars = false;

    let mut win_start = 0usize;
    while win_start < page_indices.len() {
        let win_end = (win_start + 20).min(page_indices.len());
        let mut needed_ids: Vec<String> = Vec::new();
        {
            let cache_guard = t3.turn_cache.lock().ok();
            for &idx in &page_indices[win_start..win_end] {
                let stub = &t3.stubs[idx];
                let turn_index = idx + 1;
                if cache_guard
                    .as_ref()
                    .is_some_and(|g| g.contains_key(&turn_index))
                {
                    continue;
                }
                for id in stub.tool_item_ids.iter().take(MAX_T3_TOOLS_PER_TURN) {
                    needed_ids.push(id.clone());
                }
            }
        }
        let fetched_items = fetch_t3_items_batch(t3, &needed_ids);

        let mut budget_hit = false;
        for &idx in &page_indices[win_start..win_end] {
            let stub = &t3.stubs[idx];
            let turn_index = idx + 1;
            let cached_turn = t3
                .turn_cache
                .lock()
                .ok()
                .and_then(|c| c.get(&turn_index).cloned());
            let mut turn = if let Some(hit) = cached_turn {
                hit
            } else {
                let (clean_raw, preclipped_orig) = extract_preclip_marker(&stub.clean);
                let clean_raw = sanitize_untrusted_text(&clean_raw);
                let (text, orig_text_chars_raw, text_was_truncated_raw) =
                    redact_collapse_and_clip_tracked(&clean_raw, MAX_TURN_TEXT_CHARS);
                let text_preclipped = preclipped_orig.is_some();
                let orig_text_chars =
                    preclipped_orig.map_or(orig_text_chars_raw, |o| o.max(orig_text_chars_raw));
                let text_was_truncated = text_was_truncated_raw || text_preclipped;
                let mut files = BTreeSet::new();
                collect_path_mentions_pub(&text, &mut files);

                let total_turn_tools = stub.tool_item_ids.len();
                let cap_truncated = total_turn_tools > MAX_T3_TOOLS_PER_TURN;
                let mut raw_files = BTreeSet::new();
                let mut tool_calls: Vec<SessionToolCall> =
                    Vec::with_capacity(total_turn_tools.min(MAX_T3_TOOLS_PER_TURN));
                for id in stub.tool_item_ids.iter().take(MAX_T3_TOOLS_PER_TURN) {
                    if let Some(item_row) = fetched_items.get(id) {
                        if let Some(tc) = parse_raw_t3_item(item_row, &mut raw_files) {
                            let (input_summary, input_truncated) = match tc.input_summary {
                                Some(s) => {
                                    let (clipped, _, trunc) = redact_and_clip_tracked(
                                        &sanitize_untrusted_text(&s),
                                        MAX_TOOL_SUMMARY_CHARS,
                                    );
                                    if clipped.is_empty() {
                                        (None, None)
                                    } else {
                                        (Some(clipped), trunc.then_some(true))
                                    }
                                }
                                None => (None, None),
                            };
                            if let Some(ref inp) = input_summary {
                                collect_path_mentions_pub(inp, &mut files);
                            }
                            let (output_summary, output_truncated) = match tc.output_summary {
                                Some(s) => {
                                    let (clipped, _, trunc) = redact_and_clip_tracked(
                                        &sanitize_untrusted_text(&s),
                                        MAX_TOOL_SUMMARY_CHARS,
                                    );
                                    if clipped.is_empty() {
                                        (None, None)
                                    } else {
                                        (Some(clipped), trunc.then_some(true))
                                    }
                                }
                                None => (None, None),
                            };
                            tool_calls.push(SessionToolCall {
                                name: redact_and_clip(&sanitize_untrusted_text(&tc.name), 120),
                                input_summary,
                                output_summary,
                                input_truncated,
                                output_truncated,
                                is_error: tc.is_error,
                            });
                        }
                    }
                }
                for rf in raw_files {
                    if is_valid_session_file_path(&rf, true) {
                        let (masked, _) = redact_secrets(&sanitize_untrusted_text(&rf));
                        if is_valid_session_file_path(&masked, true) {
                            files.insert(masked);
                        }
                    }
                }
                let tokens = if stub.owns_run_tokens && !stub.run_id.is_empty() {
                    fetch_t3_run_tokens(t3, &stub.run_id)
                } else {
                    None
                };
                let built_turn = SessionTurn {
                    turn_index,
                    native_message_id: stub.message_id.clone(),
                    parent_message_id: stub.parent_message_id.clone(),
                    role: stub.role.clone(),
                    author_kind: stub.author_kind.to_owned(),
                    trust_level: default_untrusted_session_trust(),
                    text,
                    text_chars: text_was_truncated.then_some(orig_text_chars),
                    text_truncated: text_was_truncated.then_some(true),
                    text_preclipped: text_preclipped.then_some(true),
                    tool_calls,
                    tool_calls_total: cap_truncated.then_some(total_turn_tools),
                    tool_calls_truncated: cap_truncated.then_some(true),
                    files_touched: files
                        .into_iter()
                        .filter(|p| is_valid_session_file_path(p, true))
                        .map(|p| redact_secrets(&p).0)
                        .filter(|p| !p.is_empty())
                        .take(30)
                        .collect(),
                    timestamp: stub.ts,
                    timestamp_iso: format_iso(stub.ts),
                    tokens: tokens.filter(|t| !t.is_empty()),
                };
                if let Ok(mut guard) = t3.turn_cache.lock() {
                    if guard.len() >= 400 {
                        guard.clear();
                    }
                    guard.insert(turn_index, built_turn.clone());
                }
                built_turn
            };

            let cost = estimate_turn_chars(&turn);
            if !selected.is_empty() && used_chars + cost > eff_max_chars {
                truncated = true;
                hit_max_chars = true;
                budget_hit = true;
                break;
            }
            if selected.is_empty() && cost > eff_max_chars {
                clip_single_turn_to_budget(&mut turn, eff_max_chars);
                truncated = true;
                hit_max_chars = true;
            }
            used_chars += estimate_turn_chars(&turn);
            selected.push(turn);
        }
        if budget_hit {
            break;
        }
        win_start = win_end;
    }

    if is_tail {
        selected.reverse();
    }

    let has_more = if is_tail {
        false
    } else {
        match (selected.last().map(|t| t.turn_index), last_matching_turn) {
            (Some(lr), Some(lm)) => lr < lm,
            _ => false,
        }
    };
    let next_after_turn = if has_more {
        selected.last().map(|t| t.turn_index)
    } else {
        None
    };
    let stop_reason = if hit_max_chars {
        "max_chars"
    } else if has_more {
        "limit"
    } else {
        "eof"
    }
    .to_owned();

    LoadedTurnsPage {
        turns: selected,
        total_turns,
        matched_turns,
        has_more,
        next_after_turn,
        truncated,
        effective_max_chars: eff_max_chars,
        stop_reason,
    }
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
                        input_truncated: None,
                        output_truncated: None,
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
            ..Default::default()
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
            timestamp: ts,
            ..Default::default()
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
                    timestamp: ts,
                    ..Default::default()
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
                    timestamp: ts,
                    ..Default::default()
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
    let mut reader = BufReader::with_capacity(32 * 1024, file);
    let mut line_buf = Vec::with_capacity(8 * 1024);
    let mut turns = Vec::new();
    while let Ok(Some(ok_len)) = read_bounded_jsonl_line(&mut reader, &mut line_buf) {
        if !ok_len || line_buf.is_empty() {
            continue;
        }
        let line = String::from_utf8_lossy(&line_buf);
        let Some(val) = parse_jsonl_line(&line) else {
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
            timestamp: ts,
            ..Default::default()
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
        ..Default::default()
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
                        ..Default::default()
                    });
                }
                let a = clean_turn_text_unredacted_pub(
                    row.get("agent_body").and_then(Value::as_str).unwrap_or(""),
                );
                if !a.is_empty() {
                    turns.push(RawTurn {
                        role: "assistant".to_owned(),
                        text: a,
                        ..Default::default()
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
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = Vec::with_capacity(8 * 1024);
    let mut turns: Vec<RawTurn> = Vec::new();

    while let Ok(Some(ok_len)) = read_bounded_jsonl_line(&mut reader, &mut line_buf) {
        if !ok_len || line_buf.is_empty() {
            continue;
        }
        let line = String::from_utf8_lossy(&line_buf);
        if !line.contains("USER_INPUT") && !line.contains("PLANNER_RESPONSE") {
            continue;
        }
        let Some(val) = parse_jsonl_line(&line) else {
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
                        timestamp: ts,
                        ..Default::default()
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
                            input_truncated: None,
                            output_truncated: None,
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
                    ..Default::default()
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
            timestamp: Some(rec.timestamp),
            ..Default::default()
        });
    }
    turns
}
