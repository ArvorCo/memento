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
/// Fast-path line length threshold (512 KiB). Lines up to this size parse directly without
/// pre-stripping embedded images or giant strings.
pub(super) const MAX_LINE_BYTES: usize = 512 * 1024;
/// Upper bound on the *stripped* JSON output emitted by [`StreamingJsonlStripper`] (4 MiB) so
/// arbitrarily large JSONL lines (34+ MiB pasted screenshots, giant tool outputs) stream through
/// in O(1) RAM while pathological non-string structural garbage still cannot OOM the daemon.
const MAX_STRIPPED_JSONL_BYTES: usize = 4 * 1024 * 1024;
const OVERSIZED_JSON_BLOB_THRESHOLD: usize = 8 * 1024;
const MAX_OVERSIZED_JSON_TEXT_BYTES: usize = 32 * 1024;
const MAX_TURNS_PER_SESSION: usize = 60;

enum StreamStripState {
    Outside,
    /// Just closed a short JSON string; inspecting following bytes (after optional whitespace) to
    /// see if `:` follows (meaning the string was an object key name).
    AfterShortString {
        key_candidate: String,
    },
    /// Inside a JSON string literal `"..."`.
    InString {
        escaped: bool,
        captured: Vec<u8>,
        total_bytes: usize,
        discard_as_binary: bool,
    },
}

/// Streaming single-pass JSON string-blob stripper that consumes raw JSONL line chunks of
/// arbitrary size (34+ MiB pasted screenshots, 100+ MiB tool outputs) in O(1) memory, dropping
/// oversized image/binary string values to `""` and safely clipping giant text strings to 32 KiB
/// while preserving all surrounding JSON structure and small text fields intact.
struct StreamingJsonlStripper {
    out: Vec<u8>,
    state: StreamStripState,
    last_key: Option<String>,
    in_key_array: bool,
    overflowed: bool,
}

impl StreamingJsonlStripper {
    fn new() -> Self {
        Self {
            out: Vec::with_capacity(64 * 1024),
            state: StreamStripState::Outside,
            last_key: None,
            in_key_array: false,
            overflowed: false,
        }
    }

    fn emit_slice(&mut self, s: &[u8]) {
        if self.overflowed {
            return;
        }
        if self.out.len() + s.len() > MAX_STRIPPED_JSONL_BYTES {
            self.overflowed = true;
            self.out.clear();
            return;
        }
        self.out.extend_from_slice(s);
    }

    fn emit_byte(&mut self, b: u8) {
        if self.overflowed {
            return;
        }
        if self.out.len() >= MAX_STRIPPED_JSONL_BYTES {
            self.overflowed = true;
            self.out.clear();
            return;
        }
        self.out.push(b);
    }

    fn push(&mut self, chunk: &[u8]) {
        if self.overflowed {
            return;
        }
        let mut i = 0usize;
        while i < chunk.len() && !self.overflowed {
            match &mut self.state {
                StreamStripState::Outside => {
                    // Fast-copy structural bytes up to the next `"`, `[`, `]`, `{`, `}`, `,`
                    let b = chunk[i];
                    if b == b'"' {
                        self.state = StreamStripState::InString {
                            escaped: false,
                            captured: Vec::with_capacity(256),
                            total_bytes: 0,
                            discard_as_binary: false,
                        };
                        i += 1;
                    } else {
                        match b {
                            b'[' => {
                                if self.last_key.is_some() {
                                    self.in_key_array = true;
                                }
                            }
                            b']' => {
                                self.in_key_array = false;
                                self.last_key = None;
                            }
                            b'{' | b'}' => {
                                self.in_key_array = false;
                                self.last_key = None;
                            }
                            b',' if !self.in_key_array => {
                                self.last_key = None;
                            }
                            _ => {}
                        }
                        self.emit_byte(b);
                        i += 1;
                    }
                }
                StreamStripState::AfterShortString { .. } => {
                    let b = chunk[i];
                    if b.is_ascii_whitespace() {
                        self.emit_byte(b);
                        i += 1;
                    } else {
                        let prev = std::mem::replace(&mut self.state, StreamStripState::Outside);
                        if let StreamStripState::AfterShortString { key_candidate } = prev {
                            if b == b':' {
                                self.last_key = Some(key_candidate);
                                self.in_key_array = false;
                                self.emit_byte(b);
                                i += 1;
                            }
                            // Else leave `i` unchanged so `Outside` processes `b`
                        }
                    }
                }
                StreamStripState::InString {
                    escaped,
                    captured,
                    total_bytes,
                    discard_as_binary,
                } => {
                    // Fast inner scan for giant strings once we either discarded them as binary or
                    // already captured our 32 KiB text prefix: scan at slice speed for `\` or `"`.
                    if *discard_as_binary || *total_bytes >= MAX_OVERSIZED_JSON_TEXT_BYTES {
                        if *escaped {
                            *escaped = false;
                            *total_bytes += 1;
                            i += 1;
                            continue;
                        }
                        let rest = &chunk[i..];
                        if let Some(rel) = rest.iter().position(|&b| b == b'\\' || b == b'"') {
                            *total_bytes += rel;
                            i += rel;
                            if chunk[i] == b'\\' {
                                *escaped = true;
                                *total_bytes += 1;
                                i += 1;
                                continue;
                            }
                            // Closing unescaped `"`!
                            i += 1;
                        } else {
                            *total_bytes += rest.len();
                            break;
                        }
                    } else {
                        let mut closed = false;
                        while i < chunk.len() {
                            let b = chunk[i];
                            i += 1;
                            if *escaped {
                                *escaped = false;
                                *total_bytes += 1;
                                if captured.len() < MAX_OVERSIZED_JSON_TEXT_BYTES {
                                    captured.push(b);
                                }
                                continue;
                            }
                            if b == b'\\' {
                                *escaped = true;
                                *total_bytes += 1;
                                if captured.len() < MAX_OVERSIZED_JSON_TEXT_BYTES {
                                    captured.push(b);
                                }
                                continue;
                            }
                            if b == b'"' {
                                closed = true;
                                break;
                            }
                            *total_bytes += 1;
                            if captured.len() < MAX_OVERSIZED_JSON_TEXT_BYTES {
                                captured.push(b);
                            }
                            if *total_bytes == OVERSIZED_JSON_BLOB_THRESHOLD + 1 {
                                let head =
                                    String::from_utf8_lossy(&captured[..captured.len().min(64)]);
                                if is_binary_or_image_json_blob(self.last_key.as_deref(), &head) {
                                    *discard_as_binary = true;
                                    captured.clear();
                                    break;
                                }
                            }
                            if *total_bytes >= MAX_OVERSIZED_JSON_TEXT_BYTES {
                                break;
                            }
                        }
                        if !closed {
                            continue;
                        }
                    }

                    // String literal closed — emit stripped representation!
                    let done = std::mem::replace(&mut self.state, StreamStripState::Outside);
                    if let StreamStripState::InString {
                        captured,
                        total_bytes,
                        discard_as_binary,
                        ..
                    } = done
                    {
                        if discard_as_binary {
                            self.emit_slice(b"\"\"");
                        } else if total_bytes > MAX_OVERSIZED_JSON_TEXT_BYTES {
                            let s = String::from_utf8_lossy(&captured);
                            let safe = safe_json_string_prefix(&s, MAX_OVERSIZED_JSON_TEXT_BYTES);
                            self.emit_byte(b'"');
                            self.emit_slice(safe.as_bytes());
                            self.emit_byte(b'"');
                        } else if total_bytes <= OVERSIZED_JSON_BLOB_THRESHOLD {
                            self.emit_byte(b'"');
                            self.emit_slice(&captured);
                            self.emit_byte(b'"');
                            if captured.len() <= 64 {
                                let key_candidate = String::from_utf8_lossy(&captured).into_owned();
                                self.state = StreamStripState::AfterShortString { key_candidate };
                            }
                        } else {
                            let head = String::from_utf8_lossy(&captured[..captured.len().min(64)]);
                            if is_binary_or_image_json_blob(self.last_key.as_deref(), &head) {
                                self.emit_slice(b"\"\"");
                            } else {
                                self.emit_byte(b'"');
                                self.emit_slice(&captured);
                                self.emit_byte(b'"');
                            }
                        }
                    }
                }
            }
        }
    }

    fn finish_into(mut self, out_buf: &mut Vec<u8>) -> bool {
        if self.overflowed {
            out_buf.clear();
            return false;
        }
        // Handle an unclosed trailing string gracefully if a file was truncated mid-write.
        if let StreamStripState::InString {
            captured,
            discard_as_binary,
            ..
        } = std::mem::replace(&mut self.state, StreamStripState::Outside)
        {
            if discard_as_binary {
                self.emit_slice(b"\"\"");
            } else {
                let s = String::from_utf8_lossy(&captured);
                let safe = safe_json_string_prefix(&s, MAX_OVERSIZED_JSON_TEXT_BYTES);
                self.emit_byte(b'"');
                self.emit_slice(safe.as_bytes());
                self.emit_byte(b'"');
            }
        }
        if self.overflowed {
            out_buf.clear();
            return false;
        }
        if self.out.last() == Some(&b'\r') {
            self.out.pop();
        }
        *out_buf = self.out;
        true
    }
}

/// Read the next line from `reader` into a reused `buf`.
/// - Lines `<= MAX_LINE_BYTES` (512 KiB) take the zero-overhead fast path.
/// - Lines above 512 KiB of **any size** (including 34+ MiB base64 screenshots or giant tool
///   outputs) stream through [`StreamingJsonlStripper`] in O(1) RAM, discarding oversized image
///   and binary fields while preserving all text turns and clipped tool outputs.
///
/// Returns `Ok(None)` at EOF, `Ok(Some(false))` if even stripped JSON exceeded the safety cap,
/// or `Ok(Some(true))` when the line bytes (without trailing `\r\n`) are ready in `buf`.
pub(super) fn read_bounded_jsonl_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> std::io::Result<Option<bool>> {
    buf.clear();
    let mut saw_any = false;
    let mut stripper: Option<StreamingJsonlStripper> = None;

    loop {
        let avail = match reader.fill_buf() {
            Ok(slice) => slice,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if avail.is_empty() {
            if !saw_any {
                return Ok(None);
            }
            break;
        }
        saw_any = true;
        if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
            let chunk = &avail[..nl_pos];
            if let Some(ref mut st) = stripper {
                st.push(chunk);
            } else if buf.len() + chunk.len() <= MAX_LINE_BYTES {
                buf.extend_from_slice(chunk);
            } else {
                let mut st = StreamingJsonlStripper::new();
                st.push(buf);
                buf.clear();
                st.push(chunk);
                stripper = Some(st);
            }
            reader.consume(nl_pos + 1);
            break;
        }
        let n = avail.len();
        if let Some(ref mut st) = stripper {
            st.push(avail);
        } else if buf.len() + n <= MAX_LINE_BYTES {
            buf.extend_from_slice(avail);
        } else {
            let mut st = StreamingJsonlStripper::new();
            st.push(buf);
            buf.clear();
            st.push(avail);
            stripper = Some(st);
        }
        reader.consume(n);
    }

    if let Some(st) = stripper {
        return Ok(Some(st.finish_into(buf)));
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    Ok(Some(true))
}

fn is_binary_or_image_json_blob(key_hint: Option<&str>, inner: &str) -> bool {
    let mut head_end = inner.len().min(64);
    while head_end > 0 && !inner.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let head = &inner[..head_end];
    let head_lower = head.to_ascii_lowercase();
    if head_lower.starts_with("data:image/")
        || head_lower.starts_with("data:audio/")
        || head_lower.starts_with("data:video/")
        || head_lower.starts_with("data:application/")
        || head.starts_with("iVBORw0KGgo")
        || head.starts_with("/9j/")
        || head.starts_with("R0lGOD")
        || head.starts_with("UklGR")
        || head.starts_with("JVBERi0")
        || head.starts_with("UEsDB")
    {
        return true;
    }
    matches!(
        key_hint,
        Some(
            "image_url"
                | "images"
                | "image_data"
                | "inline_data"
                | "data"
                | "b64_json"
                | "base64"
                | "bytes"
                | "image"
                | "thumbnail"
                | "screenshot"
                | "audio"
        )
    )
}

fn safe_json_string_prefix(inner: &str, max_bytes: usize) -> &str {
    if inner.len() <= max_bytes {
        return inner;
    }
    let mut end = max_bytes;
    while end > 0 && !inner.is_char_boundary(end) {
        end -= 1;
    }
    let bytes = inner.as_bytes();
    let scan_from = end.saturating_sub(5);
    for pos in (scan_from..end).rev() {
        if bytes[pos] == b'\\' {
            let mut bs = 0usize;
            let mut k = pos;
            loop {
                bs += 1;
                if k == 0 || bytes[k - 1] != b'\\' {
                    break;
                }
                k -= 1;
            }
            if bs % 2 == 1
                && (pos + 1 == end || (bytes.get(pos + 1) == Some(&b'u') && pos + 6 > end))
            {
                end = pos;
            }
            break;
        }
    }
    &inner[..end]
}

fn strip_oversized_json_string_blobs(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len().min(64 * 1024));
    let mut i = 0usize;
    let mut last_key: Option<&str> = None;

    while i < bytes.len() {
        if bytes[i] != b'"' {
            let next_q = bytes[i..]
                .iter()
                .position(|&b| b == b'"')
                .map_or(bytes.len(), |rel| i + rel);
            out.push_str(&line[i..next_q]);
            i = next_q;
            continue;
        }
        let str_start = i + 1;
        let mut j = str_start;
        while j < bytes.len() {
            if bytes[j] == b'\\' {
                j = (j + 2).min(bytes.len());
            } else if bytes[j] == b'"' {
                break;
            } else {
                j += 1;
            }
        }
        if j >= bytes.len() {
            out.push_str(&line[i..]);
            break;
        }
        let inner = &line[str_start..j];
        let mut la = j + 1;
        while la < bytes.len() && bytes[la].is_ascii_whitespace() {
            la += 1;
        }
        let is_object_key = bytes.get(la) == Some(&b':');
        if is_object_key {
            last_key = Some(inner);
            out.push_str(&line[i..=j]);
        } else {
            let key_hint = last_key.take();
            if inner.len() <= OVERSIZED_JSON_BLOB_THRESHOLD {
                out.push_str(&line[i..=j]);
            } else if is_binary_or_image_json_blob(key_hint, inner) {
                out.push_str("\"\"");
            } else if inner.len() > MAX_OVERSIZED_JSON_TEXT_BYTES {
                out.push('"');
                out.push_str(safe_json_string_prefix(
                    inner,
                    MAX_OVERSIZED_JSON_TEXT_BYTES,
                ));
                out.push('"');
            } else {
                out.push_str(&line[i..=j]);
            }
        }
        i = j + 1;
    }
    out
}

/// Parse one JSONL line into a `serde_json::Value`. Lines above `MAX_LINE_BYTES` (e.g. user
/// prompts with pasted base64 screenshots or giant tool outputs) strip embedded binary/image
/// blobs and clip oversized string payloads before parsing so the turn text is preserved.
pub(super) fn parse_jsonl_line(line: &str) -> Option<Value> {
    if line.is_empty() {
        return None;
    }
    if line.len() <= MAX_LINE_BYTES {
        serde_json::from_str::<Value>(line).ok()
    } else {
        let stripped = strip_oversized_json_string_blobs(line);
        serde_json::from_str::<Value>(&stripped).ok()
    }
}
/// How long to wait for the program that owns a database to finish writing to it.
const SQLITE_BUSY_TIMEOUT: Duration = Duration::from_millis(500);

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTokens {
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub input: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub cache_read: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub cache_write: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub output: u64,
}

impl SessionTokens {
    pub fn is_empty(&self) -> bool {
        self.input == 0 && self.cache_read == 0 && self.cache_write == 0 && self.output == 0
    }

    pub fn add_assign(&mut self, other: &SessionTokens) {
        self.input = self.input.saturating_add(other.input);
        self.cache_read = self.cache_read.saturating_add(other.cache_read);
        self.cache_write = self.cache_write.saturating_add(other.cache_write);
        self.output = self.output.saturating_add(other.output);
    }
}

fn extract_usage_tokens_json(usage: &Value) -> Option<SessionTokens> {
    let input = usage
        .get("input_tokens")
        .or_else(|| usage.get("inputTokens"))
        .or_else(|| usage.get("prompt_tokens"))
        .or_else(|| usage.get("input"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_read = usage
        .get("cache_read_input_tokens")
        .or_else(|| usage.get("cached_input_tokens"))
        .or_else(|| usage.get("cachedInputTokens"))
        .or_else(|| usage.get("cache_read_tokens"))
        .or_else(|| usage.get("cacheReadTokens"))
        .or_else(|| usage.get("cache_read"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = usage
        .get("cache_creation_input_tokens")
        .or_else(|| usage.get("cache_write_tokens"))
        .or_else(|| usage.get("cacheCreationTokens"))
        .or_else(|| usage.get("cacheWriteTokens"))
        .or_else(|| usage.get("cache_write"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = usage
        .get("output_tokens")
        .or_else(|| usage.get("outputTokens"))
        .or_else(|| usage.get("completion_tokens"))
        .or_else(|| usage.get("output"))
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

fn normalize_status_str(raw: &str) -> Option<&'static str> {
    let l = raw.trim().to_ascii_lowercase();
    if l.is_empty() {
        return None;
    }
    if l.contains("approval") || l.contains("permission") {
        return Some("awaiting_approval");
    }
    if l.contains("awaiting_user")
        || l.contains("waiting_for_user")
        || l.contains("waiting_user")
        || l.contains("user_input")
        || l.contains("question")
        || l == "paused"
    {
        return Some("awaiting_user");
    }
    if l.contains("error") || l.contains("failed") || l == "fail" {
        return Some("error");
    }
    if l.contains("running")
        || l == "working"
        || l == "streaming"
        || l == "in_progress"
        || l == "active"
    {
        return Some("running");
    }
    if l.contains("complete")
        || l.contains("idle")
        || l == "done"
        || l == "finished"
        || l == "cancelled"
        || l == "canceled"
        || l == "interrupted"
        || l == "closed"
        || l == "archived"
    {
        return Some("completed");
    }
    None
}

fn derive_effort_from_model(model: &str) -> Option<String> {
    let lower = model.trim().to_ascii_lowercase();
    for level in ["xhigh", "high", "medium", "low", "max", "minimal"] {
        if lower.ends_with(&format!("-{level}"))
            || lower.ends_with(&format!("({level})"))
            || lower.ends_with(&format!(" {level}"))
        {
            return Some(level.to_owned());
        }
    }
    None
}

fn decode_file_uri(uri: &str) -> Option<String> {
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return None;
    }
    let raw_path = trimmed
        .strip_prefix("file://localhost")
        .or_else(|| trimmed.strip_prefix("file://"))
        .unwrap_or(trimmed);
    if raw_path.is_empty() {
        return None;
    }
    // Percent-decode `%XX` sequences into UTF-8 bytes
    let bytes = raw_path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    let decoded = String::from_utf8_lossy(&out).into_owned();
    (!decoded.is_empty()).then_some(decoded)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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
    /// Absolute working directory where the session runs (redacted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Absolute git worktree path when the session runs inside a dedicated worktree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_path: Option<String>,
    /// Model identifier when recorded by the runtime.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Reasoning effort (`low`, `medium`, `high`, `xhigh`, `max`) when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Finer lifecycle status: `running`, `awaiting_approval`, `awaiting_user`, `completed`, `error`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Cumulative token usage across the session when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<SessionTokens>,
    /// Native provider session IDs recorded by an orchestrator (e.g. T3 Code's
    /// `orchestration_v2_projection_provider_threads.payload_json $.nativeThreadRef.nativeId`)
    /// for exact 1-to-1 fusion with the underlying provider session file.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_session_ids: Vec<String>,
    /// Declared session originator / entrypoint recorded in the native session file
    /// (e.g. Claude `entrypoint: "t3-code"`, Codex `session_meta.payload.originator: "T3 Code"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub originator: Option<String>,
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

/// Extract `(main_repo_root, worktree_root)` from a path matching common worktree directory layouts
/// (`.claude/worktrees/<name>`, `.codex/worktrees/<name>`, `.worktrees/<name>`, `.git-worktrees/<name>`).
fn split_worktree_pattern(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    // Both `\` and `/` are single-byte ASCII, so byte offsets in `norm` match `trimmed` 1:1.
    let norm = trimmed.replace('\\', "/");
    for marker in [
        "/.claude/worktrees/",
        "/.codex/worktrees/",
        "/.worktrees/",
        "/.git-worktrees/",
    ] {
        if let Some(idx) = norm.find(marker) {
            if idx == 0 {
                continue;
            }
            let after = &norm[idx + marker.len()..];
            let wt_name = after.split('/').next().unwrap_or("");
            if wt_name.trim().is_empty() {
                continue;
            }
            let wt_end = idx + marker.len() + wt_name.len();
            return Some((trimmed[..idx].to_owned(), trimmed[..wt_end].to_owned()));
        }
    }
    None
}

fn parse_git_head_branch(head_path: &Path) -> Option<String> {
    let raw = fs::read_to_string(head_path).ok()?;
    let trimmed = raw.trim();
    if let Some(branch) = trimmed.strip_prefix("ref: refs/heads/") {
        let b = branch.trim();
        return (!b.is_empty()).then(|| b.to_owned());
    }
    if let Some(rest) = trimmed.strip_prefix("ref: ") {
        let b = rest.trim().rsplit('/').next().unwrap_or("").trim();
        return (!b.is_empty()).then(|| b.to_owned());
    }
    None
}

fn normalize_lexical_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Inspect `cwd` for worktree layout (by path pattern AND live `.git` file/dir) and git HEAD branch.
/// Pure lightweight filesystem reads — zero subprocess spawns.
fn detect_worktree_and_git_from_cwd(cwd: &str) -> (Option<String>, Option<String>, Option<String>) {
    let trimmed = cwd.trim();
    if trimmed.is_empty() {
        return (None, None, None);
    }
    let (pattern_main, pattern_wt) = match split_worktree_pattern(trimmed) {
        Some((m, w)) => (Some(m), Some(w)),
        None => (None, None),
    };

    // Item 8b: If `cwd` matches a worktree path whose directory was already removed, do NOT walk
    // up into the parent repository's `.git/HEAD` (the parent's current branch is not this
    // removed worktree's branch).
    if let Some(ref wt) = pattern_wt {
        if !Path::new(wt).exists() {
            return (pattern_main, pattern_wt, None);
        }
    }

    let mut fs_main: Option<String> = None;
    let mut fs_wt: Option<String> = None;
    let mut git_branch: Option<String> = None;

    let mut cur = Some(Path::new(trimmed));
    for _ in 0..8 {
        let Some(dir) = cur else { break };
        let dot_git = dir.join(".git");
        let Ok(meta) = fs::metadata(&dot_git) else {
            cur = dir.parent();
            continue;
        };
        if meta.is_file() {
            if let Ok(raw) = fs::read_to_string(&dot_git) {
                if let Some(gd_raw) = raw.lines().find_map(|l| l.trim().strip_prefix("gitdir:")) {
                    let gd_str = gd_raw.trim();
                    let gd_path = if Path::new(gd_str).is_absolute() {
                        PathBuf::from(gd_str)
                    } else {
                        normalize_lexical_path(&dir.join(gd_str))
                    };
                    git_branch = parse_git_head_branch(&gd_path.join("HEAD"));
                    let gd_norm = gd_path.to_string_lossy().replace('\\', "/");
                    let is_wt = gd_norm.contains("/.git/worktrees/")
                        || gd_norm.contains("/worktrees/")
                        || gd_path.join("commondir").is_file();
                    if is_wt {
                        fs_wt = Some(dir.to_string_lossy().into_owned());
                        // Resolve main repository root via `commondir` or `/.git/worktrees/`
                        if let Ok(common_raw) = fs::read_to_string(gd_path.join("commondir")) {
                            let common_str = common_raw.trim();
                            let common_path = if Path::new(common_str).is_absolute() {
                                PathBuf::from(common_str)
                            } else {
                                normalize_lexical_path(&gd_path.join(common_str))
                            };
                            if let Some(main_root) = common_path.parent() {
                                fs_main = Some(main_root.to_string_lossy().into_owned());
                            }
                        } else if let Some((before_git, _)) = gd_norm.split_once("/.git/worktrees/")
                        {
                            if !before_git.is_empty() {
                                fs_main = Some(before_git.to_owned());
                            }
                        }
                    } else {
                        fs_main = Some(dir.to_string_lossy().into_owned());
                    }
                }
            }
            break;
        } else if meta.is_dir() {
            // Item 8a: Record the git repository root so sessions started inside a subfolder
            // (e.g. `<repo>/packages/web`) resolve `repo` to `<repo>`, not `web`.
            fs_main = Some(dir.to_string_lossy().into_owned());
            git_branch = parse_git_head_branch(&dot_git.join("HEAD"));
            break;
        }
        cur = dir.parent();
    }

    (fs_main.or(pattern_main), fs_wt.or(pattern_wt), git_branch)
}

/// Populate missing `worktree_path`, canonical parent `repo`, and missing git `branch` from `cwd`.
fn enrich_record_from_cwd(rec: &mut SessionRecord, known_repos: &HashMap<String, String>) {
    let inspect_path = rec
        .worktree_path
        .as_deref()
        .or(rec.cwd.as_deref())
        .map(str::to_owned);
    let Some(path) = inspect_path else {
        return;
    };
    let (main_root, wt_path, git_branch) = detect_worktree_and_git_from_cwd(&path);
    if rec.worktree_path.is_none() {
        if let Some(wt) = wt_path {
            rec.worktree_path = Some(redact_secrets(&wt).0);
        }
    }
    if let Some(main) = main_root {
        let inferred = infer_repo_from_path(&main, known_repos);
        if inferred != "global" {
            rec.repo = inferred;
        }
    }
    if rec.branch.is_none() {
        if let Some(b) = git_branch {
            rec.branch = Some(redact_secrets(&b).0);
        }
    }
}

/// Infer a canonical short repository/project name from a working directory path
/// or Claude Code's dash-encoded project folder name (e.g. `-Users-alice-dev-memento`).
pub fn infer_repo_from_path(raw: &str, known_repos: &HashMap<String, String>) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "global".to_owned();
    }
    // If the path points inside a git worktree (`<repo>/.claude/worktrees/<name>` etc.),
    // resolve the repository name from `<repo>`, NEVER from the temporary worktree directory name.
    if let Some((repo_root, _)) = split_worktree_pattern(trimmed) {
        return infer_repo_from_path(&repo_root, known_repos);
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
        // Claude's `-Users-foo-projects-myrepo` folder name: strip `-claude-worktrees-<wt>` suffix first
        if last.starts_with('-') {
            let stripped = last
                .split("-claude-worktrees-")
                .next()
                .and_then(|s| s.split("-codex-worktrees-").next())
                .and_then(|s| s.split("-worktrees-").next())
                .unwrap_or(last);
            if let Some(tail) = stripped.rsplit('-').find(|seg| !seg.is_empty()) {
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
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = Vec::with_capacity(8 * 1024);

    let file_stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("claude-session");
    let parent_dir = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");
    // Claude Desktop local-agent-mode-sessions store each session in `local_<id>/audit.jsonl`;
    // never collapse distinct sessions into generic `claude::audit`.
    let is_audit_file = file_stem.eq_ignore_ascii_case("audit");
    let mut session_id = if is_audit_file && !parent_dir.is_empty() {
        parent_dir.to_owned()
    } else {
        file_stem.to_owned()
    };
    let mut resolved_audit_sid = false;
    let mut repo = if is_audit_file {
        "global".to_owned()
    } else {
        infer_repo_from_path(parent_dir, known_repos)
    };
    let mut cwd_val: Option<String> = None;
    let mut branch: Option<String> = None;
    let mut model: Option<String> = None;
    let mut effort: Option<String> = None;
    let mut originator: Option<String> = None;
    let mut tokens = SessionTokens::default();
    let mut last_stop_reason: Option<String> = None;
    let mut had_error = false;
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
    let mut actual_turn_count: usize = 0;
    let mut files_touched: BTreeSet<String> = BTreeSet::new();
    let mut parsed_ts: Option<i64> = None;
    let mut total_chars = 0usize;

    while let Ok(Some(ok_len)) = read_bounded_jsonl_line(&mut reader, &mut line_buf) {
        if !ok_len || line_buf.is_empty() {
            continue;
        }
        let line = String::from_utf8_lossy(&line_buf);
        // Fast byte prefilter: skip 90%+ of progress/snapshot/hook noise before JSON parsing!
        let maybe_turn = line.contains("\"type\":\"user\"")
            || line.contains("\"type\":\"assistant\"")
            || line.contains("\"type\": \"user\"")
            || line.contains("\"type\": \"assistant\"");
        let need_audit_sid = is_audit_file
            && !resolved_audit_sid
            && (line.contains("\"session_id\"") || line.contains("\"sessionId\""));
        let need_originator = originator.is_none() && line.contains("\"entrypoint\"");
        if !maybe_turn && !need_audit_sid && !need_originator {
            continue;
        }
        let Some(val) = parse_jsonl_line(&line) else {
            continue;
        };
        if originator.is_none() {
            if let Some(ep) = val
                .get("entrypoint")
                .or_else(|| val.get("originator"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                originator = Some(ep.to_owned());
            }
        }
        if is_audit_file && !resolved_audit_sid && !is_subagent {
            if let Some(inner_sid) = val
                .get("session_id")
                .or_else(|| val.get("sessionId"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("audit"))
            {
                session_id = inner_sid.to_owned();
                resolved_audit_sid = true;
            }
        }
        if !maybe_turn {
            continue;
        }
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
        if let Some(cwd) = val
            .get("cwd")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cwd_val = Some(cwd.to_owned());
            repo = infer_repo_from_path(cwd, known_repos);
        }
        if branch.is_none() {
            if let Some(b) = val.get("gitBranch").and_then(Value::as_str) {
                if !b.is_empty() {
                    branch = Some(b.to_owned());
                }
            }
        }
        if let Some(eff) = val
            .get("perTurnEffort")
            .or_else(|| val.get("effort"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            effort = Some(eff.to_owned());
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
        if msg_type == "assistant" {
            if let Some(m) = msg
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                model = Some(m.to_owned());
            }
            if let Some(sr) = msg.get("stop_reason").and_then(Value::as_str) {
                last_stop_reason = Some(sr.to_owned());
            }
            if let Some(usage) = msg.get("usage").and_then(extract_usage_tokens_json) {
                tokens.add_assign(&usage);
            }
        }
        if val
            .get("isApiErrorMessage")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            had_error = true;
        }
        let (text, touched, has_tool_use) = extract_anthropic_message_content(msg);
        for f in touched {
            files_touched.insert(f);
        }
        let clean_turn = clean_turn_text(&text);
        if clean_turn.is_empty() && !has_tool_use {
            continue;
        }
        actual_turn_count += 1;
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
        }
    }

    if turns.is_empty() {
        return Ok(None);
    }

    let ts = parsed_ts.unwrap_or_else(|| meta_unix_secs(&meta));
    let recent_live = (Utc::now().timestamp() - ts).abs() <= 300;
    let working = recent_live && last_stop_reason.as_deref() == Some("tool_use");
    let status = if had_error {
        Some("error".to_owned())
    } else if working {
        Some("running".to_owned())
    } else {
        Some("completed".to_owned())
    };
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
        ts,
    );
    rec.turn_count = actual_turn_count.max(rec.turn_count);
    rec.is_subagent = is_subagent || parent_session_id.is_some();
    rec.parent_session_id = parent_session_id;
    rec.working = working;
    rec.status = status;
    rec.cwd = cwd_val.map(|c| redact_secrets(&c).0);
    rec.model = model.map(|m| redact_secrets(&m).0);
    rec.effort = effort.or_else(|| rec.model.as_deref().and_then(derive_effort_from_model));
    rec.originator = originator;
    rec.tokens = (!tokens.is_empty()).then_some(tokens);
    enrich_record_from_cwd(&mut rec, known_repos);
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
    let mut reader = BufReader::with_capacity(64 * 1024, boxed_read);
    let mut line_buf = Vec::with_capacity(8 * 1024);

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
    let mut cwd_val: Option<String> = None;
    let mut branch: Option<String> = None;
    let mut model: Option<String> = None;
    let mut effort: Option<String> = None;
    let mut originator: Option<String> = None;
    let mut total_tokens: Option<SessionTokens> = None;
    let mut summed_tokens = SessionTokens::default();
    let mut seen_session_meta = false;
    let mut is_subagent = false;
    let mut parent_session_id: Option<String> = None;
    let mut first_user = String::new();
    let mut turns: Vec<String> = Vec::new();
    let mut codex_reducer = CodexTurnReducer::default();
    let mut files_touched: BTreeSet<String> = BTreeSet::new();
    let mut parsed_ts: Option<i64> = None;
    let mut total_chars = 0usize;

    let mut line_idx = 0usize;
    while let Ok(Some(ok_len)) = read_bounded_jsonl_line(&mut reader, &mut line_buf) {
        let cur_idx = line_idx;
        line_idx += 1;
        if !ok_len || line_buf.is_empty() {
            continue;
        }
        let line = String::from_utf8_lossy(&line_buf);
        let is_meta = cur_idx < 5
            || line.contains("\"session_meta\"")
            || line.contains("\"turn_context\"")
            || line.contains("\"token_usage_record\"")
            || line.contains("\"token_count\"")
            || line.contains("\"cwd\"");
        let maybe_msg = line.contains("\"role\"")
            || line.contains("\"user_message\"")
            || line.contains("\"agent_message\"")
            || line.contains("\"type\":\"message\"")
            || line.contains("\"type\": \"message\"")
            || line.contains("\"function_call\"")
            || line.contains("\"custom_tool_call\"");
        if !is_meta && !maybe_msg {
            continue;
        }
        let Some(val) = parse_jsonl_line(&line) else {
            continue;
        };
        let top_type = val.get("type").and_then(Value::as_str).unwrap_or("");
        if cur_idx == 0 && top_type != "response_item" {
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
        if top_type == "token_usage_record" {
            if let Some(m) = val
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                model = Some(m.to_owned());
            }
            if let Some(tok) = val
                .get("thread_token_usage")
                .and_then(extract_usage_tokens_json)
            {
                total_tokens = Some(tok);
            } else if let Some(tok) = val
                .get("turn_token_usage")
                .or_else(|| val.get("usage"))
                .and_then(extract_usage_tokens_json)
            {
                summed_tokens.add_assign(&tok);
            }
            continue;
        }
        // Codex v2 `session_meta` / `turn_context` / `event_msg(token_count)`
        if let Some(payload) = val.get("payload") {
            if top_type == "session_meta" {
                // Forked subagent rollouts include a second `session_meta` repeating the parent's
                // metadata; always keep the first `session_meta` as this session's identity.
                if seen_session_meta {
                    continue;
                }
                seen_session_meta = true;
                if let Some(id) = payload.get("id").and_then(Value::as_str) {
                    if !id.is_empty() && !id.starts_with("msg_") {
                        session_id = id.to_owned();
                    }
                }
                if let Some(orig) = payload
                    .get("originator")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    originator = Some(orig.to_owned());
                }
                if payload.get("parent_thread_id").is_some()
                    || payload.get("parent_session_id").is_some()
                    || payload.get("agent_role").is_some()
                    || payload
                        .get("source")
                        .and_then(Value::as_str)
                        .is_some_and(|s| s.to_ascii_lowercase().contains("subagent"))
                    || payload
                        .get("source")
                        .and_then(Value::as_object)
                        .is_some_and(|o| o.contains_key("subagent"))
                    || payload
                        .get("thread_source")
                        .and_then(Value::as_object)
                        .is_some_and(|o| o.contains_key("subagent"))
                {
                    is_subagent = true;
                }
                let extracted_parent = payload
                    .get("parent_thread_id")
                    .or_else(|| payload.get("parent_session_id"))
                    .and_then(Value::as_str)
                    .or_else(|| {
                        let sub = payload
                            .get("source")
                            .and_then(|s| s.get("subagent"))
                            .or_else(|| {
                                payload.get("thread_source").and_then(|s| s.get("subagent"))
                            });
                        sub.and_then(|s| {
                            s.get("thread_spawn")
                                .and_then(|ts| {
                                    ts.get("parent_thread_id")
                                        .or_else(|| ts.get("parent_session_id"))
                                })
                                .or_else(|| s.get("parent_thread_id"))
                                .or_else(|| s.get("parent_session_id"))
                                .and_then(Value::as_str)
                        })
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
            if top_type == "turn_context" {
                if let Some(m) = payload
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    model = Some(m.to_owned());
                }
                if let Some(e) = payload
                    .get("effort")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    effort = Some(e.to_owned());
                }
            }
            if top_type == "event_msg"
                && payload.get("type").and_then(Value::as_str) == Some("token_count")
            {
                if let Some(tok) = payload
                    .get("info")
                    .and_then(|i| i.get("total_token_usage"))
                    .and_then(extract_usage_tokens_json)
                {
                    total_tokens = Some(tok);
                }
            }
            if let Some(cwd) = payload
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                cwd_val = Some(cwd.to_owned());
                repo = infer_repo_from_path(cwd, known_repos);
            }
            if let Some(b) = payload
                .get("git")
                .and_then(|g| g.get("branch"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                branch = Some(b.to_owned());
            }
        }
        if let Some(cwd) = val
            .get("cwd")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cwd_val = Some(cwd.to_owned());
            repo = infer_repo_from_path(cwd, known_repos);
        }

        // Extract user/assistant text & tool turns via the SAME reducer used by `turns.rs`
        // so `turn_count` matches `sessions show` `total_turns` by construction (Item 6).
        let target = val.get("payload").unwrap_or(&val);
        let CodexTurnEvent::Message {
            role,
            clean_multiline,
            ..
        } = codex_reducer.step_target(target)
        else {
            continue;
        };
        let (masked, _) = redact_secrets(&clean_multiline);
        let clean = masked.split_whitespace().collect::<Vec<_>>().join(" ");
        if clean.is_empty() {
            continue;
        }
        collect_path_mentions(&clean, &mut files_touched);
        if role == "user" && first_user.is_empty() {
            first_user = truncate_chars(&clean, 140);
        }
        if turns.len() < MAX_TURNS_PER_SESSION && total_chars < MAX_DISTILLED_CHARS {
            let tag = if role == "user" { "U" } else { "A" };
            let clipped = truncate_chars(&clean, 500);
            total_chars += clipped.len();
            turns.push(format!("{tag}: {clipped}"));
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
    let ts = parsed_ts.unwrap_or_else(|| meta_unix_secs(&meta));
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
        ts,
    );
    rec.turn_count = codex_reducer.turn_count().max(rec.turn_count);
    rec.archived = archived;
    rec.status = Some("completed".to_owned());
    rec.is_subagent = is_subagent || parent_session_id.is_some();
    rec.parent_session_id = parent_session_id;
    rec.cwd = cwd_val.map(|c| redact_secrets(&c).0);
    rec.model = model.map(|m| redact_secrets(&m).0);
    rec.effort = effort.or_else(|| rec.model.as_deref().and_then(derive_effort_from_model));
    rec.originator = originator;
    rec.tokens = total_tokens.or_else(|| (!summed_tokens.is_empty()).then_some(summed_tokens));
    enrich_record_from_cwd(&mut rec, known_repos);
    Ok(Some(rec))
}

/// Parse a Factory Droid `.jsonl` session file (plus optional sibling `<id>.settings.json`).
pub fn parse_droid_jsonl(
    path: &Path,
    known_repos: &HashMap<String, String>,
) -> Result<Option<SessionRecord>> {
    parse_droid_or_pi_jsonl(path, known_repos, "droid")
}

/// Parse a Pi coding agent `.jsonl` session file (`~/.pi/agent/sessions/**/*.jsonl`).
pub fn parse_pi_jsonl(
    path: &Path,
    known_repos: &HashMap<String, String>,
) -> Result<Option<SessionRecord>> {
    parse_droid_or_pi_jsonl(path, known_repos, "pi")
}

fn parse_droid_or_pi_jsonl(
    path: &Path,
    known_repos: &HashMap<String, String>,
    agent_kind: &str,
) -> Result<Option<SessionRecord>> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    let mut reader = BufReader::with_capacity(32 * 1024, file);
    let mut line_buf = Vec::with_capacity(8 * 1024);

    let default_sid = format!("{agent_kind}-session");
    let mut session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&default_sid)
        .to_owned();
    let parent_dir = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let mut repo = infer_repo_from_path(parent_dir.trim_matches('-'), known_repos);
    let mut cwd_val: Option<String> = None;
    let mut branch: Option<String> = None;
    let mut model: Option<String> = None;
    let mut effort: Option<String> = None;
    let mut is_subagent = false;
    let mut parent_session_id: Option<String> = None;
    let mut tokens = SessionTokens::default();
    let mut title = String::new();
    let mut turns: Vec<String> = Vec::new();
    let mut actual_turn_count: usize = 0;
    let mut files_touched: BTreeSet<String> = BTreeSet::new();
    let mut parsed_ts: Option<i64> = None;
    let mut total_chars = 0usize;

    // Optional sibling `<stem>.settings.json` written by Factory Droid with model/effort/branch/tokens
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        let settings_path = path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{stem}.settings.json"));
        if let Ok(raw_s) = fs::read_to_string(&settings_path) {
            if let Ok(sv) = serde_json::from_str::<Value>(&raw_s) {
                if let Some(c) = sv
                    .get("cwd")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    cwd_val = Some(c.to_owned());
                    repo = infer_repo_from_path(c, known_repos);
                }
                if let Some(b) = sv
                    .get("gitBranch")
                    .or_else(|| sv.get("branch"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    branch = Some(b.to_owned());
                }
                if let Some(m) = sv
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    model = Some(m.to_owned());
                }
                if let Some(e) = sv
                    .get("reasoningEffort")
                    .or_else(|| sv.get("effort"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    effort = Some(e.to_owned());
                }
                if let Some(pid) = sv
                    .get("parentSessionId")
                    .or_else(|| sv.get("parent_session_id"))
                    .or_else(|| sv.get("parentId"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    parent_session_id = Some(pid.to_owned());
                    is_subagent = true;
                }
                if let Some(tok) = sv
                    .get("tokenUsage")
                    .or_else(|| sv.get("usage"))
                    .and_then(extract_usage_tokens_json)
                {
                    tokens = tok;
                }
            }
        }
    }

    while let Ok(Some(ok_len)) = read_bounded_jsonl_line(&mut reader, &mut line_buf) {
        if !ok_len || line_buf.is_empty() {
            continue;
        }
        let line = String::from_utf8_lossy(&line_buf);
        let Some(val) = parse_jsonl_line(&line) else {
            continue;
        };
        let top_type = val.get("type").and_then(Value::as_str).unwrap_or("");
        if matches!(top_type, "session_start" | "session") {
            if let Some(id) = val.get("id").and_then(Value::as_str) {
                session_id = id.to_owned();
            }
            if let Some(ts_str) = val.get("timestamp").and_then(Value::as_str) {
                if let Ok(dt) = DateTime::parse_from_rfc3339(ts_str) {
                    let ts = dt.timestamp();
                    parsed_ts = Some(parsed_ts.map_or(ts, |cur| cur.max(ts)));
                }
            }
            if let Some(t) = val.get("title").and_then(Value::as_str) {
                if !t.is_empty() && t != "New Session" {
                    title = t.to_owned();
                }
            }
            if let Some(cwd) = val
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                cwd_val = Some(cwd.to_owned());
                repo = infer_repo_from_path(cwd, known_repos);
            }
            if let Some(b) = val
                .get("gitBranch")
                .or_else(|| val.get("branch"))
                .or_else(|| val.get("git").and_then(|g| g.get("branch")))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                branch = Some(b.to_owned());
            }
            if let Some(m) = val
                .get("model")
                .or_else(|| val.get("modelId"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                model = Some(m.to_owned());
            }
            if let Some(e) = val
                .get("reasoningEffort")
                .or_else(|| val.get("effort"))
                .or_else(|| val.get("thinkingLevel"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("off"))
            {
                effort = Some(e.to_owned());
            }
            if val
                .get("isSubagent")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || val
                    .get("subagent")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
            {
                is_subagent = true;
            }
            if let Some(pid) = val
                .get("parentSessionId")
                .or_else(|| val.get("parent_session_id"))
                .or_else(|| val.get("parentId"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && *s != session_id)
            {
                parent_session_id = Some(pid.to_owned());
                is_subagent = true;
            }
            continue;
        }
        if top_type == "model_change" {
            if let Some(m) = val
                .get("modelId")
                .or_else(|| val.get("model"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                model = Some(m.to_owned());
            }
            continue;
        }
        if top_type == "thinking_level_change" {
            if let Some(lvl) = val
                .get("thinkingLevel")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("off"))
            {
                effort = Some(lvl.to_owned());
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
        if role == "assistant" {
            if let Some(m) = msg
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                model = Some(m.to_owned());
            }
            if let Some(usage) = msg.get("usage").and_then(extract_usage_tokens_json) {
                tokens.add_assign(&usage);
            }
        }
        let (text, touched, has_tool_use) = extract_anthropic_message_content(msg);
        for f in touched {
            files_touched.insert(f);
        }
        let clean = clean_turn_text(&text);
        if clean.is_empty() && !has_tool_use {
            continue;
        }
        actual_turn_count += 1;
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
        }
    }

    if turns.is_empty() {
        return Ok(None);
    }
    if title.is_empty() {
        let label = if agent_kind == "pi" { "Pi" } else { "Droid" };
        title = format!("{label} session {session_id}");
    }
    let mut rec = finalize_record(
        format!("{agent_kind}::{session_id}"),
        session_id,
        agent_kind.to_owned(),
        repo,
        title,
        turns,
        path.display().to_string(),
        None,
        branch,
        files_touched.into_iter().take(40).collect(),
        parsed_ts.unwrap_or_else(|| meta_unix_secs(&meta)),
    );
    rec.turn_count = actual_turn_count.max(rec.turn_count);
    rec.status = Some("completed".to_owned());
    rec.is_subagent = is_subagent || parent_session_id.is_some();
    rec.parent_session_id = parent_session_id;
    rec.cwd = cwd_val.map(|c| redact_secrets(&c).0);
    rec.model = model.map(|m| redact_secrets(&m).0);
    rec.effort = effort.or_else(|| rec.model.as_deref().and_then(derive_effort_from_model));
    rec.tokens = (!tokens.is_empty()).then_some(tokens);
    enrich_record_from_cwd(&mut rec, known_repos);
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
    let mut reader = BufReader::with_capacity(32 * 1024, file);
    let mut line_buf = Vec::with_capacity(8 * 1024);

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

    while let Ok(Some(ok_len)) = read_bounded_jsonl_line(&mut reader, &mut line_buf) {
        if !ok_len || line_buf.is_empty() {
            continue;
        }
        let line = String::from_utf8_lossy(&line_buf);
        let Some(val) = parse_jsonl_line(&line) else {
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
        let (text, touched, _has_tool_use) = extract_anthropic_message_content(msg);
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
    let (masked_trimmed, _) = redact_secrets(trimmed);
    let mut files_touched = BTreeSet::new();
    collect_path_mentions(&masked_trimmed, &mut files_touched);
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
        "COALESCE(json_extract(t.payload_json, '$.lineage.parentThreadId'), json_extract(t.payload_json, '$.parentThreadId'), json_extract(t.payload_json, '$.parent_thread_id'), '')"
    } else {
        "''"
    };
    let branch_expr = if has_payload_json {
        "COALESCE(json_extract(t.payload_json, '$.branch'), '')"
    } else {
        "''"
    };
    let worktree_expr = if has_payload_json {
        "COALESCE(json_extract(t.payload_json, '$.worktreePath'), '')"
    } else {
        "''"
    };
    let model_sel_expr = if has_payload_json {
        "COALESCE(json_extract(t.payload_json, '$.modelSelection'), '')"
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
    let has_run_ordinal = run_cols.iter().any(|c| c == "ordinal");
    let latest_run_status_expr = if has_runs {
        if has_run_ordinal {
            "COALESCE((SELECT r.status FROM orchestration_v2_projection_runs r WHERE r.thread_id = t.thread_id ORDER BY r.ordinal DESC LIMIT 1), '')"
        } else {
            "COALESCE((SELECT r.status FROM orchestration_v2_projection_runs r WHERE r.thread_id = t.thread_id ORDER BY r.rowid DESC LIMIT 1), '')"
        }
    } else {
        "''"
    };
    let rr_cols = sqlite_table_columns(db_path, "orchestration_v2_projection_runtime_requests");
    let pending_req_kind_expr = if rr_cols.iter().any(|c| c == "status")
        && rr_cols.iter().any(|c| c == "kind")
    {
        if rr_cols.iter().any(|c| c == "created_at") {
            "COALESCE((SELECT rr.kind FROM orchestration_v2_projection_runtime_requests rr WHERE rr.thread_id = t.thread_id AND rr.status = 'pending' ORDER BY rr.created_at DESC LIMIT 1), '')"
        } else {
            "COALESCE((SELECT rr.kind FROM orchestration_v2_projection_runtime_requests rr WHERE rr.thread_id = t.thread_id AND rr.status = 'pending' ORDER BY rr.rowid DESC LIMIT 1), '')"
        }
    } else {
        "''"
    };
    let ps_cols = sqlite_table_columns(db_path, "orchestration_v2_projection_provider_sessions");
    let ps_model_expr = if ps_cols.iter().any(|c| c == "model")
        && ps_cols.iter().any(|c| c == "thread_id")
    {
        if ps_cols.iter().any(|c| c == "updated_at") {
            "COALESCE((SELECT ps.model FROM orchestration_v2_projection_provider_sessions ps WHERE ps.thread_id = t.thread_id AND ps.model IS NOT NULL ORDER BY ps.updated_at DESC LIMIT 1), '')"
        } else {
            "COALESCE((SELECT ps.model FROM orchestration_v2_projection_provider_sessions ps WHERE ps.thread_id = t.thread_id AND ps.model IS NOT NULL ORDER BY ps.rowid DESC LIMIT 1), '')"
        }
    } else {
        "''"
    };
    let thread_filter = match &target_thread_ids {
        Some(ids) => format!("AND t.thread_id IN ({})", sql_in_list(ids)),
        None => String::new(),
    };

    // Pre-aggregate cumulative token usage per thread from orchestration_v2_projection_provider_turns
    let mut t3_tokens_by_thread: HashMap<String, SessionTokens> = HashMap::new();
    let pt_cols = sqlite_table_columns(db_path, "orchestration_v2_projection_provider_turns");
    if pt_cols.iter().any(|c| c == "payload_json") && pt_cols.iter().any(|c| c == "thread_id") {
        let pt_filter = match &target_thread_ids {
            Some(ids) => format!("WHERE thread_id IN ({})", sql_in_list(ids)),
            None => String::new(),
        };
        let pt_sql = format!(
            "SELECT thread_id, COALESCE(json_extract(payload_json, '$.turnTokenUsage'), '') AS tok_json \
             FROM orchestration_v2_projection_provider_turns {pt_filter};"
        );
        if let Ok(Some(pt_rows)) = run_sqlite_json(db_path, &pt_sql) {
            for r in pt_rows {
                let Some(tid) = r.get("thread_id").and_then(Value::as_str) else {
                    continue;
                };
                let raw_tok = r.get("tok_json").and_then(Value::as_str).unwrap_or("");
                if !raw_tok.is_empty() {
                    if let Ok(v) = serde_json::from_str::<Value>(raw_tok) {
                        if let Some(tok) = extract_usage_tokens_json(&v) {
                            t3_tokens_by_thread
                                .entry(tid.to_owned())
                                .or_default()
                                .add_assign(&tok);
                        }
                    }
                }
            }
        }
    }

    // Pre-fetch which `(thread_id, run_id)` pairs have tool items using the SAME SQL predicate
    // as `turns.rs` (`T3_TOOL_ITEM_TYPES_SQL`) so tool-only assistant turns are counted identically.
    let mut t3_runs_with_items: HashMap<String, HashSet<String>> = HashMap::new();
    let ti_cols = sqlite_table_columns(db_path, "orchestration_v2_projection_turn_items");
    if ti_cols.iter().any(|c| c == "thread_id")
        && ti_cols.iter().any(|c| c == "run_id")
        && ti_cols.iter().any(|c| c == "type")
    {
        let ti_filter = match &target_thread_ids {
            Some(ids) => format!("AND thread_id IN ({})", sql_in_list(ids)),
            None => String::new(),
        };
        let ti_sql = format!(
            "SELECT DISTINCT thread_id, COALESCE(run_id, '') AS run_id \
             FROM orchestration_v2_projection_turn_items \
             WHERE type IN ({T3_TOOL_ITEM_TYPES_SQL}) {ti_filter};"
        );
        if let Ok(Some(ti_rows)) = run_sqlite_json(db_path, &ti_sql) {
            for r in ti_rows {
                let Some(tid) = r.get("thread_id").and_then(Value::as_str) else {
                    continue;
                };
                let rid = r.get("run_id").and_then(Value::as_str).unwrap_or("");
                if !rid.is_empty() {
                    t3_runs_with_items
                        .entry(tid.to_owned())
                        .or_default()
                        .insert(rid.to_owned());
                }
            }
        }
    }

    // Pre-fetch exact native provider session IDs from `orchestration_v2_projection_provider_threads`
    // (`$.nativeThreadRef.nativeId`) so T3 <-> native session fusion uses exact keys instead of
    // time proximity heuristics.
    let mut t3_native_ids_by_thread: HashMap<String, Vec<String>> = HashMap::new();
    let pth_cols = sqlite_table_columns(db_path, "orchestration_v2_projection_provider_threads");
    if pth_cols.iter().any(|c| c == "thread_id") && pth_cols.iter().any(|c| c == "payload_json") {
        let pth_filter = match &target_thread_ids {
            Some(ids) => format!("WHERE thread_id IN ({})", sql_in_list(ids)),
            None => String::new(),
        };
        let pth_sql = format!(
            "SELECT thread_id, \
             COALESCE(json_extract(payload_json, '$.nativeThreadRef.nativeId'), '') AS native_id \
             FROM orchestration_v2_projection_provider_threads {pth_filter};"
        );
        if let Ok(Some(pth_rows)) = run_sqlite_json(db_path, &pth_sql) {
            for r in pth_rows {
                let Some(tid) = r.get("thread_id").and_then(Value::as_str) else {
                    continue;
                };
                let nid = r
                    .get("native_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                if !nid.is_empty() {
                    let list = t3_native_ids_by_thread.entry(tid.to_owned()).or_default();
                    if !list.iter().any(|x| x == nid) {
                        list.push(nid.to_owned());
                    }
                }
            }
        }
    }

    let msg_cols = sqlite_table_columns(db_path, "orchestration_v2_projection_messages");
    let msg_run_id_expr = if msg_cols.iter().any(|c| c == "run_id") {
        "COALESCE(m.run_id, '')"
    } else {
        "''"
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
  {latest_run_status_expr} AS latest_run_status,
  {pending_req_kind_expr} AS pending_req_kind,
  {parent_payload_expr} AS parent_thread_id,
  {branch_expr} AS branch,
  {worktree_expr} AS worktree_path,
  {model_sel_expr} AS model_selection_json,
  {ps_model_expr} AS ps_model,
  COALESCE(p.title, '') AS project_title,
  COALESCE(p.workspace_root, '') AS workspace_root,
  {msg_run_id_expr} AS run_id,
  m.role,
  COALESCE(m.search_text, json_extract(m.payload_json, '$.text'), '') AS msg_text
FROM orchestration_v2_projection_threads t
LEFT JOIN projection_projects p ON p.project_id = t.project_id
JOIN orchestration_v2_projection_messages m ON m.thread_id = t.thread_id
WHERE t.deleted_at IS NULL
  {thread_filter}
  AND m.streaming = 0
  AND m.role IN ('user', 'assistant')
ORDER BY t.thread_id, m.created_at, m.rowid;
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
        cwd: Option<String>,
        worktree_path: Option<String>,
        branch: Option<String>,
        model: Option<String>,
        effort: Option<String>,
        status: Option<String>,
        updated_at: i64,
        archived: bool,
        working: bool,
        parent_thread_id: Option<String>,
        turns: Vec<String>,
        actual_turn_count: usize,
        seen_tool_runs: HashSet<String>,
        files: BTreeSet<String>,
        chars: usize,
    }
    let mut by_thread: HashMap<String, Acc> = HashMap::new();
    let empty_runs: HashSet<String> = HashSet::new();

    for row in rows {
        let Some(tid) = row.get("thread_id").and_then(Value::as_str) else {
            continue;
        };
        let role = row.get("role").and_then(Value::as_str).unwrap_or("");
        let run_id = row.get("run_id").and_then(Value::as_str).unwrap_or("");
        let msg = row.get("msg_text").and_then(Value::as_str).unwrap_or("");
        let runs_set = t3_runs_with_items.get(tid).unwrap_or(&empty_runs);
        let acc_exists = by_thread.contains_key(tid);
        if !acc_exists {
            // Fast pre-check before constructing `Acc` for empty rows without tool items
            let mut probe_seen = HashSet::new();
            if t3_keep_message_turn(role, run_id, msg, runs_set, &mut probe_seen).is_none() {
                continue;
            }
        }
        let acc = by_thread.entry(tid.to_owned()).or_insert_with(|| {
            let ws = row
                .get("workspace_root")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            let wt = row
                .get("worktree_path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let cwd = wt
                .clone()
                .or_else(|| (!ws.is_empty()).then(|| ws.to_owned()));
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
            let branch = row
                .get("branch")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let mut model: Option<String> = None;
            let mut effort: Option<String> = None;
            let ms_raw = row
                .get("model_selection_json")
                .and_then(Value::as_str)
                .unwrap_or("");
            if !ms_raw.is_empty() {
                if let Ok(ms_val) = serde_json::from_str::<Value>(ms_raw) {
                    model = ms_val
                        .get("model")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                    effort = ms_val
                        .get("options")
                        .and_then(|o| {
                            o.get("reasoningEffort")
                                .or_else(|| o.get("effort"))
                                .or_else(|| o.get("reasoning_effort"))
                                .and_then(Value::as_str)
                        })
                        .or_else(|| {
                            ms_val
                                .get("reasoningEffort")
                                .or_else(|| ms_val.get("effort"))
                                .and_then(Value::as_str)
                        })
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                }
            }
            if model.is_none() {
                model = row
                    .get("ps_model")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
            }
            if effort.is_none() {
                effort = model.as_deref().and_then(derive_effort_from_model);
            }
            let ts = row
                .get("updated_at")
                .and_then(Value::as_str)
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.timestamp())
                .unwrap_or(0);
            let archived = row.get("is_archived").and_then(Value::as_i64).unwrap_or(0) != 0;
            let run_working = row.get("is_working").and_then(Value::as_i64).unwrap_or(0) != 0;
            let pending_req = row
                .get("pending_req_kind")
                .and_then(Value::as_str)
                .unwrap_or("");
            let latest_run_status = row
                .get("latest_run_status")
                .and_then(Value::as_str)
                .unwrap_or("");
            let status_str = if !archived && !pending_req.is_empty() {
                normalize_status_str(pending_req).unwrap_or("awaiting_user")
            } else if !archived && run_working {
                "running"
            } else {
                normalize_status_str(latest_run_status).unwrap_or("completed")
            };
            let working = !archived
                && matches!(
                    status_str,
                    "running" | "awaiting_approval" | "awaiting_user"
                );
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
                cwd,
                worktree_path: wt,
                branch,
                model,
                effort,
                status: Some(status_str.to_owned()),
                updated_at: ts,
                archived,
                working,
                parent_thread_id,
                turns: Vec::new(),
                actual_turn_count: 0,
                seen_tool_runs: HashSet::new(),
                files: BTreeSet::new(),
                chars: 0,
            }
        });
        let Some((clean_multiline, _owns_tools)) =
            t3_keep_message_turn(role, run_id, msg, runs_set, &mut acc.seen_tool_runs)
        else {
            continue;
        };
        acc.actual_turn_count += 1;
        if !clean_multiline.is_empty() {
            let (masked, _) = redact_secrets(&clean_multiline);
            let clean = masked.split_whitespace().collect::<Vec<_>>().join(" ");
            if !clean.is_empty() {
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

    let mut out = Vec::with_capacity(by_thread.len());
    for (tid, acc) in by_thread {
        if acc.turns.is_empty() && acc.actual_turn_count == 0 {
            continue;
        }
        let title_clean = clean_turn_text(&acc.title);
        let title = if title_clean.is_empty() {
            acc.turns
                .first()
                .map(|t| {
                    t.trim_start_matches("U: ")
                        .trim_start_matches("A: ")
                        .to_owned()
                })
                .unwrap_or_else(|| format!("T3 session {tid}"))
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
            acc.branch,
            acc.files.into_iter().take(40).collect(),
            acc.updated_at,
        );
        rec.archived = acc.archived;
        rec.working = acc.working;
        rec.status = acc.status;
        rec.turn_count = acc.actual_turn_count.max(rec.turn_count);
        rec.is_subagent = is_subagent;
        rec.parent_session_id = acc.parent_thread_id;
        rec.cwd = acc.cwd.map(|c| redact_secrets(&c).0);
        rec.worktree_path = acc.worktree_path.map(|w| redact_secrets(&w).0);
        rec.model = acc.model.map(|m| redact_secrets(&m).0);
        rec.effort = acc.effort;
        rec.tokens = t3_tokens_by_thread.remove(&tid).filter(|t| !t.is_empty());
        rec.native_session_ids = t3_native_ids_by_thread.remove(&tid).unwrap_or_default();
        enrich_record_from_cwd(&mut rec, known_repos);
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
    let cwd_expr = match (has("cwd"), has("git_repo_root")) {
        (true, true) => "COALESCE(NULLIF(s.cwd, ''), s.git_repo_root, '')",
        (true, false) => "COALESCE(s.cwd, '')",
        (false, true) => "COALESCE(s.git_repo_root, '')",
        (false, false) => "''",
    };
    let model_expr = if has("model") {
        "COALESCE(s.model, '')"
    } else {
        "''"
    };
    let model_cfg_expr = if has("model_config") {
        "COALESCE(s.model_config, '')"
    } else {
        "''"
    };
    let end_reason_expr = if has("end_reason") {
        "COALESCE(s.end_reason, '')"
    } else {
        "''"
    };
    let in_tok_expr = if has("input_tokens") {
        "CAST(COALESCE(s.input_tokens, 0) AS INTEGER)"
    } else {
        "0"
    };
    let out_tok_expr = if has("output_tokens") {
        "CAST(COALESCE(s.output_tokens, 0) AS INTEGER)"
    } else {
        "0"
    };
    let cr_tok_expr = if has("cache_read_tokens") {
        "CAST(COALESCE(s.cache_read_tokens, 0) AS INTEGER)"
    } else {
        "0"
    };
    let cw_tok_expr = if has("cache_write_tokens") {
        "CAST(COALESCE(s.cache_write_tokens, 0) AS INTEGER)"
    } else {
        "0"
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

    let msg_cols = sqlite_table_columns(db_path, "messages");
    let msg_tc_expr = if msg_cols.iter().any(|c| c == "tool_calls") {
        "COALESCE(m.tool_calls, '')"
    } else {
        "''"
    };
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
  {cwd_expr} AS cwd_path,
  {branch_expr} AS branch,
  {model_expr} AS model,
  {model_cfg_expr} AS model_config,
  {end_reason_expr} AS end_reason,
  {in_tok_expr} AS input_tokens,
  {cr_tok_expr} AS cache_read_tokens,
  {cw_tok_expr} AS cache_write_tokens,
  {out_tok_expr} AS output_tokens,
  {ts_expr} AS updated_at,
  {archived_expr} AS is_archived,
  {ended_null_expr} AS is_open,
  COALESCE(m.role, '') AS role,
  COALESCE(m.content, '') AS msg_text,
  {msg_tc_expr} AS tool_calls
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
        cwd: Option<String>,
        branch: Option<String>,
        model: Option<String>,
        effort: Option<String>,
        end_reason: String,
        tokens: SessionTokens,
        updated_at: i64,
        archived: bool,
        is_open: bool,
        turns: Vec<String>,
        actual_turn_count: usize,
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
        let tc_raw = row.get("tool_calls").and_then(Value::as_str).unwrap_or("");
        let has_tool_calls = !tc_raw.is_empty()
            && serde_json::from_str::<Value>(tc_raw)
                .ok()
                .and_then(|v| v.as_array().map(|a| !a.is_empty()))
                .unwrap_or(false);
        let clean = clean_turn_text(msg);
        if clean.is_empty() && !has_tool_calls {
            continue;
        }
        let acc = by_session.entry(sid.to_owned()).or_insert_with(|| {
            let rp = row.get("repo_path").and_then(Value::as_str).unwrap_or("");
            let cwd = row
                .get("cwd_path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let repo = if !rp.is_empty() {
                infer_repo_from_path(rp, known_repos)
            } else {
                "global".to_owned()
            };
            let b = row
                .get("branch")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let model = row
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let effort = row
                .get("model_config")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                .and_then(|v| {
                    v.get("reasoning_effort")
                        .or_else(|| v.get("reasoningEffort"))
                        .or_else(|| v.get("effort"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                })
                .or_else(|| model.as_deref().and_then(derive_effort_from_model));
            let tokens = SessionTokens {
                input: row.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
                cache_read: row
                    .get("cache_read_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                cache_write: row
                    .get("cache_write_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                output: row
                    .get("output_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            };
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
                cwd,
                branch: b,
                model,
                effort,
                end_reason: row
                    .get("end_reason")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                tokens,
                updated_at: ts,
                archived,
                is_open,
                turns: Vec::new(),
                actual_turn_count: 0,
                files: BTreeSet::new(),
                chars: 0,
            }
        });
        acc.actual_turn_count += 1;
        if !clean.is_empty() {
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
        let status = if normalize_status_str(&acc.end_reason) == Some("error") {
            Some("error".to_owned())
        } else if working {
            Some("running".to_owned())
        } else if !acc.archived && acc.is_open {
            Some("awaiting_user".to_owned())
        } else {
            Some("completed".to_owned())
        };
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
        rec.status = status;
        rec.turn_count = acc.actual_turn_count.max(rec.turn_count);
        rec.is_subagent = is_subagent;
        rec.parent_session_id = acc.parent_session_id;
        rec.cwd = acc.cwd.map(|c| redact_secrets(&c).0);
        rec.model = acc.model.map(|m| redact_secrets(&m).0);
        rec.effort = acc.effort;
        rec.tokens = (!acc.tokens.is_empty()).then_some(acc.tokens);
        enrich_record_from_cwd(&mut rec, known_repos);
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
                let (text, touched, _has_tool_use) = extract_anthropic_message_content(msg_val);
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
        rec.status = Some(if acc.working {
            "running".to_owned()
        } else {
            "completed".to_owned()
        });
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
    let has = |name: &str| cols.iter().any(|c| c == name);
    let status_expr = if has("status") {
        "COALESCE(s.status, '')"
    } else {
        "''"
    };
    let cwd_expr = {
        let mut parts: Vec<&str> = Vec::new();
        if has("cwd") {
            parts.push("NULLIF(s.cwd, '')");
        }
        if has("project_path") {
            parts.push("NULLIF(s.project_path, '')");
        }
        if has("workspace_root") {
            parts.push("NULLIF(s.workspace_root, '')");
        }
        if parts.is_empty() {
            "''".to_owned()
        } else {
            format!("COALESCE({}, '')", parts.join(", "))
        }
    };
    let project_name_expr = if has("project_name") {
        "COALESCE(s.project_name, '')"
    } else {
        "''"
    };
    let wt_expr = if has("worktree_path") {
        "COALESCE(s.worktree_path, '')"
    } else {
        "''"
    };
    let branch_expr = match (has("branch"), has("git_branch")) {
        (true, true) => "COALESCE(NULLIF(s.branch, ''), s.git_branch, '')",
        (true, false) => "COALESCE(s.branch, '')",
        (false, true) => "COALESCE(s.git_branch, '')",
        (false, false) => "''",
    };
    let model_expr = match (has("model"), has("model_name")) {
        (true, true) => "COALESCE(NULLIF(s.model, ''), s.model_name, '')",
        (true, false) => "COALESCE(s.model, '')",
        (false, true) => "COALESCE(s.model_name, '')",
        (false, false) => "''",
    };
    let effort_expr = {
        let mut parts: Vec<&str> = Vec::new();
        if has("effort") {
            parts.push("NULLIF(s.effort, '')");
        }
        if has("effort_level") {
            parts.push("NULLIF(s.effort_level, '')");
        }
        if has("reasoning_effort") {
            parts.push("NULLIF(s.reasoning_effort, '')");
        }
        if parts.is_empty() {
            "''".to_owned()
        } else {
            format!("COALESCE({}, '')", parts.join(", "))
        }
    };
    let parent_expr = if has("parent_session_id") {
        "COALESCE(s.parent_session_id, '')"
    } else {
        "''"
    };
    let in_tok_expr = if has("input_tokens") {
        "CAST(COALESCE(s.input_tokens, 0) AS INTEGER)"
    } else {
        "0"
    };
    let cr_tok_expr = if has("cache_read_tokens") {
        "CAST(COALESCE(s.cache_read_tokens, 0) AS INTEGER)"
    } else {
        "0"
    };
    let cw_tok_expr = if has("cache_write_tokens") {
        "CAST(COALESCE(s.cache_write_tokens, 0) AS INTEGER)"
    } else {
        "0"
    };
    let out_tok_expr = if has("output_tokens") {
        "CAST(COALESCE(s.output_tokens, 0) AS INTEGER)"
    } else {
        "0"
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
  {cwd_expr} AS cwd,
  {project_name_expr} AS project_name,
  {wt_expr} AS worktree_path,
  {branch_expr} AS branch,
  {model_expr} AS model,
  {effort_expr} AS effort,
  {parent_expr} AS parent_session_id,
  {in_tok_expr} AS input_tokens,
  {cr_tok_expr} AS cache_read_tokens,
  {cw_tok_expr} AS cache_write_tokens,
  {out_tok_expr} AS output_tokens,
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
        project_name: String,
        cwd: Option<String>,
        worktree_path: Option<String>,
        branch: Option<String>,
        model: Option<String>,
        effort: Option<String>,
        parent_session_id: Option<String>,
        tokens: SessionTokens,
        status_raw: String,
        archived: bool,
        updated_at: i64,
        turns: Vec<String>,
        actual_turn_count: usize,
        files: BTreeSet<String>,
        chars: usize,
    }
    let mut by_session: HashMap<String, Acc> = HashMap::new();

    for row in rows {
        let Some(sid) = row.get("session_id").and_then(Value::as_str) else {
            continue;
        };
        let acc = by_session.entry(sid.to_owned()).or_insert_with(|| {
            let status_raw = row
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let archived = matches!(status_raw.as_str(), "archived" | "deleted" | "closed");
            let model = row
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let effort = row
                .get("effort")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| model.as_deref().and_then(derive_effort_from_model));
            let wt = row
                .get("worktree_path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let cwd = wt.clone().or_else(|| {
                row.get("cwd")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            });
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
                project_name: row
                    .get("project_name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_owned(),
                cwd,
                worktree_path: wt,
                branch: row
                    .get("branch")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
                model,
                effort,
                parent_session_id: row
                    .get("parent_session_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && *s != sid)
                    .map(str::to_owned),
                tokens: SessionTokens {
                    input: row.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
                    cache_read: row
                        .get("cache_read_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    cache_write: row
                        .get("cache_write_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    output: row
                        .get("output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                },
                status_raw,
                archived,
                updated_at: row.get("updated_at").and_then(Value::as_i64).unwrap_or(0),
                turns: Vec::new(),
                actual_turn_count: 0,
                files: BTreeSet::new(),
                chars: 0,
            }
        });
        let role = row.get("role").and_then(Value::as_str).unwrap_or("");
        let msg = row.get("msg_text").and_then(Value::as_str).unwrap_or("");
        let clean = clean_turn_text(msg);
        if !clean.is_empty() {
            if matches!(role, "user" | "assistant" | "system") {
                acc.actual_turn_count += 1;
            }
            if acc.turns.len() < MAX_TURNS_PER_SESSION && acc.chars < MAX_DISTILLED_CHARS {
                collect_path_mentions(&clean, &mut acc.files);
                let tag = if role == "user" { "U" } else { "A" };
                let clipped = truncate_chars(&clean, 500);
                acc.chars += clipped.len();
                acc.turns.push(format!("{tag}: {clipped}"));
            }
        }
    }

    let now_ts = Utc::now().timestamp();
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
        // Aginus defaults `status` to `'active'` even on idle sessions from days ago; only treat
        // `'active'` as live when updated within the last 10 minutes.
        let is_recent_live = (now_ts - ts).abs() <= 600;
        let norm_status = match normalize_status_str(&acc.status_raw) {
            Some("running") if acc.status_raw == "active" && !is_recent_live => "completed",
            Some(s) => s,
            None => "completed",
        };
        let working = !acc.archived
            && matches!(
                norm_status,
                "running" | "awaiting_approval" | "awaiting_user"
            );
        let repo = acc
            .cwd
            .as_deref()
            .map(|c| infer_repo_from_path(c, &HashMap::new()))
            .filter(|r| r != "global")
            .or_else(|| {
                (!acc.project_name.is_empty() && !acc.project_name.eq_ignore_ascii_case("vault"))
                    .then(|| acc.project_name.clone())
            })
            .unwrap_or_else(|| "aginus".to_owned());
        let mut rec = finalize_record(
            format!("aginus::{}::{sid}", acc.bot_id),
            sid.clone(),
            format!("aginus/{}", acc.bot_id),
            repo,
            truncate_chars(&acc.title, 140),
            acc.turns,
            format!("{}#session:{sid}", db_path.display()),
            None,
            acc.branch,
            acc.files.into_iter().take(30).collect(),
            ts,
        );
        rec.archived = acc.archived;
        rec.working = working;
        rec.status = Some(norm_status.to_owned());
        rec.turn_count = if acc.actual_turn_count > 0 {
            acc.actual_turn_count
        } else {
            rec.turn_count
        };
        rec.is_subagent = acc.parent_session_id.is_some();
        rec.parent_session_id = acc.parent_session_id;
        rec.cwd = acc.cwd.map(|c| redact_secrets(&c).0);
        rec.worktree_path = acc.worktree_path.map(|w| redact_secrets(&w).0);
        rec.model = acc.model.map(|m| redact_secrets(&m).0);
        rec.effort = acc.effort;
        rec.tokens = (!acc.tokens.is_empty()).then_some(acc.tokens);
        enrich_record_from_cwd(&mut rec, &HashMap::new());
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

/// Row-level incremental **Antigravity** standalone SQLite parser (`~/.gemini/antigravity/conversation_summaries.db`,
/// `~/.gemini/antigravity-cli/conversation_summaries.db`, `~/.gemini/antigravity-ide/conversation_summaries.db`)
/// combined with `<db_dir>/brain/<id>/.system_generated/logs/transcript.jsonl` for turns, model, and tokens.
pub fn parse_antigravity_sqlite_incremental(
    db_path: &Path,
    known_repos: &HashMap<String, String>,
    since_ts: Option<i64>,
    prev_row_stamps: Option<&HashMap<String, String>>,
) -> Result<IncrementalDbBatch> {
    if !db_path.is_file() {
        return Ok(IncrementalDbBatch::default());
    }
    let cols = sqlite_table_columns(db_path, "conversation_summaries");
    if cols.is_empty() {
        return Ok(IncrementalDbBatch::default());
    }
    let has = |c: &str| cols.iter().any(|x| x == c);
    let status_expr = if has("status") {
        "COALESCE(status, '')"
    } else {
        "''"
    };
    let parent_expr = if has("parent_conversation_id") {
        "COALESCE(parent_conversation_id, '')"
    } else {
        "''"
    };
    let idle_expr = if has("not_fully_idle") {
        "COALESCE(not_fully_idle, 0)"
    } else {
        "0"
    };
    let killed_expr = if has("killed") {
        "COALESCE(killed, 0)"
    } else {
        "0"
    };
    let ws_expr = if has("workspace_uris") {
        "COALESCE(workspace_uris, '')"
    } else {
        "''"
    };

    let meta_sql = format!(
        "SELECT conversation_id, COALESCE(last_modified_time, '') AS upd, {status_expr} AS status, \
         COALESCE(step_count, 0) AS steps, {idle_expr} AS not_idle, {killed_expr} AS killed \
         FROM conversation_summaries;"
    );
    let mut full_replace = true;
    let mut deleted_ids: Vec<String> = Vec::new();
    let mut target_cids: Option<Vec<String>> = None;
    let mut row_stamps: HashMap<String, String> = HashMap::new();

    if let Some(mrows) = run_sqlite_json(db_path, &meta_sql)? {
        let mut changed: Vec<String> = Vec::new();
        for r in mrows {
            let Some(cid) = r.get("conversation_id").and_then(Value::as_str) else {
                continue;
            };
            let upd = r.get("upd").and_then(Value::as_str).unwrap_or("");
            let st = r.get("status").and_then(Value::as_str).unwrap_or("");
            let steps = r.get("steps").and_then(Value::as_i64).unwrap_or(0);
            let idle = r.get("not_idle").and_then(Value::as_i64).unwrap_or(0);
            let killed = r.get("killed").and_then(Value::as_i64).unwrap_or(0);
            let rec_id = format!("antigravity::{cid}");
            let stamp = format!("{upd}|{st}|{steps}|{idle}|{killed}");
            if let Some(prev) = prev_row_stamps {
                if prev.get(&rec_id).map(String::as_str) != Some(stamp.as_str()) {
                    changed.push(cid.to_owned());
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
                target_cids = Some(changed);
            }
        }
    }

    // Optional parent links from conversation_parents table
    let mut parent_map: HashMap<String, String> = HashMap::new();
    if !sqlite_table_columns(db_path, "conversation_parents").is_empty() {
        if let Ok(Some(prows)) = run_sqlite_json(
            db_path,
            "SELECT conversation_id, parent_id FROM conversation_parents WHERE parent_id != '';",
        ) {
            for r in prows {
                if let (Some(c), Some(p)) = (
                    r.get("conversation_id").and_then(Value::as_str),
                    r.get("parent_id").and_then(Value::as_str),
                ) {
                    if !c.is_empty() && !p.is_empty() && c != p {
                        parent_map.insert(c.to_owned(), p.to_owned());
                    }
                }
            }
        }
    }

    // Optional archived flag + text snippets from conversations_fts
    let mut fts_archived: HashMap<String, bool> = HashMap::new();
    let mut fts_snippets: HashMap<String, Vec<String>> = HashMap::new();
    let fts_cols = sqlite_table_columns(db_path, "conversations_fts");
    if !fts_cols.is_empty() {
        let fts_filter = match &target_cids {
            Some(ids) => format!("WHERE conversation_id IN ({})", sql_in_list(ids)),
            None => String::new(),
        };
        let fts_sql = format!(
            "SELECT conversation_id, COALESCE(archived, 0) AS archived, \
             COALESCE(user_body, '') AS user_body, COALESCE(agent_body, '') AS agent_body \
             FROM conversations_fts {fts_filter} ORDER BY chunk_index;"
        );
        if let Ok(Some(frows)) = run_sqlite_json(db_path, &fts_sql) {
            for r in frows {
                let Some(cid) = r.get("conversation_id").and_then(Value::as_str) else {
                    continue;
                };
                if r.get("archived").and_then(Value::as_i64).unwrap_or(0) != 0 {
                    fts_archived.insert(cid.to_owned(), true);
                }
                let entry = fts_snippets.entry(cid.to_owned()).or_default();
                if entry.len() < 20 {
                    let ub =
                        clean_turn_text(r.get("user_body").and_then(Value::as_str).unwrap_or(""));
                    if !ub.is_empty() {
                        entry.push(format!("U: {}", truncate_chars(&ub, 500)));
                    }
                    let ab =
                        clean_turn_text(r.get("agent_body").and_then(Value::as_str).unwrap_or(""));
                    if !ab.is_empty() {
                        entry.push(format!("A: {}", truncate_chars(&ab, 500)));
                    }
                }
            }
        }
    }

    let cid_filter = match &target_cids {
        Some(ids) => format!("WHERE conversation_id IN ({})", sql_in_list(ids)),
        None => String::new(),
    };
    let sql = format!(
        "SELECT conversation_id, COALESCE(title, '') AS title, COALESCE(preview, '') AS preview, \
         COALESCE(step_count, 0) AS step_count, COALESCE(last_modified_time, '') AS upd, \
         {ws_expr} AS workspace_uris, {status_expr} AS status, {parent_expr} AS parent_id, \
         {idle_expr} AS not_idle, {killed_expr} AS killed \
         FROM conversation_summaries {cid_filter};"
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

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(cid) = row.get("conversation_id").and_then(Value::as_str) else {
            continue;
        };
        let raw_title = row
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let raw_preview = row
            .get("preview")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let step_count = row.get("step_count").and_then(Value::as_i64).unwrap_or(0);

        // Parse workspace_uris JSON array (e.g. `["file:///path/to/repo"]`)
        let ws_raw = row
            .get("workspace_uris")
            .and_then(Value::as_str)
            .unwrap_or("");
        let cwd: Option<String> = serde_json::from_str::<Value>(ws_raw)
            .ok()
            .and_then(|v| {
                v.as_array()
                    .and_then(|arr| arr.first())
                    .and_then(Value::as_str)
                    .and_then(decode_file_uri)
            })
            .or_else(|| {
                (!ws_raw.trim().is_empty() && !ws_raw.trim().starts_with('['))
                    .then(|| decode_file_uri(ws_raw))
                    .flatten()
            });
        let repo = cwd
            .as_deref()
            .map(|c| infer_repo_from_path(c, known_repos))
            .unwrap_or_else(|| "global".to_owned());

        // Inspect optional transcript.jsonl for turns, model, tokens, files_touched, and timestamp
        let tr_path = super::turns::antigravity_transcript_path(db_path, cid);
        let mut turns: Vec<String> = Vec::new();
        let mut actual_turn_count: usize = 0;
        let mut files: BTreeSet<String> = BTreeSet::new();
        let mut model: Option<String> = None;
        let mut tokens = SessionTokens::default();
        let mut tr_ts: Option<i64> = None;
        let mut first_user = String::new();
        let mut total_chars = 0usize;

        if tr_path.is_file() {
            if let Ok(file) = File::open(&tr_path) {
                let mut reader = BufReader::with_capacity(32 * 1024, file);
                let mut line_buf = Vec::with_capacity(8 * 1024);
                while let Ok(Some(ok_len)) = read_bounded_jsonl_line(&mut reader, &mut line_buf) {
                    if !ok_len || line_buf.is_empty() {
                        continue;
                    }
                    let line = String::from_utf8_lossy(&line_buf);
                    let Some(v) = parse_jsonl_line(&line) else {
                        continue;
                    };
                    if let Some(ts_s) = v.get("created_at").and_then(Value::as_str) {
                        if let Ok(dt) = DateTime::parse_from_rfc3339(ts_s) {
                            let t = dt.timestamp();
                            tr_ts = Some(tr_ts.map_or(t, |cur| cur.max(t)));
                        }
                    }
                    match v.get("type").and_then(Value::as_str).unwrap_or("") {
                        "USER_INPUT" => {
                            let txt = v
                                .get("text")
                                .or_else(|| v.get("content"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let clean = clean_turn_text(txt);
                            if !clean.is_empty() {
                                actual_turn_count += 1;
                                collect_path_mentions(&clean, &mut files);
                                if first_user.is_empty() {
                                    first_user = truncate_chars(&clean, 140);
                                }
                                if turns.len() < MAX_TURNS_PER_SESSION
                                    && total_chars < MAX_DISTILLED_CHARS
                                {
                                    let clipped = truncate_chars(&clean, 500);
                                    total_chars += clipped.len();
                                    turns.push(format!("U: {clipped}"));
                                }
                            }
                        }
                        "PLANNER_RESPONSE" => {
                            if let Some(m) = v
                                .get("model")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                model = Some(m.to_owned());
                            }
                            let tok = SessionTokens {
                                input: v.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
                                cache_read: v
                                    .get("cache_read_tokens")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0),
                                cache_write: v
                                    .get("cache_write_tokens")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0),
                                output: v.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
                            };
                            tokens.add_assign(&tok);
                            let txt = v
                                .get("response")
                                .or_else(|| v.get("content"))
                                .or_else(|| v.get("text"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let clean = clean_turn_text(txt);
                            let has_tools = v
                                .get("tool_calls")
                                .and_then(Value::as_array)
                                .is_some_and(|a| !a.is_empty());
                            if !clean.is_empty() || has_tools {
                                actual_turn_count += 1;
                            }
                            if !clean.is_empty() {
                                collect_path_mentions(&clean, &mut files);
                                if turns.len() < MAX_TURNS_PER_SESSION
                                    && total_chars < MAX_DISTILLED_CHARS
                                {
                                    let clipped = truncate_chars(&clean, 500);
                                    total_chars += clipped.len();
                                    turns.push(format!("A: {clipped}"));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        if turns.is_empty() {
            if let Some(fts_turns) = fts_snippets.remove(cid) {
                for t in fts_turns {
                    collect_path_mentions(&t, &mut files);
                    turns.push(t);
                }
            }
        }
        if turns.is_empty() && !raw_preview.is_empty() {
            let clean_prev = clean_turn_text(raw_preview);
            if !clean_prev.is_empty() {
                collect_path_mentions(&clean_prev, &mut files);
                turns.push(format!("A: {}", truncate_chars(&clean_prev, 500)));
            }
        }
        if turns.is_empty() && !raw_title.is_empty() {
            let clean_t = clean_turn_text(raw_title);
            if !clean_t.is_empty() {
                turns.push(format!("U: {}", truncate_chars(&clean_t, 500)));
            }
        }
        if turns.is_empty() && step_count <= 0 {
            // Skip completely empty placeholder conversations
            continue;
        }
        if turns.is_empty() {
            turns.push(format!("U: Antigravity session {cid}"));
        }

        let upd_raw = row.get("upd").and_then(Value::as_str).unwrap_or("").trim();
        // Antigravity stores `2026-12-29 06:42:07.282933+00:00` (space separator) or RFC3339
        let parsed_upd = DateTime::parse_from_rfc3339(upd_raw)
            .or_else(|_| DateTime::parse_from_rfc3339(&upd_raw.replace(' ', "T")))
            .ok()
            .map(|dt| dt.timestamp())
            .filter(|&t| t > 946_684_800); // ignore Go zero-time 0001-01-01
        let ts = tr_ts.or(parsed_upd).unwrap_or_else(|| {
            fs::metadata(db_path)
                .map(|m| meta_unix_secs(&m))
                .unwrap_or(0)
        });

        let title_clean = clean_turn_text(raw_title);
        let title = if !title_clean.is_empty() {
            title_clean
        } else if !first_user.is_empty() {
            first_user
        } else {
            format!("Antigravity session {cid}")
        };

        let status_raw = row.get("status").and_then(Value::as_str).unwrap_or("");
        let not_idle = row.get("not_idle").and_then(Value::as_i64).unwrap_or(0) != 0;
        let killed = row.get("killed").and_then(Value::as_i64).unwrap_or(0) != 0;
        let archived = fts_archived.get(cid).copied().unwrap_or(false);
        let norm_status = if killed {
            "completed"
        } else if let Some(s) = normalize_status_str(status_raw) {
            if s == "completed" && not_idle && !archived {
                "running"
            } else {
                s
            }
        } else if not_idle && !archived {
            "running"
        } else {
            "completed"
        };
        let working = !archived
            && matches!(
                norm_status,
                "running" | "awaiting_approval" | "awaiting_user"
            );
        let parent_session_id = parent_map.get(cid).cloned().or_else(|| {
            row.get("parent_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && *s != cid)
                .map(str::to_owned)
        });
        let effort = model.as_deref().and_then(derive_effort_from_model);

        let mut rec = finalize_record(
            format!("antigravity::{cid}"),
            cid.to_owned(),
            "antigravity".to_owned(),
            repo,
            truncate_chars(&title, 140),
            turns,
            format!("{}#conv:{cid}", db_path.display()),
            None,
            None,
            files.into_iter().take(40).collect(),
            ts,
        );
        rec.archived = archived;
        rec.working = working;
        rec.status = Some(norm_status.to_owned());
        rec.turn_count = actual_turn_count.max(rec.turn_count);
        rec.is_subagent = parent_session_id.is_some();
        rec.parent_session_id = parent_session_id;
        rec.cwd = cwd.map(|c| redact_secrets(&c).0);
        rec.model = model.map(|m| redact_secrets(&m).0);
        rec.effort = effort;
        rec.tokens = (!tokens.is_empty()).then_some(tokens);
        enrich_record_from_cwd(&mut rec, known_repos);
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

pub(super) fn sqlite_table_columns_pub(db_path: &Path, table: &str) -> Vec<String> {
    sqlite_table_columns(db_path, table)
}

pub(super) fn query_sqlite_json_pub(db_path: &Path, sql: &str) -> Result<Option<Vec<Value>>> {
    run_sqlite_json(db_path, sql)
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

fn extract_anthropic_message_content(msg: &Value) -> (String, Vec<String>, bool) {
    let mut text = String::new();
    let mut files = Vec::new();
    let mut has_tool_use = false;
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
                    "tool_use" | "toolCall" => {
                        has_tool_use = true;
                        let raw_inp = b.get("input").or_else(|| b.get("arguments"));
                        let parsed_inp;
                        let inp_ref = match raw_inp {
                            Some(Value::String(s)) => {
                                parsed_inp = serde_json::from_str::<Value>(s).ok();
                                parsed_inp.as_ref()
                            }
                            other => other,
                        };
                        if let Some(inp) = inp_ref {
                            for key in ["file_path", "filePath", "path", "Path", "target_file"] {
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
    (text, files, has_tool_use)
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

fn clean_turn_text_unredacted_multiline(raw: &str) -> String {
    // 1) If wrapped in `<user_request>...</user_request>` (any case), prefer the inner user request
    // (automatically dropping trailing `<ADDITIONAL_METADATA>` / `<USER_SETTINGS_CHANGE>` even when truncated).
    let raw_lower = raw.to_ascii_lowercase();
    let mut text = if let Some(idx) = raw_lower.find("<user_request>") {
        let start = idx + "<user_request>".len();
        let after = &raw[start..];
        let after_lower = &raw_lower[start..];
        if let Some(end_rel) = after_lower.find("</user_request>") {
            after[..end_rel].to_owned()
        } else {
            after.to_owned()
        }
    } else {
        raw.to_owned()
    };
    // Strip any truncated trailing harness metadata blocks lacking their closing tag
    // (common in DB titles truncated to ~140 chars like `<ADDITIONAL_METADATA> The current local time...`).
    for marker in [
        "<ADDITIONAL_METADATA>",
        "<USER_SETTINGS_CHANGE>",
        "<SYSTEM_MESSAGE>",
        "<t3_code_instructions>",
    ] {
        if let Some(pos) = text.find(marker) {
            if !text[pos..].contains(&marker.replacen('<', "</", 1)) {
                text.truncate(pos);
            }
        }
    }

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
        ("<ADDITIONAL_METADATA>", "</ADDITIONAL_METADATA>"),
        ("<USER_SETTINGS_CHANGE>", "</USER_SETTINGS_CHANGE>"),
        ("<SYSTEM_MESSAGE>", "</SYSTEM_MESSAGE>"),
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
    trimmed.to_owned()
}

fn clean_turn_text(raw: &str) -> String {
    let cleaned = clean_turn_text_unredacted_multiline(raw);
    if cleaned.is_empty() {
        return String::new();
    }
    // Mask credentials BEFORE collapsing newlines so multi-line Markdown tables in sessions
    // keep their row/column structure during redaction (Item 1a).
    let (masked, _) = redact_secrets(&cleaned);
    masked.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) const T3_TOOL_ITEM_TYPES_SQL: &str =
    "'command_execution', 'dynamic_tool', 'file_change', 'file_search', 'web_search', 'subagent', 'error'";

/// Single shared turn-keeping & run-tool-ownership predicate used by BOTH
/// `parse_t3_sqlite_incremental` (`parsers.rs`) and `load_t3_stubs` (`turns.rs`) so
/// `sessions list` `turn_count` and `sessions show` `total_turns` always match (Item 6),
/// and each `run_id`'s tool calls attach to AT MOST one owning turn across the thread (Item 3).
pub(super) fn t3_keep_message_turn(
    role: &str,
    run_id: &str,
    raw_text: &str,
    runs_with_items: &HashSet<String>,
    seen_tool_runs: &mut HashSet<String>,
) -> Option<(String, bool)> {
    let clean = clean_turn_text_unredacted_multiline(raw_text)
        .trim()
        .to_owned();
    let owns_run_tools = role == "assistant"
        && !run_id.is_empty()
        && runs_with_items.contains(run_id)
        && !seen_tool_runs.contains(run_id);
    if clean.is_empty() && !owns_run_tools {
        return None;
    }
    if owns_run_tools {
        seen_tool_runs.insert(run_id.to_owned());
    }
    Some((clean, owns_run_tools))
}

/// Shared Codex line event returned by [`CodexTurnReducer::step_target`], ensuring `parsers.rs`
/// and `turns.rs` share ONE single counting & deduplication implementation (Item 6).
pub(super) enum CodexTurnEvent {
    ToolCall {
        starts_new_assistant_turn: bool,
    },
    ToolOutput,
    Message {
        role: &'static str,
        clean_multiline: String,
    },
    Ignore,
}

#[derive(Default)]
pub(super) struct CodexTurnReducer {
    last_role: Option<&'static str>,
    last_norm_text: String,
    turn_count: usize,
}

impl CodexTurnReducer {
    pub(super) fn turn_count(&self) -> usize {
        self.turn_count
    }

    pub(super) fn step_target(&mut self, target: &Value) -> CodexTurnEvent {
        let target_type = target.get("type").and_then(Value::as_str).unwrap_or("");
        if matches!(target_type, "function_call" | "custom_tool_call") {
            let starts_new = self.last_role != Some("assistant");
            if starts_new {
                self.turn_count += 1;
                self.last_role = Some("assistant");
                self.last_norm_text.clear();
            }
            return CodexTurnEvent::ToolCall {
                starts_new_assistant_turn: starts_new,
            };
        }
        if matches!(
            target_type,
            "function_call_output" | "custom_tool_call_output"
        ) {
            return CodexTurnEvent::ToolOutput;
        }
        let role: &'static str =
            match target
                .get("role")
                .and_then(Value::as_str)
                .or(match target_type {
                    "user_message" => Some("user"),
                    "agent_message" => Some("assistant"),
                    _ => None,
                }) {
                Some("user") => "user",
                Some("assistant") => "assistant",
                _ => return CodexTurnEvent::Ignore,
            };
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
            return CodexTurnEvent::Ignore;
        }
        let clean = clean_turn_text_unredacted_multiline(&text)
            .trim()
            .to_owned();
        if clean.is_empty() {
            return CodexTurnEvent::Ignore;
        }
        let norm = clean.split_whitespace().collect::<Vec<_>>().join(" ");
        if norm.is_empty() {
            return CodexTurnEvent::Ignore;
        }
        if self.last_role == Some(role) && self.last_norm_text == norm {
            return CodexTurnEvent::Ignore;
        }
        self.last_role = Some(role);
        self.last_norm_text = norm;
        self.turn_count += 1;
        CodexTurnEvent::Message {
            role,
            clean_multiline: clean,
        }
    }
}

pub(super) fn clean_turn_text_unredacted_pub(raw: &str) -> String {
    clean_turn_text_unredacted_multiline(raw).trim().to_owned()
}

pub(super) fn collect_path_mentions_pub(text: &str, out: &mut BTreeSet<String>) {
    collect_path_mentions(text, out);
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
            && !token.contains("://")
            && !token.contains('@')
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
    let mut r3 = false;
    let clean_branch = branch.map(|b| {
        let (masked, did) = redact_secrets(&b);
        r3 |= did;
        masked
    });
    let clean_files: Vec<String> = files_touched
        .into_iter()
        .filter(|p| !p.contains("://") && !p.contains('@'))
        .map(|p| {
            let (masked, did) = redact_secrets(&p);
            r3 |= did;
            masked
        })
        .collect();
    let was_redacted = r1
        || r2
        || r3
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
        branch: clean_branch,
        files_touched: clean_files,
        timestamp,
        timestamp_iso,
        turn_count,
        redacted: was_redacted,
        archived: false,
        working: false,
        is_subagent: false,
        parent_session_id: None,
        cwd: None,
        worktree_path: None,
        model: None,
        effort: None,
        status: None,
        tokens: None,
        native_session_ids: Vec::new(),
        originator: None,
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
