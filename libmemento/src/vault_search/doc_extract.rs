//! Multi-format document and structured-text extraction for project passage indexing.
//!
//! Converts project documents (plain text, Markdown, CSV/TSV, JSON/JSONL, YAML/TOML,
//! HTML/XML, Jupyter notebooks, PDF, DOCX, PPTX, XLSX, ODT/ODS/ODP, EPUB, RTF, and
//! legacy DOC/XLS/PPT) into clean, line-structured UTF-8 text suitable for multilingual
//! passage splitting and full-text retrieval.

use std::io::{Cursor, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::Value;
use zip::ZipArchive;

use crate::ops_memory::redact::{redact_field, redact_table_field};

/// Maximum raw file size for plain-text / structured-text formats (2 MB).
pub const MAX_TEXT_BYTES: u64 = 2_000_000;
/// Maximum raw file size for compressed/binary document containers (PDF, Office, EPUB: 25 MB).
/// Presentations and PDFs frequently embed large images while holding compact searchable text.
pub const MAX_BINARY_DOC_BYTES: u64 = 25_000_000;
/// Cap extracted text per single file so giant spreadsheets/PDFs never bloat the passage index.
const MAX_EXTRACTED_CHARS: usize = 512_000;
/// Cap on what a helper program may print, far above `MAX_EXTRACTED_CHARS` in any encoding.
const MAX_HELPER_OUTPUT: u64 = 64_000_000;
/// Seconds one document may take to be converted to text (`MEMENTO_DOC_TIMEOUT_SECS`).
const DEFAULT_TIMEOUT_SECS: u64 = 120;
const MAX_TIMEOUT_SECS: u64 = 86_400;
/// Character recognition reads page after page, so it may take this many times longer.
const OCR_TIMEOUT_FACTOR: u32 = 5;

/// Extensions indexed as plain/prose text directly (preserving exact file line numbers).
const PROSE_EXTS: &[&str] = &[
    "txt", "text", "md", "markdown", "mdx", "rst", "adoc", "asciidoc", "org", "tex", "srt", "vtt",
    "ics", "vcf", "eml", "mbox", "yaml", "yml", "toml", "ini", "cfg", "conf",
];

/// Extensions indexed as delimited tabular text.
const TABLE_EXTS: &[&str] = &["csv", "tsv"];

/// Extensions indexed as JSON / structured records.
const JSON_EXTS: &[&str] = &["json", "jsonl", "ndjson", "ipynb"];

/// Extensions indexed by stripping HTML/XML markup.
const MARKUP_EXTS: &[&str] = &["html", "htm", "xhtml", "xml"];

/// Binary/container document formats (PDF, Office OpenXML, OpenDocument, EPUB, RTF, legacy Office).
const BINARY_DOC_EXTS: &[&str] = &[
    "pdf", "docx", "pptx", "xlsx", "odt", "ods", "odp", "epub", "rtf", "doc", "xls", "ppt",
];

/// Generated lockfiles and noisy build artifacts skipped even when their extension matches.
const SKIP_FILENAMES: &[&str] = &[
    "package-lock.json",
    "npm-shrinkwrap.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "composer.lock",
    "cargo.lock",
    "bun.lock",
    "poetry.lock",
    "uv.lock",
    "flake.lock",
    "gemfile.lock",
    "podfile.lock",
    "package.resolved",
    "tsconfig.tsbuildinfo",
    "manifest.json.bak",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocFormat {
    Prose,
    Csv,
    Tsv,
    Json,
    Jsonl,
    Notebook,
    Html,
    Xml,
    Pdf,
    Docx,
    Pptx,
    Xlsx,
    Odf,
    Epub,
    Rtf,
    LegacyOffice,
}

impl DocFormat {
    pub fn from_path(path: &Path) -> Option<Self> {
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_ascii_lowercase)?;
        if SKIP_FILENAMES.contains(&fname.as_str())
            || fname.ends_with(".min.json")
            || fname.ends_with(".map")
        {
            return None;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)?;
        Self::from_ext(&ext)
    }

    pub fn from_ext(ext_lower: &str) -> Option<Self> {
        if PROSE_EXTS.contains(&ext_lower) {
            return Some(Self::Prose);
        }
        match ext_lower {
            "csv" => Some(Self::Csv),
            "tsv" => Some(Self::Tsv),
            "json" => Some(Self::Json),
            "jsonl" | "ndjson" => Some(Self::Jsonl),
            "ipynb" => Some(Self::Notebook),
            "html" | "htm" | "xhtml" => Some(Self::Html),
            "xml" => Some(Self::Xml),
            "pdf" => Some(Self::Pdf),
            "docx" => Some(Self::Docx),
            "pptx" => Some(Self::Pptx),
            "xlsx" => Some(Self::Xlsx),
            "odt" | "ods" | "odp" => Some(Self::Odf),
            "epub" => Some(Self::Epub),
            "rtf" => Some(Self::Rtf),
            "doc" | "xls" | "ppt" => Some(Self::LegacyOffice),
            _ => None,
        }
    }

    pub fn max_bytes(self) -> u64 {
        match self {
            Self::Pdf
            | Self::Docx
            | Self::Pptx
            | Self::Xlsx
            | Self::Odf
            | Self::Epub
            | Self::Rtf
            | Self::LegacyOffice => MAX_BINARY_DOC_BYTES,
            _ => MAX_TEXT_BYTES,
        }
    }
}

pub fn is_supported_ext(ext: &str) -> bool {
    let lower = ext.to_ascii_lowercase();
    PROSE_EXTS.contains(&lower.as_str())
        || TABLE_EXTS.contains(&lower.as_str())
        || JSON_EXTS.contains(&lower.as_str())
        || MARKUP_EXTS.contains(&lower.as_str())
        || BINARY_DOC_EXTS.contains(&lower.as_str())
}

/// Extract clean searchable UTF-8 text from a supported project file.
/// Returns `None` when the file is binary garbage, empty, or unreadable.
pub fn extract_document_text(path: &Path, bytes: &[u8]) -> Option<String> {
    let fmt = DocFormat::from_path(path)?;
    let raw = match fmt {
        DocFormat::Prose => decode_text(bytes)?,
        DocFormat::Csv => extract_delimited(&decode_text(bytes)?, ','),
        DocFormat::Tsv => extract_delimited(&decode_text(bytes)?, '\t'),
        DocFormat::Json => extract_json(&decode_text(bytes)?),
        DocFormat::Jsonl => extract_jsonl(&decode_text(bytes)?),
        DocFormat::Notebook => extract_notebook(&decode_text(bytes)?),
        DocFormat::Html => extract_html(&decode_text(bytes)?),
        DocFormat::Xml => extract_xml_text(&decode_text(bytes)?),
        DocFormat::Pdf => extract_pdf(path, bytes)?,
        DocFormat::Docx => extract_docx(bytes)?,
        DocFormat::Pptx => extract_pptx(bytes)?,
        DocFormat::Xlsx => extract_xlsx(bytes)?,
        DocFormat::Odf => extract_odf(bytes)?,
        DocFormat::Epub => extract_epub(bytes)?,
        DocFormat::Rtf => extract_rtf(&decode_text_lossy_latin(bytes)),
        DocFormat::LegacyOffice => extract_legacy_office(path, bytes)?,
    };
    let clipped = clip_chars(&raw, MAX_EXTRACTED_CHARS);
    if clipped.chars().any(char::is_alphanumeric) {
        Some(clipped)
    } else {
        None
    }
}

/// Decode UTF-8, UTF-16 with a byte-order mark, or Windows-1252. Binary content yields `None`.
pub fn decode_text(bytes: &[u8]) -> Option<String> {
    let utf16 = |pairs: &[u8], read: fn([u8; 2]) -> u16| {
        let units: Vec<u16> = pairs.as_chunks::<2>().0.iter().copied().map(read).collect();
        String::from_utf16_lossy(&units)
    };
    match bytes {
        [0xFF, 0xFE, rest @ ..] => return Some(utf16(rest, u16::from_le_bytes)),
        [0xFE, 0xFF, rest @ ..] => return Some(utf16(rest, u16::from_be_bytes)),
        _ => {}
    }
    if bytes.iter().take(4_096).any(|&byte| byte == 0) {
        return None;
    }
    let text = String::from_utf8_lossy(bytes);
    let broken = text.chars().filter(|&ch| ch == '\u{FFFD}').count();
    let accented = text
        .chars()
        .filter(|ch| !ch.is_ascii())
        .count()
        .saturating_sub(broken);
    if broken > accented {
        return Some(bytes.iter().map(|&byte| windows_1252(byte)).collect());
    }
    Some(text.trim_start_matches('\u{FEFF}').to_owned())
}

// ---------------------------------------------------------------------------
// Time limits: one broken document must not hold the index
// ---------------------------------------------------------------------------

fn document_timeout() -> Duration {
    let seconds = std::env::var("MEMENTO_DOC_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .filter(|&seconds| seconds > 0)
        .unwrap_or(DEFAULT_TIMEOUT_SECS);
    Duration::from_secs(seconds.min(MAX_TIMEOUT_SECS))
}

/// Result of `work`, or `None` when it panics or is still running after `limit`. A thread cannot
/// be stopped from outside, so late work goes on by itself and its result is dropped.
fn finish_within<T: Send + 'static>(
    limit: Duration,
    work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let (sender, receiver) = mpsc::channel();
    std::thread::Builder::new()
        .name("document-text".to_owned())
        .spawn(move || {
            let _ = sender.send(work());
        })
        .ok()?;
    receiver.recv_timeout(limit).ok()
}

/// What `command` prints, or `None` when it fails or is still running after `limit`, in which case
/// it is stopped together with the programs it started.
fn output_within(command: &mut Command, limit: Duration) -> Option<Vec<u8>> {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(command, 0);
    let deadline = Instant::now() + limit;
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let output = child.stdout.take().and_then(|pipe| {
        finish_within(limit, move || {
            let mut output = Vec::new();
            pipe.take(MAX_HELPER_OUTPUT)
                .read_to_end(&mut output)
                .ok()
                .map(|_| output)
        })
    });
    // A program that closed its output may still be working.
    while output.is_some() && Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(status)) => return output.flatten().filter(|_| status.success()),
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(_) => break,
        }
    }
    eprintln!(
        "memento: stopped {:?} after {} s; MEMENTO_DOC_TIMEOUT_SECS sets the limit",
        command.get_program(),
        limit.as_secs()
    );
    stop_with_children(&mut child);
    None
}

fn stop_with_children(child: &mut Child) {
    #[cfg(unix)]
    let _ = rustix::process::kill_process_group(
        rustix::process::Pid::from_child(child),
        rustix::process::Signal::KILL,
    );
    #[cfg(windows)]
    let _ = Command::new("taskkill")
        .args(["/T", "/F", "/PID", &child.id().to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = child.kill();
    let _ = child.wait();
}

fn decode_text_lossy_latin(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_owned(),
        Err(_) => bytes.iter().map(|&b| windows_1252(b)).collect(),
    }
}

fn windows_1252(byte: u8) -> char {
    const HIGH: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8D}', 'Ž',
        '\u{8F}', '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9D}',
        'ž', 'Ÿ',
    ];
    match byte {
        0x80..=0x9F => HIGH[usize::from(byte - 0x80)],
        _ => char::from(byte),
    }
}

// ---------------------------------------------------------------------------
// Delimited tables (CSV / TSV)
// ---------------------------------------------------------------------------

fn extract_delimited(text: &str, sep: char) -> String {
    let mut out = String::with_capacity(text.len().min(MAX_EXTRACTED_CHARS));
    let mut header: Vec<String> = Vec::new();
    for line in text.lines().take(10_000) {
        if out.len() >= MAX_EXTRACTED_CHARS {
            break;
        }
        let cells = parse_delimited_line(line, sep);
        let non_empty = cells.iter().any(|c| !c.trim().is_empty());
        if !non_empty {
            continue;
        }
        let header_refs: Vec<&str> = header.iter().map(String::as_str).collect();
        let row = cells
            .iter()
            .enumerate()
            .map(|(at, cell)| {
                let cell = cell.trim().replace('\n', " ");
                match header.get(at) {
                    Some(name) => redact_table_field(name, at, &header_refs, &cell).to_owned(),
                    None => cell,
                }
            })
            .collect::<Vec<_>>()
            .join(" | ");
        out.push_str(&row);
        out.push('\n');
        if header.is_empty() {
            header = cells;
        }
    }
    out
}

fn parse_delimited_line(line: &str, sep: char) -> Vec<String> {
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                cur.push('"');
                chars.next();
            } else {
                in_quotes = !in_quotes;
            }
        } else if ch == sep && !in_quotes {
            cells.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    cells.push(cur);
    cells
}

// ---------------------------------------------------------------------------
// JSON / JSONL / Jupyter Notebook (.ipynb)
// ---------------------------------------------------------------------------

fn extract_json(text: &str) -> String {
    let Ok(val) = serde_json::from_str::<Value>(text) else {
        return text.to_owned();
    };
    let mut out = String::new();
    flatten_json_value(&val, "", 0, &mut out);
    if out.trim().is_empty() {
        text.to_owned()
    } else {
        out
    }
}

fn extract_jsonl(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines().take(5_000) {
        if out.len() >= MAX_EXTRACTED_CHARS {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            flatten_json_value(&val, "", 0, &mut out);
            out.push('\n');
        } else {
            out.push_str(trimmed);
            out.push('\n');
        }
    }
    out
}

fn extract_notebook(text: &str) -> String {
    let Ok(val) = serde_json::from_str::<Value>(text) else {
        return extract_json(text);
    };
    let Some(cells) = val.get("cells").and_then(Value::as_array) else {
        return extract_json(text);
    };
    let mut out = String::new();
    for (idx, cell) in cells.iter().enumerate() {
        if out.len() >= MAX_EXTRACTED_CHARS {
            break;
        }
        let kind = cell
            .get("cell_type")
            .and_then(Value::as_str)
            .unwrap_or("cell");
        let src = match cell.get("source") {
            Some(Value::Array(lines)) => lines
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(""),
            Some(Value::String(s)) => s.clone(),
            _ => String::new(),
        };
        if !src.trim().is_empty() {
            out.push_str(&format!("## Cell {} ({kind})\n", idx + 1));
            out.push_str(src.trim());
            out.push_str("\n\n");
        }
    }
    out
}

fn flatten_json_value(val: &Value, key_path: &str, depth: usize, out: &mut String) {
    if out.len() >= MAX_EXTRACTED_CHARS || depth > 12 {
        return;
    }
    match val {
        Value::Null => {}
        Value::Bool(b) => {
            if !key_path.is_empty() {
                out.push_str(&format!("{key_path}: {b}\n"));
            }
        }
        Value::Number(n) => {
            if !key_path.is_empty() {
                let number = n.to_string();
                let shown = redact_field(key_path, &number);
                out.push_str(&format!("{key_path}: {shown}\n"));
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || looks_like_base64_blob(trimmed) {
                return;
            }
            if key_path.is_empty() {
                out.push_str(trimmed);
                out.push('\n');
            } else {
                let shown = redact_field(key_path, trimmed);
                out.push_str(&format!("{key_path}: {shown}\n"));
            }
        }
        Value::Array(arr) => {
            // Skip dense numeric arrays (embeddings, pixel arrays, waveform dumps)
            if arr.len() > 24 && arr.iter().take(24).all(Value::is_number) {
                return;
            }
            // Compact short scalar string arrays onto one line for clean search snippets
            if arr.len() <= 20 && arr.iter().all(Value::is_string) {
                let joined: Vec<&str> = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !looks_like_base64_blob(s))
                    .map(|s| redact_field(key_path, s))
                    .collect();
                if !joined.is_empty() {
                    if key_path.is_empty() {
                        for item in joined {
                            out.push_str(item);
                            out.push('\n');
                        }
                    } else {
                        out.push_str(&format!("{key_path}: {}\n", joined.join(" | ")));
                    }
                    return;
                }
            }
            for item in arr.iter().take(2_000) {
                if out.len() >= MAX_EXTRACTED_CHARS {
                    break;
                }
                flatten_json_value(item, key_path, depth + 1, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if out.len() >= MAX_EXTRACTED_CHARS {
                    break;
                }
                // Skip obvious binary/base64 payload keys
                if matches!(
                    k.as_str(),
                    "base64" | "image_base64" | "audio_base64" | "embedding" | "embeddings"
                ) {
                    continue;
                }
                let next_key = if key_path.is_empty() {
                    k.clone()
                } else {
                    format!("{key_path}.{k}")
                };
                flatten_json_value(v, &next_key, depth + 1, out);
            }
        }
    }
}

fn looks_like_base64_blob(s: &str) -> bool {
    if s.starts_with("data:") && s.contains(";base64,") {
        return true;
    }
    s.len() > 240
        && !s.contains(char::is_whitespace)
        && !s.starts_with("http://")
        && !s.starts_with("https://")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_'))
}

// ---------------------------------------------------------------------------
// HTML / XML text extraction
// ---------------------------------------------------------------------------

fn extract_html(html: &str) -> String {
    let mut out = String::with_capacity(html.len().min(MAX_EXTRACTED_CHARS));
    let bytes = html.as_bytes();
    let mut i = 0;
    let mut skip_until: Option<&[u8]> = None;

    while i < bytes.len() && out.len() < MAX_EXTRACTED_CHARS {
        if let Some(end_tag) = skip_until {
            if bytes[i..].len() >= end_tag.len()
                && bytes[i..i + end_tag.len()].eq_ignore_ascii_case(end_tag)
            {
                i += end_tag.len();
                skip_until = None;
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'<' {
            let start = i + 1;
            if let Some(rel_end) = html[start..].find('>') {
                let tag_raw = &html[start..start + rel_end];
                let tag_name = tag_raw
                    .trim_start_matches('/')
                    .split(|c: char| c.is_whitespace() || c == '/')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let is_closing = tag_raw.trim_start().starts_with('/');
                if !is_closing && tag_name == "script" {
                    skip_until = Some(b"</script>");
                } else if !is_closing && tag_name == "style" {
                    skip_until = Some(b"</style>");
                } else if matches!(
                    tag_name.as_str(),
                    "p" | "div"
                        | "br"
                        | "li"
                        | "tr"
                        | "h1"
                        | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                        | "section"
                        | "article"
                        | "blockquote"
                        | "pre"
                ) {
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                } else if matches!(tag_name.as_str(), "td" | "th") && is_closing {
                    out.push_str(" | ");
                }
                i = start + rel_end + 1;
                continue;
            }
        }
        if let Some(ch) = html[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            i += 1;
        }
    }
    normalize_lines(&unescape_xml_entities(&out))
}

fn extract_xml_text(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len().min(MAX_EXTRACTED_CHARS));
    let mut in_tag = false;
    let mut tag_buf = String::new();
    for ch in xml.chars() {
        if out.len() >= MAX_EXTRACTED_CHARS {
            break;
        }
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
            continue;
        }
        if ch == '>' && in_tag {
            in_tag = false;
            let name = tag_buf
                .trim_start_matches('/')
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .unwrap_or("");
            if tag_buf.starts_with('/')
                && matches!(
                    name,
                    "p" | "w:p"
                        | "a:p"
                        | "text:p"
                        | "text:h"
                        | "tr"
                        | "w:tr"
                        | "a:tr"
                        | "table:table-row"
                        | "item"
                        | "entry"
                        | "row"
                        | "section"
                )
            {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
            } else if tag_buf.starts_with('/')
                && matches!(name, "tc" | "w:tc" | "a:tc" | "table:table-cell")
            {
                out.push_str(" | ");
            } else if matches!(name, "br" | "w:br" | "a:br" | "text:line-break") {
                out.push('\n');
            } else if matches!(name, "tab" | "w:tab" | "a:tab" | "text:tab") {
                out.push('\t');
            }
            continue;
        }
        if in_tag {
            if tag_buf.len() < 48 {
                tag_buf.push(ch);
            }
        } else {
            out.push(ch);
        }
    }
    normalize_lines(&unescape_xml_entities(&out))
}

fn unescape_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 1..];
        if let Some(semi) = after.find(';').filter(|&s| s <= 12) {
            let ent = &after[..semi];
            let decoded = match ent {
                "amp" => Some("&".to_owned()),
                "lt" => Some("<".to_owned()),
                "gt" => Some(">".to_owned()),
                "quot" => Some("\"".to_owned()),
                "apos" | "#39" => Some("'".to_owned()),
                "nbsp" | "#160" => Some(" ".to_owned()),
                "ndash" => Some("–".to_owned()),
                "mdash" => Some("—".to_owned()),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    u32::from_str_radix(&ent[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| c.to_string())
                }
                _ if ent.starts_with('#') => ent[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string()),
                _ => None,
            };
            if let Some(val) = decoded {
                out.push_str(&val);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

// ---------------------------------------------------------------------------
// PDF extraction (pure Rust + pdftotext fallback + layout/hyphen cleanup)
// ---------------------------------------------------------------------------

fn extract_pdf(path: &Path, bytes: &[u8]) -> Option<String> {
    // 1) Pure-Rust extraction on its own thread, so that a malformed PDF can neither crash
    //    mementod nor hold the index
    let limit = document_timeout();
    let owned = bytes.to_vec();
    let rust_text = finish_within(limit, move || pdf_extract::extract_text_from_mem(&owned))
        .and_then(Result::ok)
        .map(|t| clean_pdf_text(&t))
        .unwrap_or_default();

    let rust_alnum = rust_text.chars().filter(|c| c.is_alphanumeric()).count();
    let has_images = bytes.windows(15).any(|w| w == b"/Subtype /Image")
        || bytes.windows(14).any(|w| w == b"/Subtype/Image");
    let force_visual = matches!(
        std::env::var("MEMENTO_PDF_VISUALS")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes"
    );

    // 2) Layout-aware OCR & screenshot extraction via `memento-vault-sync extract-pdf` when
    //    the PDF is image-heavy/scanned (sparse text layer) or MEMENTO_PDF_VISUALS=1.
    if (has_images && (rust_alnum < 120 || force_visual)) || rust_alnum < 40 {
        if let Some(visual_md) = extract_pdf_via_vault_sync(path, limit * OCR_TIMEOUT_FACTOR) {
            if visual_md.chars().filter(|c| c.is_alphanumeric()).count() > rust_alnum {
                return Some(visual_md);
            }
        }
    }

    if rust_alnum >= 40 {
        return Some(rust_text);
    }

    // 3) Fallback to `pdftotext` (handles CID/ToUnicode/complex fonts better than pdf-extract)
    let mut pdftotext = Command::new("pdftotext");
    pdftotext
        .args(["-layout", "-enc", "UTF-8"])
        .arg(path)
        .arg("-");
    if let Some(output) = output_within(&mut pdftotext, limit) {
        let text = clean_pdf_text(&String::from_utf8_lossy(&output));
        if text.chars().filter(|c| c.is_alphanumeric()).count() >= 40 {
            return Some(text);
        }
    }

    // 4) Return whatever partial text layer was extracted if non-empty
    if rust_alnum >= 8 {
        return Some(rust_text);
    }
    None
}

/// Best-effort invocation of `memento-vault-sync extract-pdf` (Apple Vision / Tesseract OCR
/// + layout-aware screenshot & link extraction) with a content-addressed OCR cache.
fn extract_pdf_via_vault_sync(path: &Path, limit: Duration) -> Option<String> {
    if !path.is_file() || std::env::var("MEMENTO_PDF_OCR_DISABLE").as_deref() == Ok("1") {
        return None;
    }
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
    let data_dir = std::env::var_os("MEMENTO_DATA_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| home.as_ref().map(|h| h.join(".memento")));
    let bin = data_dir
        .as_ref()
        .map(|d| d.join("bin/memento-vault-sync"))
        .filter(|p| p.is_file())
        .or_else(|| {
            home.as_ref()
                .map(|h| h.join(".memento/bin/memento-vault-sync"))
                .filter(|p| p.is_file())
        })?;

    let tmp_out = std::env::temp_dir().join(format!(
        "memento-pdf-{}-{}.md",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    let mut cmd = Command::new(&bin);
    cmd.arg("extract-pdf")
        .arg(path)
        .arg("--output")
        .arg(&tmp_out)
        .arg("--ocr-engine")
        .arg("auto");
    if let Some(ref d) = data_dir {
        cmd.arg("--ocr-cache").arg(d.join("ocr-cache"));
    }
    let result =
        output_within(&mut cmd, limit).and_then(|_| std::fs::read_to_string(&tmp_out).ok());
    let _ = std::fs::remove_file(&tmp_out);
    result.filter(|s| s.chars().any(char::is_alphanumeric))
}

/// Clean PDF-extracted text: mark page breaks (`\x0C`) as `## Page N` section headings,
/// rejoin hyphenated line wraps (`palavra-\ncontinua`), and collapse whitespace noise.
fn clean_pdf_text(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let pages: Vec<&str> = normalized.split('\u{0C}').collect();
    let multi_page = pages.len() > 1;
    let mut out = String::with_capacity(normalized.len().min(MAX_EXTRACTED_CHARS));

    for (idx, page) in pages.into_iter().enumerate() {
        let trimmed_page = page.trim();
        if trimmed_page.is_empty() {
            continue;
        }
        if multi_page {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&format!("## Page {}\n", idx + 1));
        }
        let lines: Vec<&str> = trimmed_page.lines().collect();
        let mut i = 0;
        let mut prev_blank = false;
        while i < lines.len() && out.len() < MAX_EXTRACTED_CHARS {
            let line = lines[i].trim_end();
            if line.trim().is_empty() {
                if !prev_blank {
                    out.push('\n');
                    prev_blank = true;
                }
                i += 1;
                continue;
            }
            prev_blank = false;
            // Rejoin hyphenated word broken across two lines (`com-\nputador` -> `computador`)
            if line.ends_with('-')
                && !line.ends_with("--")
                && i + 1 < lines.len()
                && lines[i + 1]
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_lowercase())
            {
                let prefix = &line[..line.len() - 1];
                let next_trimmed = lines[i + 1].trim();
                out.push_str(prefix);
                out.push_str(next_trimmed);
                out.push('\n');
                i += 2;
                continue;
            }
            out.push_str(line);
            out.push('\n');
            i += 1;
        }
    }
    out.trim().to_owned()
}

// ---------------------------------------------------------------------------
// Office OpenXML (DOCX / PPTX / XLSX), OpenDocument (ODT/ODS/ODP), EPUB
// ---------------------------------------------------------------------------

fn read_zip_string(archive: &mut ZipArchive<Cursor<&[u8]>>, name: &str) -> Option<String> {
    let mut entry = archive.by_name(name).ok()?;
    let mut buf = String::new();
    entry
        .by_ref()
        .take(4 * 1024 * 1024)
        .read_to_string(&mut buf)
        .ok()?;
    Some(buf)
}

fn extract_docx(bytes: &[u8]) -> Option<String> {
    let mut archive = ZipArchive::new(Cursor::new(bytes)).ok()?;
    let mut targets: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        if let Ok(file) = archive.by_index(i) {
            let Ok(name_cow) = file.name() else { continue };
            let name = name_cow.into_owned();
            if name == "word/document.xml"
                || (name.starts_with("word/header") && name.ends_with(".xml"))
                || (name.starts_with("word/footer") && name.ends_with(".xml"))
                || name == "word/footnotes.xml"
                || name == "word/endnotes.xml"
            {
                targets.push(name);
            }
        }
    }
    // Put document.xml first, then headers/footers/notes deterministically
    targets.sort_by(|a, b| {
        let a_main = a != "word/document.xml";
        let b_main = b != "word/document.xml";
        a_main.cmp(&b_main).then_with(|| a.cmp(b))
    });
    let mut out = String::new();
    for name in targets {
        if let Some(xml) = read_zip_string(&mut archive, &name) {
            let text = extract_xml_text(&xml);
            if !text.is_empty() {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&text);
                out.push('\n');
            }
        }
    }
    (!out.trim().is_empty()).then(|| out.trim().to_owned())
}

fn extract_pptx(bytes: &[u8]) -> Option<String> {
    let mut archive = ZipArchive::new(Cursor::new(bytes)).ok()?;
    let mut slides: Vec<(u32, String)> = Vec::new();
    let mut notes: Vec<(u32, String)> = Vec::new();
    for i in 0..archive.len() {
        if let Ok(file) = archive.by_index(i) {
            let Ok(name_cow) = file.name() else { continue };
            let name = name_cow.into_owned();
            if let Some(num) = parse_numbered_xml(&name, "ppt/slides/slide", ".xml") {
                slides.push((num, name));
            } else if let Some(num) =
                parse_numbered_xml(&name, "ppt/notesSlides/notesSlide", ".xml")
            {
                notes.push((num, name));
            }
        }
    }
    slides.sort_by_key(|(n, _)| *n);
    notes.sort_by_key(|(n, _)| *n);

    let mut out = String::new();
    for (num, name) in slides {
        if out.len() >= MAX_EXTRACTED_CHARS {
            break;
        }
        let slide_text = read_zip_string(&mut archive, &name)
            .map(|xml| extract_xml_text(&xml))
            .unwrap_or_default();
        let note_text = notes
            .iter()
            .find(|(n, _)| *n == num)
            .and_then(|(_, nname)| read_zip_string(&mut archive, nname))
            .map(|xml| extract_xml_text(&xml))
            .unwrap_or_default();
        if slide_text.is_empty() && note_text.is_empty() {
            continue;
        }
        out.push_str(&format!("## Slide {num}\n"));
        if !slide_text.is_empty() {
            out.push_str(&slide_text);
            out.push('\n');
        }
        if !note_text.is_empty() {
            out.push_str("Notes: ");
            out.push_str(&note_text);
            out.push('\n');
        }
        out.push('\n');
    }
    (!out.trim().is_empty()).then(|| out.trim().to_owned())
}

fn parse_numbered_xml(name: &str, prefix: &str, suffix: &str) -> Option<u32> {
    let mid = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    if mid.is_empty() || !mid.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    mid.parse::<u32>().ok()
}

fn extract_xlsx(bytes: &[u8]) -> Option<String> {
    let mut archive = ZipArchive::new(Cursor::new(bytes)).ok()?;

    // 1) Shared string table (`xl/sharedStrings.xml`)
    let shared_strings: Vec<String> = read_zip_string(&mut archive, "xl/sharedStrings.xml")
        .map(|xml| parse_xlsx_shared_strings(&xml))
        .unwrap_or_default();

    // 2) Sheet names from `xl/workbook.xml` (in workbook tab order)
    let sheet_names: Vec<String> = read_zip_string(&mut archive, "xl/workbook.xml")
        .map(|xml| parse_xlsx_sheet_names(&xml))
        .unwrap_or_default();

    // 3) Worksheets (`xl/worksheets/sheetN.xml`)
    let mut sheets: Vec<(u32, String)> = Vec::new();
    for i in 0..archive.len() {
        if let Ok(file) = archive.by_index(i) {
            let Ok(name_cow) = file.name() else { continue };
            let name = name_cow.into_owned();
            if let Some(num) = parse_numbered_xml(&name, "xl/worksheets/sheet", ".xml") {
                sheets.push((num, name));
            }
        }
    }
    sheets.sort_by_key(|(n, _)| *n);

    let mut out = String::new();
    for (idx, (num, name)) in sheets.into_iter().enumerate() {
        if out.len() >= MAX_EXTRACTED_CHARS {
            break;
        }
        let Some(xml) = read_zip_string(&mut archive, &name) else {
            continue;
        };
        let rows = parse_xlsx_sheet_rows(&xml, &shared_strings);
        if rows.is_empty() {
            continue;
        }
        let label = sheet_names
            .get(idx)
            .cloned()
            .unwrap_or_else(|| format!("Sheet {num}"));
        out.push_str(&format!("## {label}\n"));
        for row in rows.into_iter().take(5_000) {
            if out.len() >= MAX_EXTRACTED_CHARS {
                break;
            }
            out.push_str(&row.join(" | "));
            out.push('\n');
        }
        out.push('\n');
    }
    (!out.trim().is_empty()).then(|| out.trim().to_owned())
}

fn parse_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(si_start) = rest.find("<si") {
        let after_open = &rest[si_start..];
        let Some(gt) = after_open.find('>') else {
            break;
        };
        let body = &after_open[gt + 1..];
        let Some(si_end) = body.find("</si>") else {
            break;
        };
        let chunk = &body[..si_end];
        out.push(extract_xml_inline_runs(chunk));
        rest = &body[si_end + 5..];
    }
    out
}

fn extract_xml_inline_runs(chunk: &str) -> String {
    let mut out = String::new();
    let mut rest = chunk;
    while let Some(t_pos) = rest.find("<t") {
        let after = &rest[t_pos + 2..];
        let first = after.chars().next();
        if !matches!(first, Some('>') | Some(' ') | Some('\t') | Some('\n')) {
            rest = after;
            continue;
        }
        let Some(gt) = after.find('>') else { break };
        if after[..gt].ends_with('/') {
            rest = &after[gt + 1..];
            continue;
        }
        let inner = &after[gt + 1..];
        let Some(end) = inner.find("</t>") else {
            break;
        };
        out.push_str(&unescape_xml_entities(&inner[..end]));
        rest = &inner[end + 4..];
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_xlsx_sheet_names(xml: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = xml;
    while let Some(pos) = rest.find("<sheet ") {
        let after = &rest[pos + 7..];
        let Some(end) = after.find('>') else { break };
        let attrs = &after[..end];
        if let Some(n_pos) = attrs.find("name=\"") {
            let val_rest = &attrs[n_pos + 6..];
            if let Some(q_end) = val_rest.find('"') {
                names.push(unescape_xml_entities(&val_rest[..q_end]));
            }
        }
        rest = &after[end + 1..];
    }
    names
}

fn parse_xlsx_sheet_rows(xml: &str, shared_strings: &[String]) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut rest = xml;
    while let Some(row_pos) = rest.find("<row") {
        let after = &rest[row_pos..];
        let Some(gt) = after.find('>') else { break };
        let body = &after[gt + 1..];
        let Some(row_end) = body.find("</row>") else {
            break;
        };
        let row_chunk = &body[..row_end];
        let mut cells = Vec::new();
        let mut c_rest = row_chunk;
        while let Some(c_pos) = c_rest.find("<c") {
            let c_after = &c_rest[c_pos + 2..];
            if !matches!(c_after.chars().next(), Some('>') | Some(' ')) {
                c_rest = c_after;
                continue;
            }
            let Some(c_gt) = c_after.find('>') else {
                break;
            };
            let attrs = &c_after[..c_gt];
            if attrs.ends_with('/') {
                c_rest = &c_after[c_gt + 1..];
                continue;
            }
            let c_body = &c_after[c_gt + 1..];
            let Some(c_end) = c_body.find("</c>") else {
                break;
            };
            let cell_inner = &c_body[..c_end];
            let is_shared = attrs.contains("t=\"s\"");
            let is_inline = attrs.contains("t=\"inlineStr\"");
            let val = if is_inline {
                extract_xml_inline_runs(cell_inner)
            } else if let Some(v_start) = cell_inner.find("<v>") {
                let v_body = &cell_inner[v_start + 3..];
                let raw_v = v_body
                    .find("</v>")
                    .map(|e| v_body[..e].trim())
                    .unwrap_or("");
                if is_shared {
                    raw_v
                        .parse::<usize>()
                        .ok()
                        .and_then(|i| shared_strings.get(i))
                        .cloned()
                        .unwrap_or_default()
                } else {
                    unescape_xml_entities(raw_v)
                }
            } else {
                String::new()
            };
            if !val.trim().is_empty() {
                cells.push(val.trim().to_owned());
            }
            c_rest = &c_body[c_end + 4..];
        }
        if !cells.is_empty() {
            rows.push(cells);
        }
        rest = &body[row_end + 6..];
    }
    rows
}

fn extract_odf(bytes: &[u8]) -> Option<String> {
    let mut archive = ZipArchive::new(Cursor::new(bytes)).ok()?;
    let xml = read_zip_string(&mut archive, "content.xml")?;
    let text = extract_xml_text(&xml);
    (!text.trim().is_empty()).then_some(text)
}

fn extract_epub(bytes: &[u8]) -> Option<String> {
    let mut archive = ZipArchive::new(Cursor::new(bytes)).ok()?;
    let mut html_entries: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        if let Ok(file) = archive.by_index(i) {
            let Ok(name_cow) = file.name() else { continue };
            let name = name_cow.into_owned();
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".xhtml") || lower.ends_with(".html") || lower.ends_with(".htm") {
                html_entries.push(name);
            }
        }
    }
    html_entries.sort();
    let mut out = String::new();
    for name in html_entries {
        if out.len() >= MAX_EXTRACTED_CHARS {
            break;
        }
        if let Some(html) = read_zip_string(&mut archive, &name) {
            let text = extract_html(&html);
            if !text.is_empty() {
                out.push_str(&text);
                out.push_str("\n\n");
            }
        }
    }
    (!out.trim().is_empty()).then(|| out.trim().to_owned())
}

// ---------------------------------------------------------------------------
// RTF & Legacy Office (.doc / .xls / .ppt)
// ---------------------------------------------------------------------------

fn extract_rtf(rtf: &str) -> String {
    let bytes = rtf.as_bytes();
    let mut out = String::with_capacity(rtf.len().min(MAX_EXTRACTED_CHARS));
    let mut i = 0;
    let mut depth = 0usize;
    let mut skip_depth: Option<usize> = None;

    while i < bytes.len() && out.len() < MAX_EXTRACTED_CHARS {
        match bytes[i] {
            b'{' => {
                depth += 1;
                i += 1;
            }
            b'}' => {
                if skip_depth == Some(depth) {
                    skip_depth = None;
                }
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                let next = bytes[i];
                if next == b'*' {
                    if skip_depth.is_none() {
                        skip_depth = Some(depth);
                    }
                    i += 1;
                    continue;
                }
                if next == b'\'' && i + 2 < bytes.len() {
                    if skip_depth.is_none() {
                        if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                            if let Ok(val) = u8::from_str_radix(hex, 16) {
                                out.push(windows_1252(val));
                            }
                        }
                    }
                    i += 3;
                    continue;
                }
                if matches!(next, b'\\' | b'{' | b'}') {
                    if skip_depth.is_none() {
                        out.push(next as char);
                    }
                    i += 1;
                    continue;
                }
                if next == b'~' {
                    if skip_depth.is_none() {
                        out.push(' ');
                    }
                    i += 1;
                    continue;
                }
                // Parse control word + optional signed numeric parameter
                let w_start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let word = std::str::from_utf8(&bytes[w_start..i]).unwrap_or("");
                let p_start = i;
                if i < bytes.len() && (bytes[i] == b'-' || bytes[i].is_ascii_digit()) {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let param = std::str::from_utf8(&bytes[p_start..i]).unwrap_or("");
                if i < bytes.len() && bytes[i] == b' ' {
                    i += 1;
                }
                if matches!(
                    word,
                    "fonttbl"
                        | "colortbl"
                        | "stylesheet"
                        | "info"
                        | "pict"
                        | "object"
                        | "header"
                        | "footer"
                        | "listtable"
                ) {
                    if skip_depth.is_none() {
                        skip_depth = Some(depth);
                    }
                    continue;
                }
                if skip_depth.is_some() {
                    continue;
                }
                match word {
                    "par" | "line" => out.push('\n'),
                    "tab" => out.push('\t'),
                    "u" => {
                        if let Ok(mut code) = param.parse::<i32>() {
                            if code < 0 {
                                code += 65536;
                            }
                            if let Some(ch) = char::from_u32(code as u32) {
                                out.push(ch);
                            }
                            // Skip single replacement char following `\uN`
                            if i < bytes.len() && bytes[i] == b'?' {
                                i += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            b'\r' | b'\n' => {
                i += 1;
            }
            b => {
                if skip_depth.is_none() {
                    out.push(windows_1252(b));
                }
                i += 1;
            }
        }
    }
    normalize_lines(&out)
}

fn extract_legacy_office(path: &Path, bytes: &[u8]) -> Option<String> {
    // On macOS, `textutil` natively decodes legacy `.doc` files in milliseconds
    #[cfg(target_os = "macos")]
    {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("doc"))
        {
            let mut textutil = Command::new("textutil");
            textutil.args(["-convert", "txt", "-stdout"]).arg(path);
            if let Some(output) = output_within(&mut textutil, document_timeout()) {
                let text = normalize_lines(&String::from_utf8_lossy(&output));
                if text.chars().filter(|c| c.is_alphanumeric()).count() >= 12 {
                    return Some(text);
                }
            }
        }
    }
    let _ = path;
    // Cross-platform fallback: harvest printable UTF-16LE and ASCII/Latin runs (>= 6 chars)
    let mut out = String::new();
    let mut run = String::new();
    for &pair in bytes.as_chunks::<2>().0 {
        if out.len() >= MAX_EXTRACTED_CHARS {
            break;
        }
        let u = u16::from_le_bytes(pair);
        let ch = char::from_u32(u as u32);
        if let Some(c) = ch {
            if c.is_alphanumeric() || matches!(c, ' ' | '.' | ',' | ':' | ';' | '-' | '!' | '?') {
                run.push(c);
                continue;
            }
        }
        if run.trim().len() >= 12 && run.chars().any(char::is_alphabetic) {
            out.push_str(run.trim());
            out.push('\n');
        }
        run.clear();
    }
    if run.trim().len() >= 12 && run.chars().any(char::is_alphabetic) {
        out.push_str(run.trim());
        out.push('\n');
    }
    let cleaned = normalize_lines(&out);
    (!cleaned.is_empty()).then_some(cleaned)
}

fn normalize_lines(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_EXTRACTED_CHARS));
    let mut prev_blank = true;
    for line in raw.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !prev_blank {
                out.push('\n');
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;
        out.push_str(trimmed);
        out.push('\n');
        if out.len() >= MAX_EXTRACTED_CHARS {
            break;
        }
    }
    out.trim().to_owned()
}

fn clip_chars(s: &str, max_chars: usize) -> String {
    if s.len() <= max_chars {
        return s.to_owned();
    }
    s.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    fn make_zip(entries: &[(&str, &str)]) -> Vec<u8> {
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
    }

    #[test]
    fn extracts_json_csv_tsv_html_and_skips_lockfiles() {
        assert!(DocFormat::from_path(Path::new("package-lock.json")).is_none());
        assert!(DocFormat::from_path(Path::new("Cargo.lock")).is_none());
        assert_eq!(
            DocFormat::from_path(Path::new("merge/mundo.json")),
            Some(DocFormat::Json)
        );

        let json_bytes = br#"[{"secao":"Giro LATAM","titulo":"Acordo comercial no Chile","embedding":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25]}]"#;
        let jt = extract_document_text(Path::new("mundo.json"), json_bytes).unwrap();
        assert!(jt.contains("secao: Giro LATAM"));
        assert!(jt.contains("Acordo comercial no Chile"));
        assert!(!jt.contains("25"));

        let csv_bytes = "Candidato,Votos,Estado\n\"Maria, Silva\",12500,SP\n".as_bytes();
        let ct = extract_document_text(Path::new("dados.csv"), csv_bytes).unwrap();
        assert!(ct.contains("Candidato | Votos | Estado"));
        assert!(ct.contains("Maria, Silva | 12500 | SP"));

        let html_bytes = "<html><head><style>/* título público */ .x{color:red}</style><script>const msg = \"número único de edição\";</script></head><body><h1>Edição 730</h1><p>Resumo &amp; pauta</p></body></html>".as_bytes();
        let ht = extract_document_text(Path::new("capa.html"), html_bytes).unwrap();
        assert!(ht.contains("Edição 730"));
        assert!(ht.contains("Resumo & pauta"));
        assert!(!ht.contains("número único"));
    }

    #[test]
    fn extracts_docx_pptx_xlsx_odf_and_rtf() {
        let docx = make_zip(&[(
            "word/document.xml",
            r#"<w:document><w:body><w:p><w:r><w:t>Contrato de locação &amp; cláusula</w:t></w:r></w:p></w:body></w:document>"#,
        )]);
        let dt = extract_document_text(Path::new("contrato.docx"), &docx).unwrap();
        assert!(dt.contains("Contrato de locação & cláusula"));

        let pptx = make_zip(&[
            (
                "ppt/slides/slide2.xml",
                r#"<p:sld><a:p><a:t>Segunda pauta economia</a:t></a:p></p:sld>"#,
            ),
            (
                "ppt/slides/slide1.xml",
                r#"<p:sld><a:p><a:t>Abertura Rádio Café</a:t></a:p></p:sld>"#,
            ),
            (
                "ppt/notesSlides/notesSlide1.xml",
                r#"<p:notes><a:p><a:t>Lembrar vinheta</a:t></a:p></p:notes>"#,
            ),
        ]);
        let pt = extract_document_text(Path::new("episodio.pptx"), &pptx).unwrap();
        assert!(pt.find("## Slide 1").unwrap() < pt.find("## Slide 2").unwrap());
        assert!(pt.contains("Abertura Rádio Café"));
        assert!(pt.contains("Notes: Lembrar vinheta"));
        assert!(pt.contains("Segunda pauta economia"));

        let xlsx = make_zip(&[
            (
                "xl/sharedStrings.xml",
                r#"<sst><si><t>Receita</t></si><si><t>Despesa</t></si><si><t>Janeiro</t></si></sst>"#,
            ),
            (
                "xl/workbook.xml",
                r#"<workbook><sheets><sheet name="FluxoCaixa" sheetId="1"/></sheets></workbook>"#,
            ),
            (
                "xl/worksheets/sheet1.xml",
                r#"<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>4200</v></c></row></sheetData></worksheet>"#,
            ),
        ]);
        let xt = extract_document_text(Path::new("planilha.xlsx"), &xlsx).unwrap();
        assert!(xt.contains("## FluxoCaixa"));
        assert!(xt.contains("Receita | Despesa"));
        assert!(xt.contains("Janeiro | 4200"));

        let odt = make_zip(&[(
            "content.xml",
            r#"<office:text><text:h>Relatório</text:h><text:p>Orçamento anual aprovado</text:p></office:text>"#,
        )]);
        let ot = extract_document_text(Path::new("relatorio.odt"), &odt).unwrap();
        assert!(ot.contains("Orçamento anual aprovado"));

        let rtf = br#"{\rtf1\ansi{\fonttbl{\f0 Arial;}}Relat\'f3rio de \par a\'e7\'e3o}"#;
        let rt = extract_document_text(Path::new("nota.rtf"), rtf).unwrap();
        assert!(rt.contains("Relatório de"));
        assert!(rt.contains("ação"));
    }

    #[test]
    fn masks_secret_columns_and_whole_secret_json_values() {
        let csv = b"servico,usuario,senha\nloja,ana,abacaxi2026\nblog,bia,\"dois abacaxis 27\"\n";
        let table = extract_document_text(Path::new("acessos.csv"), csv).unwrap();
        assert!(table.contains("servico | usuario | senha"));
        assert!(table.contains("loja | ana | [REDACTED_SECRET]"), "{table}");
        assert!(!table.contains("abacaxis"), "{table}");

        let json = br#"{"servico":"loja","banco":{"dbPassword":"tres abacaxis 28"},"token":"girassol","pin":{"senha":4821},"senhas":[],"passwd":["kiwi","uva"]}"#;
        let flat = extract_document_text(Path::new("app.json"), json).unwrap();
        assert!(flat.contains("servico: loja"));
        assert!(!flat.contains("abacaxis"), "{flat}");
        assert!(flat.contains("token: girassol"), "{flat}");
        assert!(!flat.contains("4821") && !flat.contains("kiwi"), "{flat}");
    }

    #[test]
    fn work_that_panics_or_takes_too_long_yields_nothing() {
        let short = Duration::from_millis(50);
        assert_eq!(finish_within(Duration::from_secs(60), || 7), Some(7));
        assert_eq!(
            finish_within(short, move || std::thread::sleep(short * 40)),
            None
        );
        let failed: Option<()> = finish_within(Duration::from_secs(60), || panic!("bad file"));
        assert_eq!(failed, None);
    }

    #[cfg(unix)]
    #[test]
    fn helper_programs_are_stopped_with_everything_they_started() {
        let shell = |script: &str| {
            let mut command = Command::new("sh");
            command.args(["-c", script]);
            command
        };
        let long = Duration::from_secs(60);
        assert_eq!(
            output_within(&mut shell("echo ok"), long),
            Some(b"ok\n".to_vec())
        );
        assert_eq!(output_within(&mut shell("echo no; exit 3"), long), None);
        assert_eq!(
            output_within(&mut Command::new("no-such-program"), long),
            None
        );

        let dir = tempfile::tempdir().unwrap();
        let (started, late) = (dir.path().join("started"), dir.path().join("late"));
        // The grandchild holds the output open and would write `late` if it were left running.
        let script = format!(
            "(touch '{}'; sleep 8; touch '{}') & wait",
            started.display(),
            late.display()
        );
        let begun = Instant::now();
        assert_eq!(
            output_within(&mut shell(&script), Duration::from_secs(3)),
            None
        );
        assert!(
            begun.elapsed() < Duration::from_secs(8),
            "{:?}",
            begun.elapsed()
        );
        assert!(started.is_file());
        std::thread::sleep(Duration::from_secs(9).saturating_sub(begun.elapsed()));
        assert!(!late.exists(), "a program outlived its limit");
    }

    #[test]
    fn cleans_pdf_page_breaks_and_hyphenation() {
        let raw = "Primeira pa-\nlavra do texto.\u{0C}Segunda página com conteúdo.";
        let cleaned = clean_pdf_text(raw);
        assert!(cleaned.contains("## Page 1"));
        assert!(cleaned.contains("Primeira palavra do texto."));
        assert!(cleaned.contains("## Page 2"));
        assert!(cleaned.contains("Segunda página com conteúdo."));
    }
}
