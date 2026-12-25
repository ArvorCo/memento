//! Fast, comment/string-aware symbol, signature, body, call, and test extractors
//! for Swift, Kotlin, Go, Java, C/C++, Ruby, C#, PHP, SQL, and Shell.

use std::collections::BTreeSet;
use std::path::Path;

use super::parser::{CodeLang, ExtractedSymbol, NOISE_CALLEES};

/// Produce a compact, searchable body digest (comments, string literals, SQL identifiers,
/// field names, variable names, and expressions) capped to `max_chars`.
pub fn compact_body_digest(raw: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(max_chars.min(raw.len()));
    let mut prev_space = true;
    for ch in raw.chars() {
        if out.chars().count() >= max_chars {
            break;
        }
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_owned()
}

/// Extract function/method/constructor call targets from a source slice (skipping comments and strings).
pub fn scan_calls_in_slice(src: &str, self_symbol: &str) -> Vec<String> {
    let mut calls = BTreeSet::new();
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut in_line_comment = false;
    let mut block_comment_depth = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut escaped = false;

    while i < len && calls.len() < 48 {
        let b = bytes[i];
        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }
        if block_comment_depth > 0 {
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                block_comment_depth += 1;
                i += 2;
                continue;
            }
            if b == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                block_comment_depth -= 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            in_line_comment = true;
            i += 2;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            block_comment_depth = 1;
            i += 2;
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_quote = Some(b);
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &src[start..i];
            let mut j = i;
            while j < len && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            let is_call = bytes.get(j) == Some(&b'(')
                || (bytes.get(j) == Some(&b'<') && src[j..].find('(').is_some_and(|p| p < 48));
            if is_call && ident.len() >= 3 && ident != self_symbol {
                let lower = ident.to_ascii_lowercase();
                if !NOISE_CALLEES.contains(&lower.as_str()) && !is_control_keyword(&lower) {
                    calls.insert(ident.to_owned());
                }
            }
            continue;
        }
        i += 1;
    }
    calls.into_iter().collect()
}

fn is_control_keyword(lower: &str) -> bool {
    matches!(
        lower,
        "if" | "for"
            | "while"
            | "switch"
            | "catch"
            | "guard"
            | "return"
            | "throw"
            | "sizeof"
            | "typeof"
            | "when"
            | "match"
            | "loop"
            | "defer"
            | "select"
            | "case"
            | "else"
            | "init"
            | "super"
            | "self"
            | "this"
            | "func"
            | "fun"
            | "def"
            | "fn"
    )
}

pub fn extract_extra_language(
    lang: CodeLang,
    rel_path: &str,
    source: &str,
) -> Vec<ExtractedSymbol> {
    match lang {
        CodeLang::Swift => extract_swift(rel_path, source),
        CodeLang::Kotlin => extract_kotlin(rel_path, source),
        CodeLang::Go => extract_go(rel_path, source),
        CodeLang::Java | CodeLang::CSharp | CodeLang::Php => {
            extract_java_like(lang, rel_path, source)
        }
        CodeLang::C | CodeLang::Cpp => extract_c_cpp(rel_path, source),
        CodeLang::Ruby => extract_ruby(rel_path, source),
        CodeLang::Scala => extract_scala(rel_path, source),
        CodeLang::Haskell => extract_haskell(rel_path, source),
        CodeLang::R => extract_r(rel_path, source),
        CodeLang::Julia => extract_julia(rel_path, source),
        CodeLang::Lean => extract_lean(rel_path, source),
        CodeLang::Sql => extract_sql(rel_path, source),
        CodeLang::Shell => extract_shell(rel_path, source),
        _ => Vec::new(),
    }
}

fn extra_is_test_path(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    let fname = Path::new(&lower)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    lower.contains("/tests/")
        || lower.contains("/test/")
        || lower.contains("/__tests__/")
        || lower.contains("/androidtest/")
        || lower.contains("/spec/")
        || lower.contains("/e2e/")
        || lower.contains("/scripts/contracts/")
        || lower.starts_with("tests/")
        || lower.starts_with("test/")
        || lower.starts_with("__tests__/")
        || lower.starts_with("spec/")
        || lower.starts_with("e2e/")
        || lower.starts_with("scripts/contracts/")
        || lower.contains("_probe.")
        || lower.contains(".probe.")
        || fname.ends_with("tests.swift")
        || fname.ends_with("test.swift")
        || fname.ends_with("probe.swift")
        || fname.ends_with("test.kt")
        || fname.ends_with("tests.kt")
        || fname.ends_with("probe.kt")
        || fname.ends_with("_test.go")
        || fname.ends_with("test.java")
        || fname.ends_with("tests.java")
        || fname.ends_with("probe.java")
        || fname.ends_with("_test.c")
        || fname.ends_with("_test.cc")
        || fname.ends_with("_test.cpp")
        || fname.ends_with("_spec.rb")
        || fname.ends_with("_test.rb")
        || fname.ends_with("test.cs")
        || fname.ends_with("tests.cs")
        || fname.ends_with("test.php")
        || fname.starts_with("test_")
}

/// Precompute brace depth at the start of every line (ignoring comments and strings),
/// plus helper to find the closing line of a block starting on `start_line`.
struct LineIndex<'a> {
    lines: Vec<&'a str>,
    line_offsets: Vec<usize>,
    brace_delta: Vec<i32>,
    depth_at_start: Vec<i32>,
}

impl<'a> LineIndex<'a> {
    fn new(source: &'a str) -> Self {
        let mut lines = Vec::new();
        let mut line_offsets = Vec::new();
        let mut offset = 0usize;
        for chunk in source.split_inclusive('\n') {
            line_offsets.push(offset);
            lines.push(chunk.trim_end_matches(['\r', '\n']));
            offset += chunk.len();
        }
        if lines.is_empty() && !source.is_empty() {
            line_offsets.push(0);
            lines.push(source);
        }

        let mut brace_delta = Vec::with_capacity(lines.len());
        let mut depth_at_start = Vec::with_capacity(lines.len());
        let mut depth = 0i32;
        let mut block_comment = 0usize;
        let mut triple_quote = false;

        for line in &lines {
            depth_at_start.push(depth);
            let mut delta = 0i32;
            let b = line.as_bytes();
            let mut i = 0usize;
            let mut in_str: Option<u8> = None;
            let mut esc = false;

            while i < b.len() {
                if triple_quote {
                    if i + 2 < b.len() && &b[i..i + 3] == b"\"\"\"" {
                        triple_quote = false;
                        i += 3;
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if block_comment > 0 {
                    if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
                        block_comment += 1;
                        i += 2;
                    } else if b[i] == b'*' && i + 1 < b.len() && b[i + 1] == b'/' {
                        block_comment -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if let Some(q) = in_str {
                    if esc {
                        esc = false;
                    } else if b[i] == b'\\' {
                        esc = true;
                    } else if b[i] == q {
                        in_str = None;
                    }
                    i += 1;
                    continue;
                }
                if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
                    break;
                }
                if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
                    block_comment = 1;
                    i += 2;
                    continue;
                }
                if i + 2 < b.len() && &b[i..i + 3] == b"\"\"\"" {
                    triple_quote = true;
                    i += 3;
                    continue;
                }
                if b[i] == b'"' || b[i] == b'\'' {
                    in_str = Some(b[i]);
                    i += 1;
                    continue;
                }
                if b[i] == b'{' {
                    delta += 1;
                } else if b[i] == b'}' {
                    delta -= 1;
                }
                i += 1;
            }
            brace_delta.push(delta);
            depth = (depth + delta).max(0);
        }

        Self {
            lines,
            line_offsets,
            brace_delta,
            depth_at_start,
        }
    }

    /// Find the 0-based inclusive end line for a declaration starting at `start_idx`.
    fn find_block_end(&self, start_idx: usize) -> usize {
        let base_depth = self.depth_at_start[start_idx];
        let mut saw_open = false;
        let mut cur_depth = base_depth;
        let mut paren_depth: i32 = 0;
        let mut header_lines_after_parens: usize = 0;
        let max_scan = (start_idx + 500).min(self.lines.len());
        for i in start_idx..max_scan {
            let line = self.lines[i];
            if !saw_open {
                let code_part = line.split("//").next().unwrap_or(line);
                if line.contains('{') && self.brace_delta[i] >= 0 {
                    // Check if line opens a brace (could also close on same line, e.g. `{ return 1 }`)
                    saw_open = true;
                    if self.brace_delta[i] == 0 {
                        return i;
                    }
                } else {
                    for b in code_part.bytes() {
                        match b {
                            b'(' | b'[' => paren_depth += 1,
                            b')' | b']' => paren_depth = (paren_depth - 1).max(0),
                            _ => {}
                        }
                    }
                    // Semicolon outside parens terminates a bodyless declaration (interface/protocol/extern)
                    if paren_depth == 0 && code_part.trim_end().ends_with(';') {
                        return i;
                    }
                }
            }
            cur_depth += self.brace_delta[i];
            if saw_open && cur_depth <= base_depth {
                return i;
            }
            // Declaration without body (protocol/interface method, field, typealias, expression-body `=`).
            // Allow multiline parameter lists (Swift/Kotlin/Java/C++/Go/Scala) up to 24 header lines.
            if !saw_open {
                if paren_depth == 0 {
                    header_lines_after_parens += 1;
                    if header_lines_after_parens >= 4 {
                        return start_idx;
                    }
                } else if i >= start_idx + 24 {
                    return start_idx;
                }
            }
        }
        if saw_open {
            max_scan.saturating_sub(1)
        } else {
            start_idx
        }
    }

    fn slice_text(&self, source: &'a str, start_idx: usize, end_idx: usize) -> &'a str {
        let s = self.line_offsets.get(start_idx).copied().unwrap_or(0);
        let e = self
            .line_offsets
            .get(end_idx + 1)
            .copied()
            .unwrap_or(source.len());
        &source[s..e.min(source.len())]
    }

    fn leading_docs(&self, start_idx: usize) -> String {
        let mut docs = Vec::new();
        let mut i = start_idx;
        let mut in_block = false;
        while i > 0 {
            i -= 1;
            let trimmed = self.lines[i].trim();
            if trimmed.is_empty() {
                if !docs.is_empty() || in_block {
                    break;
                }
                continue;
            }
            if trimmed.starts_with('@') || trimmed.starts_with('#') || trimmed.starts_with('[') {
                continue;
            }
            if trimmed.ends_with("*/") {
                in_block = true;
            }
            if in_block {
                let cleaned = trimmed
                    .trim_start_matches("/**")
                    .trim_start_matches("/*")
                    .trim_end_matches("*/")
                    .trim_start_matches('*')
                    .trim();
                if !cleaned.is_empty() {
                    docs.push(cleaned.to_owned());
                }
                if trimmed.starts_with("/*") {
                    in_block = false;
                }
                continue;
            }
            if trimmed.starts_with("///") || trimmed.starts_with("//") {
                let cleaned = trimmed
                    .trim_start_matches("///")
                    .trim_start_matches("//")
                    .trim();
                if !cleaned.is_empty() {
                    docs.push(cleaned.to_owned());
                }
                continue;
            }
            break;
        }
        docs.reverse();
        docs.join(" ").chars().take(320).collect()
    }

    fn has_preceding_attribute(&self, start_idx: usize, needle: &str) -> bool {
        let mut i = start_idx;
        while i > 0 {
            i -= 1;
            let trimmed = self.lines[i].trim();
            if trimmed.is_empty() || trimmed.starts_with("//") {
                continue;
            }
            if trimmed.contains(needle) {
                return true;
            }
            if !trimmed.starts_with('@') && !trimmed.starts_with('[') {
                break;
            }
        }
        false
    }

    fn compact_header(&self, start_idx: usize, end_idx: usize) -> String {
        let mut parts = Vec::new();
        let last = end_idx.min(start_idx + 4);
        for line in &self.lines[start_idx..=last] {
            let t = line.trim();
            if let Some(before) = t.split('{').next() {
                let clean = before.trim();
                if !clean.is_empty() {
                    parts.push(clean);
                }
            }
            if t.contains('{') {
                break;
            }
        }
        let joined = parts
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if joined.chars().count() > 240 {
            let mut cut: String = joined.chars().take(239).collect();
            cut.push('…');
            cut
        } else {
            joined
        }
    }
}

fn read_ident(s: &str) -> Option<&str> {
    let s = s.trim_start();
    let end = s
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .count();
    if end == 0 {
        None
    } else {
        Some(&s[..end])
    }
}

fn strip_leading_modifiers<'a>(mut s: &'a str, modifiers: &[&str]) -> &'a str {
    loop {
        s = s.trim_start();
        // Skip attributes like `@MainActor`, `@discardableResult`, `@objc(...)`, `@Test`
        if s.starts_with('@') {
            let bytes = s.as_bytes();
            let mut i = 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'(' {
                let mut depth = 1usize;
                i += 1;
                while i < bytes.len() && depth > 0 {
                    if bytes[i] == b'(' {
                        depth += 1;
                    } else if bytes[i] == b')' {
                        depth -= 1;
                    }
                    i += 1;
                }
            }
            s = &s[i..];
            continue;
        }
        let mut matched = false;
        for m in modifiers {
            if let Some(rest) = s.strip_prefix(m) {
                if rest.is_empty() || rest.starts_with(char::is_whitespace) || rest.starts_with('(')
                {
                    if rest.starts_with('(') {
                        if let Some(close) = rest.find(')') {
                            s = &rest[close + 1..];
                            matched = true;
                            break;
                        }
                    } else {
                        s = rest;
                        matched = true;
                        break;
                    }
                }
            }
        }
        if !matched {
            break;
        }
    }
    s.trim_start()
}

// ---------------------------------------------------------------------------
// Swift Extractor
// ---------------------------------------------------------------------------

fn extract_swift(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    const MODS: &[&str] = &[
        "public",
        "private",
        "fileprivate",
        "internal",
        "open",
        "final",
        "static",
        "class",
        "override",
        "mutating",
        "nonmutating",
        "nonisolated",
        "isolated",
        "indirect",
        "convenience",
        "required",
        "lazy",
        "weak",
        "unowned",
        "async",
        "distributed",
        "consuming",
        "borrowing",
    ];
    let idx = LineIndex::new(source);
    let file_is_test = extra_is_test_path(rel_path);
    let mut imports = BTreeSet::new();
    for line in &idx.lines {
        let t = line.trim();
        if t.starts_with("import ") && t.len() <= 140 {
            imports.insert(t.to_owned());
            if imports.len() >= 32 {
                break;
            }
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();

    // Stack of active enclosing types: (name, closing_line, is_xctest_class)
    let mut type_stack: Vec<(String, usize, bool)> = Vec::new();
    let mut out = Vec::new();

    for i in 0..idx.lines.len() {
        while type_stack.last().is_some_and(|(_, end, _)| i > *end) {
            type_stack.pop();
        }
        let raw_line = idx.lines[i];
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('*') {
            continue;
        }
        let has_inline_test_attr = trimmed.contains("@Test");
        let rest = strip_leading_modifiers(trimmed, MODS);

        // Type declarations: struct, class, actor, enum, protocol, extension, typealias
        let type_kw = [
            ("struct ", "struct"),
            ("actor ", "actor"),
            ("enum ", "enum"),
            ("protocol ", "interface"),
            ("extension ", "extension"),
            ("typealias ", "type"),
        ]
        .into_iter()
        .find_map(|(kw, kind)| rest.strip_prefix(kw).map(|after| (kind, after)))
        .or_else(|| {
            // Handle `class Foo` (note: `class` was in MODS for `class func`, so check trimmed directly)
            let no_class_mod = strip_leading_modifiers(
                trimmed,
                &[
                    "public",
                    "private",
                    "fileprivate",
                    "internal",
                    "open",
                    "final",
                    "nonisolated",
                ],
            );
            no_class_mod
                .strip_prefix("class ")
                .filter(|after| {
                    !after.trim_start().starts_with("func ")
                        && !after.trim_start().starts_with("var ")
                        && !after.trim_start().starts_with("let ")
                })
                .map(|after| ("class", after))
        });

        if let Some((kind, after)) = type_kw {
            if let Some(name) = read_ident(after) {
                let end = idx.find_block_end(i);
                let is_xctest = after.contains("XCTestCase");
                let slice = idx.slice_text(source, i, end);
                let parent = type_stack.last().map(|(n, _, _)| n.as_str());
                let qualified_name = match parent {
                    Some(p) => format!("{p}.{name}"),
                    None => name.to_owned(),
                };
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name: qualified_name.clone(),
                    kind: kind.to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 6000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test: file_is_test || is_xctest,
                    calls: scan_calls_in_slice(slice, name),
                    imports: imports.clone(),
                });
                if kind != "type" && end > i {
                    type_stack.push((name.to_owned(), end, is_xctest));
                }
                continue;
            }
        }

        // Functions & initializers: `func name(` or `init(` / `init?(`
        if let Some(after) = rest.strip_prefix("func ") {
            if let Some(name) = read_ident(after) {
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                let in_xctest = type_stack.iter().any(|(_, _, t)| *t);
                let is_test = file_is_test
                    || has_inline_test_attr
                    || idx.has_preceding_attribute(i, "@Test")
                    || (in_xctest && name.starts_with("test"));
                let parent = type_stack.last().map(|(n, _, _)| n.as_str());
                let kind = if is_test {
                    "test"
                } else if parent.is_some() {
                    "method"
                } else {
                    "fn"
                };
                let qualified_name = match parent {
                    Some(p) => format!("{p}.{name}"),
                    None => name.to_owned(),
                };
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name,
                    kind: kind.to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 8000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test,
                    calls: scan_calls_in_slice(slice, name),
                    imports: imports.clone(),
                });
                continue;
            }
        } else if (rest.starts_with("init(")
            || rest.starts_with("init?(")
            || rest.starts_with("init!("))
            && !type_stack.is_empty()
        {
            let end = idx.find_block_end(i);
            let slice = idx.slice_text(source, i, end);
            let parent = type_stack.last().map(|(n, _, _)| n.as_str()).unwrap();
            out.push(ExtractedSymbol {
                symbol: format!("{parent}.init"),
                qualified_name: format!("{parent}.init"),
                kind: "method".to_owned(),
                signature: idx.compact_header(i, end),
                doc: idx.leading_docs(i),
                body: compact_body_digest(slice, 1600),
                line_start: i + 1,
                line_end: end + 1,
                is_test: file_is_test,
                calls: scan_calls_in_slice(slice, "init"),
                imports: imports.clone(),
            });
            continue;
        }

        // Top-level or static constants (`static let`, `public let`, top-level `let`/`var`)
        let is_const_prop = (trimmed.contains("static let ")
            || trimmed.contains("public let ")
            || idx.depth_at_start[i] == 0)
            && (rest.starts_with("let ") || rest.starts_with("var "));
        if is_const_prop {
            let after = rest
                .strip_prefix("let ")
                .or_else(|| rest.strip_prefix("var "))
                .unwrap_or("");
            if let Some(name) = read_ident(after) {
                if name.len() >= 3 {
                    let parent = type_stack.last().map(|(n, _, _)| n.as_str());
                    let qualified_name = match parent {
                        Some(p) => format!("{p}.{name}"),
                        None => name.to_owned(),
                    };
                    out.push(ExtractedSymbol {
                        symbol: name.to_owned(),
                        qualified_name,
                        kind: "const".to_owned(),
                        signature: idx.compact_header(i, i),
                        doc: idx.leading_docs(i),
                        body: compact_body_digest(raw_line, 400),
                        line_start: i + 1,
                        line_end: i + 1,
                        is_test: file_is_test,
                        calls: Vec::new(),
                        imports: imports.clone(),
                    });
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Kotlin Extractor
// ---------------------------------------------------------------------------

fn extract_kotlin(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    const MODS: &[&str] = &[
        "public",
        "private",
        "protected",
        "internal",
        "open",
        "final",
        "abstract",
        "sealed",
        "data",
        "enum",
        "inner",
        "value",
        "annotation",
        "companion",
        "override",
        "suspend",
        "inline",
        "operator",
        "infix",
        "tailrec",
        "external",
        "actual",
        "expect",
        "const",
        "lateinit",
    ];
    let idx = LineIndex::new(source);
    let file_is_test = extra_is_test_path(rel_path);
    let mut imports = BTreeSet::new();
    for line in &idx.lines {
        let t = line.trim();
        if (t.starts_with("import ") || t.starts_with("package ")) && t.len() <= 140 {
            imports.insert(t.to_owned());
            if imports.len() >= 32 {
                break;
            }
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();

    let mut type_stack: Vec<(String, usize)> = Vec::new();
    let mut out = Vec::new();

    for i in 0..idx.lines.len() {
        while type_stack.last().is_some_and(|(_, end)| i > *end) {
            type_stack.pop();
        }
        let raw_line = idx.lines[i];
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('*') {
            continue;
        }
        let has_inline_test = trimmed.contains("@Test");
        let rest = strip_leading_modifiers(trimmed, MODS);

        let type_kw = [
            ("class ", "class"),
            ("interface ", "interface"),
            ("object ", "struct"),
            ("typealias ", "type"),
        ]
        .into_iter()
        .find_map(|(kw, kind)| rest.strip_prefix(kw).map(|after| (kind, after)));

        if let Some((kind, after)) = type_kw {
            if let Some(name) = read_ident(after) {
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                let parent = type_stack.last().map(|(n, _)| n.as_str());
                let qualified_name = match parent {
                    Some(p) => format!("{p}.{name}"),
                    None => name.to_owned(),
                };
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name,
                    kind: kind.to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 1800),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test: file_is_test,
                    calls: scan_calls_in_slice(slice, name),
                    imports: imports.clone(),
                });
                if kind != "type" && end > i {
                    type_stack.push((name.to_owned(), end));
                }
                continue;
            }
        }

        if let Some(after) = rest.strip_prefix("fun ") {
            // Skip optional generic `<T>` and receiver `Type.`
            let mut fn_part = after.trim_start();
            if fn_part.starts_with('<') {
                if let Some(gt) = fn_part.find('>') {
                    fn_part = fn_part[gt + 1..].trim_start();
                }
            }
            // Handle extension functions `Receiver.funcName(`
            let before_paren = fn_part.split('(').next().unwrap_or(fn_part).trim();
            let name = before_paren.rsplit('.').next().and_then(read_ident);
            if let Some(name) = name {
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                let is_test =
                    file_is_test || has_inline_test || idx.has_preceding_attribute(i, "@Test");
                let parent = type_stack.last().map(|(n, _)| n.as_str());
                let kind = if is_test {
                    "test"
                } else if parent.is_some() {
                    "method"
                } else {
                    "fn"
                };
                let qualified_name = match parent {
                    Some(p) => format!("{p}.{name}"),
                    None => name.to_owned(),
                };
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name,
                    kind: kind.to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 2000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test,
                    calls: scan_calls_in_slice(slice, name),
                    imports: imports.clone(),
                });
                continue;
            }
        }

        if (trimmed.contains("const val ") || idx.depth_at_start[i] == 0)
            && (rest.starts_with("val ") || rest.starts_with("var "))
        {
            let after = rest
                .strip_prefix("val ")
                .or_else(|| rest.strip_prefix("var "))
                .unwrap_or("");
            if let Some(name) = read_ident(after) {
                if name.len() >= 3 {
                    let parent = type_stack.last().map(|(n, _)| n.as_str());
                    let qualified_name = match parent {
                        Some(p) => format!("{p}.{name}"),
                        None => name.to_owned(),
                    };
                    out.push(ExtractedSymbol {
                        symbol: name.to_owned(),
                        qualified_name,
                        kind: "const".to_owned(),
                        signature: idx.compact_header(i, i),
                        doc: idx.leading_docs(i),
                        body: compact_body_digest(raw_line, 400),
                        line_start: i + 1,
                        line_end: i + 1,
                        is_test: file_is_test,
                        calls: Vec::new(),
                        imports: imports.clone(),
                    });
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Go Extractor
// ---------------------------------------------------------------------------

fn extract_go(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let idx = LineIndex::new(source);
    let file_is_test = extra_is_test_path(rel_path);
    let mut imports = BTreeSet::new();
    for line in &idx.lines {
        let t = line.trim();
        if t.starts_with("import ") && t.len() <= 140 {
            imports.insert(t.to_owned());
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();
    let mut out = Vec::new();

    for i in 0..idx.lines.len() {
        if idx.depth_at_start[i] != 0 {
            continue;
        }
        let trimmed = idx.lines[i].trim();
        if let Some(after) = trimmed.strip_prefix("func ") {
            let after = after.trim_start();
            let (recv_type, rest) = if let Some(after_lp) = after.strip_prefix('(') {
                if let Some(rp) = after_lp.find(')') {
                    let recv = after_lp[..rp]
                        .split_whitespace()
                        .last()
                        .unwrap_or("")
                        .trim_start_matches('*');
                    (Some(recv), after_lp[rp + 1..].trim_start())
                } else {
                    (None, after)
                }
            } else {
                (None, after)
            };
            if let Some(name) = read_ident(rest) {
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                let is_test = file_is_test
                    || name.starts_with("Test")
                    || name.starts_with("Benchmark")
                    || name.starts_with("Fuzz");
                let kind = if is_test {
                    "test"
                } else if recv_type.is_some() {
                    "method"
                } else {
                    "fn"
                };
                let qualified_name = match recv_type {
                    Some(r) if !r.is_empty() => format!("{r}.{name}"),
                    _ => name.to_owned(),
                };
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name,
                    kind: kind.to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 2000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test,
                    calls: scan_calls_in_slice(slice, name),
                    imports: imports.clone(),
                });
            }
        } else if let Some(after) = trimmed.strip_prefix("type ") {
            if let Some(name) = read_ident(after) {
                let kind = if after.contains("struct") {
                    "struct"
                } else if after.contains("interface") {
                    "interface"
                } else {
                    "type"
                };
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name: name.to_owned(),
                    kind: kind.to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 1600),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test: file_is_test,
                    calls: Vec::new(),
                    imports: imports.clone(),
                });
            }
        } else if let Some(after) = trimmed.strip_prefix("const ") {
            if let Some(name) = read_ident(after) {
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name: name.to_owned(),
                    kind: "const".to_owned(),
                    signature: idx.compact_header(i, i),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(trimmed, 400),
                    line_start: i + 1,
                    line_end: i + 1,
                    is_test: file_is_test,
                    calls: Vec::new(),
                    imports: imports.clone(),
                });
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Java / C# / PHP Extractor
// ---------------------------------------------------------------------------

fn extract_java_like(lang: CodeLang, rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    const MODS: &[&str] = &[
        "public",
        "private",
        "protected",
        "internal",
        "static",
        "final",
        "abstract",
        "sealed",
        "partial",
        "readonly",
        "virtual",
        "override",
        "async",
        "synchronized",
        "native",
        "default",
        "strictfp",
        "extern",
    ];
    let idx = LineIndex::new(source);
    let file_is_test = extra_is_test_path(rel_path);
    let mut imports = BTreeSet::new();
    for line in &idx.lines {
        let t = line.trim();
        if (t.starts_with("import ") || t.starts_with("using ") || t.starts_with("use "))
            && t.len() <= 140
        {
            imports.insert(t.to_owned());
            if imports.len() >= 32 {
                break;
            }
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();

    let mut type_stack: Vec<(String, usize)> = Vec::new();
    let mut out = Vec::new();

    for i in 0..idx.lines.len() {
        while type_stack.last().is_some_and(|(_, end)| i > *end) {
            type_stack.pop();
        }
        let raw_line = idx.lines[i];
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('*') {
            continue;
        }
        let rest = strip_leading_modifiers(trimmed, MODS);

        let type_kw = [
            ("class ", "class"),
            ("record ", "struct"),
            ("struct ", "struct"),
            ("interface ", "interface"),
            ("enum ", "enum"),
            ("trait ", "trait"),
        ]
        .into_iter()
        .find_map(|(kw, kind)| rest.strip_prefix(kw).map(|after| (kind, after)));

        if let Some((kind, after)) = type_kw {
            if let Some(name) = read_ident(after) {
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                let parent = type_stack.last().map(|(n, _)| n.as_str());
                let qualified_name = match parent {
                    Some(p) => format!("{p}.{name}"),
                    None => name.to_owned(),
                };
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name,
                    kind: kind.to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 1800),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test: file_is_test,
                    calls: scan_calls_in_slice(slice, name),
                    imports: imports.clone(),
                });
                if end > i {
                    type_stack.push((name.to_owned(), end));
                }
                continue;
            }
        }

        // PHP `function foo(`
        if lang == CodeLang::Php {
            if let Some(after) = rest.strip_prefix("function ") {
                if let Some(name) = read_ident(after.trim_start_matches('&')) {
                    let end = idx.find_block_end(i);
                    let slice = idx.slice_text(source, i, end);
                    let is_test = file_is_test || name.starts_with("test");
                    let parent = type_stack.last().map(|(n, _)| n.as_str());
                    out.push(ExtractedSymbol {
                        symbol: name.to_owned(),
                        qualified_name: match parent {
                            Some(p) => format!("{p}.{name}"),
                            None => name.to_owned(),
                        },
                        kind: if is_test {
                            "test"
                        } else if parent.is_some() {
                            "method"
                        } else {
                            "fn"
                        }
                        .to_owned(),
                        signature: idx.compact_header(i, end),
                        doc: idx.leading_docs(i),
                        body: compact_body_digest(slice, 1800),
                        line_start: i + 1,
                        line_end: end + 1,
                        is_test,
                        calls: scan_calls_in_slice(slice, name),
                        imports: imports.clone(),
                    });
                }
            }
            continue;
        }

        // Java / C# method inside a type (depth == type_stack.len())
        if !type_stack.is_empty()
            && idx.depth_at_start[i] as usize == type_stack.len()
            && rest.contains('(')
            && !rest.ends_with(';')
            && !rest.starts_with("if")
            && !rest.starts_with("for")
            && !rest.starts_with("while")
            && !rest.starts_with("switch")
            && !rest.starts_with("catch")
        {
            if let Some(before_paren) = rest.split('(').next() {
                if let Some(name) = before_paren.split_whitespace().last().and_then(read_ident) {
                    if name.len() >= 2 && !is_control_keyword(&name.to_ascii_lowercase()) {
                        let end = idx.find_block_end(i);
                        let slice = idx.slice_text(source, i, end);
                        let is_test = file_is_test
                            || trimmed.contains("@Test")
                            || idx.has_preceding_attribute(i, "@Test")
                            || idx.has_preceding_attribute(i, "[Fact")
                            || idx.has_preceding_attribute(i, "[Test");
                        let parent = type_stack.last().map(|(n, _)| n.as_str()).unwrap();
                        out.push(ExtractedSymbol {
                            symbol: name.to_owned(),
                            qualified_name: format!("{parent}.{name}"),
                            kind: if is_test { "test" } else { "method" }.to_owned(),
                            signature: idx.compact_header(i, end),
                            doc: idx.leading_docs(i),
                            body: compact_body_digest(slice, 1800),
                            line_start: i + 1,
                            line_end: end + 1,
                            is_test,
                            calls: scan_calls_in_slice(slice, name),
                            imports: imports.clone(),
                        });
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// C / C++ Extractor
// ---------------------------------------------------------------------------

fn extract_c_cpp(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let idx = LineIndex::new(source);
    let file_is_test = extra_is_test_path(rel_path);
    let mut imports = BTreeSet::new();
    for line in &idx.lines {
        let t = line.trim();
        if t.starts_with("#include ") && t.len() <= 140 {
            imports.insert(t.to_owned());
            if imports.len() >= 32 {
                break;
            }
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();

    let mut out = Vec::new();
    for i in 0..idx.lines.len() {
        let trimmed = idx.lines[i].trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('*') {
            continue;
        }
        // `#define NAME ...`
        if let Some(after) = trimmed.strip_prefix("#define ") {
            if let Some(name) = read_ident(after) {
                if name.len() >= 3 {
                    out.push(ExtractedSymbol {
                        symbol: name.to_owned(),
                        qualified_name: name.to_owned(),
                        kind: "const".to_owned(),
                        signature: idx.compact_header(i, i),
                        doc: idx.leading_docs(i),
                        body: compact_body_digest(trimmed, 400),
                        line_start: i + 1,
                        line_end: i + 1,
                        is_test: file_is_test,
                        calls: Vec::new(),
                        imports: imports.clone(),
                    });
                }
            }
            continue;
        }
        // GoogleTest `TEST(Suite, Name)` / `TEST_F(Suite, Name)`
        if trimmed.starts_with("TEST(") || trimmed.starts_with("TEST_F(") {
            if let Some(inner) = trimmed.split('(').nth(1).and_then(|s| s.split(')').next()) {
                let name = inner
                    .split(',')
                    .map(str::trim)
                    .collect::<Vec<_>>()
                    .join("::");
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                out.push(ExtractedSymbol {
                    symbol: name.clone(),
                    qualified_name: name.clone(),
                    kind: "test".to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 1600),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test: true,
                    calls: scan_calls_in_slice(slice, &name),
                    imports: imports.clone(),
                });
            }
            continue;
        }
        if idx.depth_at_start[i] > 1 {
            continue;
        }
        let type_kw = [
            ("struct ", "struct"),
            ("class ", "class"),
            ("enum class ", "enum"),
            ("enum ", "enum"),
            ("typedef struct ", "struct"),
        ]
        .into_iter()
        .find_map(|(kw, kind)| trimmed.strip_prefix(kw).map(|after| (kind, after)));
        if let Some((kind, after)) = type_kw {
            if let Some(name) = read_ident(after) {
                let end = idx.find_block_end(i);
                if end > i || trimmed.contains('{') {
                    let slice = idx.slice_text(source, i, end);
                    out.push(ExtractedSymbol {
                        symbol: name.to_owned(),
                        qualified_name: name.to_owned(),
                        kind: kind.to_owned(),
                        signature: idx.compact_header(i, end),
                        doc: idx.leading_docs(i),
                        body: compact_body_digest(slice, 1800),
                        line_start: i + 1,
                        line_end: end + 1,
                        is_test: file_is_test,
                        calls: Vec::new(),
                        imports: imports.clone(),
                    });
                    continue;
                }
            }
        }
        // Top-level or class-level C/C++ function definition (has `(` and body `{` without trailing `;`)
        if trimmed.contains('(')
            && !trimmed.ends_with(';')
            && !trimmed.starts_with('#')
            && (trimmed.contains('{')
                || idx
                    .lines
                    .get(i + 1)
                    .is_some_and(|next| next.trim().starts_with('{')))
        {
            if let Some(before_paren) = trimmed.split('(').next() {
                let raw_name = before_paren
                    .split_whitespace()
                    .last()
                    .unwrap_or("")
                    .trim_start_matches(['*', '&']);
                let short_name = raw_name.rsplit("::").next().unwrap_or(raw_name);
                if read_ident(short_name) == Some(short_name)
                    && short_name.len() >= 2
                    && !is_control_keyword(&short_name.to_ascii_lowercase())
                {
                    let end = idx.find_block_end(i);
                    let slice = idx.slice_text(source, i, end);
                    let is_test = file_is_test || short_name.starts_with("test_");
                    out.push(ExtractedSymbol {
                        symbol: short_name.to_owned(),
                        qualified_name: raw_name.to_owned(),
                        kind: if is_test { "test" } else { "fn" }.to_owned(),
                        signature: idx.compact_header(i, end),
                        doc: idx.leading_docs(i),
                        body: compact_body_digest(slice, 2000),
                        line_start: i + 1,
                        line_end: end + 1,
                        is_test,
                        calls: scan_calls_in_slice(slice, short_name),
                        imports: imports.clone(),
                    });
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Ruby Extractor
// ---------------------------------------------------------------------------

fn extract_ruby(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let lines: Vec<&str> = source.lines().collect();
    let file_is_test = extra_is_test_path(rel_path);
    let mut imports = BTreeSet::new();
    for line in &lines {
        let t = line.trim();
        if (t.starts_with("require ") || t.starts_with("require_relative ")) && t.len() <= 140 {
            imports.insert(t.to_owned());
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();
    let mut current_class: Option<String> = None;
    let mut out = Vec::new();

    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(after) = t
            .strip_prefix("class ")
            .or_else(|| t.strip_prefix("module "))
        {
            if let Some(name) = read_ident(after) {
                let kind = if t.starts_with("module ") {
                    "module"
                } else {
                    "class"
                };
                current_class = Some(name.to_owned());
                let end = (i + 40).min(lines.len().saturating_sub(1));
                let body_slice = lines[i..=end].join("\n");
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name: name.to_owned(),
                    kind: kind.to_owned(),
                    signature: t.chars().take(240).collect(),
                    doc: ruby_leading_docs(&lines, i),
                    body: compact_body_digest(&body_slice, 1600),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test: file_is_test,
                    calls: Vec::new(),
                    imports: imports.clone(),
                });
            }
        } else if let Some(after) = t.strip_prefix("def ") {
            let raw = after
                .split(['(', ' ', ';'])
                .next()
                .unwrap_or("")
                .trim_start_matches("self.");
            if !raw.is_empty() {
                let indent = line.len() - line.trim_start().len();
                let mut end = i;
                for (j, l2) in lines.iter().enumerate().skip(i + 1).take(120) {
                    let l2_indent = l2.len() - l2.trim_start().len();
                    if l2.trim() == "end" && l2_indent <= indent {
                        end = j;
                        break;
                    }
                    end = j;
                }
                let body_slice = lines[i..=end].join("\n");
                let is_test = file_is_test || raw.starts_with("test_");
                let qualified_name = match &current_class {
                    Some(c) => format!("{c}.{raw}"),
                    None => raw.to_owned(),
                };
                out.push(ExtractedSymbol {
                    symbol: raw.to_owned(),
                    qualified_name,
                    kind: if is_test {
                        "test"
                    } else if current_class.is_some() {
                        "method"
                    } else {
                        "fn"
                    }
                    .to_owned(),
                    signature: t.chars().take(240).collect(),
                    doc: ruby_leading_docs(&lines, i),
                    body: compact_body_digest(&body_slice, 1800),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test,
                    calls: scan_calls_in_slice(&body_slice, raw),
                    imports: imports.clone(),
                });
            }
        }
    }
    out
}

fn ruby_leading_docs(lines: &[&str], start: usize) -> String {
    let mut docs = Vec::new();
    let mut i = start;
    while i > 0 {
        i -= 1;
        let t = lines[i].trim();
        if let Some(rest) = t.strip_prefix('#') {
            let clean = rest.trim();
            if !clean.is_empty() {
                docs.push(clean.to_owned());
            }
        } else {
            break;
        }
    }
    docs.reverse();
    docs.join(" ").chars().take(300).collect()
}

// ---------------------------------------------------------------------------
// SQL & Shell Extractors
// ---------------------------------------------------------------------------

fn extract_sql(_rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let lines: Vec<&str> = source.lines().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let t = lines[i].trim();
        let upper = t.to_ascii_uppercase();
        if upper.starts_with("CREATE ") {
            let mut end = i;
            while end < lines.len() && !lines[end].contains(';') && end - i < 80 {
                end += 1;
            }
            let end = end.min(lines.len().saturating_sub(1));
            let stmt = lines[i..=end].join("\n");
            let tokens: Vec<&str> = t.split_whitespace().collect();
            // Skip CREATE [OR REPLACE] [TEMP|TEMPORARY] TABLE|VIEW|INDEX|TRIGGER|FUNCTION [IF NOT EXISTS] <name>
            let mut pos = 1usize;
            while pos < tokens.len()
                && matches!(
                    tokens[pos].to_ascii_uppercase().as_str(),
                    "OR" | "REPLACE"
                        | "TEMP"
                        | "TEMPORARY"
                        | "UNIQUE"
                        | "VIRTUAL"
                        | "TABLE"
                        | "VIEW"
                        | "INDEX"
                        | "TRIGGER"
                        | "FUNCTION"
                        | "PROCEDURE"
                        | "IF"
                        | "NOT"
                        | "EXISTS"
                )
            {
                pos += 1;
            }
            if let Some(raw_name) = tokens.get(pos) {
                let name = raw_name
                    .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '(' | ';'))
                    .split('(')
                    .next()
                    .unwrap_or("");
                if !name.is_empty() {
                    out.push(ExtractedSymbol {
                        symbol: name.to_owned(),
                        qualified_name: name.to_owned(),
                        kind: "sql".to_owned(),
                        signature: t.chars().take(240).collect(),
                        doc: String::new(),
                        body: compact_body_digest(&stmt, 2000),
                        line_start: i + 1,
                        line_end: end + 1,
                        is_test: false,
                        calls: Vec::new(),
                        imports: Vec::new(),
                    });
                }
            }
            i = end + 1;
            continue;
        }
        i += 1;
    }
    out
}

fn extract_shell(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let idx = LineIndex::new(source);
    let file_is_test = extra_is_test_path(rel_path);
    let mut out = Vec::new();
    for i in 0..idx.lines.len() {
        let t = idx.lines[i].trim();
        let name = if let Some(after) = t.strip_prefix("function ") {
            read_ident(after)
        } else if t.contains("()") && !t.starts_with('#') {
            t.split("()").next().and_then(|s| {
                let s = s.trim();
                (read_ident(s) == Some(s)).then_some(s)
            })
        } else {
            None
        };
        if let Some(name) = name {
            let end = idx.find_block_end(i);
            let slice = idx.slice_text(source, i, end);
            out.push(ExtractedSymbol {
                symbol: name.to_owned(),
                qualified_name: name.to_owned(),
                kind: if file_is_test { "test" } else { "fn" }.to_owned(),
                signature: idx.compact_header(i, end),
                doc: String::new(),
                body: compact_body_digest(slice, 1600),
                line_start: i + 1,
                line_end: end + 1,
                is_test: file_is_test,
                calls: Vec::new(),
                imports: Vec::new(),
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Scala, Haskell, R, Julia, and Lean 4 Extractors
// ---------------------------------------------------------------------------

fn extract_scala(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    const MODS: &[&str] = &[
        "private",
        "protected",
        "final",
        "sealed",
        "abstract",
        "case",
        "implicit",
        "lazy",
        "override",
        "inline",
        "open",
        "opaque",
        "transparent",
        "given",
    ];
    let idx = LineIndex::new(source);
    let file_is_test = extra_is_test_path(rel_path)
        || rel_path.to_ascii_lowercase().ends_with("spec.scala")
        || rel_path.to_ascii_lowercase().ends_with("suite.scala");
    let mut imports = BTreeSet::new();
    for line in &idx.lines {
        let t = line.trim();
        if (t.starts_with("import ") || t.starts_with("package ")) && t.len() <= 140 {
            imports.insert(t.to_owned());
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();
    let mut type_stack: Vec<(String, usize)> = Vec::new();
    let mut out = Vec::new();

    for i in 0..idx.lines.len() {
        while type_stack.last().is_some_and(|(_, end)| i > *end) {
            type_stack.pop();
        }
        let trimmed = idx.lines[i].trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('*') {
            continue;
        }
        let rest = strip_leading_modifiers(trimmed, MODS);
        let type_kw = [
            ("class ", "class"),
            ("trait ", "trait"),
            ("object ", "struct"),
            ("enum ", "enum"),
            ("type ", "type"),
        ]
        .into_iter()
        .find_map(|(kw, kind)| rest.strip_prefix(kw).map(|a| (kind, a)));
        if let Some((kind, after)) = type_kw {
            if let Some(name) = read_ident(after) {
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                let qualified_name = match type_stack.last() {
                    Some((p, _)) => format!("{p}.{name}"),
                    None => name.to_owned(),
                };
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name,
                    kind: kind.to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 4000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test: file_is_test,
                    calls: scan_calls_in_slice(slice, name),
                    imports: imports.clone(),
                });
                if kind != "type" && end > i {
                    type_stack.push((name.to_owned(), end));
                }
                continue;
            }
        }
        if let Some(after) = rest.strip_prefix("def ") {
            if let Some(name) = read_ident(after) {
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                let is_test = file_is_test || name.starts_with("test");
                let parent = type_stack.last().map(|(n, _)| n.as_str());
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name: match parent {
                        Some(p) => format!("{p}.{name}"),
                        None => name.to_owned(),
                    },
                    kind: if is_test {
                        "test"
                    } else if parent.is_some() {
                        "method"
                    } else {
                        "fn"
                    }
                    .to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: idx.leading_docs(i),
                    body: compact_body_digest(slice, 4000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test,
                    calls: scan_calls_in_slice(slice, name),
                    imports: imports.clone(),
                });
            }
        }
    }
    out
}

fn extract_haskell(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let lines: Vec<&str> = source.lines().collect();
    let file_is_test =
        extra_is_test_path(rel_path) || rel_path.to_ascii_lowercase().ends_with("spec.hs");
    let mut imports = BTreeSet::new();
    for line in &lines {
        let t = line.trim();
        if t.starts_with("import ") && t.len() <= 140 {
            imports.insert(t.to_owned());
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();
    let mut out = Vec::new();

    for (i, line) in lines.iter().enumerate() {
        if line.starts_with(' ') || line.starts_with('\t') {
            continue;
        }
        let t = line.trim();
        if t.is_empty()
            || t.starts_with("--")
            || t.starts_with("import ")
            || t.starts_with("module ")
        {
            continue;
        }
        let type_kw = [
            ("data ", "enum"),
            ("newtype ", "struct"),
            ("type ", "type"),
            ("class ", "trait"),
        ]
        .into_iter()
        .find_map(|(kw, kind)| t.strip_prefix(kw).map(|a| (kind, a)));

        let mut end = i;
        while end + 1 < lines.len()
            && (lines[end + 1].starts_with(' ')
                || lines[end + 1].starts_with('\t')
                || lines[end + 1].trim().is_empty())
            && end - i < 40
        {
            end += 1;
        }
        while end > i && lines[end].trim().is_empty() {
            end -= 1;
        }

        if let Some((kind, after)) = type_kw {
            if let Some(name) = read_ident(after) {
                let body_slice = lines[i..=end].join("\n");
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name: name.to_owned(),
                    kind: kind.to_owned(),
                    signature: t.chars().take(240).collect(),
                    doc: String::new(),
                    body: compact_body_digest(&body_slice, 3000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test: file_is_test,
                    calls: Vec::new(),
                    imports: imports.clone(),
                });
                continue;
            }
        }
        // Top-level Haskell type signature `foo :: ...` (include following definition lines)
        if let Some((lhs, _)) = t.split_once("::") {
            let lhs = lhs.trim();
            if read_ident(lhs) == Some(lhs) && lhs.len() >= 2 {
                let mut fn_end = end;
                if fn_end + 1 < lines.len() && lines[fn_end + 1].starts_with(lhs) {
                    fn_end += 1;
                    while fn_end + 1 < lines.len()
                        && (lines[fn_end + 1].starts_with(' ')
                            || lines[fn_end + 1].starts_with('\t')
                            || lines[fn_end + 1].starts_with(lhs))
                        && fn_end - i < 50
                    {
                        fn_end += 1;
                    }
                }
                let body_slice = lines[i..=fn_end].join("\n");
                let is_test = file_is_test || lhs.starts_with("test") || lhs.starts_with("prop_");
                out.push(ExtractedSymbol {
                    symbol: lhs.to_owned(),
                    qualified_name: lhs.to_owned(),
                    kind: if is_test { "test" } else { "fn" }.to_owned(),
                    signature: t.chars().take(240).collect(),
                    doc: String::new(),
                    body: compact_body_digest(&body_slice, 4000),
                    line_start: i + 1,
                    line_end: fn_end + 1,
                    is_test,
                    calls: Vec::new(),
                    imports: imports.clone(),
                });
            }
        }
    }
    out
}

fn extract_r(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let idx = LineIndex::new(source);
    let file_is_test = extra_is_test_path(rel_path);
    let mut imports = BTreeSet::new();
    for line in &idx.lines {
        let t = line.trim();
        if (t.starts_with("library(") || t.starts_with("require(")) && t.len() <= 140 {
            imports.insert(t.to_owned());
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();
    let mut out = Vec::new();

    for i in 0..idx.lines.len() {
        let t = idx.lines[i].trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let assign_lhs = t
            .split_once("<-")
            .or_else(|| t.split_once('='))
            .filter(|(_, rhs)| rhs.trim_start().starts_with("function("))
            .map(|(lhs, _)| lhs.trim());
        if let Some(name) = assign_lhs {
            if !name.is_empty()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'))
            {
                let end = idx.find_block_end(i);
                let slice = idx.slice_text(source, i, end);
                let is_test = file_is_test || name.starts_with("test_");
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name: name.to_owned(),
                    kind: if is_test { "test" } else { "fn" }.to_owned(),
                    signature: idx.compact_header(i, end),
                    doc: ruby_leading_docs(&idx.lines, i),
                    body: compact_body_digest(slice, 4000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test,
                    calls: scan_calls_in_slice(slice, name),
                    imports: imports.clone(),
                });
            }
        }
    }
    out
}

fn extract_julia(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let lines: Vec<&str> = source.lines().collect();
    let file_is_test = extra_is_test_path(rel_path);
    let mut imports = BTreeSet::new();
    for line in &lines {
        let t = line.trim();
        if (t.starts_with("using ") || t.starts_with("import ")) && t.len() <= 140 {
            imports.insert(t.to_owned());
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();
    let mut out = Vec::new();

    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let decl = [
            ("mutable struct ", "struct"),
            ("struct ", "struct"),
            ("abstract type ", "interface"),
            ("module ", "module"),
            ("function ", "fn"),
            ("macro ", "macro"),
        ]
        .into_iter()
        .find_map(|(kw, kind)| t.strip_prefix(kw).map(|a| (kind, a)));

        if let Some((kind, after)) = decl {
            let raw_name = after
                .split(['(', '{', '<', ' '])
                .next()
                .unwrap_or("")
                .trim();
            if let Some(name) = read_ident(raw_name.trim_start_matches("Base.")) {
                let indent = line.len() - line.trim_start().len();
                let mut end = i;
                for (j, l2) in lines.iter().enumerate().skip(i + 1).take(120) {
                    let l2_indent = l2.len() - l2.trim_start().len();
                    if l2.trim() == "end" && l2_indent <= indent {
                        end = j;
                        break;
                    }
                    end = j;
                }
                let body_slice = lines[i..=end].join("\n");
                let is_test = file_is_test || name.starts_with("test_");
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name: name.to_owned(),
                    kind: if is_test && kind == "fn" {
                        "test"
                    } else {
                        kind
                    }
                    .to_owned(),
                    signature: t.chars().take(240).collect(),
                    doc: ruby_leading_docs(&lines, i),
                    body: compact_body_digest(&body_slice, 4000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test,
                    calls: scan_calls_in_slice(&body_slice, name),
                    imports: imports.clone(),
                });
            }
        }
    }
    out
}

fn extract_lean(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    const MODS: &[&str] = &[
        "private",
        "protected",
        "noncomputable",
        "partial",
        "unsafe",
        "local",
        "scoped",
        "meta",
    ];
    let lines: Vec<&str> = source.lines().collect();
    let file_is_test = extra_is_test_path(rel_path);
    let mut imports = BTreeSet::new();
    for line in &lines {
        let t = line.trim();
        if (t.starts_with("import ") || t.starts_with("open ")) && t.len() <= 140 {
            imports.insert(t.to_owned());
        }
    }
    let imports: Vec<String> = imports.into_iter().collect();
    let mut out = Vec::new();

    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("--") {
            continue;
        }
        let rest = strip_leading_modifiers(t, MODS);
        let decl = [
            ("theorem ", "theorem"),
            ("lemma ", "theorem"),
            ("axiom ", "theorem"),
            ("def ", "fn"),
            ("abbrev ", "fn"),
            ("structure ", "struct"),
            ("inductive ", "enum"),
            ("class ", "trait"),
            ("instance ", "impl"),
            ("namespace ", "module"),
        ]
        .into_iter()
        .find_map(|(kw, kind)| rest.strip_prefix(kw).map(|a| (kind, a)));

        if let Some((kind, after)) = decl {
            let raw_name = after.split(['(', '{', '[', ':', ' ']).next().unwrap_or("");
            let short_name = raw_name.rsplit('.').next().unwrap_or(raw_name);
            if let Some(name) = read_ident(short_name) {
                let mut end = i;
                while end + 1 < lines.len()
                    && (lines[end + 1].starts_with(' ')
                        || lines[end + 1].starts_with('\t')
                        || lines[end + 1].trim().is_empty())
                    && end - i < 60
                {
                    end += 1;
                }
                while end > i && lines[end].trim().is_empty() {
                    end -= 1;
                }
                let body_slice = lines[i..=end].join("\n");
                out.push(ExtractedSymbol {
                    symbol: name.to_owned(),
                    qualified_name: raw_name.to_owned(),
                    kind: kind.to_owned(),
                    signature: t.chars().take(240).collect(),
                    doc: String::new(),
                    body: compact_body_digest(&body_slice, 4000),
                    line_start: i + 1,
                    line_end: end + 1,
                    is_test: file_is_test,
                    calls: Vec::new(),
                    imports: imports.clone(),
                });
            }
        }
    }
    out
}
