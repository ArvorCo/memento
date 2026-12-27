//! Tree-sitter AST symbol, signature, import, and call-graph extractor
//! for Rust, TypeScript/TSX, JavaScript/JSX, and Python.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::Result;
use tree_sitter::{Language, Node, Parser};

use super::extra_langs::{compact_body_digest, extract_extra_language};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeLang {
    Rust,
    TypeScript,
    Tsx,
    JavaScript,
    Python,
    Swift,
    Kotlin,
    Go,
    Java,
    C,
    Cpp,
    Ruby,
    CSharp,
    Php,
    Scala,
    Haskell,
    R,
    Julia,
    Lean,
    Sql,
    Shell,
    Markdown,
}

impl CodeLang {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "ts" | "mts" | "cts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "py" => Some(Self::Python),
            "swift" => Some(Self::Swift),
            "kt" | "kts" => Some(Self::Kotlin),
            "go" => Some(Self::Go),
            "java" => Some(Self::Java),
            "c" | "h" => Some(Self::C),
            "cc" | "cpp" | "cxx" | "hpp" | "hh" | "hxx" => Some(Self::Cpp),
            "rb" => Some(Self::Ruby),
            "cs" => Some(Self::CSharp),
            "php" => Some(Self::Php),
            "scala" | "sc" => Some(Self::Scala),
            "hs" | "lhs" => Some(Self::Haskell),
            "r" | "rmd" => Some(Self::R),
            "jl" => Some(Self::Julia),
            "lean" => Some(Self::Lean),
            "sql" => Some(Self::Sql),
            "sh" | "bash" | "zsh" => Some(Self::Shell),
            "md" | "mdx" => Some(Self::Markdown),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "typescript",
            Self::Tsx => "tsx",
            Self::JavaScript => "javascript",
            Self::Python => "python",
            Self::Swift => "swift",
            Self::Kotlin => "kotlin",
            Self::Go => "go",
            Self::Java => "java",
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::Ruby => "ruby",
            Self::CSharp => "csharp",
            Self::Php => "php",
            Self::Scala => "scala",
            Self::Haskell => "haskell",
            Self::R => "r",
            Self::Julia => "julia",
            Self::Lean => "lean",
            Self::Sql => "sql",
            Self::Shell => "shell",
            Self::Markdown => "markdown",
        }
    }

    fn language(self) -> Option<Language> {
        match self {
            Self::Rust => Some(tree_sitter_rust::LANGUAGE.into()),
            Self::TypeScript => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
            Self::Tsx => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
            Self::JavaScript => Some(tree_sitter_javascript::LANGUAGE.into()),
            Self::Python => Some(tree_sitter_python::LANGUAGE.into()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExtractedSymbol {
    pub symbol: String,
    pub qualified_name: String,
    pub kind: String,
    pub signature: String,
    pub doc: String,
    pub body: String,
    pub line_start: usize,
    pub line_end: usize,
    pub is_test: bool,
    pub calls: Vec<String>,
    pub imports: Vec<String>,
}

pub(crate) const NOISE_CALLEES: &[&str] = &[
    "clone",
    "unwrap",
    "expect",
    "ok",
    "err",
    "some",
    "none",
    "to_string",
    "to_owned",
    "as_str",
    "as_ref",
    "into",
    "from",
    "iter",
    "into_iter",
    "collect",
    "map",
    "filter",
    "push",
    "pop",
    "len",
    "is_empty",
    "get",
    "insert",
    "remove",
    "contains",
    "default",
    "new",
    "fmt",
    "println",
    "eprintln",
    "format",
    "vec",
    "log",
    "warn",
    "error",
    "info",
    "debug",
    "print",
    "str",
    "int",
    "float",
    "list",
    "dict",
    "set",
    "len",
    "range",
    "append",
    "join",
    "split",
    "strip",
    "replace",
    "trim",
    "assert",
    "assert_eq",
    "assert_ne",
    "require",
];

pub fn extract_file_symbols(
    lang: CodeLang,
    rel_path: &str,
    source: &str,
) -> Result<Vec<ExtractedSymbol>> {
    if lang == CodeLang::Markdown {
        return Ok(extract_markdown_sections(rel_path, source));
    }
    let Some(language) = lang.language() else {
        return Ok(extract_extra_language(lang, rel_path, source));
    };
    let mut parser = Parser::new();
    parser.set_language(&language)?;
    let Some(tree) = parser.parse(source, None) else {
        return Ok(Vec::new());
    };
    let root = tree.root_node();
    let bytes = source.as_bytes();
    let file_is_test = is_test_path(rel_path);
    let imports = collect_imports(lang, root, bytes);

    let mut out = Vec::new();
    match lang {
        CodeLang::Rust => {
            extract_rust(root, bytes, None, file_is_test, &imports, &mut out);
            let raw_mod_doc: String = source
                .lines()
                .take(40)
                .filter_map(|l| l.trim().strip_prefix("//!").map(str::trim))
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            let mod_doc: String = crate::ops_memory::redact_secrets(&raw_mod_doc)
                .0
                .chars()
                .take(360)
                .collect();
            if !mod_doc.is_empty() {
                if let Some(first) = out.iter_mut().find(|s| !s.is_test) {
                    if first.doc.is_empty() {
                        first.doc = mod_doc;
                    } else if !first.doc.contains(&mod_doc) {
                        first.doc = format!("{} — {}", first.doc, mod_doc)
                            .chars()
                            .take(420)
                            .collect();
                    }
                }
            }
        }
        CodeLang::TypeScript | CodeLang::Tsx | CodeLang::JavaScript => {
            extract_js_ts(root, bytes, None, file_is_test, &imports, &mut out)
        }
        CodeLang::Python => extract_python(root, bytes, None, file_is_test, &imports, &mut out),
        _ => unreachable!(),
    }
    Ok(out)
}

/// Extract structured Markdown sections (`#`, `##`, `###`) from repository docs
/// (`README.md`, `AGENTS.md`, `docs/*.md`, specs, ADRs) with exact `Lstart-Lend`
/// spans, concise section summaries, and backticked code symbol references.
fn extract_markdown_sections(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let file_stem = Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("doc")
        .to_owned();

    let mut headings: Vec<(usize, usize, String)> = Vec::new();
    let mut in_fence = false;
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=3).contains(&hashes) && trimmed.as_bytes().get(hashes) == Some(&b' ') {
            let text = trimmed[hashes..].trim().trim_end_matches('#').trim();
            if !text.is_empty() {
                headings.push((idx, hashes, text.to_owned()));
            }
        }
    }

    let doc_title = headings
        .iter()
        .find(|(_, lvl, _)| *lvl == 1)
        .map(|(_, _, t)| t.clone())
        .unwrap_or_else(|| file_stem.clone());

    let mut out = Vec::new();
    if headings.is_empty() {
        let (summary, refs) = summarize_markdown_slice(&lines);
        out.push(ExtractedSymbol {
            symbol: file_stem.clone(),
            qualified_name: file_stem.clone(),
            kind: "doc".to_owned(),
            signature: format!("# {file_stem}"),
            doc: summary.clone(),
            body: compact_body_digest(source, 1200),
            line_start: 1,
            line_end: lines.len(),
            is_test: false,
            calls: refs,
            imports: Vec::new(),
        });
        return out;
    }

    for (i, (start_idx, level, heading)) in headings.iter().enumerate().take(48) {
        let end_idx = headings
            .get(i + 1)
            .map(|(next_start, _, _)| next_start.saturating_sub(1))
            .unwrap_or_else(|| lines.len().saturating_sub(1));
        let slice = &lines[*start_idx..=end_idx.min(lines.len() - 1)];
        let (summary, refs) = summarize_markdown_slice(slice);
        let qualified = if *level == 1 || heading.eq_ignore_ascii_case(&doc_title) {
            heading.clone()
        } else {
            format!("{doc_title} > {heading}")
        };
        let hashes = "#".repeat(*level);
        let safe_heading = crate::ops_memory::redact_secrets(heading).0;
        let safe_qualified = crate::ops_memory::redact_secrets(&qualified).0;
        out.push(ExtractedSymbol {
            symbol: safe_heading.chars().take(120).collect(),
            qualified_name: safe_qualified.chars().take(180).collect(),
            kind: "doc".to_owned(),
            signature: format!("{hashes} {safe_heading}")
                .chars()
                .take(240)
                .collect(),
            doc: summary,
            body: compact_body_digest(&slice.join("\n"), 1200),
            line_start: start_idx + 1,
            line_end: end_idx + 1,
            is_test: false,
            calls: refs,
            imports: Vec::new(),
        });
    }
    out
}

fn summarize_markdown_slice(slice: &[&str]) -> (String, Vec<String>) {
    let mut summary_parts = Vec::new();
    let mut refs = BTreeSet::new();
    let mut in_fence = false;

    for (idx, line) in slice.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence {
            let mut rest = trimmed;
            while let Some(s) = rest.find('`') {
                let after = &rest[s + 1..];
                let Some(e) = after.find('`') else { break };
                let token = after[..e].trim();
                let ident = token
                    .split(['(', ' '])
                    .next()
                    .unwrap_or(token)
                    .rsplit([':', '.'])
                    .next()
                    .unwrap_or(token);
                if ident.len() >= 3
                    && ident.len() <= 64
                    && ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                    && (ident.contains('_') || ident.chars().any(|c| c.is_uppercase()))
                    && !NOISE_CALLEES.contains(&ident.to_ascii_lowercase().as_str())
                {
                    refs.insert(ident.to_owned());
                    if refs.len() >= 24 {
                        break;
                    }
                }
                rest = &after[e + 1..];
            }
            if idx > 0
                && !trimmed.is_empty()
                && !trimmed.starts_with("---")
                && summary_parts.len() < 6
            {
                summary_parts.push(trimmed);
            }
        }
    }

    let raw_summary: String = summary_parts.join("\n");
    let clean_summary = crate::ops_memory::redact_secrets(&raw_summary).0;
    let summary: String = clean_summary
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(300)
        .collect();
    (summary, refs.into_iter().collect())
}

/// Unified filename & directory classifier for test/probe files across all supported languages.
/// Note: `scripts/contracts/*` is intentionally NOT blanket-marked as test so reference clients
/// (e.g. `mobile_destinations.py`, `mobile_cloud.py`) stay discoverable; only explicit test/probe
/// filenames (`test_*`, `*_test.*`, `*Tests.swift`, `*Probe.*`, `*_probe.*`) are marked `is_test`.
pub(crate) fn is_test_path_any(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    let fname = Path::new(&lower)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    lower.contains("/tests/")
        || lower.starts_with("tests/")
        || lower.contains("/test/")
        || lower.starts_with("test/")
        || lower.contains("/__tests__/")
        || lower.starts_with("__tests__/")
        || lower.contains("/androidtest/")
        || lower.contains("/spec/")
        || lower.starts_with("spec/")
        || lower.contains("/e2e/")
        || lower.starts_with("e2e/")
        || lower.ends_with("_test.rs")
        || lower.ends_with("_tests.rs")
        || lower.ends_with("_test.py")
        || lower.ends_with("_test.ts")
        || lower.ends_with("_test.tsx")
        || lower.ends_with("_test.js")
        || lower.ends_with("_test.jsx")
        || lower.ends_with("_test.go")
        || lower.ends_with("_test.c")
        || lower.ends_with("_test.cc")
        || lower.ends_with("_test.cpp")
        || lower.ends_with("_spec.rb")
        || lower.ends_with("_test.rb")
        || lower.contains(".test.")
        || lower.contains(".spec.")
        || lower.contains("_probe.")
        || lower.contains(".probe.")
        || fname.starts_with("test_")
        || fname.ends_with("tests.swift")
        || fname.ends_with("test.swift")
        || fname.ends_with("probe.swift")
        || fname.ends_with("test.kt")
        || fname.ends_with("tests.kt")
        || fname.ends_with("probe.kt")
        || fname.ends_with("test.java")
        || fname.ends_with("tests.java")
        || fname.ends_with("probe.java")
        || fname.ends_with("test.cs")
        || fname.ends_with("tests.cs")
        || fname.ends_with("test.php")
        || fname.ends_with("spec.hs")
        || fname.ends_with("probe.py")
        || fname.ends_with("probe.ts")
        || fname.ends_with("probe.js")
        || fname.ends_with("probe.rs")
}

fn is_test_path(rel_path: &str) -> bool {
    is_test_path_any(rel_path)
}

fn node_text<'a>(node: Node<'a>, bytes: &'a [u8]) -> &'a str {
    node.utf8_text(bytes).unwrap_or("")
}

fn compact_signature(node: Node<'_>, bytes: &[u8]) -> String {
    let text = node_text(node, bytes);
    // Keep only the declaration header before the opening body `{` or `:` (for Python).
    let header = text
        .split('{')
        .next()
        .unwrap_or(text)
        .lines()
        .take(4)
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let raw_clean: String = header.split_whitespace().collect::<Vec<_>>().join(" ");
    let clean = crate::ops_memory::redact_secrets(&raw_clean).0;
    if clean.chars().count() > 240 {
        let mut cut: String = clean.chars().take(239).collect();
        cut.push('…');
        cut
    } else {
        clean
    }
}

fn compact_python_signature(node: Node<'_>, bytes: &[u8]) -> String {
    let text = node_text(node, bytes);
    let mut header = String::new();
    for line in text.lines().take(5) {
        let trimmed = line.trim();
        if !header.is_empty() {
            header.push(' ');
        }
        header.push_str(trimmed);
        if trimmed.ends_with(':') {
            break;
        }
    }
    let raw_clean: String = header.split_whitespace().collect::<Vec<_>>().join(" ");
    let clean = crate::ops_memory::redact_secrets(&raw_clean).0;
    if clean.chars().count() > 240 {
        let mut cut: String = clean.chars().take(239).collect();
        cut.push('…');
        cut
    } else {
        clean
    }
}

fn leading_doc_comment(node: Node<'_>, bytes: &[u8]) -> String {
    let mut lines = Vec::new();
    let mut prev = node.prev_sibling();
    while let Some(sib) = prev {
        match sib.kind() {
            "line_comment" | "block_comment" | "comment" => {
                let raw = node_text(sib, bytes).trim();
                let stripped = raw
                    .trim_start_matches("///")
                    .trim_start_matches("//!")
                    .trim_start_matches("//")
                    .trim_start_matches("/**")
                    .trim_start_matches("/*")
                    .trim_end_matches("*/")
                    .trim_start_matches('#')
                    .trim();
                if !stripped.is_empty() {
                    lines.push(stripped.to_owned());
                }
                prev = sib.prev_sibling();
            }
            "attribute_item" | "decorator" => {
                prev = sib.prev_sibling();
            }
            _ => break,
        }
    }
    lines.reverse();
    let joined = lines.join("\n");
    let clean = crate::ops_memory::redact_secrets(&joined)
        .0
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    clean.chars().take(300).collect()
}

fn collect_imports(lang: CodeLang, root: Node<'_>, bytes: &[u8]) -> Vec<String> {
    let mut imports = BTreeSet::new();
    let mut cursor = root.walk();
    for child in root.children(&mut cursor) {
        let keep = match lang {
            CodeLang::Rust => child.kind() == "use_declaration",
            CodeLang::TypeScript | CodeLang::Tsx | CodeLang::JavaScript => {
                child.kind() == "import_statement"
            }
            CodeLang::Python => {
                matches!(child.kind(), "import_statement" | "import_from_statement")
            }
            _ => false,
        };
        if keep {
            let line = node_text(child, bytes)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if !line.is_empty() && line.len() <= 140 {
                imports.insert(line);
            }
            if imports.len() >= 32 {
                break;
            }
        }
    }
    imports.into_iter().collect()
}

fn collect_calls_from_macro_text(raw: &str, calls: &mut BTreeSet<String>) {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    while i < bytes.len() && calls.len() < 48 {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &raw[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            // Match `ident(` or `ident::<...>(...)`
            let is_call = bytes.get(j) == Some(&b'(') || raw[j..].starts_with("::<");
            if is_call
                && ident.len() >= 3
                && !NOISE_CALLEES.contains(&ident.to_ascii_lowercase().as_str())
            {
                calls.insert(ident.to_owned());
            }
            continue;
        }
        i += 1;
    }
}

fn collect_calls(node: Node<'_>, bytes: &[u8]) -> Vec<String> {
    let mut calls = BTreeSet::new();
    fn walk(n: Node<'_>, bytes: &[u8], calls: &mut BTreeSet<String>) {
        if calls.len() >= 48 {
            return;
        }
        if matches!(n.kind(), "call_expression" | "call") {
            if let Some(func) = n.child_by_field_name("function") {
                let raw = node_text(func, bytes).trim();
                // Extract rightmost identifier (e.g. `self.index.search_hybrid_question` -> `search_hybrid_question`)
                let ident = raw
                    .rsplit(['.', ':'])
                    .next()
                    .unwrap_or(raw)
                    .trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '_');
                if ident.len() >= 3 && !NOISE_CALLEES.contains(&ident.to_ascii_lowercase().as_str())
                {
                    calls.insert(ident.to_owned());
                }
            }
        } else if n.kind() == "macro_invocation" {
            // Rust `assert_eq!(foo(), ...)` and similar macros wrap calls inside a raw `token_tree`.
            if let Some(tree) = n.child_by_field_name("token_tree").or_else(|| {
                let mut c = n.walk();
                let found = n.children(&mut c).find(|ch| ch.kind() == "token_tree");
                found
            }) {
                collect_calls_from_macro_text(node_text(tree, bytes), calls);
            }
        }
        let mut cursor = n.walk();
        for child in n.children(&mut cursor) {
            walk(child, bytes, calls);
        }
    }
    walk(node, bytes, &mut calls);
    calls.into_iter().collect()
}

fn has_rust_test_attr(node: Node<'_>, bytes: &[u8]) -> bool {
    let mut prev = node.prev_sibling();
    while let Some(sib) = prev {
        if sib.kind() == "attribute_item" {
            let text = node_text(sib, bytes);
            if text.contains("test") {
                return true;
            }
            prev = sib.prev_sibling();
        } else if sib.kind() == "line_comment" || sib.kind() == "block_comment" {
            prev = sib.prev_sibling();
        } else {
            break;
        }
    }
    false
}

fn extract_rust(
    node: Node<'_>,
    bytes: &[u8],
    parent_type: Option<&str>,
    in_test_scope: bool,
    imports: &[String],
    out: &mut Vec<ExtractedSymbol>,
) {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "function_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let symbol = node_text(name_node, bytes).to_owned();
                    let is_test = in_test_scope || has_rust_test_attr(child, bytes);
                    let kind = if is_test {
                        "test"
                    } else if parent_type.is_some() {
                        "method"
                    } else {
                        "fn"
                    };
                    let qualified_name = match parent_type {
                        Some(ty) => format!("{ty}::{symbol}"),
                        None => symbol.clone(),
                    };
                    out.push(ExtractedSymbol {
                        symbol,
                        qualified_name,
                        kind: kind.to_owned(),
                        signature: compact_signature(child, bytes),
                        doc: leading_doc_comment(child, bytes),
                        body: compact_body_digest(node_text(child, bytes), 8000),
                        line_start: child.start_position().row + 1,
                        line_end: child.end_position().row + 1,
                        is_test,
                        calls: collect_calls(child, bytes),
                        imports: imports.to_vec(),
                    });
                }
            }
            "struct_item" | "enum_item" | "trait_item" | "type_item" | "const_item"
            | "static_item" | "macro_definition" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let symbol = node_text(name_node, bytes).to_owned();
                    let kind = match child.kind() {
                        "struct_item" => "struct",
                        "enum_item" => "enum",
                        "trait_item" => "trait",
                        "type_item" => "type",
                        "macro_definition" => "macro",
                        _ => "const",
                    };
                    let mut doc = leading_doc_comment(child, bytes);
                    // Capture trailing inline comment on same line (e.g. `pub const DEFAULT_TTL_SECONDS: u64 = 86_400; // 24 hours`)
                    if let Some(next) = child.next_sibling() {
                        if next.kind() == "line_comment"
                            && next.start_position().row == child.end_position().row
                        {
                            let inline = node_text(next, bytes)
                                .trim()
                                .trim_start_matches("//")
                                .trim();
                            if !inline.is_empty() {
                                if doc.is_empty() {
                                    doc = inline.to_owned();
                                } else {
                                    doc = format!("{doc} {inline}");
                                }
                            }
                        }
                    }
                    out.push(ExtractedSymbol {
                        symbol: symbol.clone(),
                        qualified_name: symbol,
                        kind: kind.to_owned(),
                        signature: compact_signature(child, bytes),
                        doc,
                        body: compact_body_digest(node_text(child, bytes), 4000),
                        line_start: child.start_position().row + 1,
                        line_end: child.end_position().row + 1,
                        is_test: in_test_scope,
                        calls: Vec::new(),
                        imports: imports.to_vec(),
                    });
                }
            }
            "impl_item" => {
                let impl_ty = child
                    .child_by_field_name("type")
                    .map(|n| node_text(n, bytes).split('<').next().unwrap_or("").trim())
                    .filter(|s| !s.is_empty());
                if let Some(body) = child.child_by_field_name("body") {
                    extract_rust(body, bytes, impl_ty, in_test_scope, imports, out);
                }
            }
            "mod_item" => {
                let is_test_mod = in_test_scope
                    || has_rust_test_attr(child, bytes)
                    || child
                        .child_by_field_name("name")
                        .is_some_and(|n| node_text(n, bytes).contains("test"));
                if let Some(body) = child.child_by_field_name("body") {
                    extract_rust(body, bytes, parent_type, is_test_mod, imports, out);
                }
            }
            _ => {}
        }
    }
}

fn extract_js_ts(
    node: Node<'_>,
    bytes: &[u8],
    parent_class: Option<&str>,
    in_test_scope: bool,
    imports: &[String],
    out: &mut Vec<ExtractedSymbol>,
) {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "export_statement" => {
                extract_js_ts(child, bytes, parent_class, in_test_scope, imports, out);
            }
            "function_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let symbol = node_text(name_node, bytes).to_owned();
                    let is_test = in_test_scope || symbol.starts_with("test");
                    let line_start = child.start_position().row + 1;
                    let line_end = child.end_position().row + 1;
                    let qualified_name = match parent_class {
                        Some(p) => format!("{p}.{symbol}"),
                        None => symbol.clone(),
                    };
                    out.push(ExtractedSymbol {
                        symbol: symbol.clone(),
                        qualified_name,
                        kind: if is_test { "test" } else { "fn" }.to_owned(),
                        signature: compact_signature(child, bytes),
                        doc: leading_doc_comment(child, bytes),
                        body: compact_body_digest(node_text(child, bytes), 6000),
                        line_start,
                        line_end,
                        is_test,
                        calls: collect_calls(child, bytes),
                        imports: imports.to_vec(),
                    });
                    // Index direct nested helper functions (>= 5 lines) inside substantial
                    // top-level JS/TS functions (common React/Astro/DOM controller pattern).
                    if parent_class.is_none() && line_end.saturating_sub(line_start) >= 18 {
                        if let Some(body) = child.child_by_field_name("body") {
                            let mut inner_cur = body.walk();
                            for stmt in body.children(&mut inner_cur) {
                                if stmt.kind() == "function_declaration" {
                                    let s0 = stmt.start_position().row + 1;
                                    let s1 = stmt.end_position().row + 1;
                                    if s1.saturating_sub(s0) >= 4 {
                                        if let Some(iname) = stmt.child_by_field_name("name") {
                                            let isym = node_text(iname, bytes).to_owned();
                                            out.push(ExtractedSymbol {
                                                symbol: isym.clone(),
                                                qualified_name: format!("{symbol}.{isym}"),
                                                kind: if is_test { "test" } else { "fn" }
                                                    .to_owned(),
                                                signature: compact_signature(stmt, bytes),
                                                doc: leading_doc_comment(stmt, bytes),
                                                body: compact_body_digest(
                                                    node_text(stmt, bytes),
                                                    4000,
                                                ),
                                                line_start: s0,
                                                line_end: s1,
                                                is_test,
                                                calls: collect_calls(stmt, bytes),
                                                imports: imports.to_vec(),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "class_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let symbol = node_text(name_node, bytes).to_owned();
                    out.push(ExtractedSymbol {
                        symbol: symbol.clone(),
                        qualified_name: symbol.clone(),
                        kind: "class".to_owned(),
                        signature: compact_signature(child, bytes),
                        doc: leading_doc_comment(child, bytes),
                        body: compact_body_digest(node_text(child, bytes), 3200),
                        line_start: child.start_position().row + 1,
                        line_end: child.end_position().row + 1,
                        is_test: in_test_scope,
                        calls: Vec::new(),
                        imports: imports.to_vec(),
                    });
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_js_ts(body, bytes, Some(&symbol), in_test_scope, imports, out);
                    }
                }
            }
            "interface_declaration" | "type_alias_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let symbol = node_text(name_node, bytes).to_owned();
                    let kind = if child.kind() == "interface_declaration" {
                        "interface"
                    } else {
                        "type"
                    };
                    out.push(ExtractedSymbol {
                        symbol: symbol.clone(),
                        qualified_name: symbol,
                        kind: kind.to_owned(),
                        signature: compact_signature(child, bytes),
                        doc: leading_doc_comment(child, bytes),
                        body: compact_body_digest(node_text(child, bytes), 2400),
                        line_start: child.start_position().row + 1,
                        line_end: child.end_position().row + 1,
                        is_test: in_test_scope,
                        calls: Vec::new(),
                        imports: imports.to_vec(),
                    });
                }
            }
            "method_definition" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let symbol = node_text(name_node, bytes).to_owned();
                    let qualified_name = match parent_class {
                        Some(cls) => format!("{cls}.{symbol}"),
                        None => symbol.clone(),
                    };
                    out.push(ExtractedSymbol {
                        symbol,
                        qualified_name,
                        kind: "method".to_owned(),
                        signature: compact_signature(child, bytes),
                        doc: leading_doc_comment(child, bytes),
                        body: compact_body_digest(node_text(child, bytes), 6000),
                        line_start: child.start_position().row + 1,
                        line_end: child.end_position().row + 1,
                        is_test: in_test_scope,
                        calls: collect_calls(child, bytes),
                        imports: imports.to_vec(),
                    });
                }
            }
            "lexical_declaration" | "variable_declaration" => {
                let mut decl_cursor = child.walk();
                for decl in child.children(&mut decl_cursor) {
                    if decl.kind() == "variable_declarator" {
                        let Some(name_node) = decl.child_by_field_name("name") else {
                            continue;
                        };
                        let Some(value_node) = decl.child_by_field_name("value") else {
                            continue;
                        };
                        let symbol = node_text(name_node, bytes).to_owned();
                        if !symbol.chars().all(|c| c.is_alphanumeric() || c == '_') {
                            continue;
                        }
                        if matches!(
                            value_node.kind(),
                            "arrow_function" | "function_expression" | "function"
                        ) {
                            out.push(ExtractedSymbol {
                                symbol: symbol.clone(),
                                qualified_name: symbol,
                                kind: "fn".to_owned(),
                                signature: compact_signature(child, bytes),
                                doc: leading_doc_comment(child, bytes),
                                body: compact_body_digest(node_text(child, bytes), 2000),
                                line_start: child.start_position().row + 1,
                                line_end: child.end_position().row + 1,
                                is_test: in_test_scope,
                                calls: collect_calls(value_node, bytes),
                                imports: imports.to_vec(),
                            });
                        } else if parent_class.is_none()
                            && symbol.len() >= 3
                            && node_text(child, bytes).trim_start().starts_with("const ")
                        {
                            out.push(ExtractedSymbol {
                                symbol: symbol.clone(),
                                qualified_name: symbol,
                                kind: "const".to_owned(),
                                signature: compact_signature(child, bytes),
                                doc: leading_doc_comment(child, bytes),
                                body: compact_body_digest(node_text(child, bytes), 800),
                                line_start: child.start_position().row + 1,
                                line_end: child.end_position().row + 1,
                                is_test: in_test_scope,
                                calls: Vec::new(),
                                imports: imports.to_vec(),
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn python_docstring(node: Node<'_>, bytes: &[u8]) -> String {
    let Some(body) = node.child_by_field_name("body") else {
        return String::new();
    };
    let mut cursor = body.walk();
    let Some(first) = body.children(&mut cursor).next() else {
        return String::new();
    };
    if first.kind() == "expression_statement" {
        let raw = node_text(first, bytes).trim();
        if raw.starts_with("\"\"\"") || raw.starts_with("'''") {
            let unquoted = raw
                .trim_start_matches("\"\"\"")
                .trim_end_matches("\"\"\"")
                .trim_start_matches("'''")
                .trim_end_matches("'''");
            let clean = crate::ops_memory::redact_secrets(unquoted)
                .0
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            return clean.chars().take(300).collect();
        }
    }
    String::new()
}

fn extract_python(
    node: Node<'_>,
    bytes: &[u8],
    parent_class: Option<&str>,
    in_test_scope: bool,
    imports: &[String],
    out: &mut Vec<ExtractedSymbol>,
) {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        let actual = if child.kind() == "decorated_definition" {
            child.child_by_field_name("definition").unwrap_or(child)
        } else {
            child
        };
        match actual.kind() {
            "function_definition" => {
                if let Some(name_node) = actual.child_by_field_name("name") {
                    let symbol = node_text(name_node, bytes).to_owned();
                    let is_test = in_test_scope || symbol.starts_with("test_");
                    let kind = if is_test {
                        "test"
                    } else if parent_class.is_some() {
                        "method"
                    } else {
                        "fn"
                    };
                    let qualified_name = match parent_class {
                        Some(cls) => format!("{cls}.{symbol}"),
                        None => symbol.clone(),
                    };
                    let doc = python_docstring(actual, bytes);
                    let doc = if doc.is_empty() {
                        leading_doc_comment(child, bytes)
                    } else {
                        doc
                    };
                    out.push(ExtractedSymbol {
                        symbol,
                        qualified_name,
                        kind: kind.to_owned(),
                        signature: compact_python_signature(actual, bytes),
                        doc,
                        body: compact_body_digest(node_text(actual, bytes), 6000),
                        line_start: child.start_position().row + 1,
                        line_end: child.end_position().row + 1,
                        is_test,
                        calls: collect_calls(actual, bytes),
                        imports: imports.to_vec(),
                    });
                }
            }
            "class_definition" => {
                if let Some(name_node) = actual.child_by_field_name("name") {
                    let symbol = node_text(name_node, bytes).to_owned();
                    let doc = python_docstring(actual, bytes);
                    out.push(ExtractedSymbol {
                        symbol: symbol.clone(),
                        qualified_name: symbol.clone(),
                        kind: "class".to_owned(),
                        signature: compact_python_signature(actual, bytes),
                        doc,
                        body: compact_body_digest(node_text(actual, bytes), 1800),
                        line_start: child.start_position().row + 1,
                        line_end: child.end_position().row + 1,
                        is_test: in_test_scope,
                        calls: Vec::new(),
                        imports: imports.to_vec(),
                    });
                    if let Some(body) = actual.child_by_field_name("body") {
                        extract_python(body, bytes, Some(&symbol), in_test_scope, imports, out);
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_rust_struct_methods_calls_and_tests() -> Result<()> {
        let src = r#"
use std::path::Path;

/// High-speed engine
pub struct Engine {
    size: usize,
}

impl Engine {
    /// Run a hybrid lookup
    pub fn search_hybrid(&self, query: &str) -> usize {
        self.rank_candidates(query)
    }

    fn rank_candidates(&self, q: &str) -> usize {
        q.len()
    }
}

#[test]
fn test_search_hybrid_works() {
    let e = Engine { size: 1 };
    assert_eq!(e.search_hybrid("abc"), 3);
}
"#;
        let syms = extract_file_symbols(CodeLang::Rust, "src/engine.rs", src)?;
        let search = syms
            .iter()
            .find(|s| s.qualified_name == "Engine::search_hybrid")
            .expect("method extracted");
        assert_eq!(search.kind, "method");
        assert!(search.doc.contains("Run a hybrid lookup"));
        assert!(search.calls.contains(&"rank_candidates".to_owned()));

        let test_fn = syms
            .iter()
            .find(|s| s.symbol == "test_search_hybrid_works")
            .expect("test extracted");
        assert!(test_fn.is_test);
        assert!(test_fn.calls.contains(&"search_hybrid".to_owned()));
        Ok(())
    }

    #[test]
    fn extracts_typescript_and_python_symbols() -> Result<()> {
        let ts = r#"
import { Router } from "express";
export class AuthService {
  /** Verify bearer token */
  verifyToken(token: string): boolean {
    return decodeJwt(token);
  }
}
export const formatHeader = (name: string) => name.trim();
"#;
        let ts_syms = extract_file_symbols(CodeLang::TypeScript, "src/auth.ts", ts)?;
        assert!(ts_syms
            .iter()
            .any(|s| s.qualified_name == "AuthService.verifyToken"
                && s.calls.contains(&"decodeJwt".to_owned())));
        assert!(ts_syms.iter().any(|s| s.symbol == "formatHeader"));

        let py = r#"
from pathlib import Path
def compute_score(items):
    """Compute weighted RRF score."""
    return normalize_scores(items)
def test_compute_score():
    assert compute_score([]) == 0
"#;
        let py_syms = extract_file_symbols(CodeLang::Python, "tools/score.py", py)?;
        let f = py_syms
            .iter()
            .find(|s| s.symbol == "compute_score")
            .unwrap();
        assert!(f.doc.contains("weighted RRF"));
        assert!(f.calls.contains(&"normalize_scores".to_owned()));
        assert!(py_syms
            .iter()
            .any(|s| s.symbol == "test_compute_score" && s.is_test));

        let md = r#"# Architecture Overview

Memento uses `VaultIndex::search_hybrid_question` for hybrid retrieval.

## Preflight Packer

Combines `OpsStore` and `CodeStore` within a strict token budget.
"#;
        let md_syms = extract_file_symbols(CodeLang::Markdown, "docs/ARCH.md", md)?;
        assert_eq!(md_syms.len(), 2);
        assert_eq!(md_syms[0].kind, "doc");
        assert!(md_syms[0]
            .calls
            .contains(&"search_hybrid_question".to_owned()));
        assert_eq!(
            md_syms[1].qualified_name,
            "Architecture Overview > Preflight Packer"
        );
        assert!(md_syms[1].calls.contains(&"OpsStore".to_owned()));
        assert!(md_syms[1].calls.contains(&"CodeStore".to_owned()));
        Ok(())
    }

    #[test]
    fn p0_1_extracts_swift_and_kotlin_symbols_callers_and_tests() -> Result<()> {
        // Swift must be recognized
        let swift_lang = CodeLang::from_path(Path::new("Sources/AginusUI/HostConnection.swift"));
        assert!(swift_lang.is_some(), "Swift files must be indexed");

        let swift_src = r#"
import Foundation
import Network

/// A private address and port. Hosts are never reached through a public address.
public struct HostAddress: Equatable, Sendable {
    public let host: String
    public let port: UInt16

    public init(host: String, port: UInt16) throws {
        if isPublicAddress(host) {
            throw HostError.publicAddressRejected
        }
        self.host = host
        self.port = port
    }
}

public actor SecretScrubber {
    public func scrub(_ text: String) -> String {
        return redactSecretTokens(text)
    }
}

final class HostAddressTests: XCTestCase {
    func testRejectsPublicAddress() throws {
        _ = try HostAddress(host: "8.8.8.8", port: 443)
    }
}

@Test func swiftTestingChecksScrubber() async {
    let s = SecretScrubber()
    _ = await s.scrub("hello")
}
"#;
        let swift_syms = extract_file_symbols(
            swift_lang.unwrap(),
            "Sources/AginusUI/HostConnection.swift",
            swift_src,
        )?;
        assert!(swift_syms
            .iter()
            .any(|s| s.symbol == "HostAddress" && s.kind == "struct"));
        assert!(swift_syms
            .iter()
            .any(|s| s.symbol == "SecretScrubber" && s.kind == "actor"));
        assert!(swift_syms
            .iter()
            .any(|s| s.symbol == "testRejectsPublicAddress" && s.is_test));
        assert!(swift_syms
            .iter()
            .any(|s| s.symbol == "swiftTestingChecksScrubber" && s.is_test));

        // Kotlin must be recognized
        let kt_lang = CodeLang::from_path(Path::new("app/src/main/OrchestratorV2Contracts.kt"));
        assert!(kt_lang.is_some(), "Kotlin files must be indexed");

        let kt_src = r#"
package co.arvor.aginus.contracts

data class VaultGraphSnapshot(val schemaVersion: Int, val vaultRoot: String)

object GraphBridge {
    fun parseSnapshot(raw: String): VaultGraphSnapshot {
        return decodeJsonSnapshot(raw)
    }
}

class GraphBridgeTest {
    @Test
    fun parsesValidSnapshot() {
        GraphBridge.parseSnapshot("{}")
    }
}
"#;
        let kt_syms = extract_file_symbols(
            kt_lang.unwrap(),
            "app/src/main/OrchestratorV2Contracts.kt",
            kt_src,
        )?;
        assert!(kt_syms.iter().any(|s| s.symbol == "VaultGraphSnapshot"));
        assert!(kt_syms
            .iter()
            .any(|s| s.qualified_name == "GraphBridge.parseSnapshot"));
        assert!(kt_syms
            .iter()
            .any(|s| s.symbol == "parsesValidSnapshot" && s.is_test));
        Ok(())
    }

    #[test]
    fn extracts_go_java_cpp_ruby_and_sql_symbols() -> Result<()> {
        let go_syms = extract_file_symbols(
            CodeLang::Go,
            "pkg/cache/cache_test.go",
            "package cache\ntype Store struct { count int }\nfunc (s *Store) Put(k string) { persistKey(k) }\nfunc TestPut(t *testing.T) { s.Put(\"a\") }\n",
        )?;
        assert!(go_syms
            .iter()
            .any(|s| s.symbol == "Store" && s.kind == "struct"));
        assert!(go_syms.iter().any(|s| s.qualified_name == "Store.Put"));
        assert!(go_syms.iter().any(|s| s.symbol == "TestPut" && s.is_test));

        let java_syms = extract_file_symbols(
            CodeLang::Java,
            "src/SecretFilter.java",
            "public class SecretFilter {\n    public String redactToken(String s) { return maskKey(s); }\n}\n",
        )?;
        assert!(java_syms.iter().any(|s| s.symbol == "SecretFilter"));
        assert!(java_syms
            .iter()
            .any(|s| s.qualified_name == "SecretFilter.redactToken"));

        let cpp_syms = extract_file_symbols(
            CodeLang::Cpp,
            "src/kernel.cpp",
            "#define MAX_TOKENS 4096\nstruct RingBuffer { int cap; };\nint flush_ring(RingBuffer* b) { return write_all(b); }\n",
        )?;
        assert!(cpp_syms.iter().any(|s| s.symbol == "MAX_TOKENS"));
        assert!(cpp_syms.iter().any(|s| s.symbol == "RingBuffer"));
        assert!(cpp_syms.iter().any(|s| s.symbol == "flush_ring"));

        let rb_syms = extract_file_symbols(
            CodeLang::Ruby,
            "lib/mailer.rb",
            "class Mailer\n  def deliver_now(msg)\n    send_smtp(msg)\n  end\nend\n",
        )?;
        assert!(rb_syms.iter().any(|s| s.symbol == "Mailer"));
        assert!(rb_syms
            .iter()
            .any(|s| s.qualified_name == "Mailer.deliver_now"));

        let sql_syms = extract_file_symbols(
            CodeLang::Sql,
            "db/schema.sql",
            "CREATE TABLE IF NOT EXISTS response_cache (\n  id TEXT PRIMARY KEY,\n  estimated_tokens_saved INTEGER NOT NULL\n);\n",
        )?;
        assert!(sql_syms
            .iter()
            .any(|s| s.symbol == "response_cache" && s.body.contains("estimated_tokens_saved")));
        Ok(())
    }

    #[test]
    fn extracts_scala_haskell_r_julia_and_lean_symbols() -> Result<()> {
        let scala_syms = extract_file_symbols(
            CodeLang::Scala,
            "src/Planner.scala",
            "case class AgentPlan(id: String)\nobject Planner {\n  def assignIdle(p: AgentPlan): Boolean = pickWorker(p)\n}\n",
        )?;
        assert!(scala_syms.iter().any(|s| s.symbol == "AgentPlan"));
        assert!(scala_syms
            .iter()
            .any(|s| s.qualified_name == "Planner.assignIdle"));

        let hs_syms = extract_file_symbols(
            CodeLang::Haskell,
            "src/TokenBudget.hs",
            "module TokenBudget where\ndata Budget = Budget Int\nfitWithinBudget :: Int -> String -> String\nfitWithinBudget n s = take n s\n",
        )?;
        assert!(hs_syms.iter().any(|s| s.symbol == "Budget"));
        assert!(hs_syms.iter().any(|s| s.symbol == "fitWithinBudget"));

        let r_syms = extract_file_symbols(
            CodeLang::R,
            "R/pnad_survey.R",
            "compute_weighted_income <- function(df, weights) {\n  sum(df$income * weights)\n}\n",
        )?;
        assert!(r_syms
            .iter()
            .any(|s| s.symbol == "compute_weighted_income" && s.kind == "fn"));

        let jl_syms = extract_file_symbols(
            CodeLang::Julia,
            "src/Solver.jl",
            "struct SparseGrid\n  dim::Int\nend\nfunction solve_eigen(g::SparseGrid)\n  return factorize_grid(g)\nend\n",
        )?;
        assert!(jl_syms.iter().any(|s| s.symbol == "SparseGrid"));
        assert!(jl_syms.iter().any(|s| s.symbol == "solve_eigen"));

        let lean_syms = extract_file_symbols(
            CodeLang::Lean,
            "Aginus/Proofs/Safety.lean",
            "structure SecretPolicy where\n  masked : Bool\ndef redactAll (s : String) : String := s\ntheorem redact_preserves_safety : True := by\n  trivial\n",
        )?;
        assert!(lean_syms
            .iter()
            .any(|s| s.symbol == "SecretPolicy" && s.kind == "struct"));
        assert!(lean_syms.iter().any(|s| s.symbol == "redactAll"));
        assert!(lean_syms
            .iter()
            .any(|s| s.symbol == "redact_preserves_safety" && s.kind == "theorem"));

        // Multiline Swift function signature (> 4 parameter lines) must capture full body span
        let multiline_swift = r#"
public final class PlanCardEngine {
    public func buildPlanCard(
        prompt: String,
        routing: String,
        activePeerLoad: [String: Int] = [:],
        localOnlyPreferred: Bool = false,
        sessionId: String? = nil,
        availablePeerModels: [String: String] = [:]
    ) -> String {
        let idleAlt = activePeerLoad.first
        return idleAlt?.key ?? prompt
    }
}
"#;
        let ml_syms = extract_file_symbols(
            CodeLang::Swift,
            "Sources/PlanCardEngine.swift",
            multiline_swift,
        )?;
        let build = ml_syms
            .iter()
            .find(|s| s.qualified_name == "PlanCardEngine.buildPlanCard")
            .expect("multiline Swift method extracted");
        assert!(
            build.line_end > build.line_start + 5,
            "multiline signature must capture full method body, got L{}-L{}",
            build.line_start,
            build.line_end
        );
        assert!(build.body.contains("idleAlt"));
        Ok(())
    }
}
