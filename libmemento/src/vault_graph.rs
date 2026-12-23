//! Vault Knowledge Graph, Orphan Detection, Hygiene Suggestions, and Direct Vault Search.
//!
//! Strictly conforms to `contracts/orchestrator/v2/vault-graph.schema.json` so Aginus
//! (both Rust CLI/runtime and Swift macOS/Apple app) interoperates directly with
//! `memento graph`, `memento orphans`, `memento hygiene`, and `memento search --vault|--path`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

use anyhow::{bail, Context, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

pub const SCHEMA_VERSION: u32 = 2;
const MAX_VAULT_FILES: usize = 5_000;
const MAX_NOTE_BYTES: u64 = 512 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VaultGraphSnapshot {
    pub schema_version: u32,
    pub source_engine: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memento_version: Option<String>,
    pub vault_root: String,
    pub generated_at: String,
    pub nodes: Vec<VaultGraphNode>,
    pub edges: Vec<VaultGraphEdge>,
    pub orphan_node_ids: Vec<String>,
    pub hygiene_suggestions: Vec<VaultHygieneSuggestion>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VaultGraphNode {
    pub id: String,
    pub title: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relative_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    pub in_degree: u64,
    pub out_degree: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VaultGraphEdge {
    pub source: String,
    pub target: String,
    pub relation: String,
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VaultHygieneSuggestion {
    pub id: String,
    pub action: String,
    pub node_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suggested_target_ids: Vec<String>,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VaultSearchHit {
    pub node_id: String,
    pub title: String,
    pub relative_path: String,
    pub snippet: String,
    pub score: f64,
}

struct ParsedNote {
    id: String,
    title: String,
    stem: String,
    relative_path: String,
    rel_no_ext: String,
    kind: String,
    tags: BTreeSet<String>,
    terms: HashSet<String>,
    raw_links: Vec<String>,
    updated_at: String,
    clean_content: String,
    has_decision_cue: bool,
}

fn wikilink_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[\[([^\]|#]+?)(?:[|#][^\]]*)?\]\]").expect("valid regex"))
}

fn inline_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:^|[\s(])#([A-Za-z][A-Za-z0-9_-]{1,48})").expect("valid regex")
    })
}

fn scrub_text(input: &str) -> String {
    #[cfg(feature = "vault-search")]
    {
        crate::ops_memory::redact_secrets(input).0
    }
    #[cfg(not(feature = "vault-search"))]
    {
        input.to_owned()
    }
}

/// Build a `VaultGraphSnapshot` directly from a vault directory.
/// Strictly conforms to `contracts/orchestrator/v2/vault-graph.schema.json`.
pub fn build_vault_graph(vault_root: &Path) -> Result<VaultGraphSnapshot> {
    let std_root = canonical_or_existing(vault_root)?;
    let parsed_notes = parse_vault_notes(&std_root)?;

    let mut id_by_stem: HashMap<String, String> = HashMap::new();
    let mut id_by_rel_no_ext: HashMap<String, String> = HashMap::new();
    let mut id_by_title_lower: HashMap<String, String> = HashMap::new();

    for n in &parsed_notes {
        id_by_stem.insert(n.stem.to_lowercase(), n.id.clone());
        id_by_rel_no_ext.insert(n.rel_no_ext.to_lowercase(), n.id.clone());
        id_by_title_lower.insert(n.title.to_lowercase(), n.id.clone());
    }

    let mut edges: Vec<VaultGraphEdge> = Vec::new();
    let mut edge_set: HashSet<(String, String)> = HashSet::new();
    let mut in_degree: HashMap<String, u64> = HashMap::new();
    let mut out_degree: HashMap<String, u64> = HashMap::new();

    for n in &parsed_notes {
        in_degree.insert(n.id.clone(), 0);
        out_degree.insert(n.id.clone(), 0);
    }

    for note in &parsed_notes {
        for raw_target in &note.raw_links {
            let norm = raw_target.trim().to_lowercase();
            if norm.is_empty() {
                continue;
            }
            let norm_no_md = norm.strip_suffix(".md").unwrap_or(&norm);
            let resolved = id_by_rel_no_ext
                .get(norm_no_md)
                .or_else(|| id_by_stem.get(norm_no_md))
                .or_else(|| id_by_title_lower.get(&norm));
            let Some(target_id) = resolved else { continue };
            if target_id == &note.id {
                continue;
            }
            if !edge_set.insert((note.id.clone(), target_id.clone())) {
                continue;
            }
            let relation = if note.kind == "session" {
                "session_citation"
            } else {
                "wikilink"
            };
            edges.push(VaultGraphEdge {
                source: note.id.clone(),
                target: target_id.clone(),
                relation: relation.to_owned(),
                weight: 1.0,
            });
            *out_degree.entry(note.id.clone()).or_default() += 1;
            *in_degree.entry(target_id.clone()).or_default() += 1;
        }
    }

    let nodes: Vec<VaultGraphNode> = parsed_notes
        .iter()
        .map(|n| VaultGraphNode {
            id: n.id.clone(),
            title: n.title.clone(),
            kind: n.kind.clone(),
            relative_path: Some(n.relative_path.clone()),
            tags: n
                .tags
                .iter()
                .take(16)
                .map(|t| truncate_chars(t, 64))
                .collect(),
            in_degree: *in_degree.get(&n.id).unwrap_or(&0),
            out_degree: *out_degree.get(&n.id).unwrap_or(&0),
            updated_at: Some(n.updated_at.clone()),
        })
        .collect();

    let mut orphan_node_ids: Vec<String> = nodes
        .iter()
        .filter(|n| n.in_degree == 0 && n.out_degree == 0)
        .map(|n| n.id.clone())
        .collect();
    orphan_node_ids.sort();

    let orphan_set: HashSet<&str> = orphan_node_ids.iter().map(String::as_str).collect();
    let hygiene_suggestions = generate_hygiene_suggestions(&parsed_notes, &orphan_set);

    Ok(VaultGraphSnapshot {
        schema_version: SCHEMA_VERSION,
        source_engine: "memento_cli".to_owned(),
        memento_version: Some(env!("CARGO_PKG_VERSION").to_owned()),
        vault_root: truncate_chars(&std_root.display().to_string(), 512),
        generated_at: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
        nodes,
        edges,
        orphan_node_ids,
        hygiene_suggestions,
    })
}

/// Fast direct search over a vault directory (works on any per-bot vault or isolated dir
/// without requiring a prebuilt index) returning `VaultSearchHit` entries ranked by
/// accent-folded term coverage across title, tags, path, and body.
pub fn search_vault_root(
    vault_root: &Path,
    query: &str,
    limit: usize,
) -> Result<Vec<VaultSearchHit>> {
    let clean_query = scrub_text(query);
    let q_terms = tokenize_query(&clean_query);
    if q_terms.is_empty() {
        return Ok(Vec::new());
    }
    let std_root = canonical_or_existing(vault_root)?;
    let parsed_notes = parse_vault_notes(&std_root)?;
    let limit = limit.clamp(1, 100);

    let mut scored: Vec<(f64, VaultSearchHit)> = Vec::new();
    for note in &parsed_notes {
        let title_f = fold_text(&note.title);
        let path_f = fold_text(&note.relative_path);
        let tags_f = note
            .tags
            .iter()
            .map(|t| fold_text(t))
            .collect::<Vec<_>>()
            .join(" ");
        let body_f = fold_text(&note.clean_content);

        let mut raw_score = 0.0f64;
        let mut matched_terms = 0usize;
        for term in &q_terms {
            let mut hit_term = false;
            if title_f.contains(term.as_str()) {
                raw_score += 5.0;
                hit_term = true;
            }
            if tags_f.contains(term.as_str()) {
                raw_score += 3.5;
                hit_term = true;
            }
            if path_f.contains(term.as_str()) {
                raw_score += 2.5;
                hit_term = true;
            }
            if body_f.contains(term.as_str()) {
                let occ = body_f.matches(term.as_str()).count().min(6) as f64;
                raw_score += 1.2 + occ.ln_1p();
                hit_term = true;
            }
            if hit_term {
                matched_terms += 1;
            }
        }
        if matched_terms == 0 {
            continue;
        }
        let coverage = matched_terms as f64 / q_terms.len() as f64;
        let total = raw_score * (0.6 + 0.4 * coverage);
        let norm_score = (total / (total + 6.0)).clamp(0.01, 1.0);
        let snippet = extract_best_snippet(&note.clean_content, &q_terms);
        scored.push((
            total,
            VaultSearchHit {
                node_id: note.id.clone(),
                title: note.title.clone(),
                relative_path: note.relative_path.clone(),
                snippet,
                score: norm_score,
            },
        ));
    }

    scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.relative_path.cmp(&b.1.relative_path))
    });
    Ok(scored.into_iter().take(limit).map(|(_, h)| h).collect())
}

fn canonical_or_existing(path: &Path) -> Result<PathBuf> {
    if !path.exists() {
        bail!("vault root does not exist: {}", path.display());
    }
    if !path.is_dir() {
        bail!("vault root is not a directory: {}", path.display());
    }
    path.canonicalize()
        .with_context(|| format!("failed to canonicalize vault root {}", path.display()))
}

fn parse_vault_notes(std_root: &Path) -> Result<Vec<ParsedNote>> {
    let mut md_files: Vec<PathBuf> = Vec::new();
    for entry in walkdir::WalkDir::new(std_root)
        .follow_links(false)
        .max_depth(12)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            e.file_name().to_str().is_none_or(|name| {
                !name.starts_with('.') && name != "node_modules" && name != "target"
            })
        })
    {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() {
            continue;
        }
        let p = entry.path();
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            if let Ok(meta) = entry.metadata() {
                if meta.len() <= MAX_NOTE_BYTES {
                    md_files.push(p.to_path_buf());
                    if md_files.len() >= MAX_VAULT_FILES {
                        break;
                    }
                }
            }
        }
    }
    md_files.sort();

    let mut notes = Vec::with_capacity(md_files.len());
    let mut used_ids: HashSet<String> = HashSet::new();
    for file_path in md_files {
        let Ok(raw) = fs::read_to_string(&file_path) else {
            continue;
        };
        let clean = scrub_text(&raw);
        let Ok(rel) = file_path.strip_prefix(std_root) else {
            continue;
        };
        let rel_path = rel
            .components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/");
        let rel_no_ext = rel_path
            .strip_suffix(".md")
            .or_else(|| rel_path.strip_suffix(".MD"))
            .unwrap_or(&rel_path)
            .to_owned();
        let stem = file_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("note")
            .to_owned();
        let node_id = unique_node_id(&rel_no_ext, &rel_path, &mut used_ids);
        let title = truncate_chars(&extract_title(&clean, &stem), 200);
        let kind = infer_node_kind(&rel_path, &title, &clean).to_owned();
        let tags = extract_tags(&clean);
        let terms = extract_keywords(&format!("{title} {clean}"));
        let raw_links = extract_wikilinks(&clean);
        let updated_at = file_path
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .map(system_time_to_rfc3339)
            .unwrap_or_else(|| Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true));
        let lower = clean.to_lowercase();
        let has_decision_cue = lower.contains("decisão")
            || lower.contains("decisao")
            || lower.contains("decision:")
            || lower.contains("## decisão")
            || lower.contains("adr-");

        notes.push(ParsedNote {
            id: node_id,
            title,
            stem,
            relative_path: truncate_chars(&rel_path, 512),
            rel_no_ext,
            kind,
            tags,
            terms,
            raw_links,
            updated_at,
            clean_content: clean,
            has_decision_cue,
        });
    }
    Ok(notes)
}

fn generate_hygiene_suggestions(
    notes: &[ParsedNote],
    orphan_ids: &HashSet<&str>,
) -> Vec<VaultHygieneSuggestion> {
    let mut suggestions = Vec::new();
    let by_id: HashMap<&str, &ParsedNote> = notes.iter().map(|n| (n.id.as_str(), n)).collect();

    // 1. Suggest safe [[links]] for orphan notes based on tag & keyword Jaccard similarity
    let mut sorted_orphans: Vec<&str> = orphan_ids.iter().copied().collect();
    sorted_orphans.sort();
    for orphan_id in sorted_orphans {
        let Some(orphan) = by_id.get(orphan_id) else {
            continue;
        };
        let mut scored: Vec<(&str, &str, f64)> = Vec::new();
        for other in notes {
            if other.id == orphan.id {
                continue;
            }
            let tag_sim = jaccard_btree(&orphan.tags, &other.tags);
            let term_sim = jaccard_hash(&orphan.terms, &other.terms);
            let combined = tag_sim * 0.65 + term_sim * 0.35;
            if combined >= 0.15 {
                scored.push((other.id.as_str(), other.title.as_str(), combined));
            }
        }
        scored.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(b.0)));
        scored.truncate(3);

        let id = truncate_chars(&format!("hyg-orphan-{}", truncate_chars(orphan_id, 40)), 80);
        if !scored.is_empty() {
            let links_text = scored
                .iter()
                .map(|(_, title, _)| format!("[[{title}]]"))
                .collect::<Vec<_>>()
                .join(", ");
            suggestions.push(VaultHygieneSuggestion {
                id,
                action: "link_orphan".to_owned(),
                node_id: orphan.id.clone(),
                suggested_target_ids: scored.iter().map(|(tid, _, _)| (*tid).to_owned()).collect(),
                summary: truncate_chars(
                    &format!(
                        "Nota órfã '{}' tem afinidade com {}. Sugestão segura: conectar via wikilinks.",
                        orphan.title, links_text
                    ),
                    400,
                ),
            });
        } else {
            suggestions.push(VaultHygieneSuggestion {
                id,
                action: "link_orphan".to_owned(),
                node_id: orphan.id.clone(),
                suggested_target_ids: Vec::new(),
                summary: truncate_chars(
                    &format!(
                        "Nota órfã '{}' sem conexões de entrada ou saída. Considere vincular a um MOC ou projeto.",
                        orphan.title
                    ),
                    400,
                ),
            });
        }
    }

    // 2. Suggest creating a MOC when >= 3 notes share a tag and no MOC covers that tag
    let mut notes_by_tag: BTreeMap<&str, Vec<&ParsedNote>> = BTreeMap::new();
    let mut moc_tags: HashSet<String> = HashSet::new();
    for n in notes {
        if n.kind == "moc" {
            for t in &n.tags {
                moc_tags.insert(t.clone());
            }
            moc_tags.insert(n.title.to_lowercase());
        }
        for t in &n.tags {
            notes_by_tag.entry(t.as_str()).or_default().push(n);
        }
    }
    for (tag, cluster) in notes_by_tag {
        if cluster.len() >= 3 && !moc_tags.contains(tag) {
            let anchor = cluster[0];
            suggestions.push(VaultHygieneSuggestion {
                id: truncate_chars(
                    &format!("hyg-moc-{}", truncate_chars(&sanitize_node_id(tag), 40)),
                    80,
                ),
                action: "create_moc".to_owned(),
                node_id: anchor.id.clone(),
                suggested_target_ids: cluster.iter().map(|n| n.id.clone()).collect(),
                summary: truncate_chars(
                    &format!(
                        "{} notas compartilham #{} sem índice dedicado. Sugestão: criar MOC 'MOC-{}'.",
                        cluster.len(),
                        tag,
                        tag
                    ),
                    400,
                ),
            });
        }
    }

    // 3. Suggest promoting session notes containing architectural/product decisions
    for n in notes {
        if n.kind == "session" && n.has_decision_cue {
            suggestions.push(VaultHygieneSuggestion {
                id: truncate_chars(
                    &format!("hyg-promote-{}", truncate_chars(&n.id, 40)),
                    80,
                ),
                action: "promote_session_note".to_owned(),
                node_id: n.id.clone(),
                suggested_target_ids: Vec::new(),
                summary: truncate_chars(
                    &format!(
                        "Sessão '{}' registra uma decisão relevante. Sugestão: promover para nota permanente de decisão.",
                        n.title
                    ),
                    400,
                ),
            });
        }
    }

    suggestions
}

fn sanitize_node_id(raw: &str) -> String {
    let folded = fold_text(raw);
    let mut out = String::with_capacity(folded.len());
    for ch in folded.chars() {
        if ch == ' ' {
            out.push('-');
        } else if ch.is_ascii_alphanumeric() || matches!(ch, '/' | '_' | '-') {
            out.push(ch);
        }
    }
    if out.is_empty() {
        "note".to_owned()
    } else {
        truncate_chars(&out, 160)
    }
}

/// Deterministic 64-bit FNV-1a hex suffix (8 chars) used to guarantee every distinct
/// relative file path gets a 100% unique `id` even when sanitized slugs collide.
fn short_path_hash(rel_path: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in rel_path.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{:08x}", (hash ^ (hash >> 32)) as u32)
}

fn unique_node_id(raw_slug: &str, exact_rel_path: &str, used: &mut HashSet<String>) -> String {
    let base = sanitize_node_id(raw_slug);
    if used.insert(base.clone()) {
        return base;
    }
    let suffix = short_path_hash(exact_rel_path);
    let prefix = truncate_chars(&base, 151);
    let mut candidate = format!("{prefix}-{suffix}");
    let mut counter = 2usize;
    while !used.insert(candidate.clone()) {
        let p = truncate_chars(&base, 146);
        candidate = format!("{p}-{suffix}-{counter}");
        counter += 1;
    }
    candidate
}

fn extract_title(markdown: &str, fallback: &str) -> String {
    for line in markdown.lines().take(20) {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("# ") {
            let heading = rest.trim();
            if !heading.is_empty() {
                return heading.to_owned();
            }
        }
    }
    fallback.to_owned()
}

fn infer_node_kind(relative_path: &str, title: &str, content: &str) -> &'static str {
    let lower_path = relative_path.to_lowercase();
    let lower_title = title.to_lowercase();
    if lower_title.starts_with("moc")
        || lower_path.contains("moc")
        || lower_title.contains("map of content")
    {
        return "moc";
    }
    if lower_path.starts_with("projects/") || lower_path.contains("/projects/") {
        return "project";
    }
    if lower_path.starts_with("sessions/")
        || lower_path.starts_with("daily/")
        || lower_title.contains("session")
    {
        return "session";
    }
    if lower_path.contains("decision")
        || lower_path.contains("adr")
        || lower_title.starts_with("adr")
    {
        return "decision";
    }
    if lower_path.starts_with("entities/") || lower_path.contains("/entities/") {
        return "entity";
    }
    if content.to_lowercase().contains("type: moc") {
        return "moc";
    }
    "note"
}

fn extract_wikilinks(markdown: &str) -> Vec<String> {
    wikilink_re()
        .captures_iter(markdown)
        .filter_map(|cap| {
            let target = cap.get(1)?.as_str().trim();
            (!target.is_empty()).then(|| target.to_owned())
        })
        .collect()
}

fn extract_tags(markdown: &str) -> BTreeSet<String> {
    let mut tags = BTreeSet::new();
    for cap in inline_tag_re().captures_iter(markdown) {
        if let Some(m) = cap.get(1) {
            tags.insert(m.as_str().to_lowercase());
        }
    }
    if let Some(rest) = markdown.strip_prefix("---\n") {
        if let Some(end_idx) = rest.find("\n---") {
            let fm = &rest[..end_idx];
            for line in fm.lines() {
                let trimmed = line.trim();
                if let Some(after) = trimmed
                    .strip_prefix("tags:")
                    .or_else(|| trimmed.strip_prefix("Tags:"))
                {
                    let cleaned = after.replace(['[', ']'], "");
                    for piece in cleaned.split(',') {
                        let t = piece
                            .trim()
                            .trim_matches(|c| matches!(c, '"' | '\'' | '#'))
                            .to_lowercase();
                        if !t.is_empty() {
                            tags.insert(t);
                        }
                    }
                }
            }
        }
    }
    tags
}

fn extract_keywords(text: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "para", "como", "mais", "com", "uma", "sobre", "that", "this", "with", "from", "have",
        "will", "note", "vault",
    ];
    let mut out = HashSet::new();
    for raw in fold_text(text).split(|c: char| !c.is_alphanumeric()) {
        if raw.chars().count() >= 4 && !STOP.contains(&raw) {
            out.insert(raw.to_owned());
            if out.len() >= 64 {
                break;
            }
        }
    }
    out
}

fn tokenize_query(query: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in fold_text(query).split(|c: char| !c.is_alphanumeric()) {
        if raw.chars().count() >= 2 && seen.insert(raw.to_owned()) {
            out.push(raw.to_owned());
            if out.len() >= 16 {
                break;
            }
        }
    }
    out
}

fn extract_best_snippet(content: &str, q_terms: &[String]) -> String {
    let mut best_line: Option<(usize, &str)> = None;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "---" {
            continue;
        }
        let folded = fold_text(trimmed);
        let hits = q_terms
            .iter()
            .filter(|t| folded.contains(t.as_str()))
            .count();
        if hits > 0 {
            if best_line.is_none_or(|(prev, _)| hits > prev) {
                best_line = Some((hits, trimmed));
            }
        }
    }
    let chosen = best_line.map(|(_, l)| l).unwrap_or_else(|| {
        content
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && *l != "---")
            .unwrap_or("")
    });
    truncate_chars(chosen, 180)
}

fn fold_text(input: &str) -> String {
    input
        .nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .flat_map(char::to_lowercase)
        .collect()
}

fn jaccard_btree(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

fn jaccard_hash(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

fn system_time_to_rfc3339(ts: SystemTime) -> String {
    let dt: DateTime<Utc> = ts.into();
    dt.to_rfc3339_opts(SecondsFormat::Secs, true)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_owned()
    } else {
        text.chars().take(max_chars).collect()
    }
}

/// Build a **Code + Docs Knowledge Graph** for a single project repository,
/// strictly conforming to `contracts/orchestrator/v2/vault-graph.schema.json`.
///
/// Nodes represent the repository hub (`kind: "project"`), source code modules
/// (`kind: "entity"`), and repository Markdown docs (`kind: "note"` / `"decision"`).
/// Edges connect every file to the project hub (`project_member`) and link modules
/// & docs whose symbols call or reference definitions in another file (`wikilink`).
/// Caps nodes to `max_nodes` (default 120) so visual graph renderers stay clean.
#[cfg(feature = "code-memory")]
pub fn build_code_graph(repo_root: &Path, max_nodes: usize) -> Result<VaultGraphSnapshot> {
    use crate::code_memory::parser::{extract_file_symbols, CodeLang};

    let std_root = canonical_or_existing(repo_root)?;
    let repo_name = std_root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("project")
        .to_owned();
    let max_nodes = max_nodes.clamp(16, 400);

    const CODE_SKIP: &[&str] = &[
        ".git",
        "target",
        "node_modules",
        "dist",
        "build",
        "out",
        ".next",
        ".nuxt",
        ".venv",
        "venv",
        "env",
        "site-packages",
        "__pycache__",
        "vendor",
        "coverage",
        "DerivedData",
        "Pods",
        "tmp",
        "logs",
        "artifacts",
    ];

    struct FileGraphInfo {
        id: String,
        rel_path: String,
        title: String,
        kind: String,
        lang: String,
        defined_symbols: HashSet<String>,
        referenced_symbols: HashSet<String>,
        symbol_count: usize,
        updated_at: String,
    }

    let mut files: Vec<FileGraphInfo> = Vec::new();
    let mut used_code_ids: HashSet<String> = HashSet::new();
    for entry in walkdir::WalkDir::new(&std_root)
        .follow_links(false)
        .max_depth(10)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            let Some(name) = e.file_name().to_str() else {
                return true;
            };
            if name.starts_with('.') || CODE_SKIP.contains(&name) {
                return false;
            }
            if e.file_type().is_dir() && e.path().join("pyvenv.cfg").is_file() {
                return false;
            }
            true
        })
    {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let Some(lang) = CodeLang::from_path(path) else {
            continue;
        };
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.len() == 0 || meta.len() > MAX_NOTE_BYTES {
            continue;
        }
        let Ok(source) = fs::read_to_string(path) else {
            continue;
        };
        let Ok(rel) = path.strip_prefix(&std_root) else {
            continue;
        };
        let rel_path = rel
            .components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/");
        let Ok(syms) = extract_file_symbols(lang, &rel_path, &source) else {
            continue;
        };
        if syms.is_empty() {
            continue;
        }

        let mut defined = HashSet::new();
        let mut referenced = HashSet::new();
        for s in &syms {
            if s.kind != "doc" && s.symbol.len() >= 3 {
                defined.insert(s.symbol.to_lowercase());
            }
            for c in &s.calls {
                if c.len() >= 3 {
                    referenced.insert(c.to_lowercase());
                }
            }
        }
        let kind = if lang == CodeLang::Markdown {
            infer_node_kind(&rel_path, &rel_path, &source).to_owned()
        } else {
            "entity".to_owned()
        };
        let title = if lang == CodeLang::Markdown {
            truncate_chars(&extract_title(&source, &rel_path), 200)
        } else {
            truncate_chars(&rel_path, 200)
        };
        let updated_at = meta
            .modified()
            .ok()
            .map(system_time_to_rfc3339)
            .unwrap_or_else(|| Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true));

        files.push(FileGraphInfo {
            id: unique_node_id(
                &format!("code/{repo_name}/{rel_path}"),
                &rel_path,
                &mut used_code_ids,
            ),
            rel_path: truncate_chars(&rel_path, 512),
            title,
            kind,
            lang: lang.as_str().to_owned(),
            defined_symbols: defined,
            referenced_symbols: referenced,
            symbol_count: syms.len(),
            updated_at,
        });
        if files.len() >= 1_500 {
            break;
        }
    }

    // Rank files by symbol count + doc importance and cap to `max_nodes - 1` (leaving room for project hub)
    files.sort_by(|a, b| {
        b.symbol_count
            .cmp(&a.symbol_count)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });
    files.truncate(max_nodes.saturating_sub(1));

    // Map unique symbol name -> defining file IDs (ignore overly generic names defined in >4 files)
    let mut symbol_to_files: HashMap<&str, Vec<&str>> = HashMap::new();
    for f in &files {
        for sym in &f.defined_symbols {
            symbol_to_files
                .entry(sym.as_str())
                .or_default()
                .push(f.id.as_str());
        }
    }

    let hub_id = sanitize_node_id(&format!("project/{repo_name}"));
    let mut edges: Vec<VaultGraphEdge> = Vec::new();
    let mut edge_set: HashSet<(String, String)> = HashSet::new();
    let mut in_deg: HashMap<String, u64> = HashMap::new();
    let mut out_deg: HashMap<String, u64> = HashMap::new();

    for f in &files {
        // Connect file -> project hub
        if edge_set.insert((f.id.clone(), hub_id.clone())) {
            edges.push(VaultGraphEdge {
                source: f.id.clone(),
                target: hub_id.clone(),
                relation: "project_member".to_owned(),
                weight: 0.7,
            });
            *out_deg.entry(f.id.clone()).or_default() += 1;
            *in_deg.entry(hub_id.clone()).or_default() += 1;
        }

        // Cross-file call / doc-reference edges
        let mut target_hits: HashMap<&str, usize> = HashMap::new();
        for ref_sym in &f.referenced_symbols {
            if let Some(def_files) = symbol_to_files.get(ref_sym.as_str()) {
                if def_files.len() <= 4 {
                    for &tid in def_files {
                        if tid != f.id.as_str() {
                            *target_hits.entry(tid).or_default() += 1;
                        }
                    }
                }
            }
        }
        let mut ranked_targets: Vec<(&str, usize)> = target_hits.into_iter().collect();
        ranked_targets.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        for (tid, count) in ranked_targets.into_iter().take(6) {
            if edge_set.insert((f.id.clone(), tid.to_owned())) {
                let weight = (0.4 + (count as f64 * 0.15)).clamp(0.4, 1.0);
                edges.push(VaultGraphEdge {
                    source: f.id.clone(),
                    target: tid.to_owned(),
                    relation: "wikilink".to_owned(),
                    weight,
                });
                *out_deg.entry(f.id.clone()).or_default() += 1;
                *in_deg.entry(tid.to_owned()).or_default() += 1;
            }
        }
    }

    let mut nodes: Vec<VaultGraphNode> = Vec::with_capacity(files.len() + 1);
    nodes.push(VaultGraphNode {
        id: hub_id.clone(),
        title: truncate_chars(&repo_name, 200),
        kind: "project".to_owned(),
        relative_path: Some(".".to_owned()),
        tags: vec!["code-hub".to_owned()],
        in_degree: *in_deg.get(&hub_id).unwrap_or(&0),
        out_degree: *out_deg.get(&hub_id).unwrap_or(&0),
        updated_at: Some(Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true)),
    });
    for f in files {
        let mut tags = vec![f.lang];
        if f.kind != "entity" {
            tags.push("repo-doc".to_owned());
        }
        nodes.push(VaultGraphNode {
            id: f.id.clone(),
            title: f.title,
            kind: f.kind,
            relative_path: Some(f.rel_path),
            tags,
            in_degree: *in_deg.get(&f.id).unwrap_or(&0),
            out_degree: *out_deg.get(&f.id).unwrap_or(&0),
            updated_at: Some(f.updated_at),
        });
    }

    Ok(VaultGraphSnapshot {
        schema_version: SCHEMA_VERSION,
        source_engine: "memento_cli".to_owned(),
        memento_version: Some(env!("CARGO_PKG_VERSION").to_owned()),
        vault_root: truncate_chars(&std_root.display().to_string(), 512),
        generated_at: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
        nodes,
        edges,
        orphan_node_ids: Vec::new(),
        hygiene_suggestions: Vec::new(),
    })
}

/// Build a **Unified Semantic-Zoom Graph** combining a user's Vault notes with
/// macro-level `project` hub nodes from their Projects/Code workspace (`projects_root`),
/// automatically linking Vault notes that reference a project to its hub node.
///
/// Clicking/zooming a `project/<name>` hub node in Aginus UI drills down via
/// `memento graph --code <projects_root>/<name> --json`.
pub fn build_unified_graph(vault_root: &Path, projects_root: &Path) -> Result<VaultGraphSnapshot> {
    let mut snap = build_vault_graph(vault_root)?;
    let std_projects = canonical_or_existing(projects_root)?;

    const SKIP_PROJECTS: &[&str] = &[
        "tmp",
        "logs",
        "media",
        "memory",
        "reports",
        "shared_corpus",
        "backups",
        "artifacts",
        "__pycache__",
        "node_modules",
        "target",
        "venv",
        "env",
    ];

    let mut project_dirs: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&std_projects)? {
        let Ok(entry) = entry else { continue };
        let Ok(ft) = entry.file_type() else { continue };
        if !ft.is_dir() || ft.is_symlink() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name.starts_with('.') || SKIP_PROJECTS.contains(&name.as_str()) {
            continue;
        }
        let path = entry.path();
        if path.join("pyvenv.cfg").is_file() {
            continue;
        }
        project_dirs.push((name, path));
    }
    project_dirs.sort_by(|a, b| a.0.cmp(&b.0));

    let existing_ids: HashSet<String> = snap.nodes.iter().map(|n| n.id.clone()).collect();
    let mut edge_set: HashSet<(String, String)> = snap
        .edges
        .iter()
        .map(|e| (e.source.clone(), e.target.clone()))
        .collect();

    // Precompute searchable tokens for each existing vault node (title + relativePath + tags)
    let vault_node_meta: Vec<(usize, String, String)> = snap
        .nodes
        .iter()
        .enumerate()
        .map(|(idx, n)| {
            let text = fold_text(&format!(
                "{} {} {}",
                n.title,
                n.relative_path.as_deref().unwrap_or(""),
                n.tags.join(" ")
            ));
            (idx, n.id.clone(), text)
        })
        .collect();

    let mut new_hubs: Vec<VaultGraphNode> = Vec::new();
    for (proj_name, proj_path) in project_dirs {
        let hub_id = sanitize_node_id(&format!("project/{proj_name}"));
        if existing_ids.contains(&hub_id) {
            continue;
        }
        let proj_needle = fold_text(&proj_name);
        let mut tags = vec!["code-hub".to_owned()];
        if proj_path.join("Cargo.toml").is_file() {
            tags.push("rust".to_owned());
        }
        if proj_path.join("package.json").is_file() {
            tags.push("typescript".to_owned());
        }
        if proj_path.join("pyproject.toml").is_file()
            || proj_path.join("requirements.txt").is_file()
        {
            tags.push("python".to_owned());
        }
        if proj_path.join("Package.swift").is_file() {
            tags.push("swift".to_owned());
        }

        let mut in_degree = 0u64;
        if proj_needle.chars().count() >= 4 {
            for (node_idx, node_id, haystack) in &vault_node_meta {
                if haystack.contains(&proj_needle)
                    && edge_set.insert((node_id.clone(), hub_id.clone()))
                {
                    snap.edges.push(VaultGraphEdge {
                        source: node_id.clone(),
                        target: hub_id.clone(),
                        relation: "project_member".to_owned(),
                        weight: 0.75,
                    });
                    snap.nodes[*node_idx].out_degree += 1;
                    in_degree += 1;
                }
            }
        }

        let updated_at = proj_path
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .map(system_time_to_rfc3339);

        new_hubs.push(VaultGraphNode {
            id: hub_id,
            title: truncate_chars(&proj_name, 200),
            kind: "project".to_owned(),
            relative_path: Some(truncate_chars(&proj_path.display().to_string(), 512)),
            tags,
            in_degree,
            out_degree: 0,
            updated_at,
        });
    }

    snap.nodes.extend(new_hubs);
    // Keep orphan list strictly scoped to Vault notes (never flag project hubs as vault orphans)
    let linked_vault_ids: HashSet<&str> = snap
        .nodes
        .iter()
        .filter(|n| n.in_degree > 0 || n.out_degree > 0)
        .map(|n| n.id.as_str())
        .collect();
    snap.orphan_node_ids
        .retain(|id| !linked_vault_ids.contains(id.as_str()));

    Ok(snap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn builds_aginus_v2_graph_detects_orphans_hygiene_and_searches() -> Result<()> {
        let dir = tempdir()?;
        fs::create_dir_all(dir.path().join("knowledge"))?;
        fs::create_dir_all(dir.path().join("sessions"))?;

        fs::write(
            dir.path().join("knowledge/hub.md"),
            "# Sovereign Crypto Hub\n\nTags: #crypto #sovereign\nSee [[manifesto]] for details.\n",
        )?;
        fs::write(
            dir.path().join("knowledge/manifesto.md"),
            "# Manifesto\n\nTags: #crypto #sovereign\nSigned with Ed25519 keys.\n",
        )?;
        fs::write(
            dir.path().join("knowledge/manifesto-ed25519.md"),
            "# Manifesto Ed25519\n\nTags: #crypto #sovereign\nStandalone orphan note about Ed25519 keys.\n",
        )?;
        fs::write(
            dir.path().join("sessions/2026-12-23.md"),
            "# Session 2026-12-23\n\nDecisão: adotar Tantivy 0.27 para busca local. Ver [[hub]].\n",
        )?;

        let snap = build_vault_graph(dir.path())?;
        assert_eq!(snap.schema_version, 2);
        assert_eq!(snap.source_engine, "memento_cli");
        assert_eq!(snap.nodes.len(), 4);
        assert!(snap
            .orphan_node_ids
            .contains(&"knowledge/manifesto-ed25519".to_owned()));
        assert!(snap
            .hygiene_suggestions
            .iter()
            .any(|s| s.action == "link_orphan" && s.node_id == "knowledge/manifesto-ed25519"));
        assert!(snap
            .hygiene_suggestions
            .iter()
            .any(|s| s.action == "create_moc"));
        assert!(snap
            .hygiene_suggestions
            .iter()
            .any(|s| s.action == "promote_session_note"));

        let hits = search_vault_root(dir.path(), "Ed25519", 5)?;
        assert!(!hits.is_empty());
        assert!(hits
            .iter()
            .any(|h| h.node_id == "knowledge/manifesto-ed25519"));
        Ok(())
    }

    #[test]
    fn builds_unified_vault_and_project_hub_graph() -> Result<()> {
        let vault = tempdir()?;
        let projects = tempdir()?;
        fs::write(
            vault.path().join("aginus-roadmap.md"),
            "# Aginus Roadmap\n\nIntegrating Memento into Aginus.\n",
        )?;
        fs::create_dir_all(projects.path().join("aginus"))?;
        fs::write(
            projects.path().join("aginus/Cargo.toml"),
            "[package]\nname=\"aginus\"\n",
        )?;

        let unified = build_unified_graph(vault.path(), projects.path())?;
        assert!(unified.nodes.iter().any(|n| n.id == "project/aginus"
            && n.kind == "project"
            && n.tags.contains(&"rust".to_owned())));
        assert!(unified.edges.iter().any(|e| e.source == "aginus-roadmap"
            && e.target == "project/aginus"
            && e.relation == "project_member"));
        assert!(!unified
            .orphan_node_ids
            .contains(&"aginus-roadmap".to_owned()));
        Ok(())
    }

    #[cfg(feature = "code-memory")]
    #[test]
    fn builds_repo_code_and_docs_graph() -> Result<()> {
        let repo = tempdir()?;
        fs::create_dir_all(repo.path().join("src"))?;
        fs::write(
            repo.path().join("src/engine.rs"),
            "pub fn compute_rank(x: usize) -> usize { x + 1 }\n",
        )?;
        fs::write(
            repo.path().join("src/api.rs"),
            "pub fn handle_req() -> usize { compute_rank(1) }\n",
        )?;
        fs::write(
            repo.path().join("README.md"),
            "# Demo Repo\n\nUses `compute_rank` for scoring.\n",
        )?;

        let graph = build_code_graph(repo.path(), 64)?;
        assert_eq!(graph.schema_version, 2);
        assert!(graph.nodes.iter().any(|n| n.kind == "project"));
        assert!(graph
            .nodes
            .iter()
            .any(|n| n.relative_path.as_deref() == Some("src/engine.rs")));
        assert!(graph
            .nodes
            .iter()
            .any(|n| n.relative_path.as_deref() == Some("README.md")));
        assert!(graph.edges.iter().any(|e| e.relation == "wikilink"));
        assert!(graph.orphan_node_ids.is_empty());
        Ok(())
    }

    #[test]
    fn generates_unique_deterministic_node_ids_when_filenames_collide() -> Result<()> {
        let dir = tempdir()?;
        fs::write(dir.path().join("foo bar.md"), "# Foo Space\n")?;
        fs::write(dir.path().join("foo-bar.md"), "# Foo Dash\n")?;
        fs::write(dir.path().join("reuniao.md"), "# Reuniao ASCII\n")?;
        fs::write(dir.path().join("reunião.md"), "# Reunião Accent\n")?;

        let snap = build_vault_graph(dir.path())?;
        assert_eq!(snap.nodes.len(), 4);
        let unique_ids: HashSet<&str> = snap.nodes.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(unique_ids.len(), 4, "every file must have a unique node id");
        // Deterministic across repeated runs
        let snap2 = build_vault_graph(dir.path())?;
        let ids1: Vec<&str> = snap.nodes.iter().map(|n| n.id.as_str()).collect();
        let ids2: Vec<&str> = snap2.nodes.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(ids1, ids2);
        Ok(())
    }
}
