//! Vault Knowledge Graph, Orphan Detection, Hygiene Suggestions, and Direct Vault Search.
//!
//! Strictly conforms to `contracts/orchestrator/v2/vault-graph.schema.json` so Aginus
//! (both Rust CLI/runtime and Swift macOS/Apple app) interoperates directly with
//! `memento graph`, `memento orphans`, `memento hygiene`, and `memento search --vault|--path`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

pub const SCHEMA_VERSION: u32 = 2;
pub const SCHEMA_ID: &str = "https://memento.arvor.co/schemas/v2/vault-graph.schema.json";
const MAX_NOTE_BYTES: u64 = 2 * 1024 * 1024;
const CACHE_MAGIC: &[u8; 8] = b"MMVG0004";

#[derive(Debug, Clone)]
pub struct VaultGraphOptions {
    /// Maximum nodes to include in the serialized snapshot (`None` = return all nodes).
    /// Degrees, orphans, and hygiene are ALWAYS computed on the entire vault.
    pub max_nodes: Option<usize>,
    /// Compute hygiene suggestions (`false` for `--no-hygiene` or `memento orphans`).
    pub include_hygiene: bool,
    /// Use external incremental per-file cache (never writes inside the vault).
    pub use_cache: bool,
    /// Optional explicit cache directory override (useful for isolated tests).
    pub cache_dir: Option<PathBuf>,
}

impl Default for VaultGraphOptions {
    fn default() -> Self {
        Self {
            max_nodes: None,
            include_hygiene: true,
            use_cache: true,
            cache_dir: None,
        }
    }
}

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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_nodes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_edges: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedNote {
    mtime_secs: i64,
    mtime_nanos: u32,
    size: u64,
    inode: u64,
    id: String,
    title: String,
    stem: String,
    relative_path: String,
    rel_no_ext: String,
    kind: String,
    tags: Vec<String>,
    aliases: Vec<String>,
    terms: Vec<String>,
    wikilinks: Vec<String>,
    md_links: Vec<String>,
    updated_at: String,
    has_decision_cue: bool,
    invalid_utf8: bool,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct VaultDiskCache {
    /// Version of `ops_memory::REDACTION_RULE_VERSION` used to scrub cached note metadata.
    redaction_rule_version: u32,
    /// Sorted strictly by `relative_path` for O(N) zero-clone merge-join on load.
    entries: Vec<CachedNote>,
}

#[derive(Serialize)]
struct VaultDiskCacheRef<'a> {
    redaction_rule_version: u32,
    entries: &'a [CachedNote],
}

fn current_redaction_rule_version() -> u32 {
    #[cfg(feature = "vault-search")]
    {
        crate::ops_memory::REDACTION_RULE_VERSION
    }
    #[cfg(not(feature = "vault-search"))]
    {
        0
    }
}

struct WalkedFile {
    full_path: PathBuf,
    rel_path: String,
    mtime_secs: i64,
    mtime_nanos: u32,
    size: u64,
    inode: u64,
}

fn scrub_text(input: &str) -> String {
    #[cfg(feature = "vault-search")]
    {
        // Fast byte prefilter: short secret patterns like `PIN: 1234` or `psw abc99` are >= 7 bytes
        // and contain at least one delimiter or known key prefix byte.
        if input.len() < 7
            || !input.bytes().any(|b| {
                matches!(
                    b,
                    b'-' | b'_' | b':' | b'=' | b'@' | b' ' | b'|' | b'<' | b'A' | b'G' | b'J'
                )
            })
        {
            return input.to_owned();
        }
        crate::ops_memory::redact_secrets(input).0
    }
    #[cfg(not(feature = "vault-search"))]
    {
        input.to_owned()
    }
}

/// Build a `VaultGraphSnapshot` directly from a vault directory using default options
/// (all notes included, hygiene enabled, incremental cache enabled).
pub fn build_vault_graph(vault_root: &Path) -> Result<VaultGraphSnapshot> {
    build_vault_graph_with_options(vault_root, &VaultGraphOptions::default())
}

/// Fast orphan-only query over a vault directory (skips hygiene similarity computation
/// and reuses the incremental per-file cache).
pub fn list_vault_orphans(vault_root: &Path, use_cache: bool) -> Result<Vec<String>> {
    let snap = build_vault_graph_with_options(
        vault_root,
        &VaultGraphOptions {
            max_nodes: None,
            include_hygiene: false,
            use_cache,
            cache_dir: None,
        },
    )?;
    Ok(snap.orphan_node_ids)
}

/// Build a `VaultGraphSnapshot` with full control over node truncation, hygiene, and caching.
/// Degrees, orphans, and hygiene are ALWAYS calculated over the entire vault.
pub fn build_vault_graph_with_options(
    vault_root: &Path,
    opts: &VaultGraphOptions,
) -> Result<VaultGraphSnapshot> {
    let std_root = canonical_or_existing(vault_root)?;
    let (notes, mut warnings) = load_vault_notes(&std_root, opts)?;

    // Build deterministic lookup tables (notes are already sorted by `relative_path`,
    // so `.entry(...).or_insert(idx)` picks the first note deterministically on bare-stem ties).
    // Only populate `*_folded` tables when a string is non-ASCII (for ASCII, `to_lowercase` == `fold_text`).
    let n = notes.len();
    let mut idx_by_rel_exact: HashMap<String, usize> = HashMap::with_capacity(n);
    let mut idx_by_rel_folded: HashMap<String, usize> = HashMap::new();
    let mut idx_by_stem_exact: HashMap<String, usize> = HashMap::with_capacity(n);
    let mut idx_by_stem_folded: HashMap<String, usize> = HashMap::new();
    let mut idx_by_alias_exact: HashMap<String, usize> = HashMap::new();
    let mut idx_by_alias_folded: HashMap<String, usize> = HashMap::new();
    let mut idx_by_title_exact: HashMap<String, usize> = HashMap::with_capacity(n);
    let mut idx_by_title_folded: HashMap<String, usize> = HashMap::new();

    for (i, note) in notes.iter().enumerate() {
        let rel_lower = note.rel_no_ext.to_lowercase();
        idx_by_rel_exact.entry(rel_lower).or_insert(i);
        if !note.rel_no_ext.is_ascii() {
            idx_by_rel_folded
                .entry(fold_text(&note.rel_no_ext))
                .or_insert(i);
        }

        let stem_lower = note.stem.to_lowercase();
        idx_by_stem_exact.entry(stem_lower).or_insert(i);
        if !note.stem.is_ascii() {
            idx_by_stem_folded.entry(fold_text(&note.stem)).or_insert(i);
        }

        let title_lower = note.title.to_lowercase();
        idx_by_title_exact.entry(title_lower).or_insert(i);
        if !note.title.is_ascii() {
            idx_by_title_folded
                .entry(fold_text(&note.title))
                .or_insert(i);
        }

        for alias in &note.aliases {
            let a_lower = alias.to_lowercase();
            if !a_lower.is_empty() {
                idx_by_alias_exact.entry(a_lower).or_insert(i);
            }
            if !alias.is_ascii() {
                let a_fold = fold_text(alias);
                if !a_fold.is_empty() {
                    idx_by_alias_folded.entry(a_fold).or_insert(i);
                }
            }
        }

        if note.invalid_utf8 {
            warnings.push(format!(
                "invalid_utf8: {} (read with lossy UTF-8 replacement)",
                note.relative_path
            ));
        }
    }

    let mut edges_idx: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
    let mut in_degree = vec![0u64; n];
    let mut out_degree = vec![0u64; n];

    for (src_idx, note) in notes.iter().enumerate() {
        let parent_dir = note
            .relative_path
            .rsplit_once('/')
            .map(|(dir, _)| dir)
            .unwrap_or("");
        let relation = if note.kind == "session" {
            "session_citation"
        } else {
            "wikilink"
        };

        // 1. Resolve [[wikilinks]] and ![[embeds]]
        for raw_target in &note.wikilinks {
            let trimmed = raw_target.trim();
            if trimmed.is_empty() {
                continue;
            }
            let cleaned = strip_md_suffix(trimmed.trim_start_matches("./").trim_start_matches('/'));
            if cleaned.is_empty() {
                continue;
            }
            let lower = cleaned.to_lowercase();
            let folded = if cleaned.is_ascii() {
                None
            } else {
                Some(fold_text(cleaned))
            };
            let lookup_folded =
                |exact: &HashMap<String, usize>, fold: &HashMap<String, usize>| -> Option<usize> {
                    if let Some(f) = folded.as_deref() {
                        exact.get(f).or_else(|| fold.get(f)).copied()
                    } else {
                        fold.get(&lower).copied()
                    }
                };

            let resolved: Option<usize> = if cleaned.contains('/') {
                idx_by_rel_exact
                    .get(&lower)
                    .copied()
                    .or_else(|| lookup_folded(&idx_by_rel_exact, &idx_by_rel_folded))
                    .or_else(|| {
                        let rel = resolve_relative_path(parent_dir, cleaned)?;
                        let rel_l = rel.to_lowercase();
                        let rel_f = fold_text(&rel);
                        idx_by_rel_exact
                            .get(&rel_l)
                            .or_else(|| idx_by_rel_exact.get(&rel_f))
                            .or_else(|| idx_by_rel_folded.get(&rel_f))
                            .copied()
                    })
                    .or_else(|| idx_by_alias_exact.get(&lower).copied())
                    .or_else(|| lookup_folded(&idx_by_alias_exact, &idx_by_alias_folded))
            } else {
                idx_by_rel_exact
                    .get(&lower)
                    .or_else(|| idx_by_stem_exact.get(&lower))
                    .or_else(|| idx_by_alias_exact.get(&lower))
                    .or_else(|| idx_by_title_exact.get(&lower))
                    .copied()
                    .or_else(|| lookup_folded(&idx_by_rel_exact, &idx_by_rel_folded))
                    .or_else(|| lookup_folded(&idx_by_stem_exact, &idx_by_stem_folded))
                    .or_else(|| lookup_folded(&idx_by_alias_exact, &idx_by_alias_folded))
                    .or_else(|| lookup_folded(&idx_by_title_exact, &idx_by_title_folded))
            };

            let Some(dst_idx) = resolved else { continue };
            if dst_idx == src_idx || !edge_set.insert((src_idx, dst_idx)) {
                continue;
            }
            edges_idx.push((src_idx, dst_idx, relation));
            out_degree[src_idx] += 1;
            in_degree[dst_idx] += 1;
        }

        // 2. Resolve internal Markdown links [label](path.md)
        for raw_md in &note.md_links {
            let Some(resolved_rel) = resolve_relative_path(parent_dir, raw_md) else {
                continue;
            };
            let cleaned = strip_md_suffix(&resolved_rel);
            if cleaned.is_empty() {
                continue;
            }
            let lower = cleaned.to_lowercase();
            let mut resolved = idx_by_rel_exact.get(&lower).or_else(|| {
                if cleaned.is_ascii() {
                    idx_by_rel_folded.get(&lower)
                } else {
                    let f = fold_text(cleaned);
                    idx_by_rel_exact
                        .get(&f)
                        .or_else(|| idx_by_rel_folded.get(&f))
                }
            });

            // Fallback to bare stem when link had no directory component
            if resolved.is_none() && !raw_md.contains('/') {
                let bare = strip_md_suffix(raw_md);
                let bare_l = bare.to_lowercase();
                resolved = idx_by_stem_exact.get(&bare_l).or_else(|| {
                    if bare.is_ascii() {
                        idx_by_stem_folded.get(&bare_l)
                    } else {
                        let f = fold_text(bare);
                        idx_by_stem_exact
                            .get(&f)
                            .or_else(|| idx_by_stem_folded.get(&f))
                    }
                });
            }

            let Some(&dst_idx) = resolved else { continue };
            if dst_idx == src_idx || !edge_set.insert((src_idx, dst_idx)) {
                continue;
            }
            edges_idx.push((src_idx, dst_idx, relation));
            out_degree[src_idx] += 1;
            in_degree[dst_idx] += 1;
        }
    }

    let mut nodes: Vec<VaultGraphNode> = notes
        .iter()
        .enumerate()
        .map(|(i, note)| VaultGraphNode {
            id: note.id.clone(),
            title: note.title.clone(),
            kind: note.kind.clone(),
            relative_path: Some(note.relative_path.clone()),
            tags: note
                .tags
                .iter()
                .take(16)
                .map(|t| truncate_chars(t, 64))
                .collect(),
            in_degree: in_degree[i],
            out_degree: out_degree[i],
            updated_at: Some(note.updated_at.clone()),
        })
        .collect();

    let mut edges: Vec<VaultGraphEdge> = edges_idx
        .iter()
        .map(|&(src, dst, rel)| VaultGraphEdge {
            source: notes[src].id.clone(),
            target: notes[dst].id.clone(),
            relation: rel.to_owned(),
            weight: 1.0,
        })
        .collect();

    let mut orphan_indices: Vec<usize> = (0..n)
        .filter(|&i| in_degree[i] == 0 && out_degree[i] == 0)
        .collect();
    orphan_indices.sort_by(|&a, &b| notes[a].id.cmp(&notes[b].id));

    let orphan_node_ids: Vec<String> = orphan_indices
        .iter()
        .map(|&i| notes[i].id.clone())
        .collect();

    let hygiene_suggestions = if opts.include_hygiene {
        generate_hygiene_suggestions(&notes, &orphan_indices)
    } else {
        Vec::new()
    };

    // Apply optional `--max-nodes` truncation AFTER computing full-vault degrees, orphans, and hygiene.
    let (truncated, total_nodes, total_edges) = match opts.max_nodes {
        Some(limit) if nodes.len() > limit => {
            let full_nodes = nodes.len() as u64;
            let full_edges = edges.len() as u64;
            let mut order: Vec<usize> = (0..nodes.len()).collect();
            order.sort_by(|&a, &b| {
                let deg_a = nodes[a].in_degree + nodes[a].out_degree;
                let deg_b = nodes[b].in_degree + nodes[b].out_degree;
                deg_b
                    .cmp(&deg_a)
                    .then_with(|| nodes[a].id.cmp(&nodes[b].id))
            });
            order.truncate(limit);
            let keep_set: HashSet<usize> = order.into_iter().collect();
            let mut kept_ids: HashSet<String> = HashSet::with_capacity(keep_set.len());
            let mut kept_nodes = Vec::with_capacity(keep_set.len());
            for (idx, node) in nodes.into_iter().enumerate() {
                if keep_set.contains(&idx) {
                    kept_ids.insert(node.id.clone());
                    kept_nodes.push(node);
                }
            }
            edges.retain(|e| kept_ids.contains(&e.source) && kept_ids.contains(&e.target));
            nodes = kept_nodes;
            (Some(true), Some(full_nodes), Some(full_edges))
        }
        _ => (None, None, None),
    };

    warnings.sort();
    warnings.dedup();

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
        truncated,
        total_nodes,
        total_edges,
        warnings,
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
    let (walked, _) = walk_vault_markdown_files(&std_root);
    let limit = limit.clamp(1, 100);
    let now_secs = crate::freshness::now_unix_secs();

    let mut scored: Vec<(f64, VaultSearchHit)> = Vec::new();
    for wf in walked {
        let Ok(bytes) = fs::read(&wf.full_path) else {
            continue;
        };
        let (raw_text, _) = decode_utf8_lossy_checked(bytes);
        let note = parse_note_from_text(&wf, &raw_text, false);
        let title_f = fold_text(&note.title);
        let path_f = fold_text(&note.relative_path);
        let tags_f = note
            .tags
            .iter()
            .map(|t| fold_text(t))
            .collect::<Vec<_>>()
            .join(" ");
        let body_f = fold_text(&raw_text);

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
        let fm_date = crate::freshness::extract_frontmatter_date_unix_at(&raw_text, now_secs);
        let eff_ts = crate::freshness::effective_document_timestamp_at(
            &note.relative_path,
            Some(&note.title),
            fm_date,
            wf.mtime_secs,
            now_secs,
        );
        let blended_total = crate::freshness::blend_freshness(
            total,
            eff_ts,
            now_secs,
            crate::freshness::VAULT_HALF_LIFE_DAYS,
            crate::freshness::VAULT_FRESHNESS_WEIGHT,
        );
        let base_norm = (total / (total + 6.0)).clamp(0.01, 1.0);
        let norm_score = crate::freshness::blend_freshness(
            base_norm,
            eff_ts,
            now_secs,
            crate::freshness::VAULT_HALF_LIFE_DAYS,
            crate::freshness::VAULT_FRESHNESS_WEIGHT,
        )
        .clamp(0.01, 1.0);
        let snippet = crate::ops_memory::sanitize_untrusted_text(&extract_best_snippet(
            &scrub_text(&raw_text),
            &q_terms,
        ));
        scored.push((
            blended_total,
            VaultSearchHit {
                node_id: note.id,
                title: note.title,
                relative_path: note.relative_path,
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

fn file_inode(meta: &fs::Metadata) -> u64 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        0
    }
}

fn system_time_parts(ts: SystemTime) -> (i64, u32) {
    match ts.duration_since(UNIX_EPOCH) {
        Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
        Err(e) => {
            let d = e.duration();
            (-(d.as_secs() as i64), d.subsec_nanos())
        }
    }
}

fn walk_subtree(
    std_root: &Path,
    subtree: &Path,
    max_depth: usize,
) -> (Vec<WalkedFile>, Vec<String>) {
    let mut files = Vec::new();
    let mut warnings = Vec::new();
    for entry in walkdir::WalkDir::new(subtree)
        .follow_links(false)
        .max_depth(max_depth)
        .into_iter()
        .filter_entry(|e| {
            if e.file_type().is_symlink() {
                return false;
            }
            if e.path() == std_root {
                return true;
            }
            e.file_name().to_str().is_none_or(|name| {
                !name.starts_with('.') && name != "node_modules" && name != "target"
            })
        })
    {
        let Ok(entry) = entry else { continue };
        let ft = entry.file_type();
        if ft.is_symlink() || !ft.is_file() {
            continue;
        }
        let p = entry.path();
        if !p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            continue;
        }
        let Ok(rel) = p.strip_prefix(std_root) else {
            continue;
        };
        let rel_path = rel
            .components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/");
        if rel_path.is_empty() {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            warnings.push(format!("unreadable_metadata: {rel_path}"));
            continue;
        };
        if meta.len() > MAX_NOTE_BYTES {
            warnings.push(format!(
                "oversized_note: {rel_path} ({} bytes > {MAX_NOTE_BYTES} limit)",
                meta.len()
            ));
            continue;
        }
        let (mtime_secs, mtime_nanos) = meta
            .modified()
            .ok()
            .map(system_time_parts)
            .unwrap_or((0, 0));
        files.push(WalkedFile {
            full_path: p.to_path_buf(),
            rel_path,
            mtime_secs,
            mtime_nanos,
            size: meta.len(),
            inode: file_inode(&meta),
        });
    }
    (files, warnings)
}

fn walk_vault_markdown_files(std_root: &Path) -> (Vec<WalkedFile>, Vec<String>) {
    let mut files = Vec::new();
    let mut warnings = Vec::new();
    let mut top_dirs: Vec<PathBuf> = Vec::new();

    let Ok(read_dir) = fs::read_dir(std_root) else {
        return (files, warnings);
    };
    for entry in read_dir.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        if name
            .to_str()
            .is_some_and(|s| s.starts_with('.') || s == "node_modules" || s == "target")
        {
            continue;
        }
        let p = entry.path();
        if ft.is_dir() {
            top_dirs.push(p);
        } else if ft.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            let Some(rel_path) = name.to_str().map(str::to_owned) else {
                continue;
            };
            let Ok(meta) = entry.metadata() else {
                warnings.push(format!("unreadable_metadata: {rel_path}"));
                continue;
            };
            if meta.len() > MAX_NOTE_BYTES {
                warnings.push(format!(
                    "oversized_note: {rel_path} ({} bytes > {MAX_NOTE_BYTES} limit)",
                    meta.len()
                ));
                continue;
            }
            let (mtime_secs, mtime_nanos) = meta
                .modified()
                .ok()
                .map(system_time_parts)
                .unwrap_or((0, 0));
            files.push(WalkedFile {
                full_path: p,
                rel_path,
                mtime_secs,
                mtime_nanos,
                size: meta.len(),
                inode: file_inode(&meta),
            });
        }
    }

    if top_dirs.len() <= 1 {
        for dir in &top_dirs {
            let (f, w) = walk_subtree(std_root, dir, 15);
            files.extend(f);
            warnings.extend(w);
        }
    } else {
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8)
            .min(top_dirs.len());
        let chunk_size = top_dirs.len().div_ceil(num_threads);
        let batches: Vec<(Vec<WalkedFile>, Vec<String>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = top_dirs
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut lf = Vec::new();
                        let mut lw = Vec::new();
                        for dir in chunk {
                            let (f, w) = walk_subtree(std_root, dir, 15);
                            lf.extend(f);
                            lw.extend(w);
                        }
                        (lf, lw)
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        for (f, w) in batches {
            files.extend(f);
            warnings.extend(w);
        }
    }

    files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    (files, warnings)
}

fn cache_file_path(std_root: &Path, explicit_dir: Option<&Path>) -> Option<PathBuf> {
    let base = if let Some(dir) = explicit_dir {
        dir.to_path_buf()
    } else if let Some(data_dir) = std::env::var_os("MEMENTO_DATA_DIR").filter(|v| !v.is_empty()) {
        PathBuf::from(data_dir).join("cache").join("vault_graph")
    } else if let Some(home) = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
    {
        PathBuf::from(home)
            .join(".memento")
            .join("cache")
            .join("vault_graph")
    } else {
        std::env::temp_dir().join("memento-vault-graph-cache")
    };
    let key = fnv1a_64_hex(&std_root.to_string_lossy());
    Some(base.join(format!("{key}.v2.bin")))
}

fn load_disk_cache(path: &Path) -> Option<VaultDiskCache> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < CACHE_MAGIC.len() || &bytes[..CACHE_MAGIC.len()] != CACHE_MAGIC {
        return None;
    }
    let cache: VaultDiskCache = bincode::deserialize(&bytes[CACHE_MAGIC.len()..]).ok()?;
    if cache.redaction_rule_version != current_redaction_rule_version() {
        return None;
    }
    Some(cache)
}

fn save_disk_cache(path: &Path, entries: &[CachedNote]) {
    let Some(parent) = path.parent() else { return };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let Ok(payload) = bincode::serialize(&VaultDiskCacheRef {
        redaction_rule_version: current_redaction_rule_version(),
        entries,
    }) else {
        return;
    };
    let mut buf = Vec::with_capacity(CACHE_MAGIC.len() + payload.len());
    buf.extend_from_slice(CACHE_MAGIC);
    buf.extend_from_slice(&payload);
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    if fs::write(&tmp, &buf).is_ok() {
        let _ = fs::rename(&tmp, path);
    }
}

fn load_vault_notes(
    std_root: &Path,
    opts: &VaultGraphOptions,
) -> Result<(Vec<CachedNote>, Vec<String>)> {
    let (walked, mut warnings) = walk_vault_markdown_files(std_root);
    let cache_path = if opts.use_cache {
        cache_file_path(std_root, opts.cache_dir.as_deref())
    } else {
        None
    };

    let disk_cache = cache_path
        .as_deref()
        .and_then(load_disk_cache)
        .unwrap_or_default();
    let prev_cache_len = disk_cache.entries.len();
    let had_existing_cache = prev_cache_len > 0;

    let mut notes: Vec<Option<CachedNote>> = vec![None; walked.len()];
    let mut to_parse: Vec<(usize, &WalkedFile)> = Vec::new();

    if opts.use_cache && had_existing_cache {
        // O(N) zero-clone two-pointer merge-join between sorted `walked` and sorted `disk_cache.entries`
        let mut cache_iter = disk_cache.entries.into_iter().peekable();
        for (idx, wf) in walked.iter().enumerate() {
            while let Some(c) = cache_iter.peek() {
                if c.relative_path.as_str() < wf.rel_path.as_str() {
                    cache_iter.next();
                } else {
                    break;
                }
            }
            if let Some(c) = cache_iter.peek() {
                if c.relative_path == wf.rel_path
                    && c.mtime_secs == wf.mtime_secs
                    && c.mtime_nanos == wf.mtime_nanos
                    && c.size == wf.size
                    && c.inode == wf.inode
                {
                    notes[idx] = cache_iter.next();
                    continue;
                }
            }
            to_parse.push((idx, wf));
        }
    } else {
        for (idx, wf) in walked.iter().enumerate() {
            to_parse.push((idx, wf));
        }
    }

    let parsed_count = to_parse.len();
    if !to_parse.is_empty() {
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 12)
            .min(to_parse.len());

        if num_threads <= 1 || to_parse.len() < 32 {
            for (idx, wf) in to_parse {
                match parse_walked_file(wf) {
                    Ok(note) => notes[idx] = Some(note),
                    Err(msg) => warnings.push(msg),
                }
            }
        } else {
            let chunk_size = to_parse.len().div_ceil(num_threads);
            let results: Vec<Vec<(usize, std::result::Result<CachedNote, String>)>> =
                std::thread::scope(|scope| {
                    let handles: Vec<_> = to_parse
                        .chunks(chunk_size)
                        .map(|chunk| {
                            scope.spawn(move || {
                                chunk
                                    .iter()
                                    .map(|&(idx, wf)| (idx, parse_walked_file(wf)))
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    handles.into_iter().filter_map(|h| h.join().ok()).collect()
                });

            for batch in results {
                for (idx, res) in batch {
                    match res {
                        Ok(note) => notes[idx] = Some(note),
                        Err(msg) => warnings.push(msg),
                    }
                }
            }
        }
    }

    let final_notes: Vec<CachedNote> = notes.into_iter().flatten().collect();

    // Persist cache ONLY when something changed (new/edited/deleted files or first cache creation)
    if let Some(cpath) = cache_path.as_deref() {
        let live_len = final_notes.len();
        let cache_changed = parsed_count > 0 || !had_existing_cache || prev_cache_len != live_len;
        if cache_changed {
            save_disk_cache(cpath, &final_notes);
        }
    }

    Ok((final_notes, warnings))
}

fn decode_utf8_lossy_checked(bytes: Vec<u8>) -> (String, bool) {
    match String::from_utf8(bytes) {
        Ok(s) => (s, false),
        Err(err) => {
            let lossy = String::from_utf8_lossy(err.as_bytes()).into_owned();
            (lossy, true)
        }
    }
}

fn parse_walked_file(wf: &WalkedFile) -> std::result::Result<CachedNote, String> {
    let bytes =
        fs::read(&wf.full_path).map_err(|e| format!("unreadable_note: {} ({e})", wf.rel_path))?;
    let (raw_text, invalid_utf8) = decode_utf8_lossy_checked(bytes);
    Ok(parse_note_from_text(wf, &raw_text, invalid_utf8))
}

fn parse_note_from_text(wf: &WalkedFile, raw_text: &str, invalid_utf8: bool) -> CachedNote {
    let text = raw_text.strip_prefix('\u{feff}').unwrap_or(raw_text);
    let rel_no_ext = strip_md_suffix(&wf.rel_path).to_owned();
    let stem = Path::new(&wf.rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("note")
        .to_owned();
    let node_id = stable_node_id(&rel_no_ext);

    let (fm, body) = parse_frontmatter(text);

    // Title priority: frontmatter `title` -> first H1 outside code blocks -> filename stem
    let raw_title = fm
        .title
        .filter(|t| !t.is_empty())
        .or_else(|| extract_h1_title(body))
        .unwrap_or_else(|| stem.clone());
    let title = truncate_chars(&scrub_text(&raw_title), 200);

    let mut tag_set: BTreeSet<String> = BTreeSet::new();
    for t in fm.tags {
        let scrubbed = scrub_text(&t);
        if !scrubbed.is_empty() {
            tag_set.insert(scrubbed);
        }
    }

    let extracted = scan_markdown_body(body);
    for t in extracted.inline_tags {
        let scrubbed = scrub_text(&t);
        if !scrubbed.is_empty() {
            tag_set.insert(scrubbed);
        }
    }

    let kind = infer_node_kind(&wf.rel_path, &title, fm.is_moc).to_owned();

    // Combine title keywords + body keywords (up to 48)
    let mut terms_set: HashSet<String> = HashSet::with_capacity(48);
    collect_keywords_into(&title, &mut terms_set, 48);
    for kw in extracted.keywords {
        if terms_set.len() >= 48 {
            break;
        }
        terms_set.insert(kw);
    }
    let mut terms: Vec<String> = terms_set.into_iter().collect();
    terms.sort();

    let updated_at = mtime_parts_to_rfc3339(wf.mtime_secs, wf.mtime_nanos);

    CachedNote {
        mtime_secs: wf.mtime_secs,
        mtime_nanos: wf.mtime_nanos,
        size: wf.size,
        inode: wf.inode,
        id: node_id,
        title,
        stem,
        relative_path: truncate_chars(&wf.rel_path, 512),
        rel_no_ext,
        kind,
        tags: tag_set.into_iter().collect(),
        aliases: fm.aliases,
        terms,
        wikilinks: extracted.wikilinks,
        md_links: extracted.md_links,
        updated_at,
        has_decision_cue: extracted.has_decision_cue,
        invalid_utf8,
    }
}

#[derive(Default)]
struct FrontmatterData {
    title: Option<String>,
    tags: Vec<String>,
    aliases: Vec<String>,
    is_moc: bool,
}

fn parse_frontmatter(text: &str) -> (FrontmatterData, &str) {
    let mut data = FrontmatterData::default();
    let rest = if let Some(r) = text.strip_prefix("---\n") {
        r
    } else if let Some(r) = text.strip_prefix("---\r\n") {
        r
    } else {
        return (data, text);
    };

    // Locate closing `---` or `...` on its own line
    let mut offset = 0usize;
    let mut fm_end: Option<usize> = None;
    let mut body_start = 0usize;
    for line in rest.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed == "---" || trimmed == "..." {
            fm_end = Some(offset);
            body_start = offset + line.len();
            break;
        }
        offset += line.len();
    }
    let Some(end) = fm_end else {
        return (data, text);
    };
    let fm_str = &rest[..end];
    let body = &rest[body_start..];

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ListField {
        None,
        Tags,
        Aliases,
    }

    let mut active_list = ListField::None;
    for raw_line in fm_str.lines() {
        let trimmed_end = raw_line.trim_end();
        let trimmed = trimmed_end.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        // Indented YAML list item (`- value`)
        let is_indented = raw_line.starts_with(' ') || raw_line.starts_with('\t');
        if active_list != ListField::None && (is_indented || trimmed.starts_with("- ")) {
            if let Some(item_raw) = trimmed.strip_prefix('-') {
                let item = unquote_yaml_scalar(item_raw.trim());
                match active_list {
                    ListField::Tags => {
                        let tag = item.trim_start_matches('#').trim().to_lowercase();
                        if !tag.is_empty() {
                            data.tags.push(tag);
                        }
                    }
                    ListField::Aliases => {
                        let alias = item.trim().to_owned();
                        if !alias.is_empty() {
                            data.aliases.push(alias);
                        }
                    }
                    ListField::None => {}
                }
                continue;
            }
        }

        active_list = ListField::None;
        let Some((raw_key, raw_val)) = trimmed.split_once(':') else {
            continue;
        };
        let key = raw_key.trim().to_ascii_lowercase();
        let val = raw_val.trim();

        match key.as_str() {
            "title" => {
                let t = unquote_yaml_scalar(val);
                if !t.is_empty() {
                    data.title = Some(t);
                }
            }
            "type" => {
                if unquote_yaml_scalar(val).eq_ignore_ascii_case("moc") {
                    data.is_moc = true;
                }
            }
            "tags" | "tag" => {
                if val.is_empty() {
                    active_list = ListField::Tags;
                } else {
                    for piece in split_yaml_inline_list(val) {
                        let tag = piece.trim_start_matches('#').trim().to_lowercase();
                        if !tag.is_empty() {
                            data.tags.push(tag);
                        }
                    }
                }
            }
            "aliases" | "alias" => {
                if val.is_empty() {
                    active_list = ListField::Aliases;
                } else {
                    for piece in split_yaml_inline_list(val) {
                        let alias = piece.trim().to_owned();
                        if !alias.is_empty() {
                            data.aliases.push(alias);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    (data, body)
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s[1..s.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\\\", "\\")
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].replace("''", "'")
    } else {
        s.to_owned()
    }
}

fn split_yaml_inline_list(raw: &str) -> Vec<String> {
    let inner = raw
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw.trim());
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in inner.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && quote == Some('"') {
            escaped = true;
            cur.push(ch);
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            cur.push(ch);
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
            cur.push(ch);
        } else if ch == ',' {
            let item = unquote_yaml_scalar(&cur);
            if !item.is_empty() {
                out.push(item);
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let last = unquote_yaml_scalar(&cur);
    if !last.is_empty() {
        out.push(last);
    }
    out
}

fn extract_h1_title(body: &str) -> Option<String> {
    let mut fence_char: Option<(u8, usize)> = None;
    for line in body.lines().take(30) {
        if let Some((fc, flen)) = fence_char {
            if is_closing_fence(line, fc, flen) {
                fence_char = None;
            }
            continue;
        }
        if let Some(opened) = detect_opening_fence(line) {
            fence_char = Some(opened);
            continue;
        }
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("# ") {
            let heading = rest.trim();
            if !heading.is_empty() {
                return Some(heading.to_owned());
            }
        }
    }
    None
}

fn detect_opening_fence(line: &str) -> Option<(u8, usize)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && i < 3 && bytes[i] == b' ' {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let ch = bytes[i];
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let start = i;
    while i < bytes.len() && bytes[i] == ch {
        i += 1;
    }
    let len = i - start;
    if len < 3 {
        return None;
    }
    // CommonMark: backtick info string cannot contain backticks
    if ch == b'`' && bytes[i..].contains(&b'`') {
        return None;
    }
    Some((ch, len))
}

fn is_closing_fence(line: &str, fc: u8, min_len: usize) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && i < 3 && bytes[i] == b' ' {
        i += 1;
    }
    let start = i;
    while i < bytes.len() && bytes[i] == fc {
        i += 1;
    }
    if i - start < min_len {
        return false;
    }
    bytes[i..].iter().all(|b| matches!(b, b' ' | b'\t' | b'\r'))
}

struct BodyExtraction {
    wikilinks: Vec<String>,
    md_links: Vec<String>,
    inline_tags: Vec<String>,
    keywords: Vec<String>,
    has_decision_cue: bool,
}

/// Single-pass Markdown body scanner that skips fenced code blocks (` ``` ` / `~~~`)
/// and inline code spans (`` `...` ``), extracting wikilinks, embeds, internal Markdown links,
/// inline `#tags`, decision cues, and keywords.
fn scan_markdown_body(body: &str) -> BodyExtraction {
    let mut wikilinks = Vec::new();
    let mut md_links = Vec::new();
    let mut inline_tags = Vec::new();
    let mut kw_set: HashSet<String> = HashSet::with_capacity(48);
    let mut has_decision_cue = false;

    let mut fence: Option<(u8, usize)> = None;
    for line in body.lines() {
        if let Some((fc, flen)) = fence {
            if is_closing_fence(line, fc, flen) {
                fence = None;
            }
            continue;
        }
        if let Some(opened) = detect_opening_fence(line) {
            fence = Some(opened);
            continue;
        }

        // Process non-code segments of this line (skipping inline `...` code spans)
        let bytes = line.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        let mut plain_start = 0usize;

        while i < len {
            if bytes[i] == b'`' {
                // Flush plain segment before inline code
                if i > plain_start {
                    process_plain_segment(
                        &line[plain_start..i],
                        &mut wikilinks,
                        &mut md_links,
                        &mut inline_tags,
                        &mut kw_set,
                        &mut has_decision_cue,
                    );
                }
                let tick_start = i;
                while i < len && bytes[i] == b'`' {
                    i += 1;
                }
                let tick_len = i - tick_start;
                // Find matching closing run of exact length `tick_len` on this line
                let mut found_close = None;
                let mut j = i;
                while j < len {
                    if bytes[j] == b'`' {
                        let cs = j;
                        while j < len && bytes[j] == b'`' {
                            j += 1;
                        }
                        if j - cs == tick_len {
                            found_close = Some(j);
                            break;
                        }
                    } else {
                        j += 1;
                    }
                }
                if let Some(after_close) = found_close {
                    i = after_close;
                    plain_start = i;
                } else {
                    // Unclosed backticks -> treat as literal text from `tick_start`
                    plain_start = tick_start;
                }
            } else {
                i += 1;
            }
        }
        if plain_start < len {
            process_plain_segment(
                &line[plain_start..len],
                &mut wikilinks,
                &mut md_links,
                &mut inline_tags,
                &mut kw_set,
                &mut has_decision_cue,
            );
        }
    }

    BodyExtraction {
        wikilinks,
        md_links,
        inline_tags,
        keywords: kw_set.into_iter().collect(),
        has_decision_cue,
    }
}

fn process_plain_segment(
    seg: &str,
    wikilinks: &mut Vec<String>,
    md_links: &mut Vec<String>,
    inline_tags: &mut Vec<String>,
    kw_set: &mut HashSet<String>,
    has_decision_cue: &mut bool,
) {
    let bytes = seg.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        match bytes[i] {
            b'[' => {
                // Wikilink `[[...]]` (and `![[...]]` since `!` precedes `[` and we don't block it)
                if i + 1 < len && bytes[i + 1] == b'[' {
                    if let Some(rel_end) = seg[i + 2..].find("]]") {
                        let inner = &seg[i + 2..i + 2 + rel_end];
                        let target = inner.split(['|', '#']).next().unwrap_or("").trim();
                        if !target.is_empty() && !target.contains('\n') {
                            wikilinks.push(target.to_owned());
                        }
                        i = i + 2 + rel_end + 2;
                        continue;
                    }
                }
                // Markdown link `[label](dest)` — skip image embeds `![alt](img.png)`
                let is_image = i > 0 && bytes[i - 1] == b'!';
                if !is_image {
                    if let Some((dest, next_i)) = parse_markdown_link_at(seg, i) {
                        if let Some(clean_target) = normalize_markdown_link_dest(&dest) {
                            md_links.push(clean_target);
                        }
                        i = next_i;
                        continue;
                    }
                }
                i += 1;
            }
            b'#' => {
                // Inline `#tag`: preceded by start-of-segment, whitespace, or `(`
                let valid_prefix = i == 0 || matches!(bytes[i - 1], b' ' | b'\t' | b'(');
                if valid_prefix && i + 1 < len && bytes[i + 1].is_ascii_alphabetic() {
                    let start = i + 1;
                    let mut end = start;
                    while end < len
                        && end - start < 48
                        && (bytes[end].is_ascii_alphanumeric()
                            || matches!(bytes[end], b'_' | b'-' | b'/'))
                    {
                        end += 1;
                    }
                    if end - start >= 2 {
                        inline_tags.push(seg[start..end].to_ascii_lowercase());
                        i = end;
                        continue;
                    }
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if !*has_decision_cue {
        let lower = seg.to_lowercase();
        if lower.contains("decisão")
            || lower.contains("decisao")
            || lower.contains("decision:")
            || lower.contains("adr-")
        {
            *has_decision_cue = true;
        }
    }

    if kw_set.len() < 48 {
        collect_keywords_into(seg, kw_set, 48);
    }
}

fn parse_markdown_link_at(seg: &str, open_bracket: usize) -> Option<(String, usize)> {
    let bytes = seg.as_bytes();
    let len = bytes.len();
    let mut i = open_bracket + 1;
    let mut depth = 1usize;
    while i < len {
        match bytes[i] {
            b'\\' if i + 1 < len => i += 2,
            b'[' => {
                depth += 1;
                i += 1;
            }
            b']' => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    if i >= len || bytes[i] != b']' || i + 1 >= len || bytes[i + 1] != b'(' {
        return None;
    }
    let dest_start = i + 2;
    let mut j = dest_start;
    let mut paren_depth = 1usize;
    let mut in_angle = false;
    while j < len {
        match bytes[j] {
            b'\\' if j + 1 < len => j += 2,
            b'<' if j == dest_start => {
                in_angle = true;
                j += 1;
            }
            b'>' if in_angle => {
                in_angle = false;
                j += 1;
            }
            b'(' if !in_angle => {
                paren_depth += 1;
                j += 1;
            }
            b')' if !in_angle => {
                paren_depth -= 1;
                if paren_depth == 0 {
                    let raw_dest = &seg[dest_start..j];
                    return Some((raw_dest.to_owned(), j + 1));
                }
                j += 1;
            }
            _ => j += 1,
        }
    }
    None
}

fn normalize_markdown_link_dest(raw_dest: &str) -> Option<String> {
    let trimmed = raw_dest.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    // Extract destination from `<dest>` or up to first whitespace before optional `"title"`
    let dest = if let Some(after_lt) = trimmed.strip_prefix('<') {
        after_lt.split('>').next()?.trim()
    } else {
        trimmed.split_whitespace().next()?
    };
    if dest.is_empty() || dest.starts_with('#') {
        return None;
    }
    // Ignore external URLs with a URI scheme (`https:`, `http:`, `mailto:`, `ftp:`, etc.)
    if has_uri_scheme(dest) || dest.starts_with("//") {
        return None;
    }
    // Strip fragment `#...` and query `?...`
    let before_frag = dest.split(['#', '?']).next().unwrap_or("").trim();
    if before_frag.is_empty() {
        return None;
    }
    let decoded = percent_decode_utf8(before_frag);
    let clean = decoded.trim();
    if clean.is_empty() {
        return None;
    }
    // Allow `.md` links (case-insensitive) or extensionless links; ignore non-note assets (.png, .pdf, etc.)
    if let Some(ext) = Path::new(clean).extension().and_then(|e| e.to_str()) {
        if !ext.eq_ignore_ascii_case("md") {
            return None;
        }
    }
    Some(clean.to_owned())
}

fn has_uri_scheme(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    for &b in &bytes[1..] {
        if b == b':' {
            return true;
        }
        if !(b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) {
            return false;
        }
    }
    false
}

fn percent_decode_utf8(input: &str) -> String {
    if !input.as_bytes().contains(&b'%') {
        return input.to_owned();
    }
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn resolve_relative_path(parent_dir: &str, target: &str) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    let normalized = target.replace('\\', "/");
    if !normalized.starts_with('/') && !parent_dir.is_empty() {
        for p in parent_dir.split('/') {
            if !p.is_empty() {
                parts.push(p);
            }
        }
    }
    for seg in normalized.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn strip_md_suffix(path: &str) -> &str {
    if path.len() >= 3 && path[path.len() - 3..].eq_ignore_ascii_case(".md") {
        &path[..path.len() - 3]
    } else {
        path
    }
}

/// Inverted-index + parallel hygiene generator.
/// Eliminates the O(orphans * total_notes) pairwise scan while producing deterministic top-3 matches.
fn generate_hygiene_suggestions(
    notes: &[CachedNote],
    orphan_indices: &[usize],
) -> Vec<VaultHygieneSuggestion> {
    let n = notes.len();
    let mut suggestions = Vec::new();

    // 1. Build inverted indices over tags and terms
    let mut tag_postings: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut term_postings: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, note) in notes.iter().enumerate() {
        for t in &note.tags {
            tag_postings.entry(t.as_str()).or_default().push(i);
        }
        for kw in &note.terms {
            term_postings.entry(kw.as_str()).or_default().push(i);
        }
    }

    // Filter out hyper-ubiquitous terms (> 10% of large vaults) that add negligible Jaccard signal
    let term_cap = (n / 10).max(512);
    let tag_cap = (n / 2).max(4096);

    let score_orphan_chunk = |chunk: &[usize]| -> Vec<VaultHygieneSuggestion> {
        let mut tag_inter = vec![0u16; n];
        let mut term_inter = vec![0u16; n];
        let mut touched: Vec<usize> = Vec::with_capacity(256);
        let mut local_out = Vec::with_capacity(chunk.len());

        for &oi in chunk {
            let orphan = &notes[oi];
            if is_structural_system_note(&orphan.relative_path) {
                continue;
            }
            let a_tags = orphan.tags.len();
            let a_terms = orphan.terms.len();

            for tag in &orphan.tags {
                if let Some(list) = tag_postings.get(tag.as_str()) {
                    if list.len() <= tag_cap {
                        for &j in list {
                            if j == oi {
                                continue;
                            }
                            if tag_inter[j] == 0 && term_inter[j] == 0 {
                                touched.push(j);
                            }
                            tag_inter[j] = tag_inter[j].saturating_add(1);
                        }
                    }
                }
            }

            for kw in &orphan.terms {
                if let Some(list) = term_postings.get(kw.as_str()) {
                    if list.len() <= term_cap {
                        for &j in list {
                            if j == oi {
                                continue;
                            }
                            if tag_inter[j] == 0 && term_inter[j] == 0 {
                                touched.push(j);
                            }
                            term_inter[j] = term_inter[j].saturating_add(1);
                        }
                    }
                }
            }

            let mut top3: Vec<(usize, f64)> = Vec::with_capacity(4);
            for &j in &touched {
                let ti = tag_inter[j] as usize;
                let ki = term_inter[j] as usize;
                tag_inter[j] = 0;
                term_inter[j] = 0;

                let tag_sim = if ti > 0 {
                    let union = a_tags + notes[j].tags.len() - ti;
                    if union > 0 {
                        ti as f64 / union as f64
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let term_sim = if ki > 0 {
                    let union = a_terms + notes[j].terms.len() - ki;
                    if union > 0 {
                        ki as f64 / union as f64
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let combined = tag_sim * 0.65 + term_sim * 0.35;
                if combined >= 0.15 {
                    top3.push((j, combined));
                    if top3.len() > 8 {
                        top3.sort_by(|a, b| {
                            b.1.total_cmp(&a.1)
                                .then_with(|| notes[a.0].id.cmp(&notes[b.0].id))
                        });
                        top3.truncate(3);
                    }
                }
            }
            touched.clear();

            top3.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| notes[a.0].id.cmp(&notes[b.0].id))
            });
            top3.truncate(3);

            let sug_id = stable_hygiene_id("hyg-orphan-", &orphan.id);
            if !top3.is_empty() {
                let links_text = top3
                    .iter()
                    .map(|&(j, _)| format!("[[{}]]", notes[j].title))
                    .collect::<Vec<_>>()
                    .join(", ");
                local_out.push(VaultHygieneSuggestion {
                    id: sug_id,
                    action: "link_orphan".to_owned(),
                    node_id: orphan.id.clone(),
                    suggested_target_ids: top3.iter().map(|&(j, _)| notes[j].id.clone()).collect(),
                    summary: truncate_chars(
                        &format!(
                            "Orphan note '{}' has affinity with {}. Suggested action: connect via wikilinks.",
                            orphan.title, links_text
                        ),
                        400,
                    ),
                });
            } else {
                local_out.push(VaultHygieneSuggestion {
                    id: sug_id,
                    action: "link_orphan".to_owned(),
                    node_id: orphan.id.clone(),
                    suggested_target_ids: Vec::new(),
                    summary: truncate_chars(
                        &format!(
                            "Orphan note '{}' has no incoming or outgoing links. Consider linking to a MOC or project.",
                            orphan.title
                        ),
                        400,
                    ),
                });
            }
        }
        local_out
    };

    if !orphan_indices.is_empty() {
        let num_threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .clamp(1, 12);
        if orphan_indices.len() < 64 || num_threads <= 1 {
            suggestions.extend(score_orphan_chunk(orphan_indices));
        } else {
            let chunk_size = orphan_indices.len().div_ceil(num_threads);
            let batches: Vec<Vec<VaultHygieneSuggestion>> = std::thread::scope(|scope| {
                let handles: Vec<_> = orphan_indices
                    .chunks(chunk_size)
                    .map(|chunk| scope.spawn(move || score_orphan_chunk(chunk)))
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });
            for batch in batches {
                suggestions.extend(batch);
            }
        }
    }

    // 2. Suggest creating a MOC when >= 3 notes share a tag and no MOC covers that tag
    let mut notes_by_tag: BTreeMap<&str, Vec<&CachedNote>> = BTreeMap::new();
    let mut moc_tags: HashSet<String> = HashSet::new();
    for note in notes {
        if note.kind == "moc" {
            for t in &note.tags {
                moc_tags.insert(t.clone());
            }
            moc_tags.insert(note.title.to_lowercase());
        }
        for t in &note.tags {
            notes_by_tag.entry(t.as_str()).or_default().push(note);
        }
    }
    for (tag, cluster) in notes_by_tag {
        if cluster.len() >= 3 && !moc_tags.contains(tag) {
            suggestions.push(VaultHygieneSuggestion {
                id: stable_hygiene_id("hyg-moc-", &sanitize_node_id(tag)),
                action: "create_moc".to_owned(),
                node_id: truncate_chars(&format!("moc:{}", sanitize_node_id(tag)), 160),
                suggested_target_ids: cluster.iter().take(64).map(|n| n.id.clone()).collect(),
                summary: truncate_chars(
                    &format!(
                        "{} notes share #{} without a dedicated index. Suggested action: create MOC 'MOC-{}'.",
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
    for note in notes {
        if note.kind == "session" && note.has_decision_cue {
            suggestions.push(VaultHygieneSuggestion {
                id: stable_hygiene_id("hyg-promote-", &note.id),
                action: "promote_session_note".to_owned(),
                node_id: note.id.clone(),
                suggested_target_ids: Vec::new(),
                summary: truncate_chars(
                    &format!(
                        "Session note '{}' records a relevant decision. Suggested action: promote to a permanent decision note.",
                        note.title
                    ),
                    400,
                ),
            });
        }
    }

    suggestions
}

fn is_structural_system_note(relative_path: &str) -> bool {
    let fname = relative_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(relative_path)
        .to_ascii_lowercase();
    matches!(
        fname.as_str(),
        "soul.md"
            | "user.md"
            | "memory.md"
            | "agents.md"
            | "identity.md"
            | "heartbeat.md"
            | "tools.md"
            | "claude.md"
            | "boot.md"
            | "bootstrap.md"
    )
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

/// Returns true iff `rel_no_ext` is already a lossless canonical ASCII slug (`[a-z0-9/_-]`,
/// non-empty, <= 160 bytes) so no information is lost when using it directly as the node ID.
fn is_canonical_lossless_slug(rel_no_ext: &str) -> bool {
    !rel_no_ext.is_empty()
        && rel_no_ext.len() <= 160
        && rel_no_ext.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'/' | b'_' | b'-')
        })
}

/// Deterministic 64-bit FNV-1a hex digest (16 hex chars).
fn fnv1a_64_hex(input: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in input.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    // SplitMix64 finalizer for strong avalanche across short/similar Unicode paths
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58476d1ce4e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d049bb133111eb);
    hash ^= hash >> 31;
    format!("{hash:016x}")
}

fn short_hash10(input: &str) -> String {
    fnv1a_64_hex(input)[..10].to_owned()
}

/// Pure, order-independent, unique, and stable node ID derived strictly from `rel_no_ext`.
/// - Lossless lowercase ASCII paths (`[a-z0-9/_-]`, <= 160 bytes) keep their clean slug directly.
/// - Any path where slugification loses information (accents, spaces, uppercase, CJK, punctuation,
///   or length > 160) deterministically appends a 10-hex-char hash of the exact relative path.
///
/// Therefore creating or deleting other notes NEVER shifts any existing note's ID.
pub fn stable_node_id(rel_no_ext: &str) -> String {
    if is_canonical_lossless_slug(rel_no_ext) {
        return rel_no_ext.to_owned();
    }
    let slug = sanitize_node_id(rel_no_ext);
    let prefix = truncate_chars(&slug, 149);
    let suffix = short_hash10(rel_no_ext);
    format!("{prefix}-{suffix}")
}

/// Build a schema-compliant hygiene suggestion ID (`<= 80` chars) that preserves full uniqueness
/// even for long node IDs.
fn stable_hygiene_id(prefix: &str, key: &str) -> String {
    let full = format!("{prefix}{key}");
    if full.chars().count() <= 80 {
        return full;
    }
    let suffix = short_hash10(key);
    let max_key_chars = 80usize
        .saturating_sub(prefix.chars().count())
        .saturating_sub(suffix.len() + 1);
    let head = truncate_chars(key, max_key_chars);
    format!("{prefix}{head}-{suffix}")
}

fn infer_node_kind(relative_path: &str, title: &str, fm_is_moc: bool) -> &'static str {
    let lower_path = relative_path.to_lowercase();
    let lower_title = title.to_lowercase();
    if fm_is_moc
        || lower_title.starts_with("moc")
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
    "note"
}

fn collect_keywords_into(text: &str, out: &mut HashSet<String>, cap: usize) {
    const STOP: &[&str] = &[
        "para", "como", "mais", "com", "uma", "sobre", "that", "this", "with", "from", "have",
        "will", "note", "vault", "https", "http",
    ];
    for raw in fold_text(text).split(|c: char| !c.is_alphanumeric()) {
        if out.len() >= cap {
            break;
        }
        if raw.chars().count() >= 4 && !STOP.contains(&raw) {
            out.insert(raw.to_owned());
        }
    }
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
        if hits > 0 && best_line.is_none_or(|(prev, _)| hits > prev) {
            best_line = Some((hits, trimmed));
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
    if input.is_ascii() {
        return input.to_ascii_lowercase();
    }
    input
        .nfd()
        .filter(|ch| !is_combining_mark(*ch))
        .flat_map(char::to_lowercase)
        .collect()
}

fn mtime_parts_to_rfc3339(secs: i64, nanos: u32) -> String {
    DateTime::<Utc>::from_timestamp(secs, nanos)
        .unwrap_or_else(Utc::now)
        .to_rfc3339_opts(SecondsFormat::Secs, true)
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
    for entry in walkdir::WalkDir::new(&std_root)
        .follow_links(false)
        .max_depth(10)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            if e.file_type().is_symlink() {
                return false;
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
        if entry.file_type().is_symlink() || !entry.file_type().is_file() {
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
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        let (source, _) = decode_utf8_lossy_checked(bytes);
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
            infer_node_kind(&rel_path, &rel_path, false).to_owned()
        } else {
            "entity".to_owned()
        };
        let title = if lang == CodeLang::Markdown {
            let (fm, body) = parse_frontmatter(&source);
            let raw = fm
                .title
                .or_else(|| extract_h1_title(body))
                .unwrap_or_else(|| rel_path.clone());
            truncate_chars(&scrub_text(&raw), 200)
        } else {
            truncate_chars(&rel_path, 200)
        };
        let updated_at = meta
            .modified()
            .ok()
            .map(system_time_to_rfc3339)
            .unwrap_or_else(|| Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true));

        files.push(FileGraphInfo {
            id: stable_node_id(&format!("code/{repo_name}/{rel_path}")),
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

    let full_file_count = files.len() + 1;
    files.sort_by(|a, b| {
        b.symbol_count
            .cmp(&a.symbol_count)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });
    let was_truncated = full_file_count > max_nodes;
    files.truncate(max_nodes.saturating_sub(1));

    let mut symbol_to_files: HashMap<&str, Vec<&str>> = HashMap::new();
    for f in &files {
        for sym in &f.defined_symbols {
            symbol_to_files
                .entry(sym.as_str())
                .or_default()
                .push(f.id.as_str());
        }
    }

    let hub_id = stable_node_id(&format!("project/{repo_name}"));
    let mut edges: Vec<VaultGraphEdge> = Vec::new();
    let mut edge_set: HashSet<(String, String)> = HashSet::new();
    let mut in_deg: HashMap<String, u64> = HashMap::new();
    let mut out_deg: HashMap<String, u64> = HashMap::new();

    for f in &files {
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

    let total_edges = if was_truncated {
        Some(edges.len() as u64)
    } else {
        None
    };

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
        truncated: was_truncated.then_some(true),
        total_nodes: was_truncated.then_some(full_file_count as u64),
        total_edges,
        warnings: Vec::new(),
    })
}

/// Build a **Unified Semantic-Zoom Graph** combining a user's Vault notes with
/// macro-level `project` hub nodes from their Projects/Code workspace (`projects_root`).
pub fn build_unified_graph(vault_root: &Path, projects_root: &Path) -> Result<VaultGraphSnapshot> {
    build_unified_graph_with_options(vault_root, projects_root, &VaultGraphOptions::default())
}

pub fn build_unified_graph_with_options(
    vault_root: &Path,
    projects_root: &Path,
    opts: &VaultGraphOptions,
) -> Result<VaultGraphSnapshot> {
    // Compute full vault first, apply max_nodes only after uniting hubs
    let mut full_opts = opts.clone();
    full_opts.max_nodes = None;
    let mut snap = build_vault_graph_with_options(vault_root, &full_opts)?;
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
        let hub_id = stable_node_id(&format!("project/{proj_name}"));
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
    let linked_vault_ids: HashSet<&str> = snap
        .nodes
        .iter()
        .filter(|n| n.in_degree > 0 || n.out_degree > 0)
        .map(|n| n.id.as_str())
        .collect();
    snap.orphan_node_ids
        .retain(|id| !linked_vault_ids.contains(id.as_str()));

    if let Some(limit) = opts.max_nodes {
        if snap.nodes.len() > limit {
            let full_nodes = snap.nodes.len() as u64;
            let full_edges = snap.edges.len() as u64;
            let mut order: Vec<usize> = (0..snap.nodes.len()).collect();
            order.sort_by(|&a, &b| {
                let deg_a = snap.nodes[a].in_degree + snap.nodes[a].out_degree;
                let deg_b = snap.nodes[b].in_degree + snap.nodes[b].out_degree;
                deg_b
                    .cmp(&deg_a)
                    .then_with(|| snap.nodes[a].id.cmp(&snap.nodes[b].id))
            });
            order.truncate(limit);
            let keep_set: HashSet<usize> = order.into_iter().collect();
            let mut kept_ids = HashSet::with_capacity(keep_set.len());
            let mut kept_nodes = Vec::with_capacity(keep_set.len());
            for (idx, node) in snap.nodes.into_iter().enumerate() {
                if keep_set.contains(&idx) {
                    kept_ids.insert(node.id.clone());
                    kept_nodes.push(node);
                }
            }
            snap.edges
                .retain(|e| kept_ids.contains(&e.source) && kept_ids.contains(&e.target));
            snap.nodes = kept_nodes;
            snap.truncated = Some(true);
            snap.total_nodes = Some(full_nodes);
            snap.total_edges = Some(full_edges);
        }
    }

    Ok(snap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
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
            .any(|s| s.action == "create_moc" && s.node_id == "moc:crypto"));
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
        let snap2 = build_vault_graph(dir.path())?;
        let ids1: Vec<&str> = snap.nodes.iter().map(|n| n.id.as_str()).collect();
        let ids2: Vec<&str> = snap2.nodes.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(ids1, ids2);
        Ok(())
    }

    #[test]
    fn non_regression_ignores_hidden_dirs_symlinks_masks_secrets_and_resolves_rich_wikilinks(
    ) -> Result<()> {
        let dir = tempdir()?;
        fs::create_dir_all(dir.path().join(".trash"))?;
        fs::create_dir_all(dir.path().join(".obsidian"))?;
        fs::create_dir_all(dir.path().join("node_modules/pkg"))?;
        fs::create_dir_all(dir.path().join("pasta"))?;

        fs::write(dir.path().join(".trash/deleted.md"), "# Deleted\n")?;
        fs::write(dir.path().join(".obsidian/conf.md"), "# Conf\n")?;
        fs::write(dir.path().join("node_modules/pkg/readme.md"), "# Pkg\n")?;
        fs::write(
            dir.path().join("pasta/Ação Especial.md"),
            "# Ação Especial\n",
        )?;
        fs::write(dir.path().join("embed-target.md"), "# Embed Target\n")?;
        fs::write(
            dir.path().join("origem.md"),
            "# Token ghp_123456789012345678901234567890123456\n\n\
             Veja [[pasta/Acao Especial#Seção 1|Meu Alias]] e ![[EMBED-TARGET]].\n",
        )?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = tempdir()?;
            fs::write(outside.path().join("secret.md"), "# Outside\n")?;
            let _ = symlink(
                outside.path().join("secret.md"),
                dir.path().join("symlink.md"),
            );
        }

        let files_before: BTreeSet<PathBuf> = walkdir::WalkDir::new(dir.path())
            .into_iter()
            .flatten()
            .map(|e| e.into_path())
            .collect();

        let snap = build_vault_graph(dir.path())?;

        // Vault must NEVER be modified (cache lives externally)
        let files_after: BTreeSet<PathBuf> = walkdir::WalkDir::new(dir.path())
            .into_iter()
            .flatten()
            .map(|e| e.into_path())
            .collect();
        assert_eq!(
            files_before, files_after,
            "vault directory must never be modified"
        );

        assert_eq!(
            snap.nodes.len(),
            3,
            "ignored dirs & symlinks must be excluded"
        );
        assert_eq!(
            snap.edges.len(),
            2,
            "accent/space/section/alias/embed/folder links must resolve"
        );

        #[cfg(feature = "vault-search")]
        {
            let origin = snap.nodes.iter().find(|n| n.id == "origem").unwrap();
            assert!(
                !origin
                    .title
                    .contains("ghp_123456789012345678901234567890123456"),
                "secrets must remain redacted in node titles: {}",
                origin.title
            );
        }
        Ok(())
    }

    // === P0, P1, P2 ACCEPTANCE TESTS ===

    #[test]
    fn p0_1_vault_with_more_than_5000_notes_is_not_silently_truncated() -> Result<()> {
        let dir = tempdir()?;
        let cache = tempdir()?;
        let total = 5_200usize;
        for i in 0..total {
            let content = if i < 5_000 {
                format!("# Note {i}\n\nLink to [[note-{:05}]]\n", (i + 1) % 5_000)
            } else {
                format!("# Orphan {i}\n\nIsolated note.\n")
            };
            fs::write(dir.path().join(format!("note-{i:05}.md")), content)?;
        }
        let opts = VaultGraphOptions {
            cache_dir: Some(cache.path().to_path_buf()),
            ..Default::default()
        };
        let snap = build_vault_graph_with_options(dir.path(), &opts)?;
        assert_eq!(
            snap.nodes.len(),
            total,
            "vault graph must not silently truncate at 5000 notes"
        );
        assert_eq!(
            snap.orphan_node_ids.len(),
            200,
            "exact ground-truth orphan count must match"
        );
        assert!(snap.truncated.is_none());
        Ok(())
    }

    #[test]
    fn p0_2_ids_are_unique_and_stable_across_creates_and_deletes() -> Result<()> {
        let dir = tempdir()?;
        let cache = tempdir()?;
        let opts = VaultGraphOptions {
            cache_dir: Some(cache.path().to_path_buf()),
            ..Default::default()
        };

        fs::write(dir.path().join("ao.md"), "# Ao\n")?;
        fs::write(dir.path().join("a-b.md"), "# A Dash B\n")?;
        fs::write(dir.path().join("中国.md"), "# China\n")?;

        let snap_before = build_vault_graph_with_options(dir.path(), &opts)?;
        let id_map_before: HashMap<String, String> = snap_before
            .nodes
            .iter()
            .map(|n| (n.relative_path.clone().unwrap(), n.id.clone()))
            .collect();

        fs::write(dir.path().join("ação.md"), "# Ação\nLink [[ao]]\n")?;
        fs::write(dir.path().join("a b.md"), "# A Space B\n")?;
        fs::write(dir.path().join("日本.md"), "# Japan\n")?;

        let snap_both = build_vault_graph_with_options(dir.path(), &opts)?;
        assert_eq!(snap_both.nodes.len(), 6);
        let id_map_both: HashMap<String, String> = snap_both
            .nodes
            .iter()
            .map(|n| (n.relative_path.clone().unwrap(), n.id.clone()))
            .collect();
        let unique_ids: HashSet<&str> = id_map_both.values().map(String::as_str).collect();
        assert_eq!(unique_ids.len(), 6, "all 6 notes must have distinct ids");

        for (rel, old_id) in &id_map_before {
            assert_eq!(
                id_map_both.get(rel),
                Some(old_id),
                "id for {rel} shifted after creating sibling"
            );
        }

        let acao_id = id_map_both["ação.md"].clone();
        let ab_space_id = id_map_both["a b.md"].clone();
        let japan_id = id_map_both["日本.md"].clone();

        // Verify edge uses the exact stable id of ação.md
        assert!(snap_both
            .edges
            .iter()
            .any(|e| e.source == acao_id && e.target == "ao"));

        fs::remove_file(dir.path().join("ao.md"))?;
        fs::remove_file(dir.path().join("a-b.md"))?;
        fs::remove_file(dir.path().join("中国.md"))?;

        let snap_after = build_vault_graph_with_options(dir.path(), &opts)?;
        let id_map_after: HashMap<String, String> = snap_after
            .nodes
            .iter()
            .map(|n| (n.relative_path.clone().unwrap(), n.id.clone()))
            .collect();

        assert_eq!(id_map_after.get("ação.md"), Some(&acao_id));
        assert_eq!(id_map_after.get("a b.md"), Some(&ab_space_id));
        assert_eq!(id_map_after.get("日本.md"), Some(&japan_id));

        // Verify orphans and hyg-orphan-<id> use the exact stable unique IDs without collision
        assert!(snap_after.orphan_node_ids.contains(&acao_id));
        assert!(snap_after.orphan_node_ids.contains(&ab_space_id));
        assert!(snap_after.orphan_node_ids.contains(&japan_id));
        let hyg_ids: HashSet<&str> = snap_after
            .hygiene_suggestions
            .iter()
            .map(|h| h.id.as_str())
            .collect();
        assert_eq!(hyg_ids.len(), snap_after.hygiene_suggestions.len());
        assert!(snap_after
            .hygiene_suggestions
            .iter()
            .any(|h| h.id == format!("hyg-orphan-{acao_id}") && h.node_id == acao_id));
        Ok(())
    }

    proptest! {
        #[test]
        fn p0_2_property_distinct_paths_always_produce_distinct_stable_ids(
            paths in prop::collection::hash_set(
                "[a-zA-Z0-9 _/\\-çãéõ日本中国]{1,40}",
                2..40
            )
        ) {
            let mut ids = HashSet::with_capacity(paths.len());
            for p in &paths {
                let id = stable_node_id(p);
                prop_assert!(!id.is_empty());
                prop_assert!(id.chars().count() <= 160);
                // Calling stable_node_id twice is always identical
                prop_assert_eq!(&id, &stable_node_id(p));
                ids.insert(id);
            }
            prop_assert_eq!(ids.len(), paths.len());
        }
    }

    #[test]
    fn p0_3_invalid_utf8_note_is_preserved_and_reported_in_warnings() -> Result<()> {
        let dir = tempdir()?;
        let cache = tempdir()?;
        fs::write(dir.path().join("alvo.md"), "# Alvo\n")?;
        let raw_bytes = b"# Nota Latina\n\xff\xfe conte\xfado com [[alvo]]\n";
        fs::write(dir.path().join("latina.md"), raw_bytes)?;

        let snap = build_vault_graph_with_options(
            dir.path(),
            &VaultGraphOptions {
                cache_dir: Some(cache.path().to_path_buf()),
                ..Default::default()
            },
        )?;
        assert_eq!(snap.nodes.len(), 2);
        assert!(snap
            .nodes
            .iter()
            .any(|n| n.relative_path.as_deref() == Some("latina.md")));
        assert_eq!(snap.edges.len(), 1);
        assert!(
            snap.warnings.iter().any(|w| w.contains("latina.md")),
            "expected UTF-8 warning for latina.md, got {:?}",
            snap.warnings
        );
        Ok(())
    }

    #[test]
    fn p2_5_links_inside_fenced_and_inline_code_are_ignored() -> Result<()> {
        let dir = tempdir()?;
        fs::write(dir.path().join("real.md"), "# Real\n")?;
        fs::write(dir.path().join("fake-fence.md"), "# Fake Fence\n")?;
        fs::write(dir.path().join("fake-tilde.md"), "# Fake Tilde\n")?;
        fs::write(dir.path().join("fake-inline.md"), "# Fake Inline\n")?;
        fs::write(dir.path().join("fake-md.md"), "# Fake MD\n")?;
        fs::write(
            dir.path().join("source.md"),
            concat!(
                "# Source\n\n",
                "Real link: [[real]].\n\n",
                "Inline code: `[[fake-inline]]` and ``[x](fake-md.md)``.\n\n",
                "```markdown\n",
                "[[fake-fence]]\n",
                "[x](fake-md.md)\n",
                "```\n\n",
                "~~~\n",
                "[[fake-tilde]]\n",
                "~~~\n",
            ),
        )?;

        let snap = build_vault_graph(dir.path())?;
        assert_eq!(snap.edges.len(), 1, "got {:?}", snap.edges);
        assert_eq!(snap.edges[0].target, "real");
        Ok(())
    }

    #[test]
    fn p2_6_resolves_frontmatter_aliases() -> Result<()> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("arquitetura.md"),
            concat!(
                "---\n",
                "aliases:\n",
                "  - Arch Principal\n",
                "  - \"Sistema Central\"\n",
                "---\n",
                "# Arquitetura\n",
            ),
        )?;
        fs::write(
            dir.path().join("inline-alias.md"),
            "---\naliases: [Apelido Curto, Outro Nome]\n---\n# Inline\n",
        )?;
        fs::write(
            dir.path().join("ref.md"),
            "# Ref\n\nVeja [[Arch Principal]], [[sistema central|centro]] e [[Apelido Curto#sec]].\n",
        )?;

        let snap = build_vault_graph(dir.path())?;
        let targets: HashSet<&str> = snap.edges.iter().map(|e| e.target.as_str()).collect();
        assert!(targets.contains("arquitetura"), "edges={:?}", snap.edges);
        assert!(targets.contains("inline-alias"), "edges={:?}", snap.edges);
        Ok(())
    }

    #[test]
    fn p2_7_uses_frontmatter_title_and_multiline_yaml_tags() -> Result<()> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("doc.md"),
            concat!(
                "---\n",
                "title: \"Título Oficial do Frontmatter\"\n",
                "tags:\n",
                "  - arquitetura\n",
                "  - \"rust/engine\"\n",
                "  - '#memoria'\n",
                "---\n",
                "# Heading Secundário\n",
                "Corpo do documento.\n",
            ),
        )?;

        let snap = build_vault_graph(dir.path())?;
        let node = &snap.nodes[0];
        assert_eq!(node.title, "Título Oficial do Frontmatter");
        assert!(
            node.tags.contains(&"arquitetura".to_owned()),
            "tags={:?}",
            node.tags
        );
        assert!(
            node.tags.contains(&"rust/engine".to_owned()),
            "tags={:?}",
            node.tags
        );
        assert!(
            node.tags.contains(&"memoria".to_owned()),
            "tags={:?}",
            node.tags
        );
        Ok(())
    }

    #[test]
    fn p2_8_counts_markdown_links_relative_and_percent_encoded_and_ignores_external_urls(
    ) -> Result<()> {
        let dir = tempdir()?;
        fs::create_dir_all(dir.path().join("sub"))?;
        fs::write(dir.path().join("raiz.md"), "# Raiz\n")?;
        fs::write(dir.path().join("nota com espaco.md"), "# Espaço\n")?;
        fs::write(dir.path().join("sub/b.md"), "# B\n")?;
        fs::write(dir.path().join("sub/c.md"), "# C\n")?;
        fs::write(
            dir.path().join("sub/a.md"),
            concat!(
                "# A\n\n",
                "[Rel](b.md)\n",
                "[Dot](./c.md#sec)\n",
                "[Parent](../raiz.md)\n",
                "[Encoded](../nota%20com%20espaco.md)\n",
                "[External](https://example.com/raiz.md)\n",
                "[Mail](mailto:test@example.com)\n",
                "[Anchor](#local-heading)\n",
                "![Image](diagram.png)\n",
            ),
        )?;

        let snap = build_vault_graph(dir.path())?;
        let targets: HashSet<&str> = snap.edges.iter().map(|e| e.target.as_str()).collect();
        assert_eq!(snap.edges.len(), 4, "edges={:?}", snap.edges);
        assert!(targets.contains("sub/b"));
        assert!(targets.contains("sub/c"));
        assert!(targets.contains("raiz"));
        assert!(targets.iter().any(|t| t.starts_with("nota-com-espaco")));
        Ok(())
    }

    #[cfg(feature = "vault-search")]
    #[test]
    fn tdd_0416_item1a_stale_disk_cache_invalidated_on_redaction_rule_upgrade() -> Result<()> {
        let dir = tempdir()?;
        let vault = dir.path().join("vault");
        let cache_dir = dir.path().join("cache");
        fs::create_dir_all(&vault)?;
        fs::create_dir_all(&cache_dir)?;

        let note_path = vault.join("cache_note.md");
        fs::write(
            &note_path,
            "# Config redis://:ZxStaleGraph99@cache\n\nDetalhes do cache.\n",
        )?;

        let opts = VaultGraphOptions {
            max_nodes: None,
            include_hygiene: false,
            use_cache: true,
            cache_dir: Some(cache_dir.clone()),
        };

        // First build populates the cache cleanly.
        let std_root = canonical_or_existing(&vault)?;
        let cache_file = cache_file_path(&std_root, Some(&cache_dir)).unwrap();
        let _ = build_vault_graph_with_options(&vault, &opts)?;
        assert!(cache_file.is_file(), "cache file must be created");

        // Simulate an older Memento (0.4.14) disk cache whose cached title still holds an
        // unredacted secret with the exact same mtime/size/inode!
        let mut stale = load_disk_cache(&cache_file).expect("load existing cache");
        stale.entries[0].title = "Config redis://:ZxStaleGraph99@cache".to_owned();
        let raw_payload = bincode::serialize(&stale)?;
        let mut legacy_bytes = Vec::with_capacity(CACHE_MAGIC.len() + raw_payload.len());
        legacy_bytes.extend_from_slice(b"MMVG0003");
        legacy_bytes.extend_from_slice(&raw_payload);
        fs::write(&cache_file, legacy_bytes)?;

        // Opening with cache enabled MUST invalidate the stale pre-versioned cache and
        // return the freshly redacted title without needing --no-cache or editing the note.
        let snap = build_vault_graph_with_options(&vault, &opts)?;
        assert_eq!(snap.nodes.len(), 1);
        assert!(
            !snap.nodes[0].title.contains("ZxStaleGraph99"),
            "Item 1a: stale vault_graph disk cache leaked old secret in title: {:?}",
            snap.nodes[0].title
        );
        assert!(
            snap.nodes[0].title.contains("[REDACTED_SECRET]"),
            "Item 1a: refreshed title must contain [REDACTED_SECRET]: {:?}",
            snap.nodes[0].title
        );
        Ok(())
    }

    #[test]
    fn tdd_0427_item2_search_vault_root_applies_freshness_frontmatter_and_ignores_future_dates(
    ) -> Result<()> {
        let dir = tempdir()?;
        let vault = dir.path();
        let body = "Relatório consolidado de arquitetura distribuída para sincronização local.";

        // 1. Alphabetically FIRST, old mtime (2024 / 700 days ago)
        let old_note = vault.join("a_2024_relatorio.md");
        fs::write(&old_note, format!("# Relatório\n\n{body}\n"))?;
        let old_700d = std::time::SystemTime::now() - std::time::Duration::from_secs(700 * 86_400);
        fs::File::options()
            .write(true)
            .open(&old_note)?
            .set_modified(old_700d)?;

        // 2. Alphabetically SECOND, dated 2023-05-17 via Obsidian frontmatter `date:` but touched TODAY by sync!
        let fm_old = vault.join("b_frontmatter_antigo.md");
        fs::write(
            &fm_old,
            format!("---\ntitle: Relatório\ndate: 2023-05-17\n---\n\n{body}\n"),
        )?;

        // 3. Alphabetically THIRD, 900 days old with a FUTURE date `2099-01-01` in its title!
        let future_old = vault.join("c_futuro_antigo.md");
        fs::write(&future_old, format!("# Relatório 2099-01-01\n\n{body}\n"))?;
        let old_900d = std::time::SystemTime::now() - std::time::Duration::from_secs(900 * 86_400);
        fs::File::options()
            .write(true)
            .open(&future_old)?
            .set_modified(old_900d)?;

        // 4. Alphabetically LAST, modified yesterday (1 day ago) — MUST WIN #1 with strictly higher score!
        let fresh_note = vault.join("z_ontem_relatorio.md");
        fs::write(&fresh_note, format!("# Relatório\n\n{body}\n"))?;
        let yesterday = std::time::SystemTime::now() - std::time::Duration::from_secs(86_400);
        fs::File::options()
            .write(true)
            .open(&fresh_note)?
            .set_modified(yesterday)?;

        let hits = search_vault_root(vault, "arquitetura distribuída sincronização", 10)?;
        assert_eq!(hits.len(), 4);
        let paths: Vec<&str> = hits.iter().map(|h| h.relative_path.as_str()).collect();
        assert_eq!(
            paths[0],
            "z_ontem_relatorio.md",
            "search_vault_root (--path / --vault) must rank yesterday's note #1 over older/sync-touched/future-dated notes: {paths:?}"
        );
        let fresh_score = hits[0].score;
        let old_2024_score = hits
            .iter()
            .find(|h| h.relative_path == "a_2024_relatorio.md")
            .unwrap()
            .score;
        let fm_score = hits
            .iter()
            .find(|h| h.relative_path == "b_frontmatter_antigo.md")
            .unwrap()
            .score;
        let future_score = hits
            .iter()
            .find(|h| h.relative_path == "c_futuro_antigo.md")
            .unwrap()
            .score;
        assert!(
            fresh_score > old_2024_score,
            "yesterday's note ({fresh_score}) must strictly outscore 2024 note ({old_2024_score})"
        );
        assert!(
            fresh_score > fm_score,
            "yesterday's note ({fresh_score}) must strictly outscore sync-touched frontmatter 2023-05-17 note ({fm_score})"
        );
        assert!(
            fresh_score > future_score,
            "yesterday's note ({fresh_score}) must strictly outscore 900d-old note with future date 2099-01-01 ({future_score})"
        );
        Ok(())
    }
}
