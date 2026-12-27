use std::collections::{BTreeSet, HashSet};
use std::fs::{self, Metadata};
use std::path::Path;
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result};
use globset::{Glob, GlobSet, GlobSetBuilder};

use crate::sync::graph::extract_wikilinks;

const GENERATED_DIRS: &[&str] = &[
    "node_modules",
    "target",
    "dist",
    "build",
    "vendor",
    "coverage",
    "tmp",
    "temp",
    "__pycache__",
    "generated",
    "_generated",
];

const PRIVATE_NAMES: &[&str] = &[
    "private",
    "_private",
    "privado",
    "privados",
    "personal",
    "secrets",
    "credentials",
    "confidential",
    "restricted",
    "noindex",
];

#[derive(Debug, Clone, Default)]
pub struct RefreshOptions {
    /// Respect `.mementoignore` and `.obsidianignore` in the vault root.
    pub respect_ignore_files: bool,
    /// Skip generated build/dependency directories (target, dist, build, etc.).
    pub exclude_generated: bool,
    /// Skip private directories/files and notes with private/noindex frontmatter or markers.
    pub exclude_private: bool,
}

impl RefreshOptions {
    /// Smart defaults for indexing a real local Obsidian/workspace vault directly.
    pub fn smart_vault() -> Self {
        Self {
            respect_ignore_files: true,
            exclude_generated: true,
            exclude_private: true,
        }
    }
}

pub(super) struct VaultFilter {
    exclude_generated: bool,
    exclude_private: bool,
    ignore_set: Option<GlobSet>,
}

impl VaultFilter {
    pub(super) fn from_root(root: &Path, options: &RefreshOptions) -> Result<Self> {
        let ignore_set = if options.respect_ignore_files {
            build_ignore_set(root)?
        } else {
            None
        };
        Ok(Self {
            exclude_generated: options.exclude_generated,
            exclude_private: options.exclude_private,
            ignore_set,
        })
    }

    pub(super) fn allow_entry(&self, root: &Path, entry: &walkdir::DirEntry) -> bool {
        if entry.depth() == 0 {
            return true;
        }
        let Some(name) = entry.file_name().to_str() else {
            return true;
        };
        if name.starts_with('.') || name == "node_modules" {
            return false;
        }
        let lower = name.to_ascii_lowercase();
        if self.exclude_generated && GENERATED_DIRS.contains(&lower.as_str()) {
            return false;
        }
        if self.exclude_private && is_private_component(&lower) {
            return false;
        }
        if let Some(ignore_set) = &self.ignore_set {
            if let Ok(rel) = entry.path().strip_prefix(root) {
                if ignore_set.is_match(rel) || ignore_set.is_match(name) {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn is_private_content(&self, content: &str) -> bool {
        if !self.exclude_private {
            return false;
        }
        let (frontmatter, body) = split_frontmatter(content.trim_start_matches('\u{feff}'));
        if !frontmatter.is_empty() && has_private_frontmatter(frontmatter) {
            return true;
        }
        let lower = content.to_ascii_lowercase();
        if lower.contains("<!-- noindex -->")
            || lower.contains("<!-- private -->")
            || lower.contains("<!-- do not index -->")
            || lower.contains("<!-- do-not-index -->")
        {
            return true;
        }
        for line in body.lines().take(24) {
            let trimmed = line.trim_start().to_ascii_lowercase();
            if trimmed.starts_with("#noindex")
                || trimmed.starts_with("#private")
                || trimmed.starts_with("#privado")
            {
                return true;
            }
        }
        false
    }
}

fn build_ignore_set(root: &Path) -> Result<Option<GlobSet>> {
    let mut builder = GlobSetBuilder::new();
    let mut added = 0usize;
    for filename in [".mementoignore", ".obsidianignore"] {
        let path = root.join(filename);
        if !path.is_file() {
            continue;
        }
        let text = fs::read_to_string(&path)?;
        for line in text.lines() {
            let rule = line.trim();
            if rule.is_empty() || rule.starts_with(['#', '!']) {
                continue;
            }
            let pattern = rule.trim_matches('/');
            if let Ok(glob) = Glob::new(pattern) {
                builder.add(glob);
                added += 1;
            }
            if !pattern.contains('/') {
                if let Ok(glob) = Glob::new(&format!("**/{pattern}")) {
                    builder.add(glob);
                    added += 1;
                }
            }
        }
    }
    if added == 0 {
        return Ok(None);
    }
    Ok(Some(builder.build()?))
}

fn is_private_component(lower: &str) -> bool {
    let stem = lower.strip_suffix(".md").unwrap_or(lower);
    if PRIVATE_NAMES.contains(&lower) || PRIVATE_NAMES.contains(&stem) {
        return true;
    }
    stem.split(['-', '_', '.', ' ']).any(|part| {
        matches!(
            part,
            "private" | "privado" | "noindex" | "secrets" | "credentials" | "confidential"
        )
    })
}

fn has_private_frontmatter(frontmatter: &str) -> bool {
    let mut in_tags = false;
    for line in frontmatter.lines() {
        let trimmed = line.trim().to_ascii_lowercase();
        if let Some((key, val)) = trimmed.split_once(':') {
            let key = key.trim();
            let val = val.trim().trim_matches(['"', '\'']);
            in_tags = key == "tags";
            match key {
                "private" | "noindex" | "do_not_index" | "confidential" | "exclude_from_search" => {
                    if matches!(val, "true" | "yes" | "on" | "1") {
                        return true;
                    }
                }
                "index" | "searchable" | "include_in_index" => {
                    if matches!(val, "false" | "no" | "off" | "0") {
                        return true;
                    }
                }
                "visibility" | "privacy" | "access" => {
                    if matches!(val, "private" | "restricted" | "personal" | "confidential") {
                        return true;
                    }
                }
                "tags"
                    if val
                        .split(|ch: char| !ch.is_alphanumeric() && !matches!(ch, '_' | '-'))
                        .any(|t| {
                            matches!(
                                t,
                                "noindex" | "private" | "confidential" | "privado" | "restricted"
                            )
                        }) =>
                {
                    return true;
                }
                _ => {}
            }
        } else if in_tags && trimmed.starts_with("- ") {
            let val = trimmed[2..].trim().trim_start_matches('#');
            if matches!(
                val,
                "noindex" | "private" | "confidential" | "privado" | "restricted"
            ) {
                return true;
            }
        } else {
            in_tags = false;
        }
    }
    false
}

pub(super) struct ParsedNoteOwned {
    pub path: String,
    pub title: String,
    pub dir: String,
    pub subdir: String,
    pub tags_json: String,
    pub tags_text: String,
    pub links_json: String,
    pub links_count: usize,
    pub body: String,
    pub excerpt: String,
    pub mtime: i64,
    pub doc_date: Option<i64>,
    pub stamp: String,
    pub size: u64,
}

pub(super) fn parse_owned(
    path: String,
    content: &str,
    mtime: i64,
    stamp: String,
    size: u64,
) -> Result<ParsedNoteOwned> {
    let parsed = parse(&path, content);
    let tags_json = serde_json::to_string(&parsed.tags)?;
    let tags_text = parsed.tags.join(" ");
    let links_json = serde_json::to_string(&parsed.links)?;
    let links_count = parsed.links.len();
    let doc_date = parsed.doc_date;
    Ok(ParsedNoteOwned {
        title: parsed.title,
        dir: parsed.dir.to_owned(),
        subdir: parsed.subdir.to_owned(),
        tags_json,
        tags_text,
        links_json,
        links_count,
        body: parsed.body.to_owned(),
        excerpt: parsed.excerpt,
        path,
        mtime,
        doc_date,
        stamp,
        size,
    })
}

pub(super) struct ParsedNote<'a> {
    pub title: String,
    pub dir: &'a str,
    pub subdir: &'a str,
    pub tags: Vec<String>,
    pub links: Vec<String>,
    pub body: &'a str,
    pub excerpt: String,
    pub doc_date: Option<i64>,
}

pub(super) fn parse<'a>(path: &'a str, content: &'a str) -> ParsedNote<'a> {
    let content = content.trim_start_matches('\u{feff}');
    let (frontmatter, body) = split_frontmatter(content);
    let mut tags = BTreeSet::new();
    let mut fm_title: Option<&str> = None;
    let mut in_tags = false;
    for line in frontmatter.lines() {
        let trimmed = line.trim();
        if !line.starts_with([' ', '\t']) {
            if let Some(raw_title) = trimmed
                .strip_prefix("title:")
                .or_else(|| trimmed.strip_prefix("Title:"))
            {
                let t = raw_title.trim().trim_matches(['"', '\'']).trim();
                if !t.is_empty() && fm_title.is_none() {
                    fm_title = Some(t);
                }
            }
        }
        let value = if let Some(value) = trimmed.strip_prefix("tags:") {
            in_tags = true;
            value
        } else if in_tags && trimmed.starts_with("- ") {
            &trimmed[2..]
        } else {
            in_tags = false;
            continue;
        };
        tags.extend(
            value
                .split(|ch: char| !ch.is_alphanumeric() && !matches!(ch, '_' | '-'))
                .filter(|part| !part.is_empty())
                .map(str::to_owned),
        );
    }
    let doc_date = if frontmatter.is_empty() {
        None
    } else {
        crate::freshness::extract_frontmatter_date_unix_from_yaml_at(
            frontmatter,
            crate::freshness::now_unix_secs(),
        )
    };
    let links: BTreeSet<_> = extract_wikilinks(path, body)
        .into_iter()
        .map(|link| link.target)
        .filter(|target| !target.is_empty())
        .collect();
    let title = body.lines().find_map(|line| {
        line.strip_prefix('#')
            .filter(|heading| heading.starts_with([' ', '\t']))
            .map(str::trim)
            .filter(|title| !title.is_empty())
    });
    let title = title.or(fm_title).unwrap_or_else(|| {
        Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(path)
    });
    let dir = path.split('/').next().unwrap_or(path);
    let subdir = path
        .match_indices('/')
        .nth(1)
        .map_or(path, |(second, _)| &path[..second]);
    ParsedNote {
        title: title.to_owned(),
        dir,
        subdir,
        tags: tags.into_iter().collect(),
        links: links.into_iter().collect(),
        body,
        excerpt: body
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(500)
            .collect(),
        doc_date,
    }
}

fn split_frontmatter(content: &str) -> (&str, &str) {
    let mut lines = content.split_inclusive('\n');
    if let Some(first) = lines.next().filter(|line| line.trim_end() == "---") {
        let mut offset = first.len();
        for line in lines {
            if line.trim_end() == "---" {
                return (
                    &content[first.len()..offset],
                    &content[offset + line.len()..],
                );
            }
            offset += line.len();
        }
    }
    ("", content)
}

pub(super) fn relative(root: &Path, file: &Path) -> Result<String> {
    file.strip_prefix(root)?
        .components()
        .map(|part| part.as_os_str().to_str().context("note path is not UTF-8"))
        .collect::<Result<Vec<_>>>()
        .map(|parts| parts.join("/"))
}

pub(super) fn mtime(meta: &Metadata) -> Result<i64> {
    Ok(match meta.modified()?.duration_since(UNIX_EPOCH) {
        Ok(duration) => i64::try_from(duration.as_secs())?,
        Err(error) => -i64::try_from(error.duration().as_secs())?,
    })
}

pub(super) fn fingerprint(meta: &Metadata) -> Result<String> {
    let modified = meta.modified()?;
    let size = meta.len();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(format!(
            "v2:{modified:?}:{size}:{}:{}:{}",
            meta.ino(),
            meta.ctime(),
            meta.ctime_nsec()
        ))
    }
    #[cfg(not(unix))]
    Ok(format!("v2:{modified:?}:{size}"))
}

/// Extract the persisted byte length from either a vault/text `v2:SystemTime { ... }:<size>:...`
/// fingerprint or a code-memory `<mtime_ns>:<size>` fingerprint.
pub(crate) fn fingerprint_size_bytes(stamp: &str) -> u64 {
    if let Some(after_brace) = stamp.split_once("}:").map(|(_, rest)| rest) {
        let size_token = after_brace.split(':').next().unwrap_or("");
        return size_token.parse::<u64>().unwrap_or(0);
    }
    stamp
        .rsplit_once(':')
        .and_then(|(_, size_str)| size_str.parse::<u64>().ok())
        .unwrap_or(0)
}

pub(super) fn link_candidates(target: &str, out: &mut HashSet<String>) {
    let target = target.trim();
    let filename = target.rsplit('/').next().unwrap_or(target);
    for name in [target, filename] {
        if !name.is_empty() {
            out.insert(name.to_owned());
            if name.to_ascii_lowercase().ends_with(".md") {
                out.insert(name[..name.len() - 3].to_owned());
            } else {
                out.insert(format!("{name}.md"));
            }
        }
    }
}
