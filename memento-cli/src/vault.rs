use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use chrono::{Days, Local, NaiveDate, TimeZone};
use clap::Args as ClapArgs;
use libmemento::vault_search::{Filters, Note, RefreshOptions, Sort, SortField, VaultIndex};
use percent_encoding::{utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use serde::Serialize;
use serde_json::{json, Value};

use crate::{client, config};

#[derive(ClapArgs)]
#[command(
    after_help = "Commands: search, count, stats, facets, orphans, top, recent [N], links-to TARGET,\n          links-from PATH, path PATH, agent NAME, index, help.\nWithout a command, positional words form a search query. Use an empty string to browse.\nPass --semantic (or --hybrid) to fuse Memento's learned eigenvectors with full-text search."
)]
pub struct Args {
    #[arg(value_name = "COMMAND_OR_QUERY", num_args = 0..)]
    words: Vec<String>,
    /// Local index directory (default: [vault].index_db or vault.tantivy under MEMENTO_DATA_DIR)
    #[arg(long)]
    db: Option<PathBuf>,
    /// Markdown root for index (default: [vault].root in daemon.toml)
    #[arg(long)]
    root: Option<String>,
    /// Direct vault directory to search without a prebuilt index
    #[arg(long)]
    vault: Option<PathBuf>,
    /// Direct vault directory to search (alias for --vault)
    #[arg(long)]
    path: Option<PathBuf>,
    /// Explicit query string (optional alternative to positional words)
    #[arg(long)]
    query: Option<String>,
    /// Search mode: hybrid (default), lexical, or strict
    #[arg(long)]
    mode: Option<String>,
    /// Apply smart vault ignore, generated-dir, and privacy rules during `index`
    #[arg(long)]
    smart: bool,
    /// Fuse Memento eigenvector semantic expansion with FTS5/BM25F ranking
    #[arg(long, visible_alias = "hybrid", short = 's')]
    semantic: bool,
    /// Page size, 0–1000
    #[arg(long, value_parser = clap::value_parser!(u32).range(0..=1000))]
    limit: Option<u32>,
    #[arg(long, default_value_t = 0)]
    offset: usize,
    /// All results in human, quiet, JSONL or TSV list output
    #[arg(long)]
    all: bool,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    jsonl: bool,
    #[arg(long, short)]
    quiet: bool,
    #[arg(long)]
    tsv: bool,
    #[arg(long)]
    count: bool,
    /// Comma-separated projection for JSON and JSONL
    #[arg(long)]
    fields: Option<String>,
    /// mtime, links_count or size, followed by :asc or :desc
    #[arg(long)]
    sort: Option<String>,
    #[arg(long)]
    dir: Option<String>,
    #[arg(long)]
    subdir: Option<String>,
    #[arg(long)]
    tag: Option<String>,
    #[arg(long)]
    ext: Option<String>,
    /// Inclusive local date, YYYY-MM-DD
    #[arg(long)]
    after: Option<String>,
    /// Inclusive local date, YYYY-MM-DD
    #[arg(long)]
    before: Option<String>,
    #[arg(long, conflicts_with = "no_links")]
    has_links: bool,
    #[arg(long)]
    no_links: bool,
    #[arg(long, allow_hyphen_values = true)]
    min_links: Option<i64>,
    #[arg(long, allow_hyphen_values = true)]
    max_links: Option<i64>,
    #[arg(long)]
    compact: bool,
    #[arg(long)]
    no_color: bool,
}

const FIELDS: &[&str] = &[
    "path",
    "title",
    "dir",
    "subdir",
    "tags",
    "mtime",
    "snippet",
    "links_count",
    "size",
    "score",
];
const URL_QUERY: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~');
const URL_PATH: &AsciiSet = &URL_QUERY.remove(b'/');

fn resolve_database_path(explicit: Option<&PathBuf>, _is_index: bool) -> PathBuf {
    if let Some(db) = explicit {
        return db.clone();
    }
    if let Ok(Some(cfg)) = config::load_daemon_config() {
        if let Some(index_db) = cfg.vault.and_then(|v| v.index_db) {
            return config::expand_user_path(&index_db);
        }
    }
    config::data_dir().join("vault.tantivy")
}

fn date_boundary(raw: &str, next_day: bool) -> Result<i64> {
    let mut date = NaiveDate::parse_from_str(raw, "%Y-%m-%d")
        .with_context(|| format!("invalid date {raw:?}; expected YYYY-MM-DD"))?;
    if next_day {
        date = date
            .checked_add_days(Days::new(1))
            .context("date out of range")?;
    }
    (0..24)
        .find_map(|hour| {
            let midnight = date.and_hms_opt(hour, 0, 0)?;
            Local
                .from_local_datetime(&midnight)
                .earliest()
                .map(|dt| dt.timestamp())
        })
        .with_context(|| format!("no local time for {date}"))
}

fn parse_sort(raw: &str) -> Result<Sort> {
    let (field, direction) = raw.split_once(':').context("expected --sort FIELD:DIR")?;
    let field = match field.trim() {
        "mtime" => SortField::Mtime,
        "links_count" => SortField::LinksCount,
        "size" => SortField::Size,
        _ => bail!("unknown sort field {field:?}"),
    };
    let descending = match direction.trim().to_ascii_lowercase().as_str() {
        "asc" => false,
        "desc" => true,
        _ => bail!("expected sort direction asc or desc"),
    };
    Ok(Sort(field, descending))
}

fn clean_snippet(raw: &str) -> String {
    let text = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut inside = false;
    let mut excerpt = String::new();
    for ch in text.chars().take(340) {
        if ch == '\u{f}' {
            inside = true;
        } else if ch == '\u{e}' {
            inside = false;
        }
        excerpt.push(ch);
    }
    if inside {
        excerpt.push('\u{e}');
    }
    if text.chars().count() > 340 {
        excerpt.push('…');
    }
    excerpt
}

fn marked(text: &str) -> String {
    text.replace(['\u{f}', '\u{e}'], "**")
}

fn hl_terminal(text: &str) -> String {
    let out = text
        .replace('\u{f}', "\x1b[1;33m")
        .replace('\u{e}', "\x1b[0m\x1b[37m");
    format!("\x1b[37m{out}\x1b[0m")
}

fn color_path(path: &str) -> String {
    let (dir, rest) = match path.split_once('/') {
        Some((d, r)) => (d, format!("/{r}")),
        None => (path, String::new()),
    };
    let dir_color = match dir {
        "agents" => "\x1b[1;35m",
        "projects" => "\x1b[1;34m",
        "insights" => "\x1b[1;32m",
        "council" => "\x1b[1;33m",
        "journal" | "daily-notes" => "\x1b[1;36m",
        _ => "\x1b[1;96m",
    };
    format!("{dir_color}{dir}\x1b[0m\x1b[1;96m{rest}\x1b[0m")
}

fn date_label(timestamp: i64, format: &str) -> Option<String> {
    (timestamp > 0)
        .then(|| Local.timestamp_opt(timestamp, 0).single())?
        .map(|dt| dt.format(format).to_string())
}

fn hit(note: &Note, vault: &str, fields: &BTreeSet<&str>, formatted: bool, ranked: bool) -> Value {
    let raw = clean_snippet(if formatted {
        note.body_match.as_deref().unwrap_or(&note.excerpt)
    } else {
        &note.excerpt
    });
    let snippet = marked(&raw);
    let score = if ranked {
        Some(note.score.unwrap_or(1.0))
    } else {
        None
    };
    let relevance = match score {
        Some(score) if score >= 0.99 => "exact",
        Some(score) if score >= 0.70 => "high",
        Some(score) if score >= 0.40 => "medium",
        Some(_) => "low",
        None => "?",
    };
    let mut highlights = serde_json::Map::new();
    if formatted {
        if let Some(title) = &note.title_match {
            highlights.insert("title".into(), json!(marked(title)));
        }
        if raw.contains('\u{f}') {
            highlights.insert("body".into(), json!(snippet));
        }
    }
    let matched_fields: Vec<&str> = ["title", "body"]
        .into_iter()
        .filter(|field| highlights.contains_key(*field))
        .collect();
    let mut out = json!({
        "path": note.path, "title": note.title, "dir": note.dir, "subdir": note.subdir,
        "tags": note.tags, "snippet": snippet, "excerpt": raw.replace(['\u{f}', '\u{e}'], ""),
        "links_count": note.links.len(), "mtime": note.mtime,
        "mtime_iso": date_label(note.mtime, "%Y-%m-%d"), "size": note.size, "score": score,
        "relevance": relevance, "match_count": note.match_count,
        "obsidian_url": format!("obsidian://open?vault={}&file={}",
            utf8_percent_encode(vault, URL_QUERY), utf8_percent_encode(&note.path, URL_PATH)),
    });
    let object = out.as_object_mut().expect("hit is an object");
    if !matched_fields.is_empty() {
        object.insert("matched_fields".into(), json!(matched_fields));
        object.insert("highlights".into(), json!(highlights));
    }
    object.retain(|key, value| {
        !value.is_null()
            && (fields.is_empty()
                || fields.contains(key.as_str())
                || (key == "mtime_iso" && fields.contains("mtime")))
    });
    out
}

type Distribution = BTreeMap<&'static str, BTreeMap<String, usize>>;

fn facets(notes: &[Note], include_links: bool) -> Distribution {
    let mut distribution = BTreeMap::from([("dir", BTreeMap::new()), ("tags", BTreeMap::new())]);
    if include_links {
        distribution.insert("has_links", BTreeMap::new());
    }
    for note in notes {
        *distribution
            .get_mut("dir")
            .unwrap()
            .entry(note.dir.clone())
            .or_default() += 1;
        for tag in &note.tags {
            *distribution
                .get_mut("tags")
                .unwrap()
                .entry(tag.clone())
                .or_default() += 1;
        }
        if include_links {
            *distribution
                .get_mut("has_links")
                .unwrap()
                .entry((!note.links.is_empty()).to_string())
                .or_default() += 1;
        }
    }
    distribution
}

fn show_distribution(out: &mut impl Write, distribution: Distribution) -> Result<()> {
    for (field, counts) in distribution {
        writeln!(out, "\n{field}:")?;
        let mut items: Vec<_> = counts.into_iter().collect();
        items.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        for (key, count) in items.into_iter().take(20) {
            writeln!(out, "  {key:<30} {count:>7}")?;
        }
    }
    Ok(())
}

fn emit(out: &mut impl Write, value: impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *out, &value)?;
    writeln!(out)?;
    Ok(())
}

async fn fetch_eigenvector_expansion(query: &str) -> Vec<(String, f64)> {
    let body = json!({ "query": query, "limit": 16 }).to_string();
    let Ok(Ok(resp)) =
        tokio::time::timeout(Duration::from_millis(120), client::post("/expand", &body)).await
    else {
        return Vec::new();
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&resp) else {
        return Vec::new();
    };
    parsed["terms"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|item| Some((item["term"].as_str()?.to_owned(), item["weight"].as_f64()?)))
        .collect()
}

pub async fn run(args: Args) -> Result<()> {
    let result = run_inner(args).await;
    if result.as_ref().err().is_some_and(|error| {
        error.chain().any(|cause| {
            cause
                .downcast_ref::<io::Error>()
                .is_some_and(|error| error.kind() == io::ErrorKind::BrokenPipe)
        }) || error
            .downcast_ref::<serde_json::Error>()
            .is_some_and(|error| error.io_error_kind() == Some(io::ErrorKind::BrokenPipe))
    }) {
        return Ok(());
    }
    result
}

async fn run_inner(args: Args) -> Result<()> {
    // Direct per-vault search contract (`memento search --vault <DIR> --query <Q> --json`).
    // Emits the unified `/v1/vault/search` JSON DTO envelope when `--json` is set.
    if let Some(target_vault) = args.vault.as_deref().or(args.path.as_deref()) {
        let started = Instant::now();
        let query = args
            .query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| args.words.join(" ").trim().to_owned());
        let limit = args.limit.unwrap_or(10) as usize;
        let hits = libmemento::vault_graph::search_vault_root(target_vault, &query, limit)?;
        let mut out = io::BufWriter::new(io::stdout().lock());
        if args.json {
            let matches = hits.len();
            let confidence_tier = match hits.first().map(|h| h.score) {
                None => "none",
                Some(s) if s >= 0.72 => "high",
                Some(s) if s >= 0.45 => "medium",
                Some(_) => "low",
            };
            let dto_hits: Vec<Value> = hits
                .into_iter()
                .map(|h| {
                    json!({
                        "path": h.relative_path,
                        "relativePath": h.relative_path,
                        "node_id": h.node_id,
                        "title": h.title,
                        "snippet": h.snippet,
                        "score": h.score,
                        "trust_level": "user_vault",
                    })
                })
                .collect();
            let envelope = json!({
                "api_version": 1,
                "mode": args.mode.as_deref().unwrap_or("lexical"),
                "query": query,
                "total": matches,
                "matches": matches,
                "offset": 0,
                "limit": limit,
                "confidence_tier": confidence_tier,
                "trust_level": "user_vault",
                "hits": dto_hits,
                "took_ms": started.elapsed().as_secs_f64() * 1000.0,
            });
            emit(&mut out, envelope)?;
        } else {
            for hit in &hits {
                if hit.snippet.is_empty() {
                    writeln!(out, "• `{}`", hit.relative_path)?;
                } else {
                    writeln!(out, "• `{}` — {}", hit.relative_path, hit.snippet)?;
                }
            }
        }
        return Ok(out.flush()?);
    }

    let (kind, words) = match args.words.split_first() {
        Some((kind, words))
            if matches!(
                kind.as_str(),
                "search"
                    | "count"
                    | "stats"
                    | "facets"
                    | "orphans"
                    | "top"
                    | "recent"
                    | "links-to"
                    | "links-from"
                    | "path"
                    | "agent"
                    | "index"
                    | "help"
            ) =>
        {
            (kind.as_str(), words)
        }
        Some(_) => ("search", args.words.as_slice()),
        None => ("help", &[][..]),
    };
    if kind == "help" {
        use clap::CommandFactory;
        let mut cli = crate::Cli::command();
        cli.build();
        cli.find_subcommand_mut("search")
            .unwrap()
            .print_long_help()?;
        return Ok(());
    }
    // Unified `/v1/vault/search` path when querying via `--json` without local-only filter flags
    // and the daemon is reachable, ensuring `memento search --json`, `memento query --json`,
    // and `POST /v1/vault/search` return the exact same DTO and hits.
    if kind == "search"
        && args.json
        && args.db.is_none()
        && args.fields.is_none()
        && args.sort.is_none()
        && args.after.is_none()
        && args.before.is_none()
        && !args.has_links
        && !args.no_links
        && args.min_links.is_none()
        && args.max_links.is_none()
        && args.ext.is_none()
        && !args.count
        && client::endpoint_exists()
    {
        let q = args
            .query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| words.join(" ").trim().to_owned());
        let mode = args.mode.as_deref().unwrap_or("hybrid");
        let body = json!({
            "query": q,
            "mode": mode,
            "limit": args.limit.unwrap_or(15) as usize,
            "offset": args.offset,
            "dir": args.dir,
            "subdir": args.subdir,
            "tag": args.tag,
        });
        if let Ok(raw) = client::post("/v1/vault/search", &body.to_string()).await {
            let mut out = io::BufWriter::new(io::stdout().lock());
            writeln!(out, "{raw}")?;
            return Ok(out.flush()?);
        }
    }
    let database = resolve_database_path(args.db.as_ref(), kind == "index");
    let stdout = io::stdout();
    let color = stdout.is_terminal()
        && !args.no_color
        && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty());
    let mut out = io::BufWriter::new(stdout.lock());
    if kind == "index" {
        let root = match args.root.as_deref() {
            Some(root) => config::expand_user_path(root),
            None => {
                let cfg = config::load_daemon_config()?
                    .and_then(|cfg| cfg.vault)
                    .context("provide --root or configure [vault].root with 'memento init'")?;
                config::expand_user_path(&cfg.root)
            }
        };
        let options = if args.smart {
            RefreshOptions::smart_vault()
        } else {
            RefreshOptions::default()
        };
        let started = Instant::now();
        let stats = VaultIndex::refresh_with_options(&database, &root, &options)?;
        if args.json {
            emit(&mut out, stats)?;
        } else {
            writeln!(
                out,
                "Vault indexed in {:.2}s: {} added, {} updated, {} deleted, {} unchanged",
                started.elapsed().as_secs_f64(),
                stats.added,
                stats.updated,
                stats.deleted,
                stats.unchanged
            )?;
        }
        return Ok(out.flush()?);
    }

    let start = Instant::now();
    let fields: BTreeSet<_> = args
        .fields
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|field| !field.is_empty())
        .collect();
    if let Some(bad) = fields.iter().find(|field| !FIELDS.contains(field)) {
        bail!("unknown --fields value {bad:?}");
    }
    let sort = args.sort.as_deref().map(parse_sort).transpose()?;
    let mut filters = Filters {
        dir: args.dir.as_deref().filter(|dir| !dir.contains('/')),
        subdir: args.subdir.as_deref(),
        tag: args.tag.as_deref(),
        ext: args.ext.as_deref(),
        since: args
            .after
            .as_deref()
            .map(|raw| date_boundary(raw, false))
            .transpose()?,
        until: args
            .before
            .as_deref()
            .map(|raw| date_boundary(raw, true))
            .transpose()?,
        has_links: if args.has_links {
            Some(true)
        } else if args.no_links {
            Some(false)
        } else {
            None
        },
        min_links: args.min_links,
        max_links: args.max_links,
    };
    let mut impossible = false;
    if let Some(subdir) = args.dir.as_deref().filter(|dir| dir.contains('/')) {
        impossible = filters
            .subdir
            .is_some_and(|value| !value.eq_ignore_ascii_case(subdir));
        filters.subdir = Some(subdir);
    }
    let index = VaultIndex::open_up_to_date(&database)?;
    let _snapshot = index.snapshot()?;
    let root = index.root()?;
    let vault = root
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    let target = || {
        words
            .first()
            .map(String::as_str)
            .with_context(|| format!("missing argument for {kind}"))
    };
    if matches!(kind, "path" | "links-from") {
        let path = target()?;
        let note = index
            .get(path)?
            .ok_or_else(|| anyhow!("note not found: {path}"))?;
        if args.json {
            let obj = if kind == "links-from" {
                json!({"kind": kind, "path": path, "links": note.links})
            } else {
                let mut value = hit(&note, vault, &BTreeSet::new(), false, false);
                value["kind"] = json!(kind);
                value["links"] = json!(note.links);
                value
            };
            emit(&mut out, obj)?;
        } else if kind == "links-from" {
            for link in &note.links {
                writeln!(out, "{link}")?;
            }
        } else {
            writeln!(
                out,
                "{}\n  title: {}\n  dir: {}  subdir: {}\n  tags: {}\n  links_count: {}\n  mtime: {}\n\nLinks:",
                note.path,
                note.title,
                note.dir,
                note.subdir,
                note.tags.join(", "),
                note.links.len(),
                date_label(note.mtime, "%Y-%m-%d %H:%M:%S").unwrap_or_default()
            )?;
            for link in &note.links {
                writeln!(out, "  - {link}")?;
            }
        }
        return Ok(out.flush()?);
    }

    let query = match kind {
        "search" | "count" if words.is_empty() => {
            bail!("missing query; use an empty string to browse")
        }
        "search" | "count" => words.join(" ").trim().to_owned(),
        _ => String::new(),
    };
    let agent = if kind == "agent" {
        Some(
            target()?
                .trim()
                .trim_matches('/')
                .rsplit('/')
                .next()
                .unwrap_or(""),
        )
    } else {
        None
    };
    let agent_dir = agent.map(|name| format!("agents/{name}"));
    if let Some(subdir) = agent_dir.as_deref() {
        impossible |= filters
            .subdir
            .is_some_and(|value| !value.eq_ignore_ascii_case(subdir));
        filters.subdir = Some(subdir);
    }
    if kind == "orphans" {
        impossible |= filters.has_links == Some(true);
        filters.has_links = Some(false);
    }
    let backlink = if kind == "links-to" {
        Some(target()?)
    } else {
        None
    };
    let sort = sort.or(match kind {
        "top" => Some(Sort(SortField::LinksCount, true)),
        "agent" | "recent" | "orphans" | "links-to" => Some(Sort(SortField::Mtime, true)),
        _ => None,
    });
    let mut limit = args.limit.unwrap_or(15) as usize;
    if kind == "recent" && args.limit.is_none() {
        if let Some(n) = words
            .first()
            .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        {
            limit = n.parse()?;
            if limit > 1000 {
                bail!("maximum limit is 1000");
            }
        }
    }

    if kind == "stats" || kind == "facets" {
        let (total_docs, mut distribution) = if kind == "stats" {
            let paged =
                index.search_paged("", &Filters::default(), None, None, 0, Some(0), true)?;
            let dist = BTreeMap::from([
                ("dir", paged.dir_counts.unwrap_or_default()),
                ("tags", paged.tag_counts.unwrap_or_default()),
            ]);
            (paged.total, dist)
        } else if impossible {
            (
                0,
                BTreeMap::from([
                    ("dir", BTreeMap::new()),
                    ("tags", BTreeMap::new()),
                    ("has_links", BTreeMap::new()),
                ]),
            )
        } else {
            let paged = index.search_paged(&query, &filters, None, backlink, 0, Some(0), true)?;
            let mut has_links_dist = BTreeMap::new();
            let with_links = if filters.has_links == Some(false) {
                0
            } else {
                let with_f = Filters {
                    has_links: Some(true),
                    ..filters
                };
                index.count(&query, &with_f, backlink)?
            };
            let without_links = paged.total.saturating_sub(with_links);
            if with_links > 0 {
                has_links_dist.insert("true".to_owned(), with_links);
            }
            if without_links > 0 {
                has_links_dist.insert("false".to_owned(), without_links);
            }
            let dist = BTreeMap::from([
                ("dir", paged.dir_counts.unwrap_or_default()),
                ("tags", paged.tag_counts.unwrap_or_default()),
                ("has_links", has_links_dist),
            ]);
            (paged.total, dist)
        };
        let elapsed = start.elapsed().as_millis();
        if args.json && kind == "stats" {
            emit(
                &mut out,
                json!({"kind": kind, "total_docs": total_docs, "index": "vault", "dir": distribution.remove("dir").unwrap_or_default()}),
            )?;
        } else if args.json {
            emit(
                &mut out,
                json!({"kind": kind, "facets": distribution, "took_ms": elapsed}),
            )?;
        } else {
            if kind == "stats" {
                writeln!(
                    out,
                    "Memento Search Index (Tantivy) | {total_docs} documents"
                )?;
            }
            show_distribution(&mut out, distribution)?;
        }
        return Ok(out.flush()?);
    }

    if args.count || kind == "count" {
        let total = if impossible {
            0
        } else {
            index.count(&query, &filters, backlink)?
        };
        if matches!(kind, "search" | "count") && (args.json || args.all) {
            emit(&mut out, json!({"query": query, "total": total}))?;
        } else if args.json {
            let mut obj = json!({"kind": kind, "total": total});
            if let Some(target) = backlink {
                obj["target"] = json!(target);
            }
            if let Some(agent) = agent {
                obj["agent"] = json!(agent);
            }
            emit(&mut out, obj)?;
        } else {
            writeln!(out, "{total}")?;
        }
        return Ok(out.flush()?);
    }

    let all = args.all && !args.json && kind != "links-to";
    let offset = if all { 0 } else { args.offset };
    let page_limit = if all { None } else { Some(limit) };
    let need_search_facets = args.json && kind == "search" && !args.semantic;

    let (total, mut page_notes, search_facets) = if impossible {
        (0usize, Vec::new(), None)
    } else if args.semantic && kind == "search" && !query.is_empty() {
        let semantic_terms = fetch_eigenvector_expansion(&query).await;
        let fetch_n = (offset + limit).clamp(1, 64);
        let mut hits = index.search_hybrid_question(&query, &semantic_terms, fetch_n)?;
        let total = hits.len();
        let page: Vec<Note> = hits.drain(offset.min(total)..).take(limit).collect();
        (total, page, None)
    } else {
        let paged = index.search_paged(
            &query,
            &filters,
            sort,
            backlink,
            offset,
            page_limit,
            need_search_facets,
        )?;
        let f = match (paged.dir_counts, paged.tag_counts) {
            (Some(dirs), Some(tags)) => Some(BTreeMap::from([("dir", dirs), ("tags", tags)])),
            _ => None,
        };
        (paged.total, paged.notes, f)
    };

    let elapsed = start.elapsed().as_millis();
    if args.json || args.jsonl || !(args.tsv || args.quiet || args.compact) {
        index.excerpts(&mut page_notes)?;
    }

    if args.json {
        let hits: Vec<_> = page_notes
            .iter()
            .map(|note| hit(note, vault, &fields, true, true))
            .collect();
        let mut envelope = json!({
            "api_version": 1,
            "mode": args.mode.as_deref().unwrap_or(if args.semantic { "hybrid" } else { "lexical" }),
            "kind": kind,
            "total": total,
            "matches": hits.len(),
            "offset": offset,
            "limit": limit,
            "confidence_tier": if hits.is_empty() { "none" } else { "medium" },
            "trust_level": "user_vault",
            "took_ms": elapsed,
            "hits": hits
        });
        if let Some(target) = backlink {
            envelope["target"] = json!(target);
        } else if let Some(agent) = agent {
            envelope["agent"] = json!(agent);
        } else {
            envelope["query"] = json!(query);
        }
        if kind == "search" {
            let facet_map = search_facets.unwrap_or_else(|| facets(&page_notes, false));
            envelope["facets"] = json!(facet_map);
        }
        emit(&mut out, envelope)?;
    } else if args.jsonl {
        for note in &page_notes {
            emit(&mut out, hit(note, vault, &fields, false, true))?;
        }
    } else if args.quiet && (all || !args.tsv) {
        if let Some(agent) = agent.filter(|_| !all) {
            writeln!(out, "\nAgent '{agent}' — {total} files")?;
        }
        for note in &page_notes {
            writeln!(out, "{}", note.path)?;
        }
    } else if args.tsv {
        for note in &page_notes {
            writeln!(
                out,
                "{}\t{}\t{}",
                note.path,
                note.title,
                date_label(note.mtime, "%Y-%m-%d").unwrap_or_default()
            )?;
        }
    } else {
        if color {
            writeln!(
                out,
                "\x1b[90m{kind}: {} / {total} ({elapsed}ms)\x1b[0m",
                page_notes.len()
            )?;
        } else {
            writeln!(out, "{kind}: {} / {total}", page_notes.len())?;
        }
        for note in &page_notes {
            let date = date_label(note.mtime, "%Y-%m-%d").unwrap_or_default();
            match kind {
                "links-to" => writeln!(out, "{}", note.path)?,
                "top" => writeln!(out, "{:>5}  {}", note.links.len(), note.path)?,
                "search" if !args.compact => {
                    let raw_snippet =
                        clean_snippet(note.body_match.as_deref().unwrap_or(&note.excerpt));
                    if color {
                        let path_fmt = color_path(&note.path);
                        let snip_fmt = hl_terminal(&raw_snippet);
                        let meta = if note.tags.is_empty() {
                            format!("{date} · {} links", note.links.len())
                        } else {
                            format!(
                                "{date} · {} links · #{}",
                                note.links.len(),
                                note.tags.join(" #")
                            )
                        };
                        writeln!(
                            out,
                            "\n{path_fmt} \x1b[90m— {}\x1b[0m\n  \x1b[90m{meta}\x1b[0m\n  {snip_fmt}",
                            note.title
                        )?;
                    } else {
                        writeln!(
                            out,
                            "{} — {}\n  {date}  {}",
                            note.title,
                            note.path,
                            marked(&raw_snippet)
                        )?;
                    }
                }
                _ => writeln!(out, "{date}  {}", note.path)?,
            }
        }
    }
    Ok(out.flush()?)
}
