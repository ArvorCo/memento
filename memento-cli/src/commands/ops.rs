//! CLI handlers for Universal Operational Memory & Structural Code Memory.

use anyhow::{bail, Result};
use clap::{Args, Subcommand};
use serde_json::{json, Value};

use crate::client;

#[derive(Debug, Args)]
pub struct PreflightArgs {
    /// Task or objective you are about to work on
    pub task: String,
    /// Optional repository name to prioritize (e.g. memento, aginus)
    #[arg(long)]
    pub repo: Option<String>,
    /// Strict token budget for the packed context block (80-8000)
    #[arg(long, default_value_t = 1500)]
    pub budget: usize,
    /// Output format: markdown (default compact), json (structured lists), or both
    #[arg(long)]
    pub format: Option<String>,
    /// Exclude structural code symbols from preflight
    #[arg(long, default_value_t = false)]
    pub no_code: bool,
    /// Exclude vault notes from preflight
    #[arg(long, default_value_t = false)]
    pub no_vault: bool,
    /// Exclude subagent sessions from recent sessions
    #[arg(long, visible_alias = "exclude-subagents", default_value_t = false)]
    pub top_level_only: bool,
    /// Exclude a specific session ID (e.g. current session) to prevent self-echo
    #[arg(long = "exclude-session")]
    pub exclude_session: Option<String>,
    /// Include full structured JSON arrays in addition to compact prompt_block
    #[arg(long, default_value_t = false)]
    pub verbose: bool,
    /// Emit raw daemon JSON
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct DiagnoseArgs {
    /// Error message, compiler diagnostic, or stack trace
    pub error: String,
    /// Optional repository name
    #[arg(long)]
    pub repo: Option<String>,
    /// Max candidate fixes to return
    #[arg(short, long, default_value_t = 5)]
    pub limit: usize,
    /// Emit raw daemon JSON
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct RememberArgs {
    /// Memory kind: command, tool_recipe, error_fix, decision, env_fact, preference, handoff
    pub kind: String,
    /// Short descriptive title
    #[arg(long)]
    pub title: String,
    /// Concise distilled body (secrets are redacted automatically)
    #[arg(long)]
    pub content: String,
    /// Repository name (default: global)
    #[arg(long)]
    pub repo: Option<String>,
    /// Verified shell command or invocation
    #[arg(long)]
    pub command: Option<String>,
    /// Error signature for error_fix memories
    #[arg(long = "error-sig")]
    pub error_sig: Option<String>,
    /// Associated relative or absolute file path
    #[arg(long)]
    pub file: Option<String>,
    /// Associated code symbol name
    #[arg(long)]
    pub symbol: Option<String>,
    /// Stable decision ID (new writes with the same ID supersede prior active revisions)
    #[arg(long = "decision-id")]
    pub decision_id: Option<String>,
    /// Comma-separated tags
    #[arg(long, value_delimiter = ',')]
    pub tags: Vec<String>,
    /// Optional git SHA / file fingerprint
    #[arg(long)]
    pub fingerprint: Option<String>,
    /// Emit raw daemon JSON
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct HandoffArgs {
    /// Short title for the working checkpoint
    #[arg(long)]
    pub title: String,
    /// Current state, next step, and caveats for the next agent or session
    #[arg(long)]
    pub content: String,
    /// Repository name
    #[arg(long)]
    pub repo: Option<String>,
    /// Comma-separated tags
    #[arg(long, value_delimiter = ',')]
    pub tags: Vec<String>,
    /// Emit raw daemon JSON
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Subcommand)]
pub enum ModelsSubcommand {
    /// Show installed vs missing local models, estimated sizes, and active mode (bm25_only vs hybrid)
    Status {
        /// Emit machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Download local semantic/translation models after user acceptance, reporting size and progress
    Download {
        /// Model bundle or ID (`default`, `embedder`, `translator`, `all`, `qwen3-embedding`, `translator-romance`, `qwen3-reranker`, ...)
        #[arg(long, default_value = "default")]
        model: String,
        /// Show download plan and byte sizes without downloading anything
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Explicit non-interactive acceptance flag (for scripts/apps)
        #[arg(long, short = 'y', default_value_t = false)]
        yes: bool,
        /// Stream NDJSON progress events (`plan`, `file_start`, `progress`, `file_done`, `complete`)
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Remove obsolete or non-default cached local models from disk
    Prune {
        /// Preview which cached model directories would be removed without deleting files
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Explicit non-interactive confirmation flag
        #[arg(long, short = 'y', default_value_t = false)]
        yes: bool,
        /// Emit machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

pub async fn run_models(cmd: ModelsSubcommand) -> Result<()> {
    let data_dir = client::data_dir();
    let cache_dir = libmemento::code_memory::models::cache_dir_for_data_dir(&data_dir);
    match cmd {
        ModelsSubcommand::Status { json: as_json } => {
            let report = libmemento::code_memory::models::inspect_models_status(&cache_dir);
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            println!(
                "Memento Local Models (mode: {}, cache: {})",
                report.mode, report.cache_dir
            );
            for m in &report.models {
                let state = if m.installed {
                    "installed"
                } else {
                    "not downloaded"
                };
                let def = if m.default_for_platform {
                    " [default]"
                } else {
                    ""
                };
                println!(
                    "  - {:22} ({:10}) {:14} ~{:>6.1} MB{} — {}",
                    m.id,
                    m.role,
                    state,
                    m.estimated_bytes as f64 / 1_048_576.0,
                    def,
                    m.description
                );
            }
            if report.default_remaining_bytes > 0 {
                println!(
                    "\nRemaining default download: ~{:.1} MB. Run `memento models download` to enable hybrid semantic search.",
                    report.default_remaining_bytes as f64 / 1_048_576.0
                );
            }
            Ok(())
        }
        ModelsSubcommand::Download {
            model,
            dry_run,
            yes,
            json: as_json,
        } => {
            use libmemento::code_memory::models::{
                download_models_with_progress_opts, plan_models_download, DownloadEvent,
            };
            use std::io::{IsTerminal, Write};

            let render_event = |ev: DownloadEvent| {
                if as_json {
                    if let Ok(line) = serde_json::to_string(&ev) {
                        println!("{line}");
                        let _ = std::io::stdout().flush();
                    }
                } else {
                    match ev {
                        DownloadEvent::Plan {
                            models,
                            total_files,
                            cached_files,
                            remaining_estimated_bytes,
                            dry_run,
                            ..
                        } => {
                            println!(
                                "{} models: {} ({} files, {} already cached, ~{:.1} MB to download)",
                                if dry_run { "Dry-run" } else { "Downloading" },
                                models.join(", "),
                                total_files,
                                cached_files,
                                remaining_estimated_bytes as f64 / 1_048_576.0
                            );
                        }
                        DownloadEvent::FileStart {
                            model,
                            filename,
                            file_index,
                            total_files,
                            bytes_total,
                            ..
                        } => {
                            println!(
                                "[{file_index}/{total_files}] {model}: {filename} ({:.1} MB)...",
                                bytes_total as f64 / 1_048_576.0
                            );
                        }
                        DownloadEvent::Progress {
                            filename,
                            bytes_downloaded,
                            bytes_total,
                            percent,
                            ..
                        } => {
                            eprint!(
                                "\r  {filename}: {:.1}% ({:.1}/{:.1} MB)",
                                percent,
                                bytes_downloaded as f64 / 1_048_576.0,
                                bytes_total as f64 / 1_048_576.0
                            );
                            let _ = std::io::stderr().flush();
                        }
                        DownloadEvent::FileDone {
                            filename,
                            bytes_downloaded,
                            cached,
                            ..
                        } => {
                            if !cached {
                                eprintln!();
                            }
                            println!(
                                "  done: {filename} ({:.1} MB{})",
                                bytes_downloaded as f64 / 1_048_576.0,
                                if cached { ", cached" } else { "" }
                            );
                        }
                        DownloadEvent::Complete {
                            models_ready,
                            downloaded_bytes,
                            elapsed_ms,
                            ..
                        } => {
                            println!(
                                "Models ready: {} (downloaded {:.1} MB in {:.1}s)",
                                models_ready.join(", "),
                                downloaded_bytes as f64 / 1_048_576.0,
                                elapsed_ms / 1000.0
                            );
                        }
                    }
                }
            };

            let mut emit_plan = true;
            if !dry_run && !yes {
                let plan = plan_models_download(&cache_dir, &model, false)?;
                let remaining_bytes = match &plan {
                    DownloadEvent::Plan {
                        remaining_estimated_bytes,
                        ..
                    } => *remaining_estimated_bytes,
                    _ => 0,
                };
                render_event(plan);
                emit_plan = false;
                if !std::io::stdin().is_terminal() {
                    bail!(
                        "user consent required to download ~{:.1} MB of local models; re-run with --yes to confirm (or --dry-run to preview)",
                        remaining_bytes as f64 / 1_048_576.0
                    );
                }
                if remaining_bytes > 0 {
                    eprint!(
                        "Download ~{:.1} MB of local models into {}? [y/N] ",
                        remaining_bytes as f64 / 1_048_576.0,
                        cache_dir.display()
                    );
                    let _ = std::io::stderr().flush();
                    let mut answer = String::new();
                    std::io::stdin().read_line(&mut answer)?;
                    let norm = answer.trim().to_ascii_lowercase();
                    if !matches!(norm.as_str(), "y" | "yes" | "s" | "sim") {
                        bail!("download cancelled by user");
                    }
                }
            }

            let _summary = download_models_with_progress_opts(
                &cache_dir,
                &model,
                dry_run,
                emit_plan,
                render_event,
            )?;
            // Item 2 (0.4.8): If mementod is already running, immediately kick off background
            // dense-vector backfill for any repositories indexed before models were downloaded.
            if !dry_run && client::endpoint_exists() {
                if let Ok(Ok(raw)) = tokio::time::timeout(
                    std::time::Duration::from_secs(2),
                    client::post("/v1/code/backfill", "{}"),
                )
                .await
                {
                    if !as_json {
                        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                            if let Some(w) = val.get("warning").and_then(Value::as_str) {
                                eprintln!("Warning: {w}");
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        ModelsSubcommand::Prune {
            dry_run,
            yes,
            json: as_json,
        } => {
            use std::io::{IsTerminal, Write};

            if !dry_run && !yes {
                let preview =
                    libmemento::code_memory::models::prune_unused_models(&cache_dir, true)?;
                if preview.pruned.is_empty() {
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&preview)?);
                    } else {
                        println!("No unused cached models to prune in {}.", preview.cache_dir);
                    }
                    return Ok(());
                }
                if !std::io::stdin().is_terminal() {
                    bail!(
                        "confirmation required to prune {} unused model(s) (~{:.1} MB); re-run with --yes (or --dry-run to preview)",
                        preview.pruned_count,
                        preview.freed_bytes as f64 / 1_048_576.0
                    );
                }
                eprint!(
                    "Remove {} unused model cache(s) (~{:.1} MB) from {}? [y/N] ",
                    preview.pruned_count,
                    preview.freed_bytes as f64 / 1_048_576.0,
                    preview.cache_dir
                );
                let _ = std::io::stderr().flush();
                let mut answer = String::new();
                std::io::stdin().read_line(&mut answer)?;
                let norm = answer.trim().to_ascii_lowercase();
                if !matches!(norm.as_str(), "y" | "yes") {
                    bail!("prune cancelled by user");
                }
            }
            let report = libmemento::code_memory::models::prune_unused_models(&cache_dir, dry_run)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            if report.pruned.is_empty() {
                println!("No unused cached models found in {}.", report.cache_dir);
            } else {
                println!(
                    "{} {} unused model(s) ({:.1} MB):",
                    if report.dry_run {
                        "Would prune"
                    } else {
                        "Pruned"
                    },
                    report.pruned_count,
                    report.freed_bytes as f64 / 1_048_576.0
                );
                for item in &report.pruned {
                    println!(
                        "  - {} ({:.1} MB) — {}",
                        item.repo_id,
                        item.bytes as f64 / 1_048_576.0,
                        item.path
                    );
                }
            }
            Ok(())
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum OpsSubcommand {
    /// List active operational memories
    List {
        /// Filter by kind (command, tool_recipe, error_fix, decision, env_fact, preference, handoff)
        #[arg(long)]
        kind: Option<String>,
        /// Filter by repository name
        #[arg(long)]
        repo: Option<String>,
        /// Zero-based pagination offset into matching memories
        #[arg(long, default_value_t = 0)]
        offset: usize,
        /// Max records to show
        #[arg(short, long, default_value_t = 25)]
        limit: usize,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Search operational memories
    Search {
        /// Search query
        query: String,
        /// Optional kind filter
        #[arg(long)]
        kind: Option<String>,
        /// Optional repository name
        #[arg(long)]
        repo: Option<String>,
        /// Max results
        #[arg(short, long, default_value_t = 10)]
        limit: usize,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show operational memory and tool cache statistics
    Stats {
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum CodeSubcommand {
    /// Incrementally index a local repository (or every project in a workspace with --workspace)
    Index {
        /// Path to the local repository root (or workspace folder with --workspace; defaults to [code].workspace_root in daemon.toml)
        path: Option<String>,
        /// Optional repository name override (defaults to folder name; ignored with --workspace)
        #[arg(long)]
        repo: Option<String>,
        /// Scan every child project directory under <path> and index each under its folder name
        #[arg(long, default_value_t = false)]
        workspace: bool,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Search code symbols, signatures, line ranges, callers, related tests, and project text/document files
    Search {
        /// Symbol name, identifier, or natural-language query
        query: String,
        /// Filter by repository name
        #[arg(long)]
        repo: Option<String>,
        /// Filter by kind (fn, method, struct, trait, enum, class, interface, test), or `text` for
        /// project text & document files (.txt, .md, .csv, .tsv, .json, .pdf, .docx, .pptx, .xlsx, ...) only
        #[arg(long)]
        kind: Option<String>,
        /// Include test functions in results
        #[arg(long, default_value_t = false)]
        include_tests: bool,
        /// Max symbols to return
        #[arg(short, long, default_value_t = 10)]
        limit: usize,
        /// Disable dense semantic embeddings for this query (pure BM25 baseline)
        #[arg(long, default_value_t = false)]
        bm25_only: bool,
        /// Use dense vector retrieval only (ablation mode)
        #[arg(long, default_value_t = false)]
        vectors_only: bool,
        /// Disable local query translation (ablation mode)
        #[arg(long, default_value_t = false)]
        no_translate: bool,
        /// Disable local cross-encoder reranker (ablation mode)
        #[arg(long, default_value_t = false)]
        no_rerank: bool,
        /// Include per-stage latency timings in JSON output
        #[arg(long, default_value_t = false)]
        timings: bool,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show definitions, callers, callees, and related tests for a symbol
    Graph {
        /// Symbol name (e.g. search_hybrid_question or VaultIndex::search_hybrid_question)
        symbol: String,
        /// Optional repository name filter
        #[arg(long)]
        repo: Option<String>,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// List indexed code repositories
    Repos {
        /// Include per-file fingerprints and file_symbol_counts maps (omitted by default)
        #[arg(long, default_value_t = false)]
        verbose: bool,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum SessionsSubcommand {
    /// Incrementally index agent & bot sessions (T3, Aginus, Entire, Claude, Codex, Droid, Pi, OpenClaw, Antigravity)
    Index {
        /// Optional comma-separated sources filter (e.g. t3,aginus,entire,claude,codex,droid,pi,openclaw,antigravity)
        #[arg(long, value_delimiter = ',')]
        sources: Vec<String>,
        /// Optional extra project roots to scan for Entire checkpoints & repo resolution
        #[arg(long = "projects-root")]
        projects_roots: Vec<String>,
        /// Optional extra vault roots to scan for Aginus sessions.sqlite
        #[arg(long = "vault-root")]
        vault_roots: Vec<String>,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Search past agent & bot session traces
    Search {
        /// Topic, error message, prompt snippet, or Entire checkpoint ID
        query: String,
        /// Filter by repository/project name
        #[arg(long)]
        repo: Option<String>,
        /// Filter by agent runtime (t3, aginus, entire, claude, codex, droid, pi, openclaw, antigravity)
        #[arg(long)]
        agent: Option<String>,
        /// Filter by touched file path
        #[arg(long)]
        file: Option<String>,
        /// Inclusive UTC start date (YYYY-MM-DD)
        #[arg(long)]
        after: Option<String>,
        /// Inclusive UTC end date (YYYY-MM-DD)
        #[arg(long)]
        before: Option<String>,
        /// Only include sessions updated at or after this Unix timestamp (seconds UTC)
        #[arg(long)]
        since: Option<i64>,
        /// Only include sessions that are currently working/active
        #[arg(long, default_value_t = false)]
        working: bool,
        /// Only include child sessions of this parent session ID
        #[arg(long)]
        parent: Option<String>,
        /// Exclude subagent child sessions
        #[arg(long, visible_alias = "exclude-subagents", default_value_t = false)]
        top_level_only: bool,
        /// Exclude a specific session ID (e.g. active session)
        #[arg(long = "exclude-session")]
        exclude_session: Option<String>,
        /// Filter turns/sessions by author kind (human, assistant, tool, system, synthetic)
        #[arg(long = "author-kind")]
        author_kind: Vec<String>,
        /// Max sessions to return
        #[arg(short, long, default_value_t = 8)]
        limit: usize,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// List recent agent & bot sessions (newest first, with archived/working status)
    List {
        /// Only include sessions active within the last N days
        #[arg(long)]
        recent: Option<u64>,
        /// Only include sessions updated at or after this Unix timestamp (seconds UTC)
        #[arg(long)]
        since: Option<i64>,
        /// Filter by repository name or absolute path
        #[arg(long)]
        repo: Option<String>,
        /// Filter by agent runtime (hermes, t3, aginus, entire, claude, codex, droid, pi, openclaw, antigravity)
        #[arg(long)]
        agent: Option<String>,
        /// Only include sessions that are currently working/active
        #[arg(long, default_value_t = false)]
        working: bool,
        /// Only include child sessions of this parent session ID
        #[arg(long)]
        parent: Option<String>,
        /// Exclude subagent child sessions
        #[arg(long, visible_alias = "exclude-subagents", default_value_t = false)]
        top_level_only: bool,
        /// Exclude a specific session ID
        #[arg(long = "exclude-session")]
        exclude_session: Option<String>,
        /// Exclude archived sessions
        #[arg(long, default_value_t = false)]
        hide_archived: bool,
        /// Max sessions to return per page (up to 500)
        #[arg(short, long, default_value_t = 50)]
        limit: usize,
        /// Zero-based pagination offset into matching sessions
        #[arg(long, default_value_t = 0)]
        offset: usize,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show a single session and its normalized, paginated conversation turns
    Show {
        /// Full session record ID (e.g. t3::..., codex::...) or raw session_id
        id: String,
        /// Return only turns after this 1-based turn index (for live tailing)
        #[arg(long = "after-turn")]
        after_turn: Option<usize>,
        /// Return the last N turns directly (alias: --last)
        #[arg(long, visible_alias = "last")]
        tail: Option<usize>,
        /// Filter turns server-side by author kind (human, assistant, tool, system, synthetic)
        #[arg(long = "author-kind")]
        author_kind: Vec<String>,
        /// Max turns to return per page (1..=100)
        #[arg(short, long, default_value_t = 20)]
        limit: usize,
        /// Max character budget for returned turns
        #[arg(long = "max-chars")]
        max_chars: Option<usize>,
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show indexed agent & bot session statistics
    Stats {
        /// Emit raw daemon JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

fn normalize_kind(raw: &str) -> Result<&'static str> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "command" | "cmd" | "runbook" => Ok("command"),
        "tool_recipe" | "recipe" | "tool" | "trajectory" => Ok("tool_recipe"),
        "error_fix" | "error" | "fix" | "gotcha" | "pitfall" => Ok("error_fix"),
        "decision" | "adr" => Ok("decision"),
        "env_fact" | "env" | "environment" | "infra" => Ok("env_fact"),
        "preference" | "pref" | "style" | "policy" => Ok("preference"),
        "handoff" | "checkpoint" => Ok("handoff"),
        other => bail!(
            "unknown memory kind `{other}`; expected: command, tool_recipe, error_fix, decision, env_fact, preference, handoff"
        ),
    }
}

fn resolve_cli_session_and_client() -> (String, String) {
    let client = std::env::var("MEMENTO_CLIENT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            for (var, name) in [
                ("CLAUDE_SESSION_ID", "claude-code-cli"),
                ("CODEX_THREAD_ID", "codex-cli"),
                ("T3_THREAD_ID", "t3-code-cli"),
                ("OPENCLAW_SESSION_ID", "openclaw-cli"),
                ("AGINUS_SESSION_ID", "aginus-cli"),
            ] {
                if std::env::var(var).is_ok_and(|v| !v.trim().is_empty()) {
                    return Some(name.to_owned());
                }
            }
            None
        })
        .unwrap_or_else(|| "memento-cli".to_owned());

    for var in [
        "MEMENTO_SESSION_ID",
        "CLAUDE_SESSION_ID",
        "CODEX_THREAD_ID",
        "T3_THREAD_ID",
        "OPENCLAW_SESSION_ID",
        "AGINUS_SESSION_ID",
        "TERM_SESSION_ID",
        "TMUX_PANE",
    ] {
        if let Ok(v) = std::env::var(var) {
            let t = v.trim();
            if !t.is_empty() {
                return (t.to_owned(), client);
            }
        }
    }
    (format!("cli-pid{}", std::process::id()), client)
}

fn warning_message(w: &Value) -> Option<&str> {
    w.as_str()
        .or_else(|| w.get("message").and_then(Value::as_str))
}

pub async fn run_preflight(args: PreflightArgs) -> Result<()> {
    let (session_id, client) = resolve_cli_session_and_client();
    let bm25_only = libmemento::code_memory::models::is_no_download_mode();
    let payload = json!({
        "task": args.task,
        "repo": args.repo,
        "token_budget": args.budget,
        "format": args.format,
        "include_code": !args.no_code,
        "include_vault": !args.no_vault,
        "bm25_only": bm25_only,
        "top_level_only": args.top_level_only,
        "exclude_session": args.exclude_session,
        "verbose": args.verbose,
        "session_id": session_id,
        "client": client,
    });
    let raw = client::post("/v1/preflight", &payload.to_string()).await?;
    if args.json {
        println!("{raw}");
        return Ok(());
    }
    let val: Value = serde_json::from_str(&raw)?;
    if let Some(block) = val.get("prompt_block").and_then(Value::as_str) {
        print!("{block}");
    }
    let est = val
        .get("prompt_block_tokens")
        .or_else(|| val.get("estimated_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let budget = val
        .get("budget_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(args.budget as u64);
    let took = val.get("took_ms").and_then(Value::as_f64).unwrap_or(0.0);
    eprintln!("\n[preflight: ~{est}/{budget} tokens, {took:.2} ms]");
    Ok(())
}

pub async fn run_diagnose(args: DiagnoseArgs) -> Result<()> {
    let (session_id, client) = resolve_cli_session_and_client();
    let payload = json!({
        "error": args.error,
        "repo": args.repo,
        "limit": args.limit,
        "session_id": session_id,
        "client": client,
    });
    let raw = client::post("/v1/ops/diagnose", &payload.to_string()).await?;
    if args.json {
        println!("{raw}");
        return Ok(());
    }
    let val: Value = serde_json::from_str(&raw)?;
    let took = val.get("took_ms").and_then(Value::as_f64).unwrap_or(0.0);
    let sig = val
        .get("normalized_signature")
        .and_then(Value::as_str)
        .unwrap_or("");
    println!("Signature: {sig} ({took:.2} ms)");

    if let Some(matches) = val.get("matches").and_then(Value::as_array) {
        if matches.is_empty() {
            println!("No matching error fixes found in operational memory.");
        } else {
            println!("\nMatching Fixes ({}):", matches.len());
            for (idx, hit) in matches.iter().enumerate() {
                let rec = &hit["record"];
                let score = hit["score"].as_f64().unwrap_or(0.0);
                println!(
                    "  {}. [{}|{}] {} (score {:.2})",
                    idx + 1,
                    rec["kind"].as_str().unwrap_or(""),
                    rec["repo"].as_str().unwrap_or(""),
                    rec["title"].as_str().unwrap_or(""),
                    score
                );
                if let Some(cmd) = rec["command"].as_str().filter(|s| !s.is_empty()) {
                    println!("     cmd: {cmd}");
                }
                println!("     {}", rec["content"].as_str().unwrap_or(""));
            }
        }
    }
    if let Some(syms) = val.get("related_symbols").and_then(Value::as_array) {
        if !syms.is_empty() {
            println!("\nRelated Code Symbols:");
            for sym in syms {
                println!(
                    "  - [{}] {} ({}:L{}-L{})",
                    sym["repo"].as_str().unwrap_or(""),
                    sym["qualified_name"].as_str().unwrap_or(""),
                    sym["file_path"].as_str().unwrap_or(""),
                    sym["line_start"].as_u64().unwrap_or(0),
                    sym["line_end"].as_u64().unwrap_or(0),
                );
            }
        }
    }
    Ok(())
}

pub async fn run_remember(args: RememberArgs) -> Result<()> {
    let kind = normalize_kind(&args.kind)?;
    let payload = json!({
        "kind": kind,
        "repo": args.repo,
        "title": args.title,
        "content": args.content,
        "command": args.command,
        "error_signature": args.error_sig,
        "file_path": args.file,
        "symbol": args.symbol,
        "decision_id": args.decision_id,
        "tags": args.tags,
        "fingerprint": args.fingerprint,
    });
    let raw = client::post("/v1/ops/remember", &payload.to_string()).await?;
    if args.json {
        println!("{raw}");
        return Ok(());
    }
    let rec: Value = serde_json::from_str(&raw)?;
    println!(
        "Remembered [{}|{}] {} (id: {}, redacted: {})",
        rec["kind"].as_str().unwrap_or(kind),
        rec["repo"].as_str().unwrap_or("global"),
        rec["title"].as_str().unwrap_or(""),
        rec["id"].as_str().unwrap_or(""),
        rec["redacted"].as_bool().unwrap_or(false),
    );
    Ok(())
}

pub async fn run_handoff(args: HandoffArgs) -> Result<()> {
    run_remember(RememberArgs {
        kind: "handoff".to_owned(),
        title: args.title,
        content: args.content,
        repo: args.repo,
        command: None,
        error_sig: None,
        file: None,
        symbol: None,
        decision_id: None,
        tags: args.tags,
        fingerprint: None,
        json: args.json,
    })
    .await
}

pub async fn run_ops(cmd: OpsSubcommand) -> Result<()> {
    match cmd {
        OpsSubcommand::List {
            kind,
            repo,
            offset,
            limit,
            json: as_json,
        } => {
            let norm_kind = kind.as_deref().map(normalize_kind).transpose()?;
            let payload = json!({
                "kind": norm_kind,
                "repo": repo,
                "offset": offset,
                "limit": limit,
            });
            let raw = client::post("/v1/ops/list", &payload.to_string()).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let rows: Vec<Value> = serde_json::from_str(&raw)?;
            println!("Operational Memories ({}):", rows.len());
            for rec in rows {
                println!(
                    "  - [{}|{}] {} (uses={})",
                    rec["kind"].as_str().unwrap_or(""),
                    rec["repo"].as_str().unwrap_or(""),
                    rec["title"].as_str().unwrap_or(""),
                    rec["use_count"].as_u64().unwrap_or(0),
                );
            }
            Ok(())
        }
        OpsSubcommand::Search {
            query,
            kind,
            repo,
            limit,
            json: as_json,
        } => {
            let kinds: Vec<&str> = match kind.as_deref() {
                Some(k) => vec![normalize_kind(k)?],
                None => Vec::new(),
            };
            let payload = json!({
                "query": query,
                "kinds": kinds,
                "repo": repo,
                "include_global": true,
                "include_superseded": false,
                "limit": limit,
            });
            let raw = client::post("/v1/ops/search", &payload.to_string()).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let hits: Vec<Value> = serde_json::from_str(&raw)?;
            println!("Operational Search Hits ({}):", hits.len());
            for (idx, hit) in hits.iter().enumerate() {
                let rec = &hit["record"];
                println!(
                    "  {}. [{}|{}] {} (score {:.2})",
                    idx + 1,
                    rec["kind"].as_str().unwrap_or(""),
                    rec["repo"].as_str().unwrap_or(""),
                    rec["title"].as_str().unwrap_or(""),
                    hit["score"].as_f64().unwrap_or(0.0),
                );
                if let Some(cmd) = rec["command"].as_str().filter(|s| !s.is_empty()) {
                    println!("     cmd: {cmd}");
                }
                println!("     {}", rec["content"].as_str().unwrap_or(""));
            }
            Ok(())
        }
        OpsSubcommand::Stats { json: as_json } => {
            let raw = client::get("/v1/ops/stats").await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let val: Value = serde_json::from_str(&raw)?;
            println!(
                "Operational Memory: {} active / {} total",
                val["active_records"].as_u64().unwrap_or(0),
                val["total_records"].as_u64().unwrap_or(0)
            );
            if let Some(map) = val.get("by_kind").and_then(Value::as_object) {
                for (k, v) in map {
                    println!("  {k}: {}", v.as_u64().unwrap_or(0));
                }
            }
            let cache = &val["cache"];
            println!(
                "Tool Cache: {} entries, {} hits, ~{} tokens saved",
                cache["entries"].as_u64().unwrap_or(0),
                cache["total_hits"].as_u64().unwrap_or(0),
                cache["estimated_tokens_saved"].as_u64().unwrap_or(0),
            );
            if let Some(tel) = val.get("telemetry") {
                let calls = tel["total_calls"].as_u64().unwrap_or(0);
                if calls > 0 {
                    println!(
                        "Telemetry: {} calls, {} tokens sent (avg {}), avg {:.1} ms, {} unique paths",
                        calls,
                        tel["total_tokens_sent"].as_u64().unwrap_or(0),
                        tel["avg_tokens_sent"].as_u64().unwrap_or(0),
                        tel["avg_took_ms"].as_f64().unwrap_or(0.0),
                        tel["unique_paths_cited"].as_u64().unwrap_or(0),
                    );
                }
            }
            Ok(())
        }
    }
}

/// Suffix of the indexing report about plain-text files, or nothing when there are none.
fn text_summary(val: &Value) -> String {
    let count = |key: &str| val["texts"][key].as_u64().unwrap_or(0);
    if count("files") + count("deleted") + count("too_large") == 0 {
        return String::new();
    }
    let mut out = format!(
        "; {} texts ({} updated, {} deleted)",
        count("files"),
        count("updated"),
        count("deleted")
    );
    if count("too_large") > 0 {
        let limit_mb = libmemento::vault_search::MAX_TEXT_BYTES / 1_000_000;
        out.push_str(&format!(
            ", {} above {limit_mb} MB skipped",
            count("too_large")
        ));
    }
    out
}

fn print_texts(texts: &[Value]) {
    if texts.is_empty() {
        return;
    }
    println!("Texts ({}):", texts.len());
    for (idx, text) in texts.iter().enumerate() {
        println!(
            "  {}. [{}:{}] {}:L{}-L{} score={:.2}",
            idx + 1,
            text["repo"].as_str().unwrap_or(""),
            text["lang"].as_str().unwrap_or(""),
            text["file_path"].as_str().unwrap_or(""),
            text["line_start"].as_u64().unwrap_or(0),
            text["line_end"].as_u64().unwrap_or(0),
            text["score"].as_f64().unwrap_or(0.0),
        );
        println!("     | {}", text["snippet"].as_str().unwrap_or(""));
    }
}

pub async fn run_code(cmd: CodeSubcommand) -> Result<()> {
    match cmd {
        CodeSubcommand::Index {
            path,
            repo,
            workspace,
            json: as_json,
        } => {
            if workspace && path.is_none() {
                let cfg = crate::config::load_daemon_config().ok().flatten();
                let mut ws_roots: Vec<std::path::PathBuf> = Vec::new();
                let mut single_repos: Vec<std::path::PathBuf> = Vec::new();
                if let Some(code_cfg) = cfg.and_then(|c| c.code) {
                    if let Some(r) = code_cfg.workspace_root {
                        ws_roots.push(crate::config::expand_user_path(&r));
                    }
                    for r in code_cfg.workspace_roots {
                        let p = crate::config::expand_user_path(&r);
                        if !ws_roots.contains(&p) {
                            ws_roots.push(p);
                        }
                    }
                    for r in code_cfg.repos {
                        single_repos.push(crate::config::expand_user_path(&r));
                    }
                }
                if ws_roots.is_empty() && single_repos.is_empty() {
                    bail!("path is required (or configure [code].workspace_root / workspace_roots / repos via `memento onboard --projects-root <PATH>`)");
                }
                for ws in ws_roots {
                    let canonical = ws.canonicalize().unwrap_or(ws);
                    let payload = json!({ "path": canonical.display().to_string() });
                    let raw =
                        client::post("/v1/code/index-workspace", &payload.to_string()).await?;
                    if as_json {
                        println!("{raw}");
                    } else {
                        let val: Value = serde_json::from_str(&raw)?;
                        println!(
                            "Indexed workspace {}: {}/{} projects -> {} files ({} updated, {} unchanged, {} deleted) -> {} symbols{}",
                            val["root"].as_str().unwrap_or(""),
                            val["repos_indexed"].as_u64().unwrap_or(0),
                            val["repos_scanned"].as_u64().unwrap_or(0),
                            val["files_scanned"].as_u64().unwrap_or(0),
                            val["files_updated"].as_u64().unwrap_or(0),
                            val["files_unchanged"].as_u64().unwrap_or(0),
                            val["files_deleted"].as_u64().unwrap_or(0),
                            val["total_symbols"].as_u64().unwrap_or(0),
                            text_summary(&val),
                        );
                    }
                }
                for single in single_repos {
                    let canonical = single.canonicalize().unwrap_or(single);
                    let payload =
                        json!({ "path": canonical.display().to_string(), "repo": Value::Null });
                    let raw = client::post("/v1/code/index", &payload.to_string()).await?;
                    if as_json {
                        println!("{raw}");
                    } else {
                        let val: Value = serde_json::from_str(&raw)?;
                        println!(
                            "Indexed repo `{}` ({}): {} files -> {} symbols{}",
                            val["repo"].as_str().unwrap_or(""),
                            val["root"].as_str().unwrap_or(""),
                            val["files_scanned"].as_u64().unwrap_or(0),
                            val["total_symbols"].as_u64().unwrap_or(0),
                            text_summary(&val),
                        );
                    }
                }
                return Ok(());
            }
            let resolved_path = match path {
                Some(p) => crate::config::expand_user_path(&p),
                None => {
                    let configured = crate::config::load_daemon_config()
                        .ok()
                        .flatten()
                        .and_then(|c| c.code)
                        .and_then(|c| c.workspace_root)
                        .map(|raw| crate::config::expand_user_path(&raw));
                    match configured {
                        Some(p) => p,
                        None => bail!("path is required (or configure [code].workspace_root via `memento onboard --projects-root <PATH>`)"),
                    }
                }
            };
            let canonical = resolved_path.canonicalize().unwrap_or(resolved_path);
            if workspace {
                let payload = json!({
                    "path": canonical.display().to_string(),
                });
                let raw = client::post("/v1/code/index-workspace", &payload.to_string()).await?;
                if as_json {
                    println!("{raw}");
                    return Ok(());
                }
                let val: Value = serde_json::from_str(&raw)?;
                println!(
                    "Indexed workspace {}: {}/{} projects -> {} files ({} updated, {} unchanged, {} deleted) -> {} symbols{}",
                    val["root"].as_str().unwrap_or(""),
                    val["repos_indexed"].as_u64().unwrap_or(0),
                    val["repos_scanned"].as_u64().unwrap_or(0),
                    val["files_scanned"].as_u64().unwrap_or(0),
                    val["files_updated"].as_u64().unwrap_or(0),
                    val["files_unchanged"].as_u64().unwrap_or(0),
                    val["files_deleted"].as_u64().unwrap_or(0),
                    val["total_symbols"].as_u64().unwrap_or(0),
                    text_summary(&val),
                );
                if let Some(repos) = val.get("repos").and_then(Value::as_array) {
                    for r in repos {
                        let upd = r["files_updated"].as_u64().unwrap_or(0);
                        let del = r["files_deleted"].as_u64().unwrap_or(0);
                        if upd > 0 || del > 0 {
                            println!(
                                "  + {:28} {:5} files ({} updated, {} deleted) -> {:6} symbols",
                                r["repo"].as_str().unwrap_or(""),
                                r["files_scanned"].as_u64().unwrap_or(0),
                                upd,
                                del,
                                r["total_symbols"].as_u64().unwrap_or(0),
                            );
                        }
                    }
                }
                return Ok(());
            }
            let payload = json!({
                "path": canonical.display().to_string(),
                "repo": repo,
            });
            let raw = client::post("/v1/code/index", &payload.to_string()).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let val: Value = serde_json::from_str(&raw)?;
            println!(
                "Indexed repo `{}` ({}): scanned {} files ({} updated, {} unchanged, {} deleted) -> {} symbols{}",
                val["repo"].as_str().unwrap_or(""),
                val["root"].as_str().unwrap_or(""),
                val["files_scanned"].as_u64().unwrap_or(0),
                val["files_updated"].as_u64().unwrap_or(0),
                val["files_unchanged"].as_u64().unwrap_or(0),
                val["files_deleted"].as_u64().unwrap_or(0),
                val["total_symbols"].as_u64().unwrap_or(0),
                text_summary(&val),
            );
            Ok(())
        }
        CodeSubcommand::Search {
            query,
            repo,
            kind,
            include_tests,
            limit,
            bm25_only,
            vectors_only,
            no_translate,
            no_rerank,
            timings,
            json: as_json,
        } => {
            let (session_id, client) = resolve_cli_session_and_client();
            let effective_bm25_only =
                bm25_only || libmemento::code_memory::models::is_no_download_mode();
            let payload = json!({
                "query": query,
                "repo": repo,
                "kind": kind,
                "include_tests": include_tests,
                "limit": limit,
                "bm25_only": effective_bm25_only,
                "vectors_only": vectors_only,
                "no_translate": no_translate,
                "no_rerank": no_rerank,
                "include_timings": timings,
                "session_id": session_id,
                "client": client,
            });
            let raw = client::post("/v1/code/search", &payload.to_string()).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let val: Value = serde_json::from_str(&raw)?;
            let took = val["took_ms"].as_f64().unwrap_or(0.0);
            if let Some(warnings) = val.get("warnings").and_then(Value::as_array) {
                for w in warnings.iter().filter_map(warning_message) {
                    eprintln!("Warning: {w}");
                }
            }
            let hits = val["hits"].as_array().cloned().unwrap_or_default();
            let texts = val["texts"].as_array().cloned().unwrap_or_default();
            // Texts come first when the code did not answer the query well.
            let texts_first = hits.is_empty() || val["low_confidence"].as_bool().unwrap_or(false);
            if texts_first {
                print_texts(&texts);
            }
            if hits.is_empty() {
                if texts.is_empty() {
                    let notice = val
                        .get("notice")
                        .and_then(Value::as_str)
                        .unwrap_or("no reliable matches found");
                    println!("{notice} ({took:.2} ms)");
                }
                return Ok(());
            }
            println!("Code Symbols ({}, {:.2} ms):", hits.len(), took);
            let mut file_order: Vec<String> = Vec::new();
            let mut grouped: std::collections::HashMap<String, Vec<(usize, &Value)>> =
                std::collections::HashMap::new();
            for (idx, hit) in hits.iter().enumerate() {
                let fp = hit["file_path"].as_str().unwrap_or("").to_owned();
                if !grouped.contains_key(&fp) {
                    file_order.push(fp.clone());
                }
                grouped.entry(fp).or_default().push((idx, hit));
            }
            for fp in file_order {
                let Some(entries) = grouped.get(&fp) else {
                    continue;
                };
                let multi = entries.len() > 1;
                if multi {
                    let repo_lbl = entries[0].1["repo"].as_str().unwrap_or("");
                    println!("  [{repo_lbl}] {fp}");
                }
                let mut file_others: Vec<&str> = Vec::new();
                for &(idx, hit) in entries {
                    if multi {
                        println!(
                            "    {}. [{}] {} (L{}-L{}) score={:.2}",
                            idx + 1,
                            hit["kind"].as_str().unwrap_or(""),
                            hit["qualified_name"].as_str().unwrap_or(""),
                            hit["line_start"].as_u64().unwrap_or(0),
                            hit["line_end"].as_u64().unwrap_or(0),
                            hit["score"].as_f64().unwrap_or(0.0),
                        );
                    } else {
                        println!(
                            "  {}. [{}:{}] {} ({}:L{}-L{}) score={:.2}",
                            idx + 1,
                            hit["repo"].as_str().unwrap_or(""),
                            hit["kind"].as_str().unwrap_or(""),
                            hit["qualified_name"].as_str().unwrap_or(""),
                            fp,
                            hit["line_start"].as_u64().unwrap_or(0),
                            hit["line_end"].as_u64().unwrap_or(0),
                            hit["score"].as_f64().unwrap_or(0.0),
                        );
                    }
                    if let Some(snip) = hit.get("snippet").and_then(Value::as_str) {
                        for line in snip.lines() {
                            println!("     | {line}");
                        }
                    } else if let Some(sig) = hit
                        .get("signature")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        println!("     sig: {sig}");
                    }
                    if let Some(others) = hit.get("other_symbols").and_then(Value::as_array) {
                        for s in others.iter().filter_map(Value::as_str) {
                            if !file_others.contains(&s) {
                                file_others.push(s);
                            }
                        }
                    }
                    if let Some(callers) = hit.get("callers").and_then(Value::as_array) {
                        let cs: Vec<&str> = callers.iter().filter_map(Value::as_str).collect();
                        if !cs.is_empty() {
                            println!("     callers: {}", cs.join(", "));
                        }
                    }
                    if let Some(tests) = hit.get("related_tests").and_then(Value::as_array) {
                        let ts: Vec<&str> = tests.iter().filter_map(Value::as_str).collect();
                        if !ts.is_empty() {
                            println!("     tests: {}", ts.join(", "));
                        }
                    }
                }
                if !file_others.is_empty() {
                    println!("     other candidates: {}", file_others.join(", "));
                }
            }
            if !texts_first {
                print_texts(&texts);
            }
            Ok(())
        }
        CodeSubcommand::Graph {
            symbol,
            repo,
            json: as_json,
        } => {
            let (session_id, client) = resolve_cli_session_and_client();
            let payload = json!({
                "symbol": symbol,
                "repo": repo,
                "session_id": session_id,
                "client": client,
            });
            let raw = client::post("/v1/code/graph", &payload.to_string()).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let val: Value = serde_json::from_str(&raw)?;
            println!("Symbol Graph: {}", val["symbol"].as_str().unwrap_or(""));
            for (label, key) in [
                ("Definitions", "definitions"),
                ("Callers", "callers"),
                ("Callees", "callees"),
                ("Related Tests", "related_tests"),
            ] {
                let items = val[key].as_array().cloned().unwrap_or_default();
                println!("  {label} ({}):", items.len());
                for item in items.iter().take(12) {
                    println!(
                        "    - [{}] {} ({}:L{}-L{})",
                        item["repo"].as_str().unwrap_or(""),
                        item["qualified_name"].as_str().unwrap_or(""),
                        item["file_path"].as_str().unwrap_or(""),
                        item["line_start"].as_u64().unwrap_or(0),
                        item["line_end"].as_u64().unwrap_or(0),
                    );
                }
            }
            Ok(())
        }
        CodeSubcommand::Repos {
            verbose,
            json: as_json,
        } => {
            let endpoint = if verbose {
                "/v1/code/repos?include_files=true"
            } else {
                "/v1/code/repos"
            };
            let raw = client::get(endpoint).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let repos: Vec<Value> = serde_json::from_str(&raw)?;
            println!("Indexed Code Repositories ({}):", repos.len());
            for r in repos {
                println!(
                    "  - {} ({} files, {} symbols) -> {}",
                    r["repo"].as_str().unwrap_or(""),
                    r["file_count"].as_u64().unwrap_or(0),
                    r["symbol_count"].as_u64().unwrap_or(0),
                    r["root"].as_str().unwrap_or(""),
                );
            }
            Ok(())
        }
    }
}

pub async fn run_sessions(cmd: SessionsSubcommand) -> Result<()> {
    match cmd {
        SessionsSubcommand::Index {
            sources,
            projects_roots,
            vault_roots,
            json: as_json,
        } => {
            let cfg = crate::config::load_daemon_config().ok().flatten();
            let mut proj_paths: Vec<String> = projects_roots
                .into_iter()
                .map(|p| crate::config::expand_user_path(&p).display().to_string())
                .collect();
            let mut v_paths: Vec<String> = vault_roots
                .into_iter()
                .map(|p| crate::config::expand_user_path(&p).display().to_string())
                .collect();
            let mut srcs = sources;

            if let Some(c) = cfg {
                if let Some(code_cfg) = c.code {
                    if let Some(r) = code_cfg.workspace_root {
                        proj_paths.push(crate::config::expand_user_path(&r).display().to_string());
                    }
                    for r in code_cfg.workspace_roots {
                        proj_paths.push(crate::config::expand_user_path(&r).display().to_string());
                    }
                    for r in code_cfg.repos {
                        if let Some(parent) = crate::config::expand_user_path(&r).parent() {
                            proj_paths.push(parent.display().to_string());
                        }
                    }
                }
                if let Some(v_cfg) = c.vault {
                    v_paths.push(
                        crate::config::expand_user_path(&v_cfg.root)
                            .display()
                            .to_string(),
                    );
                    for r in v_cfg.roots {
                        v_paths.push(crate::config::expand_user_path(&r).display().to_string());
                    }
                }
                if srcs.is_empty() {
                    if let Some(s_cfg) = c.sessions {
                        srcs = s_cfg.sources;
                    }
                }
            }

            let payload = json!({
                "project_roots": proj_paths,
                "vault_roots": v_paths,
                "sources": srcs,
            });
            let raw = client::post("/v1/sessions/index", &payload.to_string()).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let val: Value = serde_json::from_str(&raw)?;
            println!(
                "Indexed sessions: scanned {} sources ({} updated, {} unchanged) -> {} new/refreshed, {} total sessions",
                val["sources_scanned"].as_u64().unwrap_or(0),
                val["sources_updated"].as_u64().unwrap_or(0),
                val["sources_unchanged"].as_u64().unwrap_or(0),
                val["sessions_indexed"].as_u64().unwrap_or(0),
                val["total_sessions"].as_u64().unwrap_or(0),
            );
            if let Some(map) = val.get("by_agent").and_then(Value::as_object) {
                for (k, v) in map {
                    println!("  {:14} {}", k, v.as_u64().unwrap_or(0));
                }
            }
            Ok(())
        }
        SessionsSubcommand::Search {
            query,
            repo,
            agent,
            file,
            after,
            before,
            since,
            working,
            parent,
            top_level_only,
            exclude_session,
            author_kind,
            limit,
            json: as_json,
        } => {
            let payload = json!({
                "query": query,
                "repo": repo,
                "agent": agent,
                "file": file,
                "after": after,
                "before": before,
                "since": since,
                "working_only": working,
                "parent": parent,
                "top_level_only": top_level_only,
                "exclude_session": exclude_session,
                "author_kind": if author_kind.is_empty() { Value::Null } else { json!(author_kind) },
                "limit": limit,
            });
            let raw = client::post("/v1/sessions/search", &payload.to_string()).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let val: Value = serde_json::from_str(&raw)?;
            let took = val["took_ms"].as_f64().unwrap_or(0.0);
            let hits = val["hits"].as_array().cloned().unwrap_or_default();
            if let Some(warnings) = val.get("warnings").and_then(Value::as_array) {
                for w in warnings.iter().filter_map(warning_message) {
                    eprintln!("Warning: {w}");
                }
            }
            if let Some(notice) = val["notice"].as_str() {
                println!("> Warning: {notice}");
            }
            println!("Agent & Bot Sessions ({}, {:.2} ms):", hits.len(), took);
            for (idx, hit) in hits.iter().enumerate() {
                let cp = hit["checkpoint_id"]
                    .as_str()
                    .map(|c| format!(" [entire:{c}]"))
                    .unwrap_or_default();
                let date = hit["timestamp_iso"]
                    .as_str()
                    .and_then(|s| s.get(..10))
                    .unwrap_or("");
                let mut badges = String::new();
                if hit["working"].as_bool().unwrap_or(false) {
                    badges.push_str(" [working]");
                }
                if hit["archived"].as_bool().unwrap_or(false) {
                    badges.push_str(" [archived]");
                }
                if hit["is_subagent"].as_bool().unwrap_or(false) {
                    badges.push_str(" [subagent]");
                }
                println!(
                    "  {}. [{}|{}] {} ({}){}{} score={:.2}",
                    idx + 1,
                    hit["agent"].as_str().unwrap_or(""),
                    hit["repo"].as_str().unwrap_or(""),
                    hit["title"].as_str().unwrap_or(""),
                    date,
                    cp,
                    badges,
                    hit["score"].as_f64().unwrap_or(0.0),
                );
                println!("     {}", hit["summary"].as_str().unwrap_or(""));
                if let Some(files) = hit["files_touched"].as_array().filter(|a| !a.is_empty()) {
                    let list: Vec<&str> = files.iter().take(5).filter_map(Value::as_str).collect();
                    println!("     files: {}", list.join(", "));
                }
            }
            Ok(())
        }
        SessionsSubcommand::List {
            recent,
            since,
            repo,
            agent,
            working,
            parent,
            top_level_only,
            exclude_session,
            hide_archived,
            limit,
            offset,
            json: as_json,
        } => {
            let payload = json!({
                "recent_days": recent,
                "since": since,
                "repo": repo,
                "agent": agent,
                "working_only": working,
                "parent": parent,
                "top_level_only": top_level_only,
                "exclude_session": exclude_session,
                "include_archived": !hide_archived,
                "limit": limit,
                "offset": offset,
            });
            let raw = client::post("/v1/sessions/list", &payload.to_string()).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let val: Value = serde_json::from_str(&raw)?;
            let took = val["took_ms"].as_f64().unwrap_or(0.0);
            if let Some(warnings) = val.get("warnings").and_then(Value::as_array) {
                for w in warnings.iter().filter_map(warning_message) {
                    eprintln!("Warning: {w}");
                }
            }
            let sessions = val["sessions"].as_array().cloned().unwrap_or_default();
            println!("Recent Sessions ({}, {:.2} ms):", sessions.len(), took);
            for (idx, s) in sessions.iter().enumerate() {
                let date = s["timestamp_iso"]
                    .as_str()
                    .and_then(|d| d.get(..16))
                    .unwrap_or("");
                let mut badges = String::new();
                if let Some(st) = s["status"].as_str().filter(|st| *st != "completed") {
                    badges.push_str(&format!(" [{st}]"));
                } else if s["working"].as_bool().unwrap_or(false) {
                    badges.push_str(" [working]");
                }
                if s["archived"].as_bool().unwrap_or(false) {
                    badges.push_str(" [archived]");
                }
                if s["is_subagent"].as_bool().unwrap_or(false) {
                    badges.push_str(" [subagent]");
                }
                println!(
                    "  {}. [{}|{}] {} ({}){}",
                    idx + 1,
                    s["agent"].as_str().unwrap_or(""),
                    s["repo"].as_str().unwrap_or(""),
                    s["title"].as_str().unwrap_or(""),
                    date,
                    badges,
                );
            }
            Ok(())
        }
        SessionsSubcommand::Show {
            id,
            after_turn,
            tail,
            author_kind,
            limit,
            max_chars,
            json: as_json,
        } => {
            let payload = json!({
                "id": id,
                "after_turn": after_turn,
                "tail": tail,
                "author_kind": if author_kind.is_empty() { Value::Null } else { json!(author_kind) },
                "limit": limit,
                "max_chars": max_chars,
            });
            let raw = client::post("/v1/sessions/show", &payload.to_string()).await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let val: Value = serde_json::from_str(&raw)?;
            let s = &val["session"];
            println!(
                "[{}|{}] {} (turns: {}/{}, {:.2} ms)",
                s["agent"].as_str().unwrap_or(""),
                s["repo"].as_str().unwrap_or(""),
                s["title"].as_str().unwrap_or(""),
                val["returned_turns"].as_u64().unwrap_or(0),
                val["total_turns"].as_u64().unwrap_or(0),
                val["took_ms"].as_f64().unwrap_or(0.0),
            );
            if let Some(cwd) = s["cwd"].as_str() {
                println!("  cwd: {cwd}");
            }
            if let Some(branch) = s["branch"].as_str() {
                println!("  branch: {branch}");
            }
            if let Some(model) = s["model"].as_str() {
                let eff = s["effort"]
                    .as_str()
                    .map(|e| format!(" ({e})"))
                    .unwrap_or_default();
                println!("  model: {model}{eff}");
            }
            for t in val["turns"].as_array().into_iter().flatten() {
                let idx = t["turn_index"].as_u64().unwrap_or(0);
                let role = t["role"].as_str().unwrap_or("?");
                let text = t["text"].as_str().unwrap_or("");
                println!("\n#{idx} [{role}] {text}");
                if let Some(tcs) = t["tool_calls"].as_array() {
                    for tc in tcs {
                        let name = tc["name"].as_str().unwrap_or("tool");
                        let err = if tc["is_error"].as_bool().unwrap_or(false) {
                            " [error]"
                        } else {
                            ""
                        };
                        let inp = tc["input_summary"].as_str().unwrap_or("");
                        println!("  tool: {name}{err} {inp}");
                    }
                    if t["tool_calls_truncated"].as_bool().unwrap_or(false) {
                        let total = t["tool_calls_total"].as_u64().unwrap_or(tcs.len() as u64);
                        println!(
                            "  (... showing {} of {} tool calls in this turn)",
                            tcs.len(),
                            total
                        );
                    }
                }
            }
            if let Some(next) = val["next_after_turn"].as_u64() {
                println!("\n-- more turns available: pass --after-turn {next}");
            }
            Ok(())
        }
        SessionsSubcommand::Stats { json: as_json } => {
            let raw = client::get("/v1/sessions/stats").await?;
            if as_json {
                println!("{raw}");
                return Ok(());
            }
            let val: Value = serde_json::from_str(&raw)?;
            println!(
                "Indexed Sessions: {} total across {} tracked sources",
                val["total_sessions"].as_u64().unwrap_or(0),
                val["tracked_sources"].as_u64().unwrap_or(0),
            );
            if let Some(map) = val.get("by_agent").and_then(Value::as_object) {
                for (k, v) in map {
                    println!("  {:14} {}", k, v.as_u64().unwrap_or(0));
                }
            }
            Ok(())
        }
    }
}
