use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

mod client;
mod commands;
mod config;
mod vault;

#[derive(Parser)]
#[command(
    name = "memento",
    about = "Memento CLI — semantic memory for AI agents",
    version = env!("MEMENTO_BUILD_VERSION"),
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum QueryOutput {
    Human,
    Json,
    Compact,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum GraphView {
    Vault,
    Code,
    All,
}

#[derive(Subcommand)]
enum Commands {
    /// High-speed full-text & eigenvector hybrid vault search (vs replacement)
    #[command(visible_aliases = ["vault", "vs"])]
    Search(Box<vault::Args>),
    /// Generate initial daemon and vault sync config
    #[command(visible_alias = "onboard")]
    Init {
        /// Platform preset: auto, mac, linux, windows
        #[arg(long, default_value = "auto")]
        preset: String,
        /// Vault root path to create or reuse
        #[arg(long)]
        vault_root: Option<String>,
        /// Projects / code workspace root path to create or reuse
        #[arg(long, visible_alias = "workspace-root")]
        projects_root: Option<String>,
        /// Default sync interval stored in daemon config
        #[arg(long, default_value = "5m")]
        schedule: String,
        /// Overwrite changed config files instead of reusing them
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Write configuration without launching a foreground-independent daemon
        #[arg(long)]
        configure_only: bool,
        /// Discover OS folders, cloud drives, and sources without creating directories or writing configs
        #[arg(long)]
        discover: bool,
        /// Emit machine-readable JSON (ideal for Aginus onboarding & permission prompts)
        #[arg(long)]
        json: bool,
    },
    /// Validate config, feeder paths, and runtime health
    Doctor,
    /// Import sessions or files into memory
    Import {
        /// Source: claude, codex, file, folder, obsidian
        source: String,
        /// Path (required for file/folder)
        path: Option<String>,
        /// Emit the daemon response as JSON
        #[arg(long)]
        json: bool,
    },
    /// Sync an existing source without duplicating content
    Sync {
        /// Source: claude, codex, file, folder, obsidian
        source: String,
        /// Path (required for file/folder/obsidian)
        path: Option<String>,
        /// Emit the daemon response as JSON
        #[arg(long)]
        json: bool,
    },
    /// Query your memories
    Query {
        /// Question or search query
        question: String,
        /// Max results
        #[arg(short, long, default_value = "5")]
        limit: usize,
        /// Output for humans, complete JSON, or token-efficient compact JSON
        #[arg(long, value_enum, default_value_t = QueryOutput::Human)]
        output: QueryOutput,
        /// Shorthand for `--output json` (emits unified `/v1/vault/search` JSON DTO)
        #[arg(long, default_value_t = false)]
        json: bool,
        /// Maximum characters of evidence per result in compact output
        #[arg(long, default_value_t = 800)]
        max_content_chars: usize,
    },
    /// Show memory status
    Status {
        /// Check the running daemon without starting one
        #[arg(long)]
        no_start: bool,
        /// Emit the daemon response as JSON
        #[arg(long)]
        json: bool,
    },
    /// Recompute eigenvectors (learn from ingested data)
    Learn {
        /// Emit the daemon response as JSON
        #[arg(long)]
        json: bool,
    },
    /// Build a token-budgeted preflight context pack (handoffs, pitfalls, code symbols, commands, decisions)
    Preflight(commands::ops::PreflightArgs),
    /// Match an error message or stack trace against known fixes and related code symbols
    Diagnose(commands::ops::DiagnoseArgs),
    /// Store a verified operational memory (command, tool_recipe, error_fix, decision, env_fact, preference, handoff)
    Remember(commands::ops::RememberArgs),
    /// Save an active working checkpoint for the next agent or session
    Handoff(commands::ops::HandoffArgs),
    /// Inspect, search, or check statistics for operational memory and tool cache
    Ops {
        #[command(subcommand)]
        command: commands::ops::OpsSubcommand,
    },
    /// Structural code memory (Tree-sitter AST symbol index, search, and call/test graph)
    Code {
        #[command(subcommand)]
        command: commands::ops::CodeSubcommand,
    },
    /// Agent & bot session trace memory (T3, Aginus, Entire, Claude, Codex, Droid, Pi, OpenClaw, Antigravity)
    Sessions {
        #[command(subcommand)]
        command: commands::ops::SessionsSubcommand,
    },
    /// Emit unified knowledge graph snapshot (views: vault, code, all — v2 schema)
    Graph {
        /// Path to the Markdown vault root directory (default: [vault].root in daemon.toml)
        #[arg(long)]
        vault: Option<std::path::PathBuf>,
        /// Path to a project repository directory for `--view code` (or direct code graph)
        #[arg(long)]
        code: Option<std::path::PathBuf>,
        /// Path to the projects workspace directory for `--view all` (default: [code].workspace_root in daemon.toml)
        #[arg(long)]
        projects: Option<std::path::PathBuf>,
        /// Graph view: vault (notes/wikilinks/hygiene), code (repo modules+docs), or all (vault + project hubs)
        #[arg(long, value_enum)]
        view: Option<GraphView>,
        /// Maximum nodes to emit in the snapshot (vault default: unlimited; code default: 120)
        #[arg(long)]
        max_nodes: Option<usize>,
        /// Skip hygiene suggestion calculation for faster graph generation
        #[arg(long)]
        no_hygiene: bool,
        /// Bypass the incremental per-file cache and parse all notes fresh
        #[arg(long)]
        no_cache: bool,
        /// Emit strict JSON conforming to vault-graph.schema.json
        #[arg(long)]
        json: bool,
    },
    /// List orphan Markdown note IDs (inDegree == 0 && outDegree == 0) in a vault
    Orphans {
        /// Path to the Markdown vault root directory (default: [vault].root in daemon.toml)
        #[arg(long)]
        vault: Option<std::path::PathBuf>,
        /// Bypass the incremental per-file cache
        #[arg(long)]
        no_cache: bool,
        /// Emit JSON array of orphan node IDs
        #[arg(long)]
        json: bool,
    },
    /// Generate safe vault hygiene suggestions (link_orphan, create_moc, promote_session_note)
    Hygiene {
        /// Path to the Markdown vault root directory (default: [vault].root in daemon.toml)
        #[arg(long)]
        vault: Option<std::path::PathBuf>,
        /// Bypass the incremental per-file cache
        #[arg(long)]
        no_cache: bool,
        /// Emit JSON array of hygiene suggestions
        #[arg(long)]
        json: bool,
    },
    /// Report CLI version, supported commands, options, and graph schema capabilities
    Capabilities {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Inspect local ML models (BM25-only vs hybrid) or download models with consent and progress
    Models {
        #[command(subcommand)]
        command: commands::ops::ModelsSubcommand,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Search(args) => vault::run(*args).await,
        Commands::Init {
            preset,
            vault_root,
            projects_root,
            schedule,
            force,
            configure_only,
            discover,
            json,
        } => {
            commands::init::run(
                &preset,
                vault_root.as_deref(),
                projects_root.as_deref(),
                &schedule,
                force,
                configure_only,
                discover,
                json,
            )
            .await
        }
        Commands::Status {
            json,
            no_start: true,
        } => commands::status::run(json).await,
        Commands::Doctor => commands::doctor::run().await,
        Commands::Graph {
            vault,
            code,
            projects,
            view,
            max_nodes,
            no_hygiene,
            no_cache,
            json,
        } => {
            let resolved_view = view.unwrap_or_else(|| {
                if code.is_some() && vault.is_none() {
                    GraphView::Code
                } else if projects.is_some() {
                    GraphView::All
                } else {
                    GraphView::Vault
                }
            });
            let cfg = config::load_daemon_config().ok().flatten();
            let resolve_vault = || -> Result<std::path::PathBuf> {
                if let Some(v) = &vault {
                    return Ok(v.clone());
                }
                if let Some(root) = cfg.as_ref().and_then(|c| c.vault.as_ref()).map(|v| &v.root) {
                    return Ok(config::expand_user_path(root));
                }
                anyhow::bail!(
                    "--vault <PATH> is required (or configure [vault].root in daemon.toml)"
                )
            };
            let resolve_projects = || -> Result<std::path::PathBuf> {
                if let Some(p) = &projects {
                    return Ok(p.clone());
                }
                if let Some(root) = cfg
                    .as_ref()
                    .and_then(|c| c.code.as_ref())
                    .and_then(|c| c.workspace_root.as_deref())
                {
                    return Ok(config::expand_user_path(root));
                }
                anyhow::bail!(
                    "--projects <PATH> is required for --view all (or configure [code].workspace_root in daemon.toml)"
                )
            };

            let vault_opts = libmemento::vault_graph::VaultGraphOptions {
                max_nodes,
                include_hygiene: !no_hygiene,
                use_cache: !no_cache,
                cache_dir: None,
            };

            let snap = match resolved_view {
                GraphView::Vault => libmemento::vault_graph::build_vault_graph_with_options(
                    &resolve_vault()?,
                    &vault_opts,
                )?,
                GraphView::Code => {
                    let target = code.or(vault).ok_or_else(|| {
                        anyhow::anyhow!("--code <REPO_PATH> is required for --view code")
                    })?;
                    libmemento::vault_graph::build_code_graph(&target, max_nodes.unwrap_or(120))?
                }
                GraphView::All => libmemento::vault_graph::build_unified_graph_with_options(
                    &resolve_vault()?,
                    &resolve_projects()?,
                    &vault_opts,
                )?,
            };

            if json {
                use std::io::{BufWriter, Write};
                let stdout = std::io::stdout();
                let mut writer = BufWriter::with_capacity(64 * 1024, stdout.lock());
                serde_json::to_writer(&mut writer, &snap)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            } else {
                let trunc_note = if snap.truncated == Some(true) {
                    format!(
                        " (truncated from {} nodes, {} edges)",
                        snap.total_nodes.unwrap_or(snap.nodes.len() as u64),
                        snap.total_edges.unwrap_or(snap.edges.len() as u64)
                    )
                } else {
                    String::new()
                };
                println!(
                    "Memento Graph ({:?} · {}) · {} nodes · {} edges · {} orphans · {} hygiene{}",
                    resolved_view,
                    snap.vault_root,
                    snap.nodes.len(),
                    snap.edges.len(),
                    snap.orphan_node_ids.len(),
                    snap.hygiene_suggestions.len(),
                    trunc_note,
                );
            }
            Ok(())
        }
        Commands::Orphans {
            vault,
            no_cache,
            json,
        } => {
            let resolved_vault = resolve_configured_vault(vault)?;
            let orphans = libmemento::vault_graph::list_vault_orphans(&resolved_vault, !no_cache)?;
            if json {
                println!("{}", serde_json::to_string(&orphans)?);
            } else {
                for id in &orphans {
                    println!("{id}");
                }
            }
            Ok(())
        }
        Commands::Hygiene {
            vault,
            no_cache,
            json,
        } => {
            let resolved_vault = resolve_configured_vault(vault)?;
            let snap = libmemento::vault_graph::build_vault_graph_with_options(
                &resolved_vault,
                &libmemento::vault_graph::VaultGraphOptions {
                    max_nodes: None,
                    include_hygiene: true,
                    use_cache: !no_cache,
                    cache_dir: None,
                },
            )?;
            if json {
                println!("{}", serde_json::to_string(&snap.hygiene_suggestions)?);
            } else {
                for s in &snap.hygiene_suggestions {
                    println!("- [{}] {} — {}", s.action, s.node_id, s.summary);
                }
            }
            Ok(())
        }
        Commands::Models { command } => commands::ops::run_models(command).await,
        Commands::Capabilities { json } => {
            let socket_path = client::endpoint_description();
            let payload = serde_json::json!({
                "version": env!("CARGO_PKG_VERSION"),
                "buildVersion": env!("MEMENTO_BUILD_VERSION"),
                "gitCommit": env!("MEMENTO_GIT_COMMIT"),
                "apiVersion": 1,
                "minClientCompat": "0.5.0",
                "socket_path": socket_path,
                "schemaVersion": libmemento::vault_graph::SCHEMA_VERSION,
                "schemaId": libmemento::vault_graph::SCHEMA_ID,
                "endpoints": [
                    "GET /v1/health",
                    "GET /v1/capabilities",
                    "GET /v1/status",
                    "POST /v1/vault/search",
                    "POST /v1/graph",
                    "POST /v1/vault/orphans",
                    "POST /v1/vault/hygiene",
                    "POST /v1/document",
                    "POST /v1/code/search",
                    "POST /v1/code/graph",
                    "GET /v1/code/repos",
                    "POST /v1/code/index",
                    "POST /v1/code/index-workspace",
                    "POST /v1/code/backfill",
                    "POST /v1/preflight",
                    "POST /v1/sessions/index",
                    "POST /v1/sessions/list",
                    "POST /v1/sessions/search",
                    "POST /v1/sessions/show",
                    "GET /v1/sessions/stats",
                    "POST /v1/ops/list",
                    "POST /v1/ops/search",
                    "POST /v1/ops/diagnose",
                    "POST /v1/ops/remember",
                    "POST /v1/ops/handoff",
                    "GET /v1/ops/stats",
                    "POST /v1/ingest",
                    "POST /v1/import",
                    "POST /v1/sync",
                    "POST /v1/learn",
                    "POST /v1/runtime/unload-models"
                ],
                "commands": {
                    "graph": {
                        "options": [
                            "--vault", "--code", "--projects", "--view",
                            "--max-nodes", "--no-hygiene", "--no-cache", "--json"
                        ],
                        "views": ["vault", "code", "all"]
                    },
                    "orphans": {
                        "options": ["--vault", "--no-cache", "--json"]
                    },
                    "hygiene": {
                        "options": ["--vault", "--no-cache", "--json"]
                    },
                    "search": {
                        "options": ["--vault", "--path", "--query", "--mode", "--semantic", "--limit", "--offset", "--json"]
                    },
                    "query": {
                        "options": ["--limit", "--output", "--max-content-chars", "--json"]
                    },
                    "preflight": {
                        "options": [
                            "--repo", "--budget", "--format", "--no-code", "--no-vault",
                            "--top-level-only", "--exclude-session", "--verbose", "--json"
                        ]
                    },
                    "diagnose": {
                        "options": ["--repo", "--limit", "--json"]
                    },
                    "remember": {
                        "options": ["--title", "--content", "--repo", "--command", "--error-sig", "--file", "--symbol", "--decision-id", "--tags", "--fingerprint", "--json"]
                    },
                    "handoff": {
                        "options": ["--title", "--content", "--repo", "--tags", "--json"]
                    },
                    "ops": {
                        "subcommands": ["list", "search", "stats"],
                        "options": ["--kind", "--repo", "--offset", "--limit", "--json"]
                    },
                    "status": {
                        "options": ["--no-start", "--json"]
                    },
                    "onboard": {
                        "options": [
                            "--preset", "--vault-root", "--projects-root",
                            "--discover", "--configure-only", "--force", "--json"
                        ]
                    },
                    "sessions": {
                        "subcommands": ["index", "search", "list", "show", "stats"],
                        "options": [
                            "--recent", "--since", "--working", "--parent", "--hide-archived",
                            "--top-level-only", "--exclude-subagents", "--exclude-session",
                            "--author-kind", "--tail", "--last",
                            "--offset", "--after-turn", "--limit", "--max-chars", "--repo",
                            "--agent", "--json"
                        ]
                    },
                    "code": {
                        "subcommands": ["index", "search", "graph", "repos"],
                        "options": ["--repo", "--kind", "--include-tests", "--limit", "--verbose", "--json"]
                    },
                    "models": {
                        "subcommands": ["status", "download", "prune"],
                        "options": ["--model", "--dry-run", "--yes", "--json"]
                    },
                    "capabilities": {
                        "options": ["--json"]
                    }
                },
                "features": {
                    "v1Api": true,
                    "unboundedVaultGraph": true,
                    "truncationMetadata": true,
                    "stableUniqueNodeIds": true,
                    "incrementalCache": true,
                    "parallelVaultScan": true,
                    "invertedIndexHygiene": true,
                    "lossyUtf8WithWarnings": true,
                    "obsidianCodeBlockExclusion": true,
                    "obsidianFrontmatterAliases": true,
                    "obsidianFrontmatterTitleAndMultilineTags": true,
                    "markdownRelativeLinks": true,
                    "consentModelDownloads": true,
                    "bm25OnlyNoDownloadMode": true,
                    "autoVectorBackfill": true,
                    "nonBlockingSessionRefresh": true,
                    "freshnessBoost": true,
                    "serverSideSessionExclusions": true,
                    "readonlyHttpToken": true,
                    "modelIdleUnload": true,
                    "runtimeUnloadModels": true,
                    "structuredWarnings": true,
                    "neutralEnglishI18n": true,
                    "sessionsTail": true,
                    "sessionsAuthorKindFilter": true,
                    "compactCodeRepos": true
                }
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!(
                    "memento {} (api v1, vault-graph schema v{})",
                    env!("MEMENTO_BUILD_VERSION"),
                    libmemento::vault_graph::SCHEMA_VERSION
                );
                println!("Run `memento capabilities --json` for full machine-readable contract.");
            }
            Ok(())
        }
        command => {
            client::ensure_daemon_running(std::time::Duration::from_secs(90)).await?;
            match command {
                Commands::Sync { source, path, json } => {
                    commands::sync::run(&source, path.as_deref(), json).await
                }
                Commands::Query {
                    question,
                    limit,
                    output,
                    json,
                    max_content_chars,
                } => {
                    let effective_output = if json { QueryOutput::Json } else { output };
                    commands::query::run(&question, limit, effective_output, max_content_chars)
                        .await
                }
                Commands::Status { json, .. } => commands::status::run(json).await,
                Commands::Learn { json } => commands::learn::run(json).await,
                Commands::Import { source, path, json } => {
                    commands::import::run(&source, path.as_deref(), json).await
                }
                Commands::Preflight(args) => commands::ops::run_preflight(args).await,
                Commands::Diagnose(args) => commands::ops::run_diagnose(args).await,
                Commands::Remember(args) => commands::ops::run_remember(args).await,
                Commands::Handoff(args) => commands::ops::run_handoff(args).await,
                Commands::Ops { command } => commands::ops::run_ops(command).await,
                Commands::Code { command } => commands::ops::run_code(command).await,
                Commands::Sessions { command } => commands::ops::run_sessions(command).await,
                Commands::Doctor
                | Commands::Search(_)
                | Commands::Graph { .. }
                | Commands::Orphans { .. }
                | Commands::Hygiene { .. }
                | Commands::Capabilities { .. }
                | Commands::Models { .. }
                | Commands::Init { .. } => unreachable!(),
            }
        }
    }
}

fn resolve_configured_vault(explicit: Option<std::path::PathBuf>) -> Result<std::path::PathBuf> {
    if let Some(v) = explicit {
        return Ok(v);
    }
    if let Some(root) = config::load_daemon_config()
        .ok()
        .flatten()
        .and_then(|c| c.vault)
        .map(|v| v.root)
        .filter(|s| !s.trim().is_empty())
    {
        return Ok(config::expand_user_path(&root));
    }
    anyhow::bail!("--vault <PATH> is required (or configure [vault].root in daemon.toml)")
}
