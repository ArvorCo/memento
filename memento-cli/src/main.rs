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
    version = env!("CARGO_PKG_VERSION"),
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
    /// Emit unified knowledge graph snapshot (views: vault, code, all — Aginus v2 schema)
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
        /// Maximum nodes for `--view code` repo graph (default 120)
        #[arg(long, default_value_t = 120)]
        max_nodes: usize,
        /// Emit strict JSON conforming to vault-graph.schema.json
        #[arg(long)]
        json: bool,
    },
    /// List orphan Markdown note IDs (inDegree == 0 && outDegree == 0) in a vault
    Orphans {
        /// Path to the Markdown vault root directory
        #[arg(long)]
        vault: std::path::PathBuf,
        /// Emit JSON array of orphan node IDs
        #[arg(long)]
        json: bool,
    },
    /// Generate safe vault hygiene suggestions (link_orphan, create_moc, promote_session_note)
    Hygiene {
        /// Path to the Markdown vault root directory
        #[arg(long)]
        vault: std::path::PathBuf,
        /// Emit JSON array of hygiene suggestions
        #[arg(long)]
        json: bool,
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
        } => {
            commands::init::run(
                &preset,
                vault_root.as_deref(),
                projects_root.as_deref(),
                &schedule,
                force,
                configure_only,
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

            let snap = match resolved_view {
                GraphView::Vault => libmemento::vault_graph::build_vault_graph(&resolve_vault()?)?,
                GraphView::Code => {
                    let target = code.or(vault).ok_or_else(|| {
                        anyhow::anyhow!("--code <REPO_PATH> is required for --view code")
                    })?;
                    libmemento::vault_graph::build_code_graph(&target, max_nodes)?
                }
                GraphView::All => libmemento::vault_graph::build_unified_graph(
                    &resolve_vault()?,
                    &resolve_projects()?,
                )?,
            };

            if json {
                println!("{}", serde_json::to_string(&snap)?);
            } else {
                println!(
                    "Memento Graph ({:?} · {}) · {} nodes · {} edges · {} orphans · {} hygiene",
                    resolved_view,
                    snap.vault_root,
                    snap.nodes.len(),
                    snap.edges.len(),
                    snap.orphan_node_ids.len(),
                    snap.hygiene_suggestions.len()
                );
            }
            Ok(())
        }
        Commands::Orphans { vault, json } => {
            let snap = libmemento::vault_graph::build_vault_graph(&vault)?;
            if json {
                println!("{}", serde_json::to_string(&snap.orphan_node_ids)?);
            } else {
                for id in &snap.orphan_node_ids {
                    println!("{id}");
                }
            }
            Ok(())
        }
        Commands::Hygiene { vault, json } => {
            let snap = libmemento::vault_graph::build_vault_graph(&vault)?;
            if json {
                println!("{}", serde_json::to_string(&snap.hygiene_suggestions)?);
            } else {
                for s in &snap.hygiene_suggestions {
                    println!("- [{}] {} — {}", s.action, s.node_id, s.summary);
                }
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
                    max_content_chars,
                } => commands::query::run(&question, limit, output, max_content_chars).await,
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
                | Commands::Hygiene { .. } => unreachable!(),
                Commands::Init { .. } => unreachable!(),
            }
        }
    }
}
