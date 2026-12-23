use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use colored::Colorize;
use serde::Serialize;

use crate::client;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Auto,
    Mac,
    Linux,
    Windows,
}

impl Preset {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "auto" => Ok(Self::Auto),
            "mac" => Ok(Self::Mac),
            "linux" => Ok(Self::Linux),
            "windows" => Ok(Self::Windows),
            other => Err(anyhow::anyhow!(
                "unsupported preset `{other}`; expected auto|mac|linux|windows"
            )),
        }
    }

    fn detect() -> Self {
        if cfg!(target_os = "macos") {
            Self::Mac
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Linux
        }
    }

    fn resolve(self) -> Self {
        match self {
            Self::Auto => Self::detect(),
            other => other,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mac => "mac",
            Self::Linux => "linux",
            Self::Windows => "windows",
        }
    }
}

#[derive(Debug, Clone)]
struct SourceToggle {
    path: PathBuf,
    enabled_by_default: bool,
}

#[derive(Debug, Clone)]
struct VaultSyncRunnerPlan {
    command: Vec<String>,
    working_dir: Option<PathBuf>,
}

impl VaultSyncRunnerPlan {
    fn is_available(&self) -> bool {
        !self.command.is_empty()
    }
}

#[derive(Debug, Clone, Serialize)]
struct CloudDrive {
    provider: String,
    path: PathBuf,
    exists: bool,
}

#[derive(Debug, Clone, Serialize)]
struct PermissionHint {
    kind: String,
    path: PathBuf,
    reason: String,
}

#[derive(Debug, Clone)]
struct InitPlan {
    preset: Preset,
    home_dir: PathBuf,
    data_dir: PathBuf,
    config_dir: PathBuf,
    vault_root: PathBuf,
    sync_state_dir: PathBuf,
    daemon_config_path: PathBuf,
    vault_sync_config_path: PathBuf,
    schedule_interval: String,
    documents_root: Option<PathBuf>,
    desktop_root: Option<PathBuf>,
    downloads_root: PathBuf,
    workspace_root: PathBuf,
    cloud_drives: Vec<CloudDrive>,
    vault_sync_runner: VaultSyncRunnerPlan,
    codex: SourceToggle,
    droid: SourceToggle,
    claude: SourceToggle,
    t3: SourceToggle,
    hermes: SourceToggle,
    openclaw: SourceToggle,
    aginus: SourceToggle,
    chatgpt: SourceToggle,
    whatsapp: SourceToggle,
    icloud_root: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteOutcome {
    Created,
    Updated,
    Reused,
}

#[allow(clippy::too_many_arguments)]
pub async fn run(
    preset: &str,
    vault_root: Option<&str>,
    projects_root: Option<&str>,
    schedule: &str,
    force: bool,
    configure_only: bool,
    discover: bool,
    json: bool,
) -> Result<()> {
    let requested_preset = Preset::parse(preset)?;
    let plan = build_plan(requested_preset, vault_root, projects_root, schedule)?;
    super::doctor::parse_interval(schedule)?;

    if discover {
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&build_report(&plan, "discover", None, None))?
            );
        } else {
            print_discovery_human(&plan);
        }
        return Ok(());
    }

    fs::create_dir_all(&plan.config_dir)?;
    fs::create_dir_all(&plan.vault_root)?;
    fs::create_dir_all(&plan.workspace_root)?;
    fs::create_dir_all(&plan.sync_state_dir)?;

    let daemon_outcome = write_if_needed(
        &plan.daemon_config_path,
        &render_daemon_config(&plan),
        force,
    )?;
    let feeder_outcome = write_if_needed(
        &plan.vault_sync_config_path,
        &render_vault_sync_config(&plan),
        force,
    )?;

    if json {
        if !configure_only {
            let _ = client::ensure_daemon_running(std::time::Duration::from_secs(30)).await;
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&build_report(
                &plan,
                "configured",
                Some(daemon_outcome),
                Some(feeder_outcome),
            ))?
        );
        return Ok(());
    }

    println!("{}", "Memento Onboarding".bold().cyan());
    println!("{}", "-".repeat(52));
    println!(
        "  {:<18} {}",
        "Preset:".dimmed(),
        plan.preset.as_str().bold()
    );
    if let Some(docs) = &plan.documents_root {
        println!(
            "  {:<18} {}",
            "Documents Dir:".dimmed(),
            docs.display().to_string().bold()
        );
    }
    println!(
        "  {:<18} {}",
        "Vault Root:".dimmed(),
        plan.vault_root.display().to_string().bold()
    );
    println!(
        "  {:<18} {}",
        "Projects Root:".dimmed(),
        plan.workspace_root.display().to_string().bold()
    );
    println!(
        "  {:<18} {}",
        "Schedule:".dimmed(),
        format!("every {}", plan.schedule_interval).bold()
    );
    println!(
        "  {:<18} {} ({})",
        "Daemon Config:".dimmed(),
        plan.daemon_config_path.display().to_string().bold(),
        describe_outcome(daemon_outcome)
    );
    println!(
        "  {:<18} {} ({})",
        "Vault Config:".dimmed(),
        plan.vault_sync_config_path.display().to_string().bold(),
        describe_outcome(feeder_outcome)
    );
    println!("{}", "-".repeat(52));
    println!("{}", "Detected Sources".bold().yellow());
    print_source("Codex", &plan.codex);
    print_source("Claude", &plan.claude);
    print_source("Droid", &plan.droid);
    print_source("T3 Code", &plan.t3);
    print_source("Hermes", &plan.hermes);
    print_source("OpenClaw", &plan.openclaw);
    print_source("Aginus", &plan.aginus);
    print_source("ChatGPT", &plan.chatgpt);
    print_source("WhatsApp", &plan.whatsapp);
    for drive in &plan.cloud_drives {
        println!(
            "  {:<12} {}  {}",
            format!("{}:", drive.provider).dimmed(),
            if drive.exists {
                "available".green().bold()
            } else {
                "disabled".yellow().bold()
            },
            drive.path.display()
        );
    }

    if configure_only {
        return Ok(());
    }

    match client::ensure_daemon_running(std::time::Duration::from_secs(30)).await {
        Ok(()) => println!(
            "\n{} {}",
            "OK".green().bold(),
            "Daemon reachable. Run `memento doctor` and `memento status` next.".bold()
        ),
        Err(err) => println!(
            "\n{} daemon was not started automatically: {}",
            "WARN".yellow().bold(),
            err
        ),
    }

    println!(
        "  Feeder Runner: {}",
        format_runner_command(
            &plan.vault_sync_runner,
            &plan.vault_sync_config_path,
            "run-all"
        )
        .bold()
    );
    println!("  Next learn run: {}", "memento learn".bold());

    Ok(())
}

fn build_plan(
    requested_preset: Preset,
    vault_root: Option<&str>,
    projects_root: Option<&str>,
    schedule: &str,
) -> Result<InitPlan> {
    let home = dirs::home_dir().context("Could not determine home directory for onboarding")?;
    let data_dir = std::env::var_os("MEMENTO_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".memento"));
    let config_dir = data_dir.join("config");
    let preset = requested_preset.resolve();
    let vault_root = vault_root
        .map(crate::config::expand_user_path)
        .unwrap_or_else(|| default_vault_root(&home, preset));
    let sync_state_dir = data_dir.join("sync");
    let daemon_config_path = config_dir.join("daemon.toml");
    let vault_sync_config_path = config_dir.join("vault_sync.toml");
    let documents_root = resolve_documents_root(&home, preset);
    let desktop_root = resolve_desktop_root(&home, preset);
    let downloads_root = resolve_downloads_root(&home, preset);
    let workspace_root = projects_root
        .map(crate::config::expand_user_path)
        .unwrap_or_else(|| default_workspace_root(&home, preset));
    let cloud_drives = detect_cloud_drives(&home, preset);
    let icloud_root = cloud_drives
        .iter()
        .find(|d| d.provider == "icloud")
        .map(|d| d.path.clone());

    Ok(InitPlan {
        preset,
        home_dir: home.clone(),
        data_dir,
        config_dir,
        vault_root,
        sync_state_dir,
        daemon_config_path,
        vault_sync_config_path,
        schedule_interval: schedule.to_string(),
        documents_root,
        desktop_root,
        downloads_root: downloads_root.clone(),
        workspace_root,
        cloud_drives,
        vault_sync_runner: resolve_vault_sync_runner(),
        codex: detect_source(home.join(".codex").join("sessions")),
        droid: detect_source(home.join(".factory").join("sessions")),
        claude: detect_source(home.join(".claude").join("projects")),
        t3: detect_source(home.join(".t3").join("userdata").join("statev2.sqlite")),
        hermes: detect_source(home.join(".hermes").join("state.db")),
        openclaw: detect_source(home.join(".openclaw").join("agents")),
        aginus: detect_aginus_source(&home),
        chatgpt: detect_source(downloads_root.join("chatgpt-export")),
        whatsapp: detect_whatsapp_source(downloads_root),
        icloud_root,
    })
}

/// Resolve the user's real OS Documents folder across macOS, Windows (including OneDrive
/// Known Folder redirection), and Linux (including localized XDG dirs like `~/Documentos`).
fn resolve_documents_root(home: &Path, preset: Preset) -> Option<PathBuf> {
    if preset == Preset::detect() {
        if let Some(native) = dirs::document_dir() {
            if native.exists() {
                return Some(native);
            }
        }
    }
    resolve_documents_root_for_home(home, preset)
}

fn resolve_documents_root_for_home(home: &Path, preset: Preset) -> Option<PathBuf> {
    match preset {
        Preset::Linux => {
            if let Some(xdg) = read_xdg_user_dir(home, "XDG_DOCUMENTS_DIR") {
                if xdg.exists() {
                    return Some(xdg);
                }
            }
            preferred_existing(home, &["Documents", "Documentos", "Dokumente", "Documenti"])
        }
        Preset::Windows => {
            for env_key in ["OneDriveCommercial", "OneDriveConsumer", "OneDrive"] {
                if let Some(od) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
                    let od_root = PathBuf::from(od);
                    for sub in ["Documents", "Documentos"] {
                        let candidate = od_root.join(sub);
                        if candidate.exists() {
                            return Some(candidate);
                        }
                    }
                }
            }
            preferred_existing(
                home,
                &[
                    "OneDrive/Documents",
                    "OneDrive/Documentos",
                    "Documents",
                    "Documentos",
                ],
            )
        }
        Preset::Mac | Preset::Auto => preferred_existing(home, &["Documents", "Documentos"]),
    }
}

fn resolve_desktop_root(home: &Path, preset: Preset) -> Option<PathBuf> {
    if preset == Preset::detect() {
        if let Some(native) = dirs::desktop_dir() {
            if native.exists() {
                return Some(native);
            }
        }
    }
    resolve_desktop_root_for_home(home, preset)
}

fn resolve_desktop_root_for_home(home: &Path, preset: Preset) -> Option<PathBuf> {
    match preset {
        Preset::Linux => {
            if let Some(xdg) = read_xdg_user_dir(home, "XDG_DESKTOP_DIR") {
                if xdg.exists() {
                    return Some(xdg);
                }
            }
            preferred_existing(
                home,
                &[
                    "Desktop",
                    "Área de Trabalho",
                    "Escritorio",
                    "Schreibtisch",
                    "Bureau",
                ],
            )
        }
        Preset::Windows => {
            for env_key in ["OneDriveCommercial", "OneDriveConsumer", "OneDrive"] {
                if let Some(od) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
                    let od_root = PathBuf::from(od);
                    for sub in ["Desktop", "Área de Trabalho", "Escritorio"] {
                        let candidate = od_root.join(sub);
                        if candidate.exists() {
                            return Some(candidate);
                        }
                    }
                }
            }
            preferred_existing(
                home,
                &[
                    "OneDrive/Desktop",
                    "OneDrive/Área de Trabalho",
                    "Desktop",
                    "Área de Trabalho",
                ],
            )
        }
        Preset::Mac | Preset::Auto => preferred_existing(home, &["Desktop"]),
    }
}

fn resolve_downloads_root(home: &Path, preset: Preset) -> PathBuf {
    if preset == Preset::detect() {
        if let Some(native) = dirs::download_dir() {
            if native.exists() {
                return native;
            }
        }
    }
    if preset == Preset::Linux {
        if let Some(xdg) = read_xdg_user_dir(home, "XDG_DOWNLOAD_DIR") {
            if xdg.exists() {
                return xdg;
            }
        }
    }
    preferred_existing(home, &["Downloads", "Descargas", "Téléchargements"])
        .unwrap_or_else(|| home.join("Downloads"))
}

/// Parse `~/.config/user-dirs.dirs` for an XDG user directory entry such as
/// `XDG_DOCUMENTS_DIR="$HOME/Documentos"`.
fn read_xdg_user_dir(home: &Path, key: &str) -> Option<PathBuf> {
    let config_file = home.join(".config").join("user-dirs.dirs");
    let content = fs::read_to_string(config_file).ok()?;
    parse_xdg_user_dir(&content, home, key)
}

fn parse_xdg_user_dir(content: &str, home: &Path, key: &str) -> Option<PathBuf> {
    let prefix = format!("{key}=");
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(rest) = line.strip_prefix(&prefix) else {
            continue;
        };
        let value = rest.trim().trim_matches('"').trim_matches('\'');
        if value.is_empty() {
            continue;
        }
        if let Some(rel) = value.strip_prefix("$HOME/") {
            return Some(home.join(rel));
        }
        if value == "$HOME" {
            return Some(home.to_path_buf());
        }
        return Some(PathBuf::from(value));
    }
    None
}

fn detect_cloud_drives(home: &Path, preset: Preset) -> Vec<CloudDrive> {
    let mut drives = Vec::new();
    match preset {
        Preset::Mac => {
            let icloud = home.join("Library/Mobile Documents/com~apple~CloudDocs");
            drives.push(CloudDrive {
                provider: "icloud".to_string(),
                exists: icloud.exists(),
                path: icloud,
            });
            let cloud_storage = home.join("Library/CloudStorage");
            if let Ok(entries) = fs::read_dir(&cloud_storage) {
                let mut found: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                found.sort();
                for path in found {
                    let name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or_default()
                        .to_lowercase();
                    let provider = if name.starts_with("onedrive") {
                        "onedrive"
                    } else if name.starts_with("googledrive") {
                        "google_drive"
                    } else if name.starts_with("dropbox") {
                        "dropbox"
                    } else {
                        continue;
                    };
                    drives.push(CloudDrive {
                        provider: provider.to_string(),
                        exists: true,
                        path,
                    });
                }
            }
        }
        Preset::Windows => {
            let onedrive = ["OneDriveCommercial", "OneDriveConsumer", "OneDrive"]
                .into_iter()
                .find_map(|k| {
                    std::env::var_os(k)
                        .filter(|v| !v.is_empty())
                        .map(PathBuf::from)
                })
                .unwrap_or_else(|| home.join("OneDrive"));
            drives.push(CloudDrive {
                provider: "onedrive".to_string(),
                exists: onedrive.exists(),
                path: onedrive,
            });
            for (provider, rel) in [("google_drive", "Google Drive"), ("dropbox", "Dropbox")] {
                let p = home.join(rel);
                if p.exists() {
                    drives.push(CloudDrive {
                        provider: provider.to_string(),
                        exists: true,
                        path: p,
                    });
                }
            }
        }
        Preset::Linux | Preset::Auto => {
            for (provider, rel) in [("nextcloud", "Nextcloud"), ("dropbox", "Dropbox")] {
                let p = home.join(rel);
                if p.exists() {
                    drives.push(CloudDrive {
                        provider: provider.to_string(),
                        exists: true,
                        path: p,
                    });
                }
            }
        }
    }
    drives
}

fn detect_aginus_source(home: &Path) -> SourceToggle {
    let primary = home.join("Aginus");
    if primary.exists() {
        return SourceToggle {
            path: primary,
            enabled_by_default: true,
        };
    }
    let alt = home.join(".agnus").join("bots");
    SourceToggle {
        enabled_by_default: alt.exists(),
        path: if alt.exists() { alt } else { primary },
    }
}

fn build_permission_hints(plan: &InitPlan) -> Vec<PermissionHint> {
    let mut hints = Vec::new();
    if let Some(docs) = &plan.documents_root {
        hints.push(PermissionHint {
            kind: "folder".to_string(),
            path: docs.clone(),
            reason: "Index and convert personal documents (PDF, DOCX, XLSX, Markdown, email)"
                .to_string(),
        });
    }
    if let Some(desktop) = &plan.desktop_root {
        hints.push(PermissionHint {
            kind: "folder".to_string(),
            path: desktop.clone(),
            reason: "Optional desktop notes and documents sync".to_string(),
        });
    }
    hints.push(PermissionHint {
        kind: "folder".to_string(),
        path: plan.vault_root.clone(),
        reason: "Primary Markdown memory vault".to_string(),
    });
    hints.push(PermissionHint {
        kind: "folder".to_string(),
        path: plan.workspace_root.clone(),
        reason: "Code projects workspace for structural AST & docs indexing".to_string(),
    });
    for drive in &plan.cloud_drives {
        if drive.exists {
            hints.push(PermissionHint {
                kind: "cloud".to_string(),
                path: drive.path.clone(),
                reason: format!("Optional {} cloud documents sync", drive.provider),
            });
        }
    }
    hints
}

fn outcome_str(outcome: WriteOutcome) -> &'static str {
    match outcome {
        WriteOutcome::Created => "created",
        WriteOutcome::Updated => "updated",
        WriteOutcome::Reused => "reused",
    }
}

fn build_report(
    plan: &InitPlan,
    mode: &str,
    daemon_outcome: Option<WriteOutcome>,
    feeder_outcome: Option<WriteOutcome>,
) -> serde_json::Value {
    serde_json::json!({
        "preset": plan.preset.as_str(),
        "mode": mode,
        "os_folders": {
            "home": plan.home_dir,
            "documents": plan.documents_root,
            "desktop": plan.desktop_root,
            "downloads": plan.downloads_root,
        },
        "cloud_drives": plan.cloud_drives,
        "defaults": {
            "data_dir": plan.data_dir,
            "vault_root": plan.vault_root,
            "projects_root": plan.workspace_root,
            "daemon_config": plan.daemon_config_path,
            "vault_sync_config": plan.vault_sync_config_path,
            "daemon_config_status": daemon_outcome.map(outcome_str),
            "vault_sync_config_status": feeder_outcome.map(outcome_str),
        },
        "sources": {
            "codex": { "path": plan.codex.path, "detected": plan.codex.enabled_by_default },
            "claude": { "path": plan.claude.path, "detected": plan.claude.enabled_by_default },
            "droid": { "path": plan.droid.path, "detected": plan.droid.enabled_by_default },
            "t3": { "path": plan.t3.path, "detected": plan.t3.enabled_by_default },
            "hermes": { "path": plan.hermes.path, "detected": plan.hermes.enabled_by_default },
            "openclaw": { "path": plan.openclaw.path, "detected": plan.openclaw.enabled_by_default },
            "aginus": { "path": plan.aginus.path, "detected": plan.aginus.enabled_by_default },
            "chatgpt": { "path": plan.chatgpt.path, "detected": plan.chatgpt.enabled_by_default },
            "whatsapp": { "path": plan.whatsapp.path, "detected": plan.whatsapp.enabled_by_default },
        },
        "permissions_needed": build_permission_hints(plan),
    })
}

fn print_discovery_human(plan: &InitPlan) {
    println!(
        "{}",
        "Memento Environment Discovery (dry-run)".bold().cyan()
    );
    println!("{}", "-".repeat(52));
    println!(
        "  {:<18} {}",
        "Preset:".dimmed(),
        plan.preset.as_str().bold()
    );
    println!(
        "  {:<18} {}",
        "Documents:".dimmed(),
        plan.documents_root
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(not found)".to_string())
    );
    println!(
        "  {:<18} {}",
        "Desktop:".dimmed(),
        plan.desktop_root
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(not found)".to_string())
    );
    println!(
        "  {:<18} {}",
        "Downloads:".dimmed(),
        plan.downloads_root.display()
    );
    println!(
        "  {:<18} {}",
        "Vault Default:".dimmed(),
        plan.vault_root.display()
    );
    println!(
        "  {:<18} {}",
        "Projects Default:".dimmed(),
        plan.workspace_root.display()
    );
    if !plan.cloud_drives.is_empty() {
        println!("{}", "-".repeat(52));
        println!("{}", "Cloud Drives".bold().yellow());
        for d in &plan.cloud_drives {
            println!(
                "  {:<14} {}  {}",
                format!("{}:", d.provider).dimmed(),
                if d.exists {
                    "found".green().bold()
                } else {
                    "absent".dimmed()
                },
                d.path.display()
            );
        }
    }
    println!("{}", "-".repeat(52));
    println!("{}", "Detected Sources".bold().yellow());
    print_source("Codex", &plan.codex);
    print_source("Claude", &plan.claude);
    print_source("Droid", &plan.droid);
    print_source("T3 Code", &plan.t3);
    print_source("Hermes", &plan.hermes);
    print_source("OpenClaw", &plan.openclaw);
    print_source("Aginus", &plan.aginus);
    print_source("ChatGPT", &plan.chatgpt);
    print_source("WhatsApp", &plan.whatsapp);
}

fn default_vault_root(home: &Path, preset: Preset) -> PathBuf {
    match preset {
        Preset::Windows => home.join("MementoVault"),
        Preset::Mac | Preset::Linux | Preset::Auto => home.join("MementoVault"),
    }
}

fn default_workspace_root(home: &Path, preset: Preset) -> PathBuf {
    let candidates: &[&str] = match preset {
        Preset::Mac => &["Developer", "Projects", "Workspace"],
        Preset::Linux => &["Projects", "Developer", "workspace"],
        Preset::Windows => &["source/repos", "Projects", "Developer"],
        Preset::Auto => &["Projects"],
    };
    preferred_existing(home, candidates).unwrap_or_else(|| home.join(candidates[0]))
}

fn preferred_existing(home: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates
        .iter()
        .map(|candidate| home.join(candidate))
        .find(|path| path.exists())
}

fn detect_source(path: PathBuf) -> SourceToggle {
    let enabled_by_default = path.exists();
    SourceToggle {
        path,
        enabled_by_default,
    }
}

fn detect_whatsapp_source(path: PathBuf) -> SourceToggle {
    let enabled_by_default = path.exists()
        && fs::read_dir(&path)
            .ok()
            .into_iter()
            .flat_map(|entries| entries.filter_map(Result::ok))
            .filter_map(|entry| entry.file_name().into_string().ok())
            .any(|name| {
                let lower = name.to_lowercase();
                lower.contains("whatsapp") && (lower.ends_with(".zip") || lower.ends_with(".txt"))
            });

    SourceToggle {
        path,
        enabled_by_default,
    }
}

fn render_daemon_config(plan: &InitPlan) -> String {
    let transport = if plan.preset == Preset::Windows {
        format!(
            "transport = \"named_pipe\"\npipe_name = \"{}\"\n",
            toml_string(&memento_ipc::windows_pipe_name_for_path(&plan.data_dir))
        )
    } else {
        format!(
            "transport = \"unix\"\nsocket_path = \"{}\"\n",
            toml_path(&memento_ipc::unix_socket_path(&plan.data_dir))
        )
    };
    format!(
        concat!(
            "# Generated by `memento init`\n",
            "# Edit this file to change runtime or schedule defaults.\n\n",
            "[daemon]\n",
            "data_dir = \"{}\"\n",
            "{}",
            "http_enabled = false\n",
            "http_host = \"127.0.0.1\"\n",
            "http_port = 8765\n",
            "allow_remote_http = false\n\n",
            "[vault]\n",
            "root = \"{}\"\n",
            "# Optional additional Obsidian / Aginus vaults:\n",
            "# roots = [\"/path/to/second-vault\"]\n",
            "vault_sync_config = \"{}\"\n\n",
            "[code]\n",
            "workspace_root = \"{}\"\n",
            "# Optional additional project workspaces or explicit single repos:\n",
            "# workspace_roots = [\"/path/to/work-repos\"]\n",
            "# repos = [\"/path/to/single-repo\"]\n",
            "index_markdown = true\n\n",
            "[sessions]\n",
            "enabled = true\n",
            "# Auto-discovered read-only session sources (never copied into your vault):\n",
            "sources = [\"t3\", \"aginus\", \"hermes\", \"entire\", \"claude\", \"codex\", \"droid\", \"pi\", \"openclaw\", \"antigravity\"]\n\n",
            "[vault_sync_runner]\n",
            "command = [{}]\n",
            "{}\n",
            "[scheduler]\n",
            "enabled = true\n",
            "default_interval = \"{}\"\n",
            "run_on_start = true\n",
            "batch_updates = true\n\n",
            "[[scheduler.jobs]]\n",
            "name = \"vault-sync\"\n",
            "enabled = true\n",
            "type = \"{}\"\n",
            "config = \"{}\"\n",
            "command = \"{}\"\n",
        ),
        toml_path(&plan.data_dir),
        transport,
        toml_path(&plan.vault_root),
        toml_path(&plan.vault_sync_config_path),
        toml_path(&plan.workspace_root),
        plan.vault_sync_runner
            .command
            .iter()
            .map(|part| format!("\"{}\"", toml_string(part)))
            .collect::<Vec<_>>()
            .join(", "),
        plan.vault_sync_runner
            .working_dir
            .as_ref()
            .map(|path| format!("working_dir = \"{}\"", toml_path(path)))
            .unwrap_or_else(|| "# working_dir intentionally unset".to_string()),
        plan.schedule_interval,
        if plan.vault_sync_runner.is_available() {
            "vault_sync"
        } else {
            "vault_index"
        },
        toml_path(&plan.vault_sync_config_path),
        if plan.vault_sync_runner.is_available() {
            "run-all"
        } else {
            "index"
        },
    )
}

fn render_vault_sync_config(plan: &InitPlan) -> String {
    let mut out = String::new();
    writeln!(out, "# Generated by `memento init`").unwrap();
    writeln!(
        out,
        "# This file controls imports, syncs, and connector paths."
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(out, "[vault]").unwrap();
    writeln!(out, "root = \"{}\"", toml_path(&plan.vault_root)).unwrap();
    writeln!(out, "state_dir = \"{}\"", toml_path(&plan.sync_state_dir)).unwrap();
    writeln!(out).unwrap();

    if let Some(path) = &plan.documents_root {
        append_markdown_root(&mut out, "documents", path, "documents", &[".md", ".txt"]);
    }
    if let Some(path) = &plan.desktop_root {
        append_markdown_root(&mut out, "desktop", path, "desktop", &[".md", ".txt"]);
    }
    if plan.workspace_root.is_dir() {
        append_markdown_root(
            &mut out,
            "workspace",
            &plan.workspace_root,
            "projects",
            &[".md"],
        );
    }

    writeln!(out, "[linking]").unwrap();
    writeln!(out, "enabled = true").unwrap();
    writeln!(out, "default_project_prefix = \"projects\"").unwrap();
    writeln!(out, "hub_filename = \"_memento_hub.md\"").unwrap();
    writeln!(out, "root_hub = \"_memento.md\"").unwrap();
    writeln!(out, "tag_hubs = true").unwrap();
    writeln!(out, "min_tag_documents = 2").unwrap();
    writeln!(out, "inject_navigation = true").unwrap();
    writeln!(out, "exclude_dirs = [\".git\", \".obsidian\", \".trash\"]").unwrap();
    writeln!(out).unwrap();

    // Auto-convert PDFs, DOCX, XLSX, emails, calendars, and transcripts dropped inside the vault
    writeln!(out, "[[document_import.sources]]").unwrap();
    writeln!(out, "name = \"vault-documents\"").unwrap();
    writeln!(out, "enabled = true").unwrap();
    writeln!(out, "source = \"{}\"", toml_path(&plan.vault_root)).unwrap();
    writeln!(out, "destination = \"converted/vault_docs\"").unwrap();
    writeln!(out, "manifest = \"documents-vault.json\"").unwrap();
    writeln!(
        out,
        "include_extensions = [\".pdf\", \".doc\", \".docx\", \".odt\", \".rtf\", \".pptx\", \".xlsx\", \".html\", \".csv\", \".eml\", \".mbox\", \".ics\", \".vcf\", \".srt\", \".vtt\"]"
    )
    .unwrap();
    writeln!(
        out,
        "exclude_dirs = [\".git\", \".obsidian\", \".trash\", \"converted\", \"node_modules\", \".venv\", \"venv\"]"
    )
    .unwrap();
    writeln!(out, "preserve_raw = false").unwrap();
    writeln!(out, "delete_removed = true").unwrap();
    writeln!(out, "tags = [\"vault\", \"documents\", \"converted\"]").unwrap();
    writeln!(out, "max_file_bytes = 104857600").unwrap();
    writeln!(out).unwrap();

    if let Some(path) = &plan.documents_root {
        writeln!(out, "[[document_import.sources]]").unwrap();
        writeln!(out, "name = \"personal-documents\"").unwrap();
        writeln!(out, "enabled = false").unwrap();
        writeln!(out, "source = \"{}\"", toml_path(path)).unwrap();
        writeln!(out, "destination = \"converted/documents\"").unwrap();
        writeln!(out, "manifest = \"documents-personal.json\"").unwrap();
        writeln!(
            out,
            "include_extensions = [\".pdf\", \".doc\", \".docx\", \".odt\", \".rtf\", \".pptx\", \".xlsx\", \".html\", \".csv\", \".json\", \".ipynb\", \".eml\", \".mbox\", \".ics\", \".vcf\", \".srt\", \".vtt\"]"
        )
        .unwrap();
        writeln!(
            out,
            "exclude_dirs = [\".git\", \".obsidian\", \"node_modules\", \".venv\", \"venv\"]"
        )
        .unwrap();
        writeln!(out, "preserve_raw = false").unwrap();
        writeln!(out, "delete_removed = true").unwrap();
        writeln!(out, "tags = [\"documents\", \"imported\"]").unwrap();
        writeln!(out, "max_file_bytes = 104857600").unwrap();
        writeln!(out).unwrap();
    }

    writeln!(out, "[[database_import.sources]]").unwrap();
    writeln!(out, "name = \"example-sqlite\"").unwrap();
    writeln!(out, "enabled = false").unwrap();
    writeln!(out, "driver = \"sqlite\"").unwrap();
    writeln!(
        out,
        "database = \"{}\"",
        toml_path(&plan.data_dir.join("example.db"))
    )
    .unwrap();
    writeln!(
        out,
        "query = \"SELECT id, title, body, updated_at FROM notes\""
    )
    .unwrap();
    writeln!(out, "destination = \"databases/example\"").unwrap();
    writeln!(out, "manifest = \"database-example.json\"").unwrap();
    writeln!(out, "id_column = \"id\"").unwrap();
    writeln!(out, "title_column = \"title\"").unwrap();
    writeln!(out, "content_columns = [\"body\"]").unwrap();
    writeln!(out, "metadata_columns = [\"updated_at\"]").unwrap();
    writeln!(out, "updated_at_column = \"updated_at\"").unwrap();
    writeln!(out, "tags = [\"database\", \"notes\"]").unwrap();
    writeln!(out, "delete_removed = true").unwrap();
    writeln!(out).unwrap();

    append_session_import(&mut out, "codex", "Codex", &plan.codex, "converted/codex");
    append_session_import(&mut out, "droid", "Droid", &plan.droid, "converted/droid");
    append_session_import_with_extra(
        &mut out,
        "claude",
        "Claude",
        &plan.claude,
        "converted/claude",
        Some("exclude_path_fragments = [\"subagents\"]"),
    );
    append_session_import(
        &mut out,
        "chatgpt",
        "ChatGPT",
        &plan.chatgpt,
        "converted/chatgpt",
    );

    if let Some(icloud_root) = &plan.icloud_root {
        writeln!(out, "[icloud_sync]").unwrap();
        writeln!(out, "enabled = {}", icloud_root.exists()).unwrap();
        writeln!(out, "root = \"{}\"", toml_path(icloud_root)).unwrap();
        writeln!(out).unwrap();
        writeln!(out, "[[icloud_sync.folders]]").unwrap();
        writeln!(out, "name = \"documents\"").unwrap();
        writeln!(out, "source = \"Documents\"").unwrap();
        writeln!(out, "raw_destination = \"raw/icloud/documents\"").unwrap();
        writeln!(
            out,
            "converted_destination = \"converted/icloud/documents\""
        )
        .unwrap();
        writeln!(out, "include_markdown = true").unwrap();
        writeln!(out, "include_text = true").unwrap();
        writeln!(out, "convert_doc = true").unwrap();
        writeln!(out, "convert_docx = true").unwrap();
        writeln!(out, "convert_pptx = false").unwrap();
        writeln!(out, "convert_pdf = true").unwrap();
        writeln!(out).unwrap();

        writeln!(out, "[apple_notes]").unwrap();
        writeln!(out, "enabled = false").unwrap();
        writeln!(out, "destination = \"converted/apple-notes\"").unwrap();
        writeln!(out, "include_index = true").unwrap();
        writeln!(out).unwrap();
    }

    writeln!(out, "[whatsapp_import]").unwrap();
    writeln!(out, "enabled = {}", plan.whatsapp.enabled_by_default).unwrap();
    writeln!(out, "source = \"{}\"", toml_path(&plan.whatsapp.path)).unwrap();
    writeln!(out, "destination = \"whatsapp\"").unwrap();
    writeln!(out, "manifest = \"whatsapp_manifest.json\"").unwrap();
    writeln!(out, "default_category = \"outros\"").unwrap();

    out
}

fn append_markdown_root(
    out: &mut String,
    name: &str,
    source: &Path,
    destination: &str,
    extensions: &[&str],
) {
    writeln!(out, "[[markdown_sync.roots]]").unwrap();
    writeln!(out, "name = \"{name}\"").unwrap();
    writeln!(out, "source = \"{}\"", toml_path(source)).unwrap();
    writeln!(out, "destination = \"{destination}\"").unwrap();
    writeln!(
        out,
        "include_extensions = [{}]",
        extensions
            .iter()
            .map(|ext| format!("\"{ext}\""))
            .collect::<Vec<_>>()
            .join(", ")
    )
    .unwrap();
    writeln!(
        out,
        "exclude_dirs = [\".git\", \"node_modules\", \"Pods\", \".next\", \".turbo\", \"__pycache__\", \".pytest_cache\", \".venv\", \"venv\", \"dist\", \"build\", \".build\", \"DerivedData\", \".playwright-mcp\", \".opencode\", \".amp\", \".codex\", \".factory\", \".claude\", \".gemini\"]"
    )
    .unwrap();
    writeln!(
        out,
        "protected_globs = [\"**/_*_hub.md\", \"**/MOC - *.md\", \"**/*Hub*.md\", \"**/* Hub.md\"]"
    )
    .unwrap();
    writeln!(out).unwrap();
}

fn append_session_import(
    out: &mut String,
    key: &str,
    label: &str,
    source: &SourceToggle,
    destination: &str,
) {
    append_session_import_with_extra(out, key, label, source, destination, None);
}

fn append_session_import_with_extra(
    out: &mut String,
    key: &str,
    label: &str,
    source: &SourceToggle,
    destination: &str,
    extra: Option<&str>,
) {
    writeln!(out, "[session_import.{key}]").unwrap();
    writeln!(out, "enabled = {}", source.enabled_by_default).unwrap();
    writeln!(out, "source = \"{}\"", toml_path(&source.path)).unwrap();
    writeln!(out, "destination = \"{destination}\"").unwrap();
    writeln!(out, "manifest = \"{}_manifest.json\"", key).unwrap();
    writeln!(out, "label = \"{label}\"").unwrap();
    writeln!(out, "source_tag = \"{key}\"").unwrap();
    writeln!(
        out,
        "file_glob = \"{}\"",
        if key == "chatgpt" {
            "conversations*.json"
        } else {
            "*.jsonl"
        }
    )
    .unwrap();
    if let Some(extra) = extra {
        writeln!(out, "{extra}").unwrap();
    }
    writeln!(out).unwrap();
}

fn write_if_needed(path: &Path, contents: &str, force: bool) -> Result<WriteOutcome> {
    if path.exists() {
        let existing = fs::read_to_string(path)
            .with_context(|| format!("Failed to read existing config {}", path.display()))?;
        if existing == contents {
            return Ok(WriteOutcome::Reused);
        }
        if !force {
            return Ok(WriteOutcome::Reused);
        }
        fs::write(path, contents)
            .with_context(|| format!("Failed to overwrite config {}", path.display()))?;
        return Ok(WriteOutcome::Updated);
    }

    fs::write(path, contents)
        .with_context(|| format!("Failed to write config {}", path.display()))?;
    Ok(WriteOutcome::Created)
}

fn resolve_vault_sync_runner() -> VaultSyncRunnerPlan {
    if let Some(command) = find_command("memento-vault-sync") {
        return VaultSyncRunnerPlan {
            command: vec![command.display().to_string()],
            working_dir: None,
        };
    }

    if let (Some(repo_root), Some(uv)) = (resolve_repo_root(), find_command("uv")) {
        return VaultSyncRunnerPlan {
            command: vec![
                uv.display().to_string(),
                "run".to_string(),
                "python".to_string(),
                "-m".to_string(),
                "tools.vault_sync.cli".to_string(),
            ],
            working_dir: Some(repo_root),
        };
    }

    VaultSyncRunnerPlan {
        command: Vec::new(),
        working_dir: None,
    }
}

fn format_runner_command(
    runner: &VaultSyncRunnerPlan,
    config_path: &Path,
    command: &str,
) -> String {
    if runner.command.is_empty() {
        return "not installed; direct `memento sync` remains available".to_string();
    }
    let mut parts = runner.command.clone();
    parts.push("--config".to_string());
    parts.push(config_path.display().to_string());
    parts.push(command.to_string());
    parts.join(" ")
}

fn resolve_repo_root() -> Option<PathBuf> {
    let current_dir = std::env::current_dir().ok()?;
    for ancestor in current_dir.ancestors() {
        if ancestor.join("tools/vault_sync/cli.py").exists() {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}

fn find_command(command: &str) -> Option<PathBuf> {
    let requested = PathBuf::from(command);
    if requested.components().count() > 1 {
        return requested.is_file().then_some(requested);
    }

    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let direct = dir.join(command);
        if direct.is_file() {
            return Some(direct);
        }

        #[cfg(windows)]
        if let Some(extensions) = std::env::var_os("PATHEXT") {
            for extension in std::env::split_paths(&extensions) {
                let candidate = dir.join(format!("{}{}", command, extension.to_string_lossy()));
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn toml_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn toml_string(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

fn describe_outcome(outcome: WriteOutcome) -> colored::ColoredString {
    match outcome {
        WriteOutcome::Created => "created".green().bold(),
        WriteOutcome::Updated => "updated".yellow().bold(),
        WriteOutcome::Reused => "reused".cyan().bold(),
    }
}

fn print_source(label: &str, source: &SourceToggle) {
    println!(
        "  {:<12} {}  {}",
        format!("{label}:").dimmed(),
        if source.enabled_by_default {
            "enabled".green().bold()
        } else {
            "disabled".yellow().bold()
        },
        source.path.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daemon_config_includes_schedule_and_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let plan = InitPlan {
            preset: Preset::Linux,
            home_dir: tmp.path().to_path_buf(),
            data_dir: tmp.path().join(".memento"),
            config_dir: tmp.path().join(".memento/config"),
            vault_root: tmp.path().join("vault"),
            sync_state_dir: tmp.path().join(".memento/sync"),
            daemon_config_path: tmp.path().join(".memento/config/daemon.toml"),
            vault_sync_config_path: tmp.path().join(".memento/config/vault_sync.toml"),
            schedule_interval: "8h".to_string(),
            documents_root: Some(tmp.path().join("Documents")),
            desktop_root: None,
            downloads_root: tmp.path().join("Downloads"),
            workspace_root: tmp.path().join("Projects"),
            cloud_drives: Vec::new(),
            vault_sync_runner: VaultSyncRunnerPlan {
                command: vec!["uv".to_string()],
                working_dir: Some(tmp.path().to_path_buf()),
            },
            codex: detect_source(tmp.path().join(".codex/sessions")),
            droid: detect_source(tmp.path().join(".factory/sessions")),
            claude: detect_source(tmp.path().join(".claude/projects")),
            t3: detect_source(tmp.path().join(".t3/userdata/statev2.sqlite")),
            hermes: detect_source(tmp.path().join(".hermes/state.db")),
            openclaw: detect_source(tmp.path().join(".openclaw/agents")),
            aginus: detect_source(tmp.path().join("Aginus")),
            chatgpt: detect_source(tmp.path().join("Downloads/chatgpt-export")),
            whatsapp: detect_source(tmp.path().join("Downloads")),
            icloud_root: None,
        };

        let rendered = render_daemon_config(&plan);
        assert!(rendered.contains("[scheduler]"));
        assert!(rendered.contains("[vault_sync_runner]"));
        assert!(rendered.contains("command = [\"uv\"]"));
        assert!(rendered.contains("default_interval = \"8h\""));
        assert!(rendered.contains("run_on_start = true"));
        assert!(rendered.contains("command = \"run-all\""));
    }

    #[test]
    fn parses_localized_linux_xdg_and_windows_onedrive_documents_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        fs::create_dir_all(home.join(".config")).unwrap();
        fs::create_dir_all(home.join("Documentos")).unwrap();
        fs::create_dir_all(home.join("Área de Trabalho")).unwrap();
        fs::write(
            home.join(".config/user-dirs.dirs"),
            "# localized PT-BR\nXDG_DOCUMENTS_DIR=\"$HOME/Documentos\"\nXDG_DESKTOP_DIR=\"$HOME/Área de Trabalho\"\n",
        )
        .unwrap();

        assert_eq!(
            resolve_documents_root_for_home(home, Preset::Linux),
            Some(home.join("Documentos"))
        );
        assert_eq!(
            resolve_desktop_root_for_home(home, Preset::Linux),
            Some(home.join("Área de Trabalho"))
        );

        let win_tmp = tempfile::tempdir().unwrap();
        let win_home = win_tmp.path();
        fs::create_dir_all(win_home.join("OneDrive/Documentos")).unwrap();
        assert_eq!(
            resolve_documents_root_for_home(win_home, Preset::Windows),
            Some(win_home.join("OneDrive/Documentos"))
        );
    }

    #[test]
    fn discovery_report_includes_os_folders_and_permission_hints() {
        let tmp = tempfile::tempdir().unwrap();
        let plan = build_plan(
            Preset::Mac,
            Some(tmp.path().join("vault").to_str().unwrap()),
            Some(tmp.path().join("projects").to_str().unwrap()),
            "5m",
        )
        .unwrap();
        let report = build_report(&plan, "discover", None, None);
        assert_eq!(report["mode"], "discover");
        assert!(report["os_folders"]["home"].is_string());
        assert!(report["permissions_needed"].as_array().unwrap().len() >= 2);
        assert!(report["sources"]["t3"].is_object());
        assert!(report["sources"]["hermes"].is_object());
    }

    #[test]
    fn daemon_config_indexes_vault_without_optional_feeder() {
        let tmp = tempfile::tempdir().unwrap();
        let mut plan = build_plan(
            Preset::Linux,
            Some(tmp.path().join("vault").to_str().unwrap()),
            Some(tmp.path().join("projects").to_str().unwrap()),
            "8h",
        )
        .unwrap();
        plan.vault_sync_runner = VaultSyncRunnerPlan {
            command: Vec::new(),
            working_dir: None,
        };

        let rendered = render_daemon_config(&plan);

        assert!(rendered.contains("command = []"));
        assert!(rendered.contains("enabled = true"));
        assert!(rendered.contains("type = \"vault_index\""));
        assert!(rendered.contains("run_on_start = true"));
        assert!(format_runner_command(
            &plan.vault_sync_runner,
            &plan.vault_sync_config_path,
            "run-all"
        )
        .contains("not installed"));
    }

    #[test]
    fn vault_sync_config_renders_connectors() {
        let tmp = tempfile::tempdir().unwrap();
        let mut plan = build_plan(
            Preset::Linux,
            Some(tmp.path().join("vault").to_str().unwrap()),
            Some(tmp.path().join("projects").to_str().unwrap()),
            "8h",
        )
        .unwrap();
        plan.documents_root = Some(tmp.path().join("Documents"));
        plan.codex.enabled_by_default = true;
        let rendered = render_vault_sync_config(&plan);
        assert!(rendered.contains("[session_import.codex]"));
        assert!(rendered.contains("[whatsapp_import]"));
        assert!(rendered.contains("[[markdown_sync.roots]]"));
        assert!(rendered.contains("[[document_import.sources]]"));
        assert!(rendered.contains("[[database_import.sources]]"));
        assert!(rendered.contains("hub_filename = \"_memento_hub.md\""));
    }
}
