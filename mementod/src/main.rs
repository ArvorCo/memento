//! mementod — Memento daemon
//!
//! Background service managing .memento files.
//! Serves the local API on a Unix socket or Windows named pipe, plus optional HTTP.

use anyhow::Result;
use clap::Parser;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::signal;
use tracing::{info, warn};
use uuid::Uuid;

#[cfg(target_os = "macos")]
static MACOS_MEMORY_PRESSURE_EVENTS: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "macos")]
mod macos_memory_pressure {
    use super::MACOS_MEMORY_PRESSURE_EVENTS;
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;

    const QOS_CLASS_UTILITY: isize = 0x11;
    const DISPATCH_MEMORYPRESSURE_WARN: usize = 0x02;
    const DISPATCH_MEMORYPRESSURE_CRITICAL: usize = 0x04;

    unsafe extern "C" {
        static _dispatch_source_type_memorypressure: c_void;
        fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
        fn dispatch_source_create(
            source_type: *const c_void,
            handle: usize,
            mask: usize,
            queue: *mut c_void,
        ) -> *mut c_void;
        fn dispatch_source_set_event_handler_f(
            source: *mut c_void,
            handler: extern "C" fn(*mut c_void),
        );
        fn dispatch_resume(object: *mut c_void);
        fn dispatch_source_cancel(source: *mut c_void);
        fn dispatch_release(object: *mut c_void);
    }

    extern "C" fn on_memory_pressure(_ctx: *mut c_void) {
        MACOS_MEMORY_PRESSURE_EVENTS.fetch_add(1, Ordering::SeqCst);
    }

    pub struct MemoryPressureGuard {
        source: *mut c_void,
    }

    // Dispatch sources are thread-safe GCD objects.
    unsafe impl Send for MemoryPressureGuard {}

    impl MemoryPressureGuard {
        pub fn register() -> Option<Self> {
            unsafe {
                let queue = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
                if queue.is_null() {
                    return None;
                }
                let src = dispatch_source_create(
                    &_dispatch_source_type_memorypressure as *const c_void,
                    0,
                    DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
                    queue,
                );
                if src.is_null() {
                    return None;
                }
                dispatch_source_set_event_handler_f(src, on_memory_pressure);
                dispatch_resume(src);
                Some(Self { source: src })
            }
        }
    }

    impl Drop for MemoryPressureGuard {
        fn drop(&mut self) {
            if !self.source.is_null() {
                unsafe {
                    dispatch_source_cancel(self.source);
                    dispatch_release(self.source);
                }
            }
        }
    }
}

mod api;
mod lexical_semantics;
mod log_rotate;
mod manager;
mod memory_classification;
mod morphology;
mod operation_checkpoint;
mod query_scoring;
mod recovery_snapshot;
mod scheduler;
mod server;
mod temporal;
mod text_utils;

#[derive(Parser)]
#[command(
    name = "mementod",
    about = "Memento daemon — background service managing .memento files",
    version = env!("MEMENTO_BUILD_VERSION")
)]
struct Cli {
    /// Optional HTTP port (in addition to Unix socket)
    #[arg(long)]
    http_port: Option<u16>,

    /// HTTP bind host (default: 127.0.0.1). Non-loopback hosts require --allow-remote-http.
    #[arg(long, default_value = "127.0.0.1")]
    http_host: String,

    /// Explicitly allow exposing HTTP beyond loopback.
    #[arg(long, default_value_t = false)]
    allow_remote_http: bool,

    /// Data directory (default: ~/.memento/)
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Enable the published lexical projection on this owner's Unix socket only.
    #[cfg(unix)]
    #[arg(long)]
    hybrid_vault: Option<PathBuf>,

    /// Run in foreground (don't daemonize)
    #[arg(long, short)]
    foreground: bool,

    /// Optional log file path with automatic size-based rotation (default 3 × 20 MiB)
    #[arg(long)]
    log_file: Option<PathBuf>,
}

fn data_dir(cli_override: Option<&PathBuf>) -> PathBuf {
    cli_override.cloned().unwrap_or_else(|| {
        std::env::var_os("MEMENTO_DATA_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                dirs::home_dir()
                    .expect("Could not determine home directory")
                    .join(".memento")
            })
    })
}

fn pid_path(data_dir: &std::path::Path) -> PathBuf {
    data_dir.join("mementod.pid")
}

fn http_token_path(data_dir: &std::path::Path) -> PathBuf {
    data_dir.join("config").join("http_auth_token")
}

fn http_readonly_token_path(data_dir: &std::path::Path) -> PathBuf {
    data_dir.join("config").join("http_readonly_token")
}

fn load_optional_http_readonly_token(data_dir: &std::path::Path) -> Result<Option<String>> {
    if let Some(value) = std::env::var_os("MEMENTO_HTTP_READONLY_TOKEN") {
        let token = value.to_string_lossy().trim().to_string();
        if !token.is_empty() {
            return Ok(Some(token));
        }
    }
    let path = http_readonly_token_path(data_dir);
    if !path.exists() {
        return Ok(None);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    }
    let token = fs::read_to_string(&path)?.trim().to_string();
    if token.is_empty() {
        anyhow::bail!(
            "HTTP read-only auth token file is empty: {}",
            path.display()
        );
    }
    Ok(Some(token))
}

/// How often the daemon makes sure that its data directory still exists.
const DATA_DIR_CHECK: std::time::Duration = std::time::Duration::from_secs(30);

struct RuntimeFilesGuard {
    endpoint_file: Option<PathBuf>,
    pid_path: PathBuf,
}

impl RuntimeFilesGuard {
    fn new(endpoint_file: Option<PathBuf>, pid_path: PathBuf) -> Self {
        Self {
            endpoint_file,
            pid_path,
        }
    }
}

impl Drop for RuntimeFilesGuard {
    fn drop(&mut self) {
        if let Some(path) = &self.endpoint_file {
            let _ = fs::remove_file(path);
        }
        let _ = fs::remove_file(&self.pid_path);
    }
}

fn is_loopback_http_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "::1" | "localhost")
}

fn write_pid_file(path: &Path) -> Result<()> {
    fs::write(path, std::process::id().to_string())?;
    Ok(())
}

fn ensure_http_auth_token(data_dir: &std::path::Path) -> Result<String> {
    if let Some(value) = std::env::var_os("MEMENTO_HTTP_TOKEN") {
        let token = value.to_string_lossy().trim().to_string();
        if token.is_empty() {
            anyhow::bail!("MEMENTO_HTTP_TOKEN is set but empty");
        }
        return Ok(token);
    }

    let path = http_token_path(data_dir);
    if path.exists() {
        let token = fs::read_to_string(&path)?.trim().to_string();
        if token.is_empty() {
            anyhow::bail!("HTTP auth token file is empty: {}", path.display());
        }
        return Ok(token);
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let token = format!("memento_{}", Uuid::new_v4().simple());
    let mut file = fs::File::create(&path)?;
    file.write_all(token.as_bytes())?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    }

    Ok(token)
}

fn rotate_external_daemon_logs(dir: &Path, max_bytes: u64, max_backups: usize) {
    for filename in ["launchd.log", "mementod.log"] {
        let log_path = dir.join(filename);
        let _ = log_rotate::rotate_in_place_if_needed(&log_path, max_bytes, max_backups);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShutdownOutcome {
    Clean,
    DataDirLost,
}

const RUNTIME_SHUTDOWN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Run an async daemon body inside a Tokio runtime while holding `daemon_lock` and
/// `runtime_files` OUTSIDE the runtime until `shutdown_timeout` finishes draining in-flight
/// blocking writes (Audit Item 14).
fn run_with_lifecycle_guards<F, Fut>(
    daemon_lock: std::fs::File,
    runtime_files: RuntimeFilesGuard,
    shutdown_timeout: std::time::Duration,
    body: F,
) -> Result<()>
where
    F: FnOnce(std::sync::Arc<std::fs::File>) -> Fut,
    Fut: std::future::Future<Output = Result<ShutdownOutcome>>,
{
    let lock_arc = std::sync::Arc::new(daemon_lock);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let result = rt.block_on(body(std::sync::Arc::clone(&lock_arc)));
    // Wait for in-flight blocking writes / merges to complete BEFORE releasing socket, PID, or lock.
    rt.shutdown_timeout(shutdown_timeout);

    if matches!(result, Ok(ShutdownOutcome::DataDirLost)) {
        // The files with these names now, if any, belong to another daemon.
        std::mem::forget(runtime_files);
    } else {
        drop(runtime_files);
    }
    drop(lock_arc);

    result.map(|_| ())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let dir = data_dir(cli.data_dir.as_ref());
    let (log_max_bytes, log_max_backups) = log_rotate::rotation_config_from_env();
    let explicit_log_file = cli.log_file.clone().or_else(|| {
        std::env::var_os("MEMENTO_LOG_FILE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });

    if let Some(ref log_path) = explicit_log_file {
        let writer =
            log_rotate::RotatingLogWriter::open(log_path.clone(), log_max_bytes, log_max_backups)?;
        tracing_subscriber::fmt()
            .with_env_filter(log_rotate::env_filter_from_env())
            .with_ansi(false)
            .with_writer(writer)
            .init();
    } else {
        // Rotate externally-attached daemon logs (if present and over cap) before emitting startup logs.
        rotate_external_daemon_logs(&dir, log_max_bytes, log_max_backups);
        tracing_subscriber::fmt()
            .with_env_filter(log_rotate::env_filter_from_env())
            .init();
    }

    if cli.http_port.is_some() && !cli.allow_remote_http && !is_loopback_http_host(&cli.http_host) {
        anyhow::bail!(
            "Refusing to bind HTTP on non-loopback host {} without --allow-remote-http",
            cli.http_host
        );
    }

    // Ensure data directory exists and acquire the exclusive daemon lock BEFORE creating
    // the Tokio runtime so the lock, socket, and PID stay held until shutdown_timeout drains
    // all in-flight writes.
    fs::create_dir_all(&dir)?;
    let daemon_lock = server::lock_data_dir(&dir)?;

    let pid_file = pid_path(&dir);
    server::prepare_local_endpoint(&dir)?;
    #[cfg(unix)]
    let endpoint_file = Some(memento_ipc::unix_socket_path(&dir));
    #[cfg(windows)]
    let endpoint_file = None;
    let runtime_files = RuntimeFilesGuard::new(endpoint_file, pid_file.clone());

    run_with_lifecycle_guards(
        daemon_lock,
        runtime_files,
        RUNTIME_SHUTDOWN_TIMEOUT,
        |lock| async move {
            run_daemon(
                cli,
                dir,
                lock,
                pid_file,
                explicit_log_file,
                log_max_bytes,
                log_max_backups,
            )
            .await
        },
    )
}

async fn run_daemon(
    cli: Cli,
    dir: PathBuf,
    daemon_lock: std::sync::Arc<std::fs::File>,
    pid_file: PathBuf,
    explicit_log_file: Option<PathBuf>,
    log_max_bytes: u64,
    log_max_backups: usize,
) -> Result<ShutdownOutcome> {
    let local_listener = server::bind_local(&dir)?;

    // Publish the live PID before loading a potentially large memory store so a
    // second CLI invocation waits for this process instead of racing another
    // daemon through startup.
    write_pid_file(&pid_file)?;

    // Initialize manager
    let mgr = std::sync::Arc::new(manager::MementoManager::new(&dir)?);

    info!(
        "mementod starting — local endpoint: {}, data: {}",
        memento_ipc::endpoint_description(&dir),
        dir.display()
    );

    // Auto-discover hybrid vault index: explicit CLI flag > daemon.toml [vault].index_db > data_dir/vault.tantivy
    let hybrid_target: Option<PathBuf> = {
        #[cfg(unix)]
        let explicit = cli.hybrid_vault;
        #[cfg(not(unix))]
        let explicit: Option<PathBuf> = None;

        explicit.or_else(|| {
            scheduler::load_daemon_config(&dir)
                .ok()
                .flatten()
                .and_then(|cfg| cfg.vault)
                .and_then(|v| v.index_db)
                .map(|raw| {
                    if let Some(rest) = raw.strip_prefix("~/") {
                        dirs::home_dir()
                            .map(|h| h.join(rest))
                            .unwrap_or_else(|| PathBuf::from(&raw))
                    } else {
                        PathBuf::from(raw)
                    }
                })
                .filter(|p| p.exists())
                .or_else(|| {
                    let default_db = dir.join("vault.tantivy");
                    default_db.join("meta.json").is_file().then_some(default_db)
                })
        })
    };

    // Build router
    scheduler::start_scheduler(std::sync::Arc::clone(&mgr), dir.clone()).await?;
    let mut app = server::build_router(std::sync::Arc::clone(&mgr));
    let mut attached_ops_layer: Option<api::ops::OpsLayer> = None;
    match api::ops::OpsLayer::open(&dir) {
        Ok(ops_layer) => {
            info!(
                "Operational & code memory active: {}/ops, {}/code",
                dir.display(),
                dir.display()
            );
            attached_ops_layer = Some(ops_layer.clone());
            app = app.layer(axum::Extension(ops_layer));
        }
        Err(error) => {
            warn!("Could not attach operational/code memory layer: {error}");
        }
    }
    #[cfg(target_os = "macos")]
    let _macos_memory_pressure_guard = macos_memory_pressure::MemoryPressureGuard::register();

    let model_idle_unload_secs = scheduler::load_daemon_config(&dir)
        .ok()
        .flatten()
        .and_then(|c| c.runtime)
        .unwrap_or_default()
        .model_idle_unload_secs;
    if let Some(ops_for_reaper) = attached_ops_layer {
        let mgr_for_reaper = std::sync::Arc::clone(&mgr);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(std::time::Duration::from_secs(1));
            tick.tick().await;
            let mut secs_since_idle_check: u64 = 0;
            #[cfg(target_os = "macos")]
            let mut seen_pressure = MACOS_MEMORY_PRESSURE_EVENTS.load(Ordering::SeqCst);
            loop {
                tick.tick().await;
                #[cfg(target_os = "macos")]
                {
                    let current = MACOS_MEMORY_PRESSURE_EVENTS.load(Ordering::SeqCst);
                    if current != seen_pressure {
                        seen_pressure = current;
                        let _ = mgr_for_reaper.clear_transient_caches().await;
                        let ops_bg = ops_for_reaper.clone();
                        if let Ok(report) =
                            tokio::task::spawn_blocking(move || ops_bg.unload_all_models()).await
                        {
                            info!(
                                "macOS memory pressure detected — unloaded {:?}, evicted {} vector bytes, cleared {} turn cache entries in {:.1}ms",
                                report.unloaded_models,
                                report.vectors_evicted_bytes,
                                report.turn_cache_cleared,
                                report.took_ms
                            );
                        }
                        secs_since_idle_check = 0;
                        continue;
                    }
                }
                secs_since_idle_check = secs_since_idle_check.saturating_add(1);
                if model_idle_unload_secs > 0 && secs_since_idle_check >= 30 {
                    secs_since_idle_check = 0;
                    let ops_bg = ops_for_reaper.clone();
                    let max_idle = std::time::Duration::from_secs(model_idle_unload_secs);
                    if let Ok(report) =
                        tokio::task::spawn_blocking(move || ops_bg.unload_if_idle(max_idle)).await
                    {
                        if !report.unloaded_models.is_empty() || report.vectors_evicted_bytes > 0 {
                            let _ = mgr_for_reaper.clear_transient_caches().await;
                            info!(
                                "Idle model reaper ({}s) — unloaded {:?}, evicted {} vector bytes in {:.1}ms",
                                model_idle_unload_secs,
                                report.unloaded_models,
                                report.vectors_evicted_bytes,
                                report.took_ms
                            );
                        }
                    }
                }
            }
        });
    }
    if let Some(path) = hybrid_target {
        match api::hybrid::Hybrid::new(path.clone()) {
            Ok(layer) => {
                info!("Hybrid vault search active: {}", path.display());
                app = app.layer(axum::Extension(layer));
            }
            Err(error) => {
                warn!("Could not attach hybrid vault {}: {error}", path.display());
            }
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(
            memento_ipc::unix_socket_path(&dir),
            fs::Permissions::from_mode(0o600),
        );
    }
    let http_listener = if let Some(port) = cli.http_port {
        let http_token = ensure_http_auth_token(&dir)?;
        let readonly_token = load_optional_http_readonly_token(&dir)?;
        let has_ro = readonly_token.is_some();
        let http_app = server::with_http_auth_config(
            app.clone(),
            server::HttpAuthConfig {
                full_token: http_token.into(),
                readonly_token: readonly_token.map(Into::into),
            },
        );
        let http_addr = format!("{}:{port}", cli.http_host);
        let listener = server::bind_http(&cli.http_host, port).await?;

        info!("HTTP server on {http_addr}");
        info!(
            "HTTP auth enabled — bearer token path: {}{}",
            http_token_path(&dir).display(),
            if has_ro {
                " (read-only token active)"
            } else {
                ""
            }
        );

        Some((http_app, listener, http_addr))
    } else {
        None
    };

    // Periodically rotate externally-attached daemon logs (`launchd.log`, `mementod.log`) when
    // mementod runs without `--log-file` (e.g. under launchd or manual shell redirection).
    if explicit_log_file.is_none() {
        let log_dir = dir.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(std::time::Duration::from_secs(60));
            tick.tick().await;
            loop {
                tick.tick().await;
                let dir_bg = log_dir.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    rotate_external_daemon_logs(&dir_bg, log_max_bytes, log_max_backups);
                })
                .await;
            }
        });
    }

    // Start servers with graceful shutdown so in-flight writes finish sending their HTTP
    // responses to clients before the socket closes (Item 5).
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let wait_shutdown = |mut rx: tokio::sync::watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|&stop| stop).await;
    };

    let mut local_handle = tokio::spawn(server::serve_local(
        app,
        local_listener,
        wait_shutdown(shutdown_rx.clone()),
    ));

    let mut http_handle = http_listener.map(|(http_app, listener, addr)| {
        tokio::spawn(server::serve_http(
            http_app,
            listener,
            addr,
            wait_shutdown(shutdown_rx.clone()),
        ))
    });

    // Wait for shutdown signal or server failure
    let (outcome, local_done, http_done) = tokio::select! {
        result = &mut local_handle => {
            if let Ok(Err(e)) = result {
                warn!("Local server error: {e}");
            }
            (ShutdownOutcome::Clean, true, false)
        }
        result = async {
            match http_handle.as_mut() {
                Some(h) => h.await,
                None => std::future::pending().await,
            }
        } => {
            if let Ok(Err(e)) = result {
                warn!("HTTP server error: {e}");
            }
            (ShutdownOutcome::Clean, false, true)
        }
        _ = shutdown_signal() => {
            info!("Shutdown signal received — draining in-flight requests");
            (ShutdownOutcome::Clean, false, false)
        }
        () = server::data_dir_lost(daemon_lock.as_ref(), &dir, DATA_DIR_CHECK) => {
            warn!("Data directory {} is gone; closing", dir.display());
            (ShutdownOutcome::DataDirLost, false, false)
        }
    };

    // Signal servers to stop accepting new connections and finish sending responses to all
    // in-flight requests before tearing down the runtime, socket, PID, or lock.
    let _ = shutdown_tx.send(true);
    let drain_deadline = tokio::time::Instant::now() + RUNTIME_SHUTDOWN_TIMEOUT;
    if !local_done {
        let remaining = drain_deadline.saturating_duration_since(tokio::time::Instant::now());
        if tokio::time::timeout(remaining, &mut local_handle)
            .await
            .is_err()
        {
            warn!(
                "Local server drain timed out after {:?}",
                RUNTIME_SHUTDOWN_TIMEOUT
            );
            local_handle.abort();
        }
    }
    if !http_done {
        if let Some(mut hh) = http_handle {
            let remaining = drain_deadline.saturating_duration_since(tokio::time::Instant::now());
            if tokio::time::timeout(remaining, &mut hh).await.is_err() {
                warn!(
                    "HTTP server drain timed out after {:?}",
                    RUNTIME_SHUTDOWN_TIMEOUT
                );
                hh.abort();
            }
        }
    }

    info!("mementod shut down cleanly");
    Ok(outcome)
}

#[cfg(unix)]
async fn shutdown_signal() {
    let ctrl_c = signal::ctrl_c();
    let mut term = signal::unix::signal(signal::unix::SignalKind::terminate())
        .expect("Failed to install SIGTERM handler");

    tokio::select! {
        _ = ctrl_c => {},
        _ = term.recv() => {},
    }
}

#[cfg(windows)]
async fn shutdown_signal() {
    let _ = signal::ctrl_c().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_guard_accepts_only_local_hosts_by_default() {
        assert!(is_loopback_http_host("127.0.0.1"));
        assert!(is_loopback_http_host("::1"));
        assert!(is_loopback_http_host("localhost"));
        assert!(!is_loopback_http_host("0.0.0.0"));
        assert!(!is_loopback_http_host("192.168.1.10"));
    }

    #[test]
    fn runtime_files_guard_removes_runtime_artifacts_on_drop() {
        let temp = tempfile::tempdir().unwrap();
        let socket_path = memento_ipc::unix_socket_path(temp.path());
        let pid_path = temp.path().join("mementod.pid");

        fs::write(&socket_path, "").unwrap();
        fs::write(&pid_path, "1234").unwrap();

        {
            let _guard = RuntimeFilesGuard::new(Some(socket_path.clone()), pid_path.clone());
        }

        assert!(!socket_path.exists());
        assert!(!pid_path.exists());
    }

    #[test]
    fn tdd_0427_item6_external_log_rotation_rotates_both_launchd_and_mementod_logs() {
        let temp = tempfile::tempdir().unwrap();
        let launchd_log = temp.path().join("launchd.log");
        let mementod_log = temp.path().join("mementod.log");
        let payload = vec![b'X'; 4096];
        fs::write(&launchd_log, &payload).unwrap();
        fs::write(&mementod_log, &payload).unwrap();

        rotate_external_daemon_logs(temp.path(), 2048, 3);

        assert_eq!(fs::metadata(&launchd_log).unwrap().len(), 0);
        assert!(temp.path().join("launchd.log.1").is_file());
        assert_eq!(
            fs::metadata(&mementod_log).unwrap().len(),
            0,
            "mementod.log over cap must be truncated during external log rotation"
        );
        assert!(
            temp.path().join("mementod.log.1").is_file(),
            "mementod.log.1 backup must be created on rotation"
        );
    }

    #[test]
    fn tdd_0433_item14_shutdown_holds_lock_and_runtime_files_until_inflight_writes_drain() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().to_path_buf();
        let lock = server::lock_data_dir(&dir).unwrap();
        let socket_path = memento_ipc::unix_socket_path(&dir);
        let pid_file = pid_path(&dir);
        fs::write(&socket_path, "").unwrap();
        fs::write(&pid_file, "9999").unwrap();
        let guard = RuntimeFilesGuard::new(Some(socket_path.clone()), pid_file.clone());

        let observed_locked_during_write =
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed_files_during_write =
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let write_finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));

        let locked_flag = std::sync::Arc::clone(&observed_locked_during_write);
        let files_flag = std::sync::Arc::clone(&observed_files_during_write);
        let done_flag = std::sync::Arc::clone(&write_finished);
        let dir_check = dir.clone();
        let sock_check = socket_path.clone();
        let pid_check = pid_file.clone();

        run_with_lifecycle_guards(
            lock,
            guard,
            std::time::Duration::from_secs(5),
            |_lock| async move {
                // Spawn an in-flight blocking write that outlives the async body return
                tokio::task::spawn_blocking(move || {
                    std::thread::sleep(std::time::Duration::from_millis(80));
                    // While write is still running during shutdown, lock MUST still be held
                    // and runtime files MUST still exist!
                    locked_flag.store(
                        server::lock_data_dir(&dir_check).is_err(),
                        std::sync::atomic::Ordering::SeqCst,
                    );
                    files_flag.store(
                        sock_check.exists() && pid_check.exists(),
                        std::sync::atomic::Ordering::SeqCst,
                    );
                    done_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                });
                Ok(ShutdownOutcome::Clean)
            },
        )
        .unwrap();

        assert!(
            write_finished.load(std::sync::atomic::Ordering::SeqCst),
            "Item 14: in-flight blocking write must finish before shutdown exits"
        );
        assert!(
            observed_locked_during_write.load(std::sync::atomic::Ordering::SeqCst),
            "Item 14: daemon lock must remain held until in-flight writes finish"
        );
        assert!(
            observed_files_during_write.load(std::sync::atomic::Ordering::SeqCst),
            "Item 14: socket and PID files must remain until in-flight writes finish"
        );
        // After run_with_lifecycle_guards returns, runtime files are cleaned up and lock is free!
        assert!(!socket_path.exists());
        assert!(!pid_file.exists());
        assert!(server::lock_data_dir(&dir).is_ok());
    }
}
