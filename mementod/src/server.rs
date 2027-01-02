//! Server — local Unix socket/Windows named pipe + optional HTTP listener.

use crate::api;
use crate::manager::MementoManager;
use axum::extract::Request;
use axum::http::{header, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::Router;
use std::path::Path;
use std::sync::Arc;
use tokio::net::TcpListener;
use tracing::info;

#[cfg(windows)]
use tracing::warn;

#[cfg(unix)]
use tokio::net::UnixListener;

#[cfg(windows)]
use hyper_util::rt::TokioIo;
#[cfg(windows)]
use hyper_util::service::TowerToHyperService;
#[cfg(windows)]
use tokio::net::windows::named_pipe::{NamedPipeServer, ServerOptions};

#[cfg(unix)]
pub struct LocalListener {
    inner: UnixListener,
    endpoint: String,
}

#[cfg(windows)]
pub struct LocalListener {
    inner: NamedPipeServer,
    endpoint: String,
}

pub fn build_router(state: Arc<MementoManager>) -> Router {
    api::routes(state)
}

#[derive(Clone)]
pub struct HttpAuthConfig {
    pub full_token: Arc<str>,
    pub readonly_token: Option<Arc<str>>,
}

/// Constant-time byte-slice comparison so HTTP bearer tokens never leak timing side-channels.
pub fn constant_time_eq(lhs: &[u8], rhs: &[u8]) -> bool {
    if lhs.len() != rhs.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        diff |= a ^ b;
    }
    diff == 0
}

/// Strict allowlist of routes accessible with `config/http_readonly_token`.
/// Write endpoints (`/ingest`, `/import`, `/sync`, `/learn`, `/ops/remember`, `/ops/handoff`,
/// `/code/index*`, `/sessions/index`, `/v1/runtime/unload-models`, etc.) are NEVER permitted.
pub fn is_readonly_http_route(method: &Method, path: &str) -> bool {
    matches!(
        (method, path),
        (
            &Method::GET,
            "/health"
                | "/v1/health"
                | "/v1/capabilities"
                | "/status"
                | "/v1/status"
                | "/query"
                | "/ops/stats"
                | "/v1/ops/stats"
                | "/code/repos"
                | "/v1/code/repos"
                | "/sessions/stats"
                | "/v1/sessions/stats",
        ) | (
            &Method::POST,
            "/query"
                | "/expand"
                | "/document"
                | "/v1/document"
                | "/v1/vault/search"
                | "/v1/graph"
                | "/v1/vault/orphans"
                | "/v1/vault/hygiene"
                | "/ops/search"
                | "/ops/list"
                | "/ops/diagnose"
                | "/ops/preflight"
                | "/v1/ops/search"
                | "/v1/ops/list"
                | "/v1/ops/diagnose"
                | "/v1/preflight"
                | "/code/search"
                | "/code/graph"
                | "/v1/code/search"
                | "/v1/code/graph"
                | "/sessions/search"
                | "/sessions/list"
                | "/sessions/show"
                | "/v1/sessions/search"
                | "/v1/sessions/list"
                | "/v1/sessions/show",
        )
    )
}

#[cfg(test)]
pub fn with_http_auth(app: Router, token: Arc<str>) -> Router {
    with_http_auth_config(
        app,
        HttpAuthConfig {
            full_token: token,
            readonly_token: None,
        },
    )
}

pub fn with_http_auth_config(app: Router, auth: HttpAuthConfig) -> Router {
    app.layer(middleware::from_fn(move |req, next| {
        let auth = auth.clone();
        async move { require_http_auth(req, next, auth).await }
    }))
}

/// Keep the lock open until the socket and PID file have been cleaned up.
pub fn lock_data_dir(data_dir: &Path) -> anyhow::Result<std::fs::File> {
    use anyhow::Context as _;

    let mut options = std::fs::OpenOptions::new();
    options.create(true).write(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        options.share_mode(0);
    }
    let lock = options
        .open(data_dir.join("mementod.lock"))
        .context("failed to open the daemon lock (another daemon may already own this store)")?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd as _;
        unsafe extern "C" {
            fn flock(fd: std::ffi::c_int, operation: std::ffi::c_int) -> std::ffi::c_int;
        }
        const LOCK_EX: std::ffi::c_int = 2;
        const LOCK_NB: std::ffi::c_int = 4;
        // The descriptor remains valid for the lifetime of the returned file.
        if unsafe { flock(lock.as_raw_fd(), LOCK_EX | LOCK_NB) } != 0 {
            return Err(std::io::Error::last_os_error()).context(
                "failed to acquire the daemon lock (another daemon may already own this store)",
            );
        }
    }
    Ok(lock)
}

/// Wait until the data directory is gone, or was made again and may belong to another daemon.
/// Deleting the directory does not end a daemon by itself: it would stay open forever, unreachable.
pub async fn data_dir_lost(lock: &std::fs::File, data_dir: &Path, period: std::time::Duration) {
    let path = data_dir.join("mementod.lock");
    loop {
        tokio::time::sleep(period).await;
        match std::fs::metadata(&path) {
            #[cfg(unix)]
            Ok(now) => {
                use std::os::unix::fs::MetadataExt as _;
                if lock
                    .metadata()
                    .is_ok_and(|held| (held.dev(), held.ino()) != (now.dev(), now.ino()))
                {
                    return;
                }
            }
            // Windows does not let anyone replace the file while it is open.
            #[cfg(windows)]
            Ok(_) => {
                let _ = lock;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(_) => {}
        }
    }
}

#[cfg(unix)]
pub fn prepare_local_endpoint(data_dir: &Path) -> anyhow::Result<()> {
    let path = memento_ipc::unix_socket_path(data_dir);
    memento_ipc::validate_unix_socket_path(&path).map_err(anyhow::Error::msg)?;
    // Also protect an already running daemon from an older version that did not lock.
    match std::os::unix::net::UnixStream::connect(&path) {
        Ok(_) => anyhow::bail!("another daemon already owns this socket"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => {
            std::fs::remove_file(path)?;
        }
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

#[cfg(windows)]
pub fn prepare_local_endpoint(_data_dir: &Path) -> anyhow::Result<()> {
    Ok(())
}

#[cfg(unix)]
pub fn bind_local(data_dir: &Path) -> anyhow::Result<LocalListener> {
    let path = memento_ipc::unix_socket_path(data_dir);
    memento_ipc::validate_unix_socket_path(&path).map_err(anyhow::Error::msg)?;
    Ok(LocalListener {
        inner: UnixListener::bind(&path)?,
        endpoint: path.display().to_string(),
    })
}

#[cfg(windows)]
pub fn bind_local(data_dir: &Path) -> anyhow::Result<LocalListener> {
    let endpoint = memento_ipc::windows_pipe_name(data_dir);
    let inner = pipe_server(&endpoint, true)?;
    Ok(LocalListener { inner, endpoint })
}

#[cfg(windows)]
fn pipe_server(endpoint: &str, first: bool) -> std::io::Result<NamedPipeServer> {
    let mut options = ServerOptions::new();
    options
        .first_pipe_instance(first)
        .reject_remote_clients(true);
    options.create(endpoint)
}

#[cfg(unix)]
pub async fn serve_local<F>(app: Router, listener: LocalListener, shutdown: F) -> anyhow::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    info!("Listening on Unix socket: {}", listener.endpoint);
    axum::serve(listener.inner, app)
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(())
}

#[cfg(windows)]
pub async fn serve_local<F>(
    app: Router,
    mut listener: LocalListener,
    shutdown: F,
) -> anyhow::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    info!("Listening on Windows named pipe: {}", listener.endpoint);
    let mut shutdown = std::pin::pin!(shutdown);
    let mut in_flight = tokio::task::JoinSet::new();
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            res = listener.inner.connect() => {
                res?;
                let connected = listener.inner;
                listener.inner = pipe_server(&listener.endpoint, false)?;
                let service = TowerToHyperService::new(app.clone());
                in_flight.spawn(async move {
                    let io = TokioIo::new(connected);
                    if let Err(error) = hyper::server::conn::http1::Builder::new()
                        .serve_connection(io, service)
                        .await
                    {
                        warn!("Named pipe connection error: {error}");
                    }
                });
            }
        }
        while in_flight.try_join_next().is_some() {}
    }
    // Wait for active named-pipe connections to finish sending responses.
    let drain = async { while in_flight.join_next().await.is_some() {} };
    let _ = tokio::time::timeout(std::time::Duration::from_secs(10), drain).await;
    Ok(())
}

pub async fn bind_http(host: &str, port: u16) -> anyhow::Result<TcpListener> {
    Ok(TcpListener::bind(format!("{host}:{port}")).await?)
}

pub async fn serve_http<F>(
    app: Router,
    listener: TcpListener,
    addr: String,
    shutdown: F,
) -> anyhow::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    info!("Listening on HTTP: {addr}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(())
}

async fn require_http_auth(
    req: Request,
    next: Next,
    auth: HttpAuthConfig,
) -> Result<Response, StatusCode> {
    if req.method() == Method::GET && matches!(req.uri().path(), "/health" | "/v1/health") {
        return Ok(next.run(req).await);
    }

    let presented = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .or_else(|| {
            req.headers()
                .get("x-memento-token")
                .and_then(|value| value.to_str().ok())
        });

    let Some(presented) = presented else {
        return Err(StatusCode::UNAUTHORIZED);
    };

    if constant_time_eq(presented.as_bytes(), auth.full_token.as_bytes()) {
        return Ok(next.run(req).await);
    }

    if let Some(ro) = auth.readonly_token.as_deref() {
        if constant_time_eq(presented.as_bytes(), ro.as_bytes()) {
            if is_readonly_http_route(req.method(), req.uri().path()) {
                return Ok(next.run(req).await);
            }
            return Err(StatusCode::FORBIDDEN);
        }
    }

    Err(StatusCode::UNAUTHORIZED)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use axum::routing::get;
    use tower::ServiceExt;

    #[cfg(unix)]
    #[tokio::test]
    async fn a_daemon_notices_that_its_data_directory_is_gone() {
        use std::time::Duration;
        let period = Duration::from_millis(5);
        let lost = |lock: std::fs::File, dir: std::path::PathBuf| async move {
            let wait = data_dir_lost(&lock, &dir, period);
            tokio::time::timeout(Duration::from_millis(500), wait)
                .await
                .is_ok()
        };
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("data");

        std::fs::create_dir(&dir).unwrap();
        let lock = lock_data_dir(&dir).unwrap();
        assert!(!lost(lock.try_clone().unwrap(), dir.clone()).await);

        std::fs::remove_dir_all(&dir).unwrap();
        assert!(lost(lock.try_clone().unwrap(), dir.clone()).await);

        std::fs::create_dir(&dir).unwrap();
        let _other = lock_data_dir(&dir).expect("another daemon may take the new directory");
        assert!(lost(lock, dir).await);
    }

    #[tokio::test]
    async fn http_auth_allows_health_without_token() {
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/status", get(|| async { "secure" }));
        let app = with_http_auth(app, Arc::<str>::from("secret-token"));

        let response = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn http_auth_rejects_missing_token() {
        let app = Router::new().route("/status", get(|| async { "secure" }));
        let app = with_http_auth(app, Arc::<str>::from("secret-token"));

        let response = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn http_auth_accepts_bearer_token() {
        let app = Router::new().route("/status", get(|| async { "secure" }));
        let app = with_http_auth(app, Arc::<str>::from("secret-token"));

        let response = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/status")
                    .header(header::AUTHORIZATION, "Bearer secret-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tdd_0435_item5_graceful_shutdown_delivers_inflight_write_response() {
        use axum::routing::post;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().to_path_buf();
        let listener = bind_local(&dir).unwrap();
        let started_write = Arc::new(AtomicBool::new(false));
        let started_clone = Arc::clone(&started_write);

        let app = Router::new().route(
            "/slow-write",
            post(move || {
                let flag = Arc::clone(&started_clone);
                async move {
                    flag.store(true, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(160)).await;
                    (StatusCode::OK, "saved-ok")
                }
            }),
        );

        let (tx, mut rx) = tokio::sync::watch::channel(false);
        let server_task = tokio::spawn(serve_local(app, listener, async move {
            let _ = rx.wait_for(|&v| v).await;
        }));

        // Open real Unix socket connection and send an in-flight HTTP/1.1 POST write
        let sock = memento_ipc::unix_socket_path(&dir);
        let mut stream = tokio::net::UnixStream::connect(&sock).await.unwrap();
        let raw_req = b"POST /slow-write HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        stream.write_all(raw_req).await.unwrap();
        stream.flush().await.unwrap();

        let resp_fut = tokio::spawn(async move {
            let mut buf = Vec::new();
            stream.read_to_end(&mut buf).await.map(|_| buf)
        });

        // Wait until the handler has actually entered the write, then trigger shutdown!
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while !started_write.load(Ordering::SeqCst) {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let _ = tx.send(true);

        // Client MUST receive HTTP 200 "saved-ok", NEVER connection reset!
        let raw_resp = resp_fut.await.unwrap().expect(
            "Item 5: in-flight write must receive HTTP response instead of connection error",
        );
        let resp_text = String::from_utf8_lossy(&raw_resp);
        assert!(
            resp_text.starts_with("HTTP/1.1 200") && resp_text.ends_with("saved-ok"),
            "Item 5: unexpected HTTP response during graceful shutdown: {resp_text:?}"
        );

        // Server task must also exit cleanly right after the in-flight response finishes
        tokio::time::timeout(Duration::from_secs(2), server_task)
            .await
            .expect("server must finish promptly after in-flight response")
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn tdd_0500_http_auth_constant_time_and_readonly_token_scope() {
        use axum::routing::post;

        assert!(constant_time_eq(b"tok-alpha-123", b"tok-alpha-123"));
        assert!(!constant_time_eq(b"tok-alpha-123", b"tok-alpha-124"));
        assert!(!constant_time_eq(b"tok-alpha", b"tok-alpha-123"));

        let app = with_http_auth_config(
            Router::new()
                .route("/v1/health", get(|| async { "ok" }))
                .route("/v1/capabilities", get(|| async { "caps" }))
                .route("/v1/sessions/list", post(|| async { "sessions" }))
                .route("/v1/vault/search", post(|| async { "vault" }))
                .route("/v1/preflight", post(|| async { "preflight" }))
                .route("/v1/code/repos", get(|| async { "repos" }))
                .route("/v1/ops/remember", post(|| async { "written" }))
                .route("/v1/code/index", post(|| async { "indexed" }))
                .route("/v1/ingest", post(|| async { "ingested" }))
                .route("/v1/sync", post(|| async { "synced" }))
                .route("/v1/runtime/unload-models", post(|| async { "unloaded" })),
            HttpAuthConfig {
                full_token: Arc::from("full-secret-token"),
                readonly_token: Some(Arc::from("ro-secret-token")),
            },
        );

        let send = |method: Method, path: &str, token: Option<&str>| {
            let app = app.clone();
            let path = path.to_owned();
            let token = token.map(str::to_owned);
            async move {
                let mut builder = HttpRequest::builder().method(method).uri(path);
                if let Some(tok) = token {
                    builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
                }
                let req = builder.body(Body::empty()).unwrap();
                app.oneshot(req).await.unwrap().status()
            }
        };

        // Health is public
        assert_eq!(send(Method::GET, "/v1/health", None).await, StatusCode::OK);
        // Unauthenticated / bad token -> 401
        assert_eq!(
            send(Method::GET, "/v1/capabilities", None).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            send(Method::GET, "/v1/capabilities", Some("wrong")).await,
            StatusCode::UNAUTHORIZED
        );
        // Read-only token allowed on all read-only /v1/ routes
        for (method, path) in [
            (Method::GET, "/v1/capabilities"),
            (Method::POST, "/v1/sessions/list"),
            (Method::POST, "/v1/vault/search"),
            (Method::POST, "/v1/preflight"),
            (Method::GET, "/v1/code/repos"),
        ] {
            assert_eq!(
                send(method, path, Some("ro-secret-token")).await,
                StatusCode::OK,
                "RO token must be allowed on {path}"
            );
        }
        // Read-only token MUST be rejected with 403 Forbidden on every write route and unload-models
        for path in [
            "/v1/ops/remember",
            "/v1/code/index",
            "/v1/ingest",
            "/v1/sync",
            "/v1/runtime/unload-models",
        ] {
            assert_eq!(
                send(Method::POST, path, Some("ro-secret-token")).await,
                StatusCode::FORBIDDEN,
                "RO token must return 403 Forbidden on {path}"
            );
            // Full token succeeds on all write routes
            assert_eq!(
                send(Method::POST, path, Some("full-secret-token")).await,
                StatusCode::OK,
                "Full token must succeed on {path}"
            );
        }
    }
}
