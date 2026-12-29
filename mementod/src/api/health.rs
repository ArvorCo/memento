use axum::Json;
use serde_json::{json, Value};

/// Health endpoint.
/// Returns both `ok` (Aginus-compatible) and `status` (legacy) fields.
pub async fn health() -> Json<Value> {
    Json(json!({
        "ok": true,
        "status": "ok",
        "service": "mementod",
        "version": env!("CARGO_PKG_VERSION"),
        "commit": env!("MEMENTO_GIT_COMMIT"),
        "build_version": env!("MEMENTO_BUILD_VERSION"),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn tdd_0433_item13_health_exposes_version_and_commit() {
        let Json(body) = health().await;
        assert_eq!(
            body.get("version").and_then(Value::as_str),
            Some(env!("CARGO_PKG_VERSION")),
            "Item 13: /health must include daemon version: {body}"
        );
        assert_eq!(
            body.get("commit").and_then(Value::as_str),
            Some(env!("MEMENTO_GIT_COMMIT")),
            "Item 13: /health must include daemon git commit: {body}"
        );
    }
}
