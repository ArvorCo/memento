use std::path::Path;
use std::sync::Arc;

use axum::extract::State;
use axum::{Extension, Json};

use crate::api::ops::OpsLayer;
use crate::manager::{IndexStorageSummary, MementoManager, StatusResponse};

/// Sum the regular-file byte sizes directly inside a single Tantivy index directory
/// (shallow O(segments) scan — takes < 1 ms and never traverses nested trees).
fn shallow_dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

pub async fn status(
    State(mgr): State<Arc<MementoManager>>,
    ops: Option<Extension<OpsLayer>>,
) -> Json<StatusResponse> {
    let mut resp = mgr.status().await;
    let data_dir = mgr.data_dir().to_path_buf();
    let code_store = ops.map(|Extension(layer)| Arc::clone(&layer.code));

    if let Ok((projects, storage)) = tokio::task::spawn_blocking(move || {
        let projects = code_store
            .and_then(|code| code.project_disk_stats().ok())
            .unwrap_or_default();
        let total_project_files: usize = projects.iter().map(|p| p.files).sum();
        let total_project_bytes: u64 = projects.iter().map(|p| p.bytes).sum();
        let code_index_bytes = shallow_dir_bytes(&data_dir.join("code").join("tantivy"));
        let texts_index_bytes = shallow_dir_bytes(&data_dir.join("code").join("texts"));
        let vault_index_bytes = shallow_dir_bytes(&data_dir.join("vault.tantivy"));
        let sessions_index_bytes = shallow_dir_bytes(&data_dir.join("sessions").join("tantivy"));
        let has_storage = !projects.is_empty()
            || code_index_bytes > 0
            || texts_index_bytes > 0
            || vault_index_bytes > 0
            || sessions_index_bytes > 0;
        let storage = has_storage.then_some(IndexStorageSummary {
            total_project_files,
            total_project_bytes,
            code_index_bytes,
            texts_index_bytes,
            vault_index_bytes,
            sessions_index_bytes,
        });
        (projects, storage)
    })
    .await
    {
        resp.indexed_projects = projects;
        resp.index_storage = storage;
    }

    Json(resp)
}
