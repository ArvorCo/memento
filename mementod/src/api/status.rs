use std::path::Path;
use std::sync::Arc;

use axum::extract::State;
use axum::{Extension, Json};

use crate::api::ops::OpsLayer;
use crate::manager::{IndexStorageSummary, MementoManager, StatusResponse};
use crate::operation_checkpoint::OperationCheckpoint;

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

fn texts_progress_to_checkpoint(
    p: libmemento::vault_search::TextMigrationProgress,
) -> OperationCheckpoint {
    OperationCheckpoint {
        operation: p.operation,
        source_type: "code_texts".to_owned(),
        source_key: p.current_repo,
        phase: p.phase,
        status: "running".to_owned(),
        total_files: p.total_files,
        processed_files: p.processed_files,
        total_batches: p.total_repos,
        completed_batches: p.processed_repos,
        chunks_written: p.updated_files,
        added_files: 0,
        updated_files: p.updated_files,
        removed_files: 0,
        current_file_path: None,
        current_file_size_bytes: None,
        started_unix_ms: p.started_unix_ms,
        updated_unix_ms: p.updated_unix_ms,
    }
}

pub async fn status(
    State(mgr): State<Arc<MementoManager>>,
    ops: Option<Extension<OpsLayer>>,
) -> Json<StatusResponse> {
    let mut resp = mgr.status().await;
    let data_dir = mgr.data_dir().to_path_buf();
    let code_store = ops.map(|Extension(layer)| Arc::clone(&layer.code));

    if let Ok((projects, storage, texts_op)) = tokio::task::spawn_blocking(move || {
        let texts_op = code_store
            .as_ref()
            .and_then(|code| code.texts_migration_progress())
            .map(texts_progress_to_checkpoint);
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
        (projects, storage, texts_op)
    })
    .await
    {
        resp.indexed_projects = projects;
        resp.index_storage = storage;
        if resp.active_operation.is_none() {
            resp.active_operation = texts_op;
        }
    }

    Json(resp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use libmemento::vault_search::TextMigrationProgress;

    #[test]
    fn maps_texts_migration_progress_to_active_operation_checkpoint() {
        let cp = texts_progress_to_checkpoint(TextMigrationProgress {
            operation: "texts_redaction_migration".to_owned(),
            phase: "scanning".to_owned(),
            current_repo: "aginus".to_owned(),
            total_repos: 89,
            processed_repos: 42,
            total_files: 5_200,
            processed_files: 2_400,
            total_passages: 1_767_471,
            processed_passages: 800_000,
            updated_files: 12,
            started_unix_ms: 1_000,
            updated_unix_ms: 2_500,
        });
        assert_eq!(cp.operation, "texts_redaction_migration");
        assert_eq!(cp.source_type, "code_texts");
        assert_eq!(cp.source_key, "aginus");
        assert_eq!(cp.phase, "scanning");
        assert_eq!(cp.status, "running");
        assert_eq!(cp.total_batches, 89);
        assert_eq!(cp.completed_batches, 42);
        assert_eq!(cp.total_files, 5_200);
        assert_eq!(cp.processed_files, 2_400);
        assert_eq!(cp.updated_files, 12);
    }
}
