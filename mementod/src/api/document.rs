use super::hybrid::{Hybrid, PREFIX};
use crate::manager::{DocumentRequest, DocumentResponse, MementoManager};
use axum::extract::State;
use axum::http::StatusCode;
use axum::{Extension, Json};
use std::sync::Arc;

pub async fn document(
    State(manager): State<Arc<MementoManager>>,
    hybrid: Option<Extension<Hybrid>>,
    Json(request): Json<DocumentRequest>,
) -> Result<Json<DocumentResponse>, (StatusCode, String)> {
    let result = match hybrid {
        Some(Extension(layer)) if request.source_path.starts_with(PREFIX) => {
            layer.document(request).await
        }
        _ => manager.get_document(&request).await,
    };
    result
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?
        .map(Json)
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                "document is not present in Memento; search first and pass an exact source_path"
                    .to_string(),
            )
        })
}
