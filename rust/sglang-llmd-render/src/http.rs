use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::Value;

use crate::RenderService;
use crate::validate::validate_render_request;

pub fn build_router(service: Arc<RenderService>) -> Router {
    let limit = DefaultBodyLimit::max(service.max_body_bytes());
    Router::new()
        .route("/health", get(|| async { (StatusCode::OK, "ok") }))
        .route("/v1/chat/completions/render", post(render).layer(limit))
        .with_state(service)
}

#[derive(Serialize)]
struct RenderResponse {
    token_ids: Vec<u32>,
}

async fn render(
    State(service): State<Arc<RenderService>>,
    bytes: Bytes,
) -> Result<(StatusCode, Json<RenderResponse>), (StatusCode, String)> {
    let bad_request = |message: String| (StatusCode::BAD_REQUEST, message);
    let body: Value = serde_json::from_slice(&bytes).map_err(|e| bad_request(e.to_string()))?;
    let obj = body
        .as_object()
        .ok_or_else(|| bad_request("expected a JSON object".into()))?;
    if obj.get("model").and_then(Value::as_str) != Some(service.model_name()) {
        return Err((StatusCode::NOT_FOUND, "unknown model".into()));
    }
    let runtime = service
        .runtime()
        .map_err(|reason| bad_request(reason.into()))?;
    validate_render_request(obj).map_err(bad_request)?;

    let ids = tokio::task::spawn_blocking(move || {
        runtime
            .formatter
            .encode_chat_request(&body, &runtime.defaults, &runtime.tokenizer)
    })
    .await
    .map_err(|error| {
        tracing::error!(%error, "render task failed");
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "render task failed".into(),
        )
    })?
    .map_err(|e| bad_request(e.to_string()))?;
    if ids.is_empty() {
        return Err(bad_request("rendered prompt is empty".into()));
    }
    let token_ids = ids
        .into_iter()
        .map(u32::try_from)
        .collect::<Result<_, _>>()
        .map_err(|_| bad_request("rendered prompt contains a negative token ID".into()))?;
    Ok((StatusCode::OK, Json(RenderResponse { token_ids })))
}
