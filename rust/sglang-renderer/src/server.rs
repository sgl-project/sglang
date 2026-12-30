use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::Value;
use tokio::net::TcpListener;

use crate::error::RenderError;
use crate::protocol::{ErrorBody, ErrorResponse, HealthResponse};
use crate::renderer::ChatRenderer;

pub fn build_router(renderer: Arc<ChatRenderer>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/chat/completions/render", post(render_chat))
        .with_state(renderer)
}

pub async fn serve(listener: TcpListener, renderer: Arc<ChatRenderer>) -> std::io::Result<()> {
    let app = build_router(renderer);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
}

pub async fn bind_and_serve(
    host: &str,
    port: u16,
    renderer: Arc<ChatRenderer>,
) -> std::io::Result<()> {
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidInput, err))?;
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(%addr, "sglang-renderer listening");
    serve(listener, renderer).await
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn render_chat(
    State(renderer): State<Arc<ChatRenderer>>,
    payload: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(body) = match payload {
        Ok(json) => json,
        Err(rejection) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                rejection.body_text(),
            );
        }
    };

    let result = tokio::task::spawn_blocking(move || renderer.render(body)).await;
    match result {
        Ok(Ok(rendered)) => (StatusCode::OK, Json(rendered)).into_response(),
        Ok(Err(RenderError::BadRequest(msg))) => {
            error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        Ok(Err(RenderError::Config(msg) | RenderError::Internal(msg))) => {
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg)
        }
        Err(join_err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            format!("render task failed: {join_err}"),
        ),
    }
}

fn error_response(status: StatusCode, kind: &'static str, message: String) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: ErrorBody { message, kind },
        }),
    )
        .into_response()
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            signal.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
