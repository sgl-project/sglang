//! Python's `/checkpoint/*` routes, for an orchestrator that captures the
//! whole process between prepare and restore. Bodies are Python's
//! `{"state", "message"}`.

use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{Query, State, rejection::QueryRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;

use super::app::AppState;
use super::auth::DeclaredRoute;
use super::native_api::native_error;
use crate::api_server::core::CoreError;
use crate::api_server::handlers::{CheckpointOutcome, CheckpointState};

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .declared_route("/checkpoint/prepare", post(prepare))
        .declared_route("/checkpoint/restore", post(restore))
        .declared_route("/checkpoint/status", get(status))
}

#[derive(Deserialize)]
struct PrepareQuery {
    mode: Option<String>,
}

/// `POST /checkpoint/prepare?mode=abort|retract` — pause generation with
/// `mode` (default `abort`) and release the KV cache. Returns once started.
async fn prepare(
    State(state): State<Arc<AppState>>,
    query: Result<Query<PrepareQuery>, QueryRejection>,
) -> Response {
    let mode = match query {
        Ok(Query(query)) => query.mode.unwrap_or_else(|| "abort".into()),
        Err(rejection) => {
            return native_error(StatusCode::BAD_REQUEST, &rejection.body_text(), false);
        }
    };
    transition_response(state.core.checkpoint_prepare(&mode).await)
}

/// `POST /checkpoint/restore` — bring the KV cache back and continue
/// generation; 200 again for a restore already done.
async fn restore(State(state): State<Arc<AppState>>) -> Response {
    transition_response(state.core.checkpoint_restore().await)
}

/// `GET /checkpoint/status` — 200 once safe to capture, 503 until then, and
/// 500 if that cannot happen.
async fn status(State(state): State<Arc<AppState>>) -> Response {
    match state.core.checkpoint_state().await {
        Ok(out) => {
            let code = match out.state {
                CheckpointState::Prepared => StatusCode::OK,
                CheckpointState::Failed => StatusCode::INTERNAL_SERVER_ERROR,
                _ => StatusCode::SERVICE_UNAVAILABLE,
            };
            outcome_response(code, &out)
        }
        Err(error) => native_error(error.http_status(), &error.to_string(), false),
    }
}

/// 400 for a refused prepare or restore, 500 once the lifecycle failed.
fn transition_response(result: Result<CheckpointOutcome, CoreError>) -> Response {
    match result {
        Ok(out) => {
            let code = if !out.success {
                StatusCode::BAD_REQUEST
            } else if out.state == CheckpointState::Failed {
                StatusCode::INTERNAL_SERVER_ERROR
            } else {
                StatusCode::OK
            };
            outcome_response(code, &out)
        }
        Err(error) => native_error(error.http_status(), &error.to_string(), false),
    }
}

fn outcome_response(code: StatusCode, out: &CheckpointOutcome) -> Response {
    (
        code,
        Json(serde_json::json!({"state": out.state, "message": out.message})),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    use super::*;
    use crate::api_server::handlers::{CoreConfig, CoreHandle, CoreMetadata};
    use crate::message::config::ServerArgs;
    use crate::message::request::GenerationPolicy;
    use crate::message::response::ResponseItem;
    use crate::tokenizer_manager::wiring::TmEvent;

    fn app() -> (Router, flume::Receiver<TmEvent>) {
        let server_args = Arc::new(ServerArgs::default());
        let (intake_tx, intake_rx) = flume::unbounded();
        let core = CoreHandle::new(
            intake_tx,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                peer_endpoints: Vec::new(),
                metadata: CoreMetadata::from(server_args.as_ref()),
                metrics: None,
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let state = Arc::new(AppState {
            core,
            generation_policy: GenerationPolicy::from(server_args.as_ref()),
            server_args,
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        (routes().with_state(state), intake_rx)
    }

    /// `/checkpoint/status` answers Python's codes, which an orchestrator's
    /// readiness probe reads: 200 only once safe to capture, 500 once that
    /// cannot happen, 503 otherwise.
    #[tokio::test]
    async fn status_is_ok_only_once_prepared() {
        for (state, code) in [
            ("running", StatusCode::SERVICE_UNAVAILABLE),
            ("preparing", StatusCode::SERVICE_UNAVAILABLE),
            ("prepared", StatusCode::OK),
            ("failed", StatusCode::INTERNAL_SERVER_ERROR),
        ] {
            let (router, intake_rx) = app();
            let request = Request::get("/checkpoint/status")
                .body(Body::empty())
                .unwrap();
            let (response, ()) = tokio::join!(router.oneshot(request), async {
                let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
                else {
                    panic!("status asks the scheduler");
                };
                assert!(admission.try_accept());
                let reply = serde_json::json!({"success": true, "message": "", "state": state});
                request
                    .sink
                    .try_send(ResponseItem::Control(bytes::Bytes::from(
                        rmp_serde::to_vec_named(&reply).unwrap(),
                    )))
                    .unwrap();
            });
            let response = response.unwrap();
            assert_eq!(response.status(), code, "{state}");
            let body = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body, serde_json::json!({"state": state, "message": ""}));
        }
    }
}
