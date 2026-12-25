// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Request-abort admin endpoint.

use crate::server::app_context::AppContext;
use crate::workers::worker::Worker;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::stream::{self, StreamExt};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// Cap on concurrent in-flight `/abort_request` fan-out requests.
const MAX_CONCURRENT_ABORT: usize = 32;

/// Body of `POST /abort_request`, mirroring the engine's `AbortRequest`.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AbortParams {
    rid: Option<String>,
    #[serde(default)]
    abort_all: bool,
}

/// One worker that failed to acknowledge the abort, with a reason.
#[derive(Serialize)]
pub struct FailedWorker {
    pub worker: String,
    pub error: String,
}

/// Per-worker breakdown of an `/abort_request` fan-out.
#[derive(Serialize)]
pub struct AbortResult {
    pub successful: Vec<String>,
    pub failed: Vec<FailedWorker>,
    pub total_workers: usize,
    pub message: String,
}

impl AbortResult {
    fn from_outcomes(
        total_workers: usize,
        successful: Vec<String>,
        failed: Vec<FailedWorker>,
    ) -> Self {
        let message = if total_workers == 0 {
            "No workers registered; nothing to abort".to_string()
        } else if failed.is_empty() {
            format!("Successfully sent abort to all {} workers", total_workers)
        } else {
            format!(
                "Abort request: {} succeeded, {} failed",
                successful.len(),
                failed.len()
            )
        };
        Self {
            successful,
            failed,
            total_workers,
            message,
        }
    }
}

/// `POST /abort_request` — fan SGLang's `/abort_request` admin call out to
/// every registered worker and report a per-worker breakdown.
///
/// The router does not track which worker owns a given `rid`, so the abort
/// is sent to the whole fleet; engines that do not hold the request ignore
/// it. Like `/flush_cache`, this deliberately bypasses the circuit breaker
/// and forwards the caller's `Authorization` header.
///
/// Status: `200 OK` when every worker acknowledged (or the fleet is
/// empty); `400 BAD_REQUEST` when neither `rid` nor `abort_all` is given;
/// `502 BAD_GATEWAY` when at least one worker failed.
pub async fn abort_request(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    Json(params): Json<AbortParams>,
) -> Response {
    let rid = params.rid.as_deref().unwrap_or("");
    if rid.is_empty() && !params.abort_all {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": "rid is required unless abort_all is true"
            })),
        )
            .into_response();
    }

    let workers = ctx.registry.all();
    let total_workers = workers.len();
    if workers.is_empty() {
        tracing::warn!("abort_request called but no workers are registered");
        return (
            StatusCode::OK,
            Json(AbortResult::from_outcomes(0, Vec::new(), Vec::new())),
        )
            .into_response();
    }

    let (successful, failed) = fan_out_abort(
        &workers,
        ctx.proxy.admin_client(),
        ctx.proxy.request_timeout,
        headers.get(header::AUTHORIZATION),
        rid,
        params.abort_all,
    )
    .await;

    if failed.is_empty() {
        tracing::info!(total_workers, "abort_request: all workers acknowledged");
    } else {
        tracing::warn!(
            total_workers,
            succeeded = successful.len(),
            failed = failed.len(),
            "abort_request: some workers failed",
        );
    }

    let status = if failed.is_empty() {
        StatusCode::OK
    } else {
        StatusCode::BAD_GATEWAY
    };
    (
        status,
        Json(AbortResult::from_outcomes(
            total_workers,
            successful,
            failed,
        )),
    )
        .into_response()
}

async fn fan_out_abort(
    workers: &[Arc<Worker>],
    client: &Client,
    timeout: Duration,
    auth: Option<&HeaderValue>,
    rid: &str,
    abort_all: bool,
) -> (Vec<String>, Vec<FailedWorker>) {
    let urls: Vec<String> = workers.iter().map(|w| w.url.clone()).collect();
    let body = serde_json::json!({ "rid": rid, "abort_all": abort_all });

    let outcomes = stream::iter(urls)
        .map(|url| {
            let mut request = client
                .post(format!("{}/abort_request", url.trim_end_matches('/')))
                .json(&body)
                .timeout(timeout);
            if let Some(auth) = auth {
                request = request.header(header::AUTHORIZATION, auth);
            }
            async move { (url, request.send().await) }
        })
        .buffer_unordered(MAX_CONCURRENT_ABORT)
        .collect::<Vec<_>>()
        .await;

    let mut successful = Vec::new();
    let mut failed = Vec::new();
    for (url, result) in outcomes {
        match result {
            Ok(resp) if resp.status().is_success() => successful.push(url),
            Ok(resp) => failed.push(FailedWorker {
                worker: url,
                error: format!("HTTP {}", resp.status()),
            }),
            Err(e) => failed.push(FailedWorker {
                worker: url,
                error: format!("{:#}", anyhow::Error::new(e)),
            }),
        }
    }
    (successful, failed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
    use axum::body::Body;
    use axum::http::Request;
    use axum::routing::post;
    use axum::Router;
    use http_body_util::BodyExt;
    use serde_json::Value;
    use tokio::net::TcpListener;
    use tower::ServiceExt;

    async fn spawn_fake_abort_worker(status: StatusCode) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route("/abort_request", post(move || async move { status }));
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://127.0.0.1:{port}")
    }

    fn ctx_with_workers(urls: &[&str]) -> Arc<AppContext> {
        let ctx = AppContext::stub();
        for (i, url) in urls.iter().enumerate() {
            ctx.registry
                .add(WorkerSpec {
                    id: WorkerId(format!("w-{i}")),
                    url: (*url).to_string(),
                    mode: WorkerMode::Plain,
                    model_ids: vec![ModelId("stub-model".into())],
                    ..Default::default()
                })
                .expect("worker accepted");
        }
        Arc::new(ctx)
    }

    async fn post_abort(ctx: Arc<AppContext>, body: Value) -> (StatusCode, Value) {
        let app = crate::server::app::build_router(ctx);
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/abort_request")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = res.status();
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        (status, body)
    }

    #[tokio::test]
    async fn all_workers_succeed_returns_200() {
        let u1 = spawn_fake_abort_worker(StatusCode::OK).await;
        let u2 = spawn_fake_abort_worker(StatusCode::OK).await;
        let (status, body) = post_abort(
            ctx_with_workers(&[&u1, &u2]),
            serde_json::json!({"rid": "r1"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["total_workers"], 2);
        assert_eq!(body["successful"].as_array().unwrap().len(), 2);
        assert!(body["failed"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn partial_failure_returns_502_with_breakdown() {
        let ok_url = spawn_fake_abort_worker(StatusCode::OK).await;
        let err_url = spawn_fake_abort_worker(StatusCode::INTERNAL_SERVER_ERROR).await;
        let (status, body) = post_abort(
            ctx_with_workers(&[&ok_url, &err_url]),
            serde_json::json!({"rid": "r1"}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["failed"].as_array().unwrap().len(), 1);
        assert_eq!(body["failed"][0]["worker"], err_url);
    }

    #[tokio::test]
    async fn missing_rid_and_abort_all_returns_400() {
        let (status, _) = post_abort(Arc::new(AppContext::stub()), serde_json::json!({})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn abort_all_without_rid_is_accepted() {
        let url = spawn_fake_abort_worker(StatusCode::OK).await;
        let (status, body) = post_abort(
            ctx_with_workers(&[&url]),
            serde_json::json!({"abort_all": true}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["total_workers"], 1);
    }
}
