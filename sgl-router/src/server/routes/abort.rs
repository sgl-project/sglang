// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Request-abort admin endpoint.

use crate::server::app_context::AppContext;
use crate::workers::worker::Worker;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::stream::{FuturesUnordered, StreamExt};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;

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
/// is sent to the whole fleet. An engine that does not hold the `rid`
/// remembers it for a short time (30 s at the time of writing) in case the
/// abort overtook its request, so reusing an aborted `rid` within that
/// window can abort the new request on any worker. Engine schedulers match
/// `rid` by prefix, so callers should not use a `rid` that is a prefix of
/// another. Like `/flush_cache`, this deliberately bypasses the circuit
/// breaker and forwards the caller's `Authorization` header. The whole fan-out is
/// bounded by one `request_timeout` window: workers that have not
/// acknowledged by that deadline (including ones still queued behind the
/// concurrency cap) are reported as failed rather than extending the call
/// by a timeout window per batch.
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

/// POST `/abort_request` to each worker concurrently (bounded by
/// [`MAX_CONCURRENT_ABORT`]) and partition the outcomes into (successful
/// URLs, failed workers). `timeout` bounds the whole fan-out, not each
/// batch: without an overall deadline, a fleet with several batches of
/// unresponsive workers would keep one abort call open for a timeout
/// window per batch. Workers still outstanding at the deadline — in
/// flight or queued behind the concurrency cap — are reported as failed.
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
    let deadline = tokio::time::Instant::now() + timeout;
    let semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_ABORT));

    let mut pending: HashSet<usize> = (0..urls.len()).collect();
    let mut tasks: FuturesUnordered<_> = urls
        .iter()
        .cloned()
        .enumerate()
        .map(|(idx, url)| {
            let client = client.clone();
            let auth = auth.cloned();
            let body = body.clone();
            let semaphore = Arc::clone(&semaphore);
            async move {
                // The semaphore is never closed, so acquiring cannot fail.
                let _permit = semaphore
                    .acquire_owned()
                    .await
                    .expect("abort semaphore never closed");
                let mut request = client
                    .post(format!("{}/abort_request", url.trim_end_matches('/')))
                    .json(&body)
                    .timeout(timeout);
                if let Some(auth) = &auth {
                    request = request.header(header::AUTHORIZATION, auth);
                }
                (idx, url, request.send().await)
            }
        })
        .collect();

    let mut successful = Vec::new();
    let mut failed = Vec::new();
    loop {
        match tokio::time::timeout_at(deadline, tasks.next()).await {
            Ok(Some((idx, url, result))) => {
                pending.remove(&idx);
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
            Ok(None) => break,
            Err(_) => {
                // Dropping `tasks` cancels the outstanding requests.
                for idx in pending.drain() {
                    failed.push(FailedWorker {
                        worker: urls[idx].clone(),
                        error: format!(
                            "abort fan-out deadline of {timeout:?} exceeded before this worker acknowledged"
                        ),
                    });
                }
                break;
            }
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

    async fn spawn_hanging_abort_worker() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route(
            "/abort_request",
            post(|| async {
                tokio::time::sleep(Duration::from_secs(60)).await;
                StatusCode::OK
            }),
        );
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
    async fn fan_out_deadline_bounds_all_batches() {
        // More unresponsive workers than the concurrency cap: the queued
        // batch must not add a second timeout window to the call.
        let url = spawn_hanging_abort_worker().await;
        let urls: Vec<&str> = vec![&url; MAX_CONCURRENT_ABORT + 1];
        let ctx = ctx_with_workers(&urls);
        let workers = ctx.registry.all();
        let timeout = Duration::from_millis(200);
        let started = tokio::time::Instant::now();
        let (successful, failed) =
            fan_out_abort(&workers, &Client::new(), timeout, None, "r1", false).await;
        assert!(
            started.elapsed() < timeout * 5,
            "fan-out took {:?}, expected about one {timeout:?} window",
            started.elapsed()
        );
        assert!(successful.is_empty());
        assert_eq!(failed.len(), MAX_CONCURRENT_ABORT + 1);
        // In-flight workers may report their own request timeout instead;
        // the queued one can only be cut off by the fan-out deadline.
        assert!(failed.iter().any(|f| f.error.contains("deadline")));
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
