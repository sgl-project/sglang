// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::common::mock_worker::MockWorker;
use futures::StreamExt;
use http_body_util::BodyExt;
use sgl_router::server::app_context::ChatRouting;

fn pd_specs(prefill: &str, decode: &str) -> Vec<WorkerSpec> {
    let spec = |id: &str, url: &str, mode| WorkerSpec {
        id: WorkerId(id.into()),
        url: url.into(),
        mode,
        model_ids: vec![ModelId("tiny".into())],
        bootstrap_port: Some(8997),
        ..Default::default()
    };
    vec![
        spec("p", prefill, WorkerMode::Prefill),
        spec("d", decode, WorkerMode::Decode),
    ]
}

fn pd_ctx(prefill: &str, decode: &str, reorg: bool) -> Arc<AppContext> {
    let mut ctx = build_ctx(pd_specs(prefill, decode));
    if reorg {
        let mutable = Arc::get_mut(&mut ctx).unwrap();
        mutable.config.model.policy = PolicyKind::PowerOfTwo;
        let state = sgl_router::state::kv_events::KvEventIndex::new();
        let (resolver, _) = sgl_router::policies_reorg::factory::build_resolver(
            &mutable.config.model,
            &state,
            None,
        )
        .unwrap();
        mutable.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
    }
    ctx
}

fn chat(stream: bool) -> Request<Body> {
    Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "tiny", "stream": stream}).to_string(),
        ))
        .unwrap()
}

/// A worker that answers `status` once `release` is notified.
async fn start_gated(release: Arc<tokio::sync::Notify>, status: StatusCode) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let release = release.clone();
            async move {
                release.notified().await;
                (status, axum::Json(json!({})))
            }
        }),
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

/// A worker that sends rejection headers and the first JSON chunk, but holds
/// the rest of its error body until released by the test.
async fn start_gated_error_body(
    release_headers: Arc<tokio::sync::Notify>,
    release_body: Arc<tokio::sync::Notify>,
) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let release_headers = release_headers.clone();
            let release_body = release_body.clone();
            async move {
                release_headers.notified().await;
                let chunks = futures::stream::iter([Ok::<_, std::convert::Infallible>(
                    Bytes::from_static(b"{\"error\":"),
                )])
                .chain(futures::stream::once(async move {
                    release_body.notified().await;
                    Ok(Bytes::from_static(b"\"rejected\"}"))
                }));
                (
                    StatusCode::BAD_REQUEST,
                    [(axum::http::header::CONTENT_TYPE, "application/json")],
                    Body::from_stream(chunks),
                )
            }
        }),
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

async fn wait_until(mut done: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(2), async {
        while !done() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

/// Request outcomes recorded against the worker at `url`.
fn outcomes(ctx: &AppContext, url: &str, mode: &str) -> Vec<String> {
    let prefix = format!(
        r#"sgl_router_worker_requests_total{{worker_url="{url}",model_id="tiny",mode="{mode}",outcome=""#
    );
    let metrics = ctx.metrics.render();
    metrics
        .lines()
        .filter_map(|line| Some(line.strip_prefix(&prefix)?.split('"').next()?.to_string()))
        .collect()
}

/// Either side's failure ends the request without waiting for the other side.
#[tokio::test]
async fn pd_failure_returns_without_waiting_for_the_other_side() {
    let rejected = json!({"error": "rejected"});
    let error = |status| MockWorker::start_returning_error(status, rejected.clone());
    let hanging = || MockWorker::start_hanging(Duration::from_secs(10));
    for reorg in [false, true] {
        for stream in [false, true] {
            // (prefill, decode, client status, router error code, whether prefill is blamed)
            let cases = [
                (
                    error(StatusCode::BAD_REQUEST).await,
                    hanging().await,
                    StatusCode::BAD_REQUEST,
                    None,
                    true,
                ),
                (
                    error(StatusCode::SERVICE_UNAVAILABLE).await,
                    hanging().await,
                    StatusCode::SERVICE_UNAVAILABLE,
                    None,
                    true,
                ),
                (
                    error(StatusCode::INTERNAL_SERVER_ERROR).await,
                    hanging().await,
                    StatusCode::BAD_GATEWAY,
                    Some("prefill_failed"),
                    true,
                ),
                // Transport failure: the prefill body is cut off.
                (
                    MockWorker::start_returning_partial_body(StatusCode::OK, b"{").await,
                    hanging().await,
                    StatusCode::BAD_GATEWAY,
                    Some("upstream_body_incomplete"),
                    true,
                ),
                (
                    hanging().await,
                    error(StatusCode::TOO_MANY_REQUESTS).await,
                    StatusCode::TOO_MANY_REQUESTS,
                    None,
                    false,
                ),
            ];
            for (prefill, decode, expected, code, prefill_blamed) in cases {
                let ctx = pd_ctx(&prefill.url, &decode.url, reorg);
                let response = tokio::time::timeout(
                    Duration::from_secs(1),
                    build_router(ctx.clone()).oneshot(chat(stream)),
                )
                .await
                .unwrap()
                .unwrap();
                assert_eq!(response.status(), expected);
                let router_code = response.headers().get("x-router-error-code").cloned();
                assert_eq!(router_code.as_ref().map(|c| c.to_str().unwrap()), code);
                let body = response.into_body().collect().await.unwrap().to_bytes();
                if code.is_none() {
                    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), rejected);
                }
                let (blamed, other) = match prefill_blamed {
                    true => ((&prefill.url, "prefill"), (&decode.url, "decode")),
                    false => ((&decode.url, "decode"), (&prefill.url, "prefill")),
                };
                assert_eq!(outcomes(&ctx, blamed.0, blamed.1).len(), 1);
                let workers = ctx.registry.workers_for(&ModelId("tiny".into()));
                wait_until(|| workers.iter().all(|w| w.router_inflight_load() == 0)).await;
                if prefill_blamed {
                    // A blamed prefill means decode was dispatched and then dropped,
                    // which is counted rather than dropped from the per-worker series.
                    assert_eq!(outcomes(&ctx, other.0, other.1), ["cancelled"]);
                } else {
                    // Decode rejected the request and cancelled prefill; depending on
                    // scheduling, prefill was either cancelled in-flight or dropped
                    // before its spawned task started.
                    let prefill_outcomes = outcomes(&ctx, other.0, other.1);
                    assert!(
                        prefill_outcomes.is_empty() || prefill_outcomes == ["cancelled"],
                        "unexpected prefill outcomes: {prefill_outcomes:?}"
                    );
                }
            }
        }
    }
}

/// Rejection headers are sufficient to cancel a PD peer. Holding the error
/// body must not retain the other request's engine work or router load.
#[tokio::test]
async fn pd_failure_cancels_peer_before_error_body() {
    for reorg in [false, true] {
        for wait_for_prefill in [false, true] {
            for stream in [false, true] {
                for prefill_fails in [false, true] {
                    let peer = MockWorker::start_hanging(Duration::from_secs(10)).await;
                    let release_headers = Arc::new(tokio::sync::Notify::new());
                    let release_body = Arc::new(tokio::sync::Notify::new());
                    let rejected_url =
                        start_gated_error_body(release_headers.clone(), release_body.clone()).await;
                    let (prefill, decode, peer_id, peer_mode, failed_mode) = if prefill_fails {
                        (&rejected_url, &peer.url, "d", "decode", "prefill")
                    } else {
                        (&peer.url, &rejected_url, "p", "prefill", "decode")
                    };
                    let mut ctx = pd_ctx(prefill, decode, reorg);
                    Arc::get_mut(&mut ctx)
                        .unwrap()
                        .config
                        .proxy
                        .stream_after_prefill = wait_for_prefill;
                    let router = build_router(ctx.clone());
                    let request = tokio::spawn(async move {
                        let response = router.oneshot(chat(stream)).await.unwrap();
                        let status = response.status();
                        let body = response.into_body().collect().await.unwrap().to_bytes();
                        (status, body)
                    });

                    // Prove that both sides were dispatched before rejecting.
                    let sent = peer.captured_json().await;
                    release_headers.notify_one();
                    let worker = ctx.registry.get(&WorkerId(peer_id.into())).unwrap();
                    wait_until(|| {
                        !peer.abort_log.lock().unwrap().is_empty()
                            && worker.router_inflight_load() == 0
                    })
                    .await;
                    assert!(!request.is_finished());
                    assert_eq!(
                        peer.abort_log.lock().unwrap()[0],
                        json!({"rid": sent["rid"], "abort_all": false})
                    );

                    // Only now allow the failed side to finish its error body.
                    release_body.notify_one();
                    let (status, body) = tokio::time::timeout(Duration::from_secs(2), request)
                        .await
                        .unwrap()
                        .unwrap();
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                    assert_eq!(
                        serde_json::from_slice::<Value>(&body).unwrap(),
                        json!({"error": "rejected"})
                    );
                    assert_eq!(outcomes(&ctx, &peer.url, peer_mode), ["cancelled"]);
                    assert_eq!(outcomes(&ctx, &rejected_url, failed_mode), ["client_error"]);
                }
            }
        }
    }
}

/// Until decode streams its first token, a prefill failure aborts decode: before
/// decode's headers the client sees prefill's error, after them the stream breaks.
#[tokio::test]
async fn prefill_failure_aborts_decode_before_its_first_token() {
    for reorg in [false, true] {
        for early_headers in [false, true] {
            let decode = if early_headers {
                MockWorker::start_slow_stream(vec!["data: late\n\n"], Duration::from_secs(10)).await
            } else {
                MockWorker::start_hanging(Duration::from_secs(10)).await
            };
            let release = Arc::new(tokio::sync::Notify::new());
            let prefill_url = start_gated(release.clone(), StatusCode::BAD_REQUEST).await;
            let ctx = pd_ctx(&prefill_url, &decode.url, reorg);
            let request = tokio::spawn(build_router(ctx.clone()).oneshot(chat(early_headers)));
            wait_until(|| decode.captured.lock().unwrap().last_body.is_some()).await;
            if early_headers {
                let response = request.await.unwrap().unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                release.notify_one();
                assert!(response.into_body().collect().await.is_err());
                assert!(ctx.metrics.render().contains(&format!(
                    r#"sgl_router_stream_outcome_total{{worker_url="{}",model_id="tiny",outcome="aborted"}} 1"#,
                    decode.url
                )));
            } else {
                release.notify_one();
                let response = request.await.unwrap().unwrap();
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            }
            let workers = ctx.registry.workers_for(&ModelId("tiny".into()));
            wait_until(|| {
                !decode.abort_log.lock().unwrap().is_empty()
                    && workers.iter().all(|w| w.router_inflight_load() == 0)
            })
            .await;
            let sent = parse_body(decode.captured.lock().unwrap().last_body.as_ref().unwrap());
            assert_eq!(
                decode.abort_log.lock().unwrap()[0],
                json!({"rid": sent["rid"], "abort_all": false})
            );
            // Decode's dispatch is proven by the `wait_until` above, so it owes
            // the per-worker series an outcome either way: `success` once it
            // committed 200 headers (the broken stream is `stream_outcome`'s to
            // report), `cancelled` when prefill's failure dropped it first.
            let expected = if early_headers {
                "success"
            } else {
                "cancelled"
            };
            assert_eq!(outcomes(&ctx, &decode.url, "decode"), [expected]);
        }
    }
}

/// Decode's headers do not wait for prefill, and once decode streams its first
/// token KV transfer is done, so a later prefill failure leaves the stream intact.
#[tokio::test]
async fn prefill_failure_after_decode_first_token_keeps_the_stream() {
    for reorg in [false, true] {
        let decode = MockWorker::start_slow_stream(
            vec!["data: a\n\n", "data: [DONE]\n\n"],
            Duration::from_millis(100),
        )
        .await;
        let release = Arc::new(tokio::sync::Notify::new());
        let prefill_url = start_gated(release.clone(), StatusCode::INTERNAL_SERVER_ERROR).await;
        let ctx = pd_ctx(&prefill_url, &decode.url, reorg);
        let response = build_router(ctx.clone()).oneshot(chat(true)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        assert_eq!(body.next().await.unwrap().unwrap(), "data: a\n\n");
        release.notify_one();
        let prefill = ctx.registry.get(&WorkerId("p".into())).unwrap();
        wait_until(|| prefill.router_inflight_load() == 0).await;
        assert_eq!(body.next().await.unwrap().unwrap(), "data: [DONE]\n\n");
        assert!(body.next().await.is_none());
        assert!(decode.abort_log.lock().unwrap().is_empty());
        assert_eq!(outcomes(&ctx, &prefill_url, "prefill"), ["error"]);
        assert_eq!(outcomes(&ctx, &decode.url, "decode"), ["success"]);
    }
}

/// A decode server that holds the connection until `release`, then drops it
/// without sending response headers to trigger a transport failure.
async fn start_dropping_decode(release: Arc<tokio::sync::Notify>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        if let Ok((stream, _)) = listener.accept().await {
            release.notified().await;
            drop(stream);
        }
    });
    url
}

/// On a non-2xx or transport decode failure, prefill must be aborted so it does
/// not stay stuck in bootstrap until timeout or hold router load guards.
#[tokio::test]
async fn decode_failure_aborts_prefill() {
    for reorg in [false, true] {
        for wait_for_prefill in [false, true] {
            for status in [
                Some(StatusCode::BAD_REQUEST),
                Some(StatusCode::TOO_MANY_REQUESTS),
                Some(StatusCode::INTERNAL_SERVER_ERROR),
                None, // transport drop -> 502 Bad Gateway
            ] {
                let prefill = MockWorker::start_hanging(Duration::from_secs(10)).await;
                let release = Arc::new(tokio::sync::Notify::new());
                let decode_url = match status {
                    Some(code) => start_gated(release.clone(), code).await,
                    None => start_dropping_decode(release.clone()).await,
                };
                let mut ctx = pd_ctx(&prefill.url, &decode_url, reorg);
                Arc::get_mut(&mut ctx)
                    .unwrap()
                    .config
                    .proxy
                    .stream_after_prefill = wait_for_prefill;
                let request = tokio::spawn(build_router(ctx.clone()).oneshot(chat(false)));
                wait_until(|| prefill.captured.lock().unwrap().last_body.is_some()).await;
                release.notify_one();
                let response = tokio::time::timeout(Duration::from_secs(2), request)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                assert_eq!(response.status(), status.unwrap_or(StatusCode::BAD_GATEWAY));
                let workers = ctx.registry.workers_for(&ModelId("tiny".into()));
                wait_until(|| {
                    !prefill.abort_log.lock().unwrap().is_empty()
                        && workers.iter().all(|w| w.router_inflight_load() == 0)
                })
                .await;
                let sent = parse_body(prefill.captured.lock().unwrap().last_body.as_ref().unwrap());
                assert_eq!(
                    prefill.abort_log.lock().unwrap()[0],
                    json!({"rid": sent["rid"], "abort_all": false})
                );
                assert_eq!(outcomes(&ctx, &prefill.url, "prefill"), ["cancelled"]);
            }
        }
    }
}

/// On a 2xx decode response, prefill stays detached so KV transfer can drain.
#[tokio::test]
async fn decode_success_leaves_prefill_running() {
    for reorg in [false, true] {
        let release = Arc::new(tokio::sync::Notify::new());
        let prefill_url = start_gated(release.clone(), StatusCode::OK).await;
        let decode = MockWorker::start(vec![]).await;
        let ctx = pd_ctx(&prefill_url, &decode.url, reorg);
        let response = build_router(ctx.clone())
            .oneshot(chat(false))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let prefill = ctx.registry.get(&WorkerId("p".into())).unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(prefill.router_inflight_load(), 1);
        release.notify_one();
        wait_until(|| prefill.router_inflight_load() == 0).await;
        assert_eq!(outcomes(&ctx, &prefill_url, "prefill"), ["success"]);
    }
}

/// A decode that answers a streaming request with 200 once `release` is notified,
/// sending `body` as one chunk per element with a pause between them.
async fn start_gated_sse(
    release: Arc<tokio::sync::Notify>,
    body: &'static [&'static str],
) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let release = release.clone();
            async move {
                release.notified().await;
                let chunks = futures::stream::iter(body).then(|chunk| async move {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    Ok::<_, std::convert::Infallible>(*chunk)
                });
                (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(chunks),
                )
            }
        }),
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

/// A streaming decode answers its headers before bootstrap, so a 200 stream
/// that ends on an error event with no token must still abort prefill, while
/// one that delivers a token leaves prefill to finish the KV transfer.
#[tokio::test]
async fn decode_stream_without_a_token_aborts_prefill() {
    const ERROR: &[&str] =
        &["data: {\"error\": {\"message\": \"too long\", \"code\": 400}}\n\ndata: [DONE]\n\n"];
    const SPLIT_ERROR: &[&str] = &[
        "data: {\"err",
        "or\": {\"message\": \"too long\", \"code\": 400}}\n\ndata: [DONE]\n\n",
    ];
    const TOKEN: &[&str] =
        &["data: {\"choices\": [{\"delta\": {\"content\": \"hi\"}}]}\n\ndata: [DONE]\n\n"];
    for (body, aborted) in [(ERROR, true), (SPLIT_ERROR, true), (TOKEN, false)] {
        let prefill = MockWorker::start_hanging(Duration::from_secs(10)).await;
        let release = Arc::new(tokio::sync::Notify::new());
        let decode_url = start_gated_sse(release.clone(), body).await;
        let ctx = pd_ctx(&prefill.url, &decode_url, false);
        let request = tokio::spawn(build_router(ctx.clone()).oneshot(chat(true)));
        wait_until(|| prefill.captured.lock().unwrap().last_body.is_some()).await;
        release.notify_one();
        let response = tokio::time::timeout(Duration::from_secs(2), request)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let received = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(received, body.concat().as_bytes());
        let worker = ctx.registry.get(&WorkerId("p".into())).unwrap();
        if aborted {
            wait_until(|| {
                !prefill.abort_log.lock().unwrap().is_empty() && worker.router_inflight_load() == 0
            })
            .await;
            assert_eq!(outcomes(&ctx, &prefill.url, "prefill"), ["cancelled"]);
        } else {
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(prefill.abort_log.lock().unwrap().is_empty());
            assert_eq!(worker.router_inflight_load(), 1);
        }
    }
}

/// When the stale-request timeout expires a PD request in flight, prefill is
/// aborted alongside decode and releases its load guards immediately.
#[tokio::test]
async fn pd_expiration_aborts_prefill() {
    use sgl_router::state::load_monitor::router_inflight_load::{
        spawn_janitor, RouterInflightLoadRegistry, SystemTimeClock,
    };

    let prefill = MockWorker::start_hanging(Duration::from_secs(10)).await;
    let decode = MockWorker::start_hanging(Duration::from_secs(10)).await;
    let cfg = config();
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    for spec in pd_specs(&prefill.url, &decode.url) {
        let _ = registry.add(spec);
    }
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    let router_inflight_load =
        RouterInflightLoadRegistry::new(Arc::new(SystemTimeClock), Duration::from_millis(100));
    let _janitor = spawn_janitor(Arc::clone(&router_inflight_load), Duration::from_millis(20));
    let ctx = Arc::new(AppContext::with_router_inflight_load(
        cfg,
        tokenizers,
        proxy,
        registry,
        policies,
        router_inflight_load,
    ));
    let response = tokio::time::timeout(
        Duration::from_secs(3),
        build_router(ctx.clone()).oneshot(chat(false)),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    let workers = ctx.registry.workers_for(&ModelId("tiny".into()));
    wait_until(|| {
        !prefill.abort_log.lock().unwrap().is_empty()
            && !decode.abort_log.lock().unwrap().is_empty()
            && workers.iter().all(|w| w.router_inflight_load() == 0)
    })
    .await;
    let sent = parse_body(prefill.captured.lock().unwrap().last_body.as_ref().unwrap());
    assert_eq!(
        prefill.abort_log.lock().unwrap()[0],
        json!({"rid": sent["rid"], "abort_all": false})
    );
    assert_eq!(outcomes(&ctx, &prefill.url, "prefill"), ["cancelled"]);
}

/// A streaming prefill that fails after committing a 200 is still a prefill failure.
#[tokio::test]
async fn prefill_sse_error_event_is_a_prefill_failure() {
    for reorg in [false, true] {
        let prefill =
            MockWorker::start(vec!["data: {\"error\": {\"message\": \"boom\"}}\n\n"]).await;
        let decode = MockWorker::start_hanging(Duration::from_secs(10)).await;
        let ctx = pd_ctx(&prefill.url, &decode.url, reorg);
        let response = tokio::time::timeout(
            Duration::from_secs(1),
            build_router(ctx.clone()).oneshot(chat(true)),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(response.headers()["x-router-error-code"], "prefill_failed");
        assert_eq!(outcomes(&ctx, &prefill.url, "prefill"), ["error"]);
    }
}

/// An SSE error event with a 4xx code is the engine refusing the request, not a prefill fault.
#[tokio::test]
async fn prefill_sse_client_error_passes_through() {
    const EVENT: &str = "data: {\"error\": {\"object\": \"error\", \"message\": \"Invalid grammar\", \"type\": \"BAD_REQUEST\", \"param\": null, \"code\": 400}}\n\n";
    let error = EVENT.strip_prefix("data: ").unwrap();
    for reorg in [false, true] {
        let prefill = MockWorker::start(vec![EVENT, "data: [DONE]\n\n"]).await;
        let decode = MockWorker::start_hanging(Duration::from_secs(10)).await;
        let ctx = pd_ctx(&prefill.url, &decode.url, reorg);
        let response = tokio::time::timeout(
            Duration::from_secs(1),
            build_router(ctx.clone()).oneshot(chat(true)),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(response.headers().get("x-router-error-code").is_none());
        let body = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap(),
            serde_json::from_str::<Value>(error).unwrap(),
        );
        assert_eq!(outcomes(&ctx, &prefill.url, "prefill"), ["client_error"]);
    }
}
