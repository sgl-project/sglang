// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `--retry-max-attempts`: a dispatch that fails before any response reaches
//! the client is retried on a worker the request has not tried yet, under both
//! legacy and reorg routing.

use crate::common::mock_worker::MockWorker;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::{AppContext, ChatRouting};
use sgl_router::state::load_monitor::router_inflight_load::{
    RouterInflightLoadRegistry, SystemTimeClock,
};
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

fn config(max_attempts: u32) -> Config {
    Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            ..Default::default()
        },
        observability: ObservabilityConfig::default(),
        model: ModelConfig {
            aliases: Vec::new(),
            id: "tiny".into(),
            tokenizer_path: Some("tests/fixtures/tiny_tokenizer.json".into()),
            disable_input_ids_forwarding: false,
            tokenizer: Default::default(),
            policy: PolicyKind::RoundRobin,
            decode_policy: Default::default(),
            dp_aware: false,
            dp_rank_policy: Default::default(),
            decode_dp_rank_policy: None,
            bucket_config: None,
            reorg_buckets: None,
            reorg_admission: Default::default(),
            circuit_breaker: None,
            cache_aware: None,
            sticky: None,
            affinity: None,
            fused: None,
            eligibility: None,
            sampling_overrides: Default::default(),
            default_chat_template_kwargs: Default::default(),
        },
        discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
            urls: vec!["http://placeholder:0".into()],
        }),
        proxy: ProxyConfig {
            max_attempts: NonZeroU32::new(max_attempts).unwrap(),
            ..Default::default()
        },
        router_inflight_load: InflightLoadConfig::default(),
    }
}

fn spec(id: &str, url: &str, mode: WorkerMode) -> WorkerSpec {
    WorkerSpec {
        id: WorkerId(id.into()),
        url: url.into(),
        mode,
        model_ids: vec![ModelId("tiny".into())],
        bootstrap_port: (mode == WorkerMode::Prefill).then_some(8997),
        ..Default::default()
    }
}

/// A router over `workers`, with legacy round-robin or reorg power-of-two routing.
fn router_ctx(
    workers: &[(&str, &str, WorkerMode)],
    max_attempts: u32,
    reorg: bool,
) -> Arc<AppContext> {
    let mut cfg = config(max_attempts);
    if reorg {
        cfg.model.policy = PolicyKind::PowerOfTwo;
    }
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    for (id, url, mode) in workers {
        registry.add(spec(id, url, *mode)).unwrap();
    }
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    let mut ctx = AppContext::new(cfg, tokenizers, proxy, registry, policies);
    if reorg {
        let state = sgl_router::state::kv_events::KvEventIndex::new();
        let (resolver, _) =
            sgl_router::policies_reorg::factory::build_resolver(&ctx.config.model, &state, None)
                .unwrap();
        ctx.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
    }
    Arc::new(ctx)
}

fn chat(stream: bool) -> Request<Body> {
    chat_with(json!({"stream": stream}))
}

/// A chat request carrying `fields` on top of the model and one message.
fn chat_with(mut fields: Value) -> Request<Body> {
    fields["model"] = json!("tiny");
    fields["messages"] = json!([{"role": "user", "content": "hi"}]);
    Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(fields.to_string()))
        .unwrap()
}

fn hit(worker: &MockWorker) -> bool {
    worker.captured.lock().unwrap().last_body.is_some()
}

fn retries(ctx: &AppContext) -> u64 {
    let metrics = ctx.metrics.render();
    metrics
        .lines()
        .find_map(|line| line.strip_prefix(r#"sgl_router_retries_total{model_id="tiny"} "#))
        .map_or(0, |count| count.parse().unwrap())
}

/// A URL nothing listens on, so a dispatch to it fails to connect.
async fn dead_url() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    format!("http://{}", listener.local_addr().unwrap())
}

fn rejected() -> Value {
    json!({"error": "rejected"})
}

/// Requests until the failing worker has been picked; every one still succeeds.
#[tokio::test]
async fn failed_attempt_succeeds_on_another_worker() {
    for reorg in [false, true] {
        for stream in [false, true] {
            let ok = MockWorker::start(vec!["data: {}\n\n", "data: [DONE]\n\n"]).await;
            let unavailable =
                MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, rejected())
                    .await;
            let dead = dead_url().await;
            let ctx = router_ctx(
                &[
                    ("ok", &ok.url, WorkerMode::Plain),
                    ("unavailable", &unavailable.url, WorkerMode::Plain),
                    ("dead", &dead, WorkerMode::Plain),
                ],
                3,
                reorg,
            );
            let app = build_router(ctx.clone());
            // Both failing workers are picked first at least once, so two retries show up.
            for _ in 0..50 {
                let response = app.clone().oneshot(chat(stream)).await.unwrap();
                assert_eq!(response.status(), StatusCode::OK, "reorg={reorg}");
                if hit(&unavailable) && retries(&ctx) >= 2 {
                    break;
                }
            }
            assert!(hit(&unavailable), "reorg={reorg}: 503 worker never picked");
            assert!(
                retries(&ctx) >= 2,
                "reorg={reorg}: retries {}",
                retries(&ctx)
            );
        }
    }
}

/// With every worker failing, each is tried once and the client sees the last failure.
#[tokio::test]
async fn exhausted_workers_return_the_last_failure() {
    for reorg in [false, true] {
        for stream in [false, true] {
            let a = MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, rejected())
                .await;
            let b = MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, rejected())
                .await;
            let ctx = router_ctx(
                &[
                    ("a", &a.url, WorkerMode::Plain),
                    ("b", &b.url, WorkerMode::Plain),
                ],
                3,
                reorg,
            );
            let response = build_router(ctx.clone())
                .oneshot(chat(stream))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(hit(&a) && hit(&b), "reorg={reorg}: both workers tried");
            assert_eq!(retries(&ctx), 1, "reorg={reorg}");
        }
    }
}

/// A retry waits out its jittered backoff, at least half the initial delay.
#[tokio::test]
async fn retry_backs_off_before_the_next_attempt() {
    let a = MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, rejected()).await;
    let b = MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, rejected()).await;
    let mut ctx = router_ctx(
        &[
            ("a", &a.url, WorkerMode::Plain),
            ("b", &b.url, WorkerMode::Plain),
        ],
        2,
        false,
    );
    Arc::get_mut(&mut ctx)
        .unwrap()
        .config
        .proxy
        .initial_backoff_ms = 400;
    let started = std::time::Instant::now();
    let response = build_router(ctx).oneshot(chat(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        started.elapsed() >= Duration::from_millis(200),
        "{:?}",
        started.elapsed()
    );
}

/// Client errors and a single attempt are never retried.
#[tokio::test]
async fn client_errors_and_a_single_attempt_are_not_retried() {
    for reorg in [false, true] {
        for (status, max_attempts, body) in [
            (StatusCode::BAD_REQUEST, 3, rejected()),
            (
                StatusCode::BAD_REQUEST,
                3,
                json!({"message": "x".repeat(65537)}),
            ),
            (StatusCode::SERVICE_UNAVAILABLE, 1, rejected()),
        ] {
            let a = MockWorker::start_returning_error(status, body.clone()).await;
            let b = MockWorker::start_returning_error(status, body).await;
            let ctx = router_ctx(
                &[
                    ("a", &a.url, WorkerMode::Plain),
                    ("b", &b.url, WorkerMode::Plain),
                ],
                max_attempts,
                reorg,
            );
            let response = build_router(ctx.clone())
                .oneshot(chat(false))
                .await
                .unwrap();
            assert_eq!(response.status(), status);
            assert_eq!(
                [hit(&a), hit(&b)].iter().filter(|hit| **hit).count(),
                1,
                "reorg={reorg} status={status}"
            );
            assert_eq!(retries(&ctx), 0);
        }
    }
}

/// In PD mode, a failed prefill or decode is excluded and the request is
/// re-paired; the retried pair shares one fresh bootstrap room.
#[tokio::test]
async fn pd_retry_repairs_around_the_failed_side() {
    for reorg in [false, true] {
        // A failing prefill answers at once; decode waits for KV, as an engine would.
        let failing_prefill =
            MockWorker::start_returning_error(StatusCode::INTERNAL_SERVER_ERROR, rejected()).await;
        let prefill = MockWorker::start(vec![]).await;
        let decode = MockWorker::start_hanging(Duration::from_millis(100)).await;
        let ctx = router_ctx(
            &[
                ("p-failing", &failing_prefill.url, WorkerMode::Prefill),
                ("p", &prefill.url, WorkerMode::Prefill),
                ("d", &decode.url, WorkerMode::Decode),
            ],
            3,
            reorg,
        );
        let app = build_router(ctx.clone());
        for _ in 0..50 {
            let response = app.clone().oneshot(chat(false)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "reorg={reorg}");
            if hit(&failing_prefill) {
                break;
            }
        }
        assert!(
            hit(&failing_prefill),
            "reorg={reorg}: failing prefill never picked"
        );
        assert!(retries(&ctx) >= 1);
        // The last request was the retried one: its decode carries the new prefill's room.
        let room = |body: Value| body["bootstrap_room"].clone();
        assert_eq!(
            room(prefill.captured_json().await),
            room(decode.captured_json().await)
        );

        // A failing decode is excluded the same way.
        let prefill = MockWorker::start(vec![]).await;
        let failing_decode =
            MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, rejected()).await;
        let decode = MockWorker::start(vec![]).await;
        let ctx = router_ctx(
            &[
                ("p", &prefill.url, WorkerMode::Prefill),
                ("d-failing", &failing_decode.url, WorkerMode::Decode),
                ("d", &decode.url, WorkerMode::Decode),
            ],
            3,
            reorg,
        );
        let app = build_router(ctx.clone());
        for _ in 0..50 {
            let response = app.clone().oneshot(chat(false)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "reorg={reorg}");
            if hit(&failing_decode) {
                break;
            }
        }
        assert!(
            hit(&failing_decode),
            "reorg={reorg}: failing decode never picked"
        );
        assert!(retries(&ctx) >= 1);
    }
}

/// A raw HTTP/1.1 worker that reads each of its first `closes` requests and
/// closes the connection without answering, as an engine whose HTTP worker
/// died after taking the request in, then answers the rest; returns the JSON
/// bodies it read.
async fn start_closing_after_read(closes: usize) -> (String, Arc<std::sync::Mutex<Vec<Value>>>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let bodies = Arc::new(std::sync::Mutex::new(Vec::new()));
    let read = Arc::clone(&bodies);
    tokio::spawn(async move {
        let mut accepted = 0;
        while let Ok((mut socket, _)) = listener.accept().await {
            accepted += 1;
            let mut raw = Vec::new();
            let mut buf = [0; 4096];
            let body = loop {
                match socket.read(&mut buf).await {
                    Ok(0) | Err(_) => break None,
                    Ok(n) => raw.extend_from_slice(&buf[..n]),
                }
                let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
                    continue;
                };
                let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
                let length: usize = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .map_or(0, |value| value.trim().parse().unwrap());
                if raw.len() >= end + 4 + length {
                    break Some(raw[end + 4..end + 4 + length].to_vec());
                }
            };
            if let Some(body) = body.and_then(|body| serde_json::from_slice(&body).ok()) {
                read.lock().unwrap().push(body);
            }
            if accepted > closes {
                let answer = json!({
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": "tiny",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                 "finish_reason": "stop"}],
                })
                .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{answer}",
                    answer.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
            }
        }
    });
    (url, bodies)
}

/// The PD legs among `bodies`, and the aborts; waits for `aborts` of the latter.
async fn legs_and_aborts(
    bodies: &std::sync::Mutex<Vec<Value>>,
    aborts: usize,
) -> (Vec<Value>, Vec<Value>) {
    let start = std::time::Instant::now();
    loop {
        let read = bodies.lock().unwrap().clone();
        let (legs, aborted): (Vec<Value>, Vec<Value>) = read
            .into_iter()
            .partition(|body| !body["bootstrap_room"].is_null());
        if aborted.len() >= aborts {
            return (legs, aborted);
        }
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "{} aborts, expected {aborts}",
            aborted.len()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn closed_connections(ctx: &AppContext, worker_url: &str, action: &str) -> u64 {
    let prefix = format!(
        r#"sgl_router_worker_closed_connections_total{{worker_url="{worker_url}",action="{action}"}} "#
    );
    ctx.metrics
        .render()
        .lines()
        .find_map(|line| line.strip_prefix(prefix.as_str()))
        .map_or(0, |count| count.parse().unwrap())
}

/// A PD leg whose connection the engine closes after reading it is not sent
/// again as is: a second copy with the same bootstrap room would register a
/// second receiver on the decode, which crashes its scheduler once the KV
/// arrives. The pair is sent again at once on the same workers with a new
/// room, the closed copy is aborted, and no retry attempt is spent on it.
#[tokio::test]
async fn pd_leg_closed_once_is_resent_as_a_new_pair() {
    for reorg in [false, true] {
        let prefill = MockWorker::start(vec![]).await;
        let (decode_url, decode_bodies) = start_closing_after_read(1).await;
        let ctx = router_ctx(
            &[
                ("p", &prefill.url, WorkerMode::Prefill),
                ("d", &decode_url, WorkerMode::Decode),
            ],
            1,
            reorg,
        );
        let response = build_router(ctx.clone())
            .oneshot(chat(false))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "reorg={reorg}");
        let (legs, aborts) = legs_and_aborts(&decode_bodies, 1).await;
        assert_eq!(legs.len(), 2, "reorg={reorg}: {legs:?}");
        assert_ne!(legs[0]["bootstrap_room"], legs[1]["bootstrap_room"]);
        assert_ne!(legs[0]["rid"], legs[1]["rid"]);
        assert_eq!(aborts[0]["rid"], legs[0]["rid"], "reorg={reorg}");
        assert_eq!(
            prefill.captured_json().await["bootstrap_room"],
            legs[1]["bootstrap_room"]
        );
        assert_eq!(retries(&ctx), 0, "reorg={reorg}");
        assert_eq!(closed_connections(&ctx, &decode_url, "redispatched"), 1);
        assert_eq!(closed_connections(&ctx, &decode_url, "failed"), 0);
    }
}

/// A decode that closes the connection on the fresh pair too is an ordinary
/// failure: it is excluded and the retry moves to another decode.
#[tokio::test]
async fn pd_leg_closed_twice_is_retried_on_another_decode() {
    for reorg in [false, true] {
        let prefill = MockWorker::start(vec![]).await;
        let (closing_url, closed_bodies) = start_closing_after_read(usize::MAX).await;
        let decode = MockWorker::start(vec![]).await;
        let ctx = router_ctx(
            &[
                ("p", &prefill.url, WorkerMode::Prefill),
                ("d-closing", &closing_url, WorkerMode::Decode),
                ("d", &decode.url, WorkerMode::Decode),
            ],
            3,
            reorg,
        );
        let app = build_router(ctx.clone());
        for _ in 0..50 {
            let response = app.clone().oneshot(chat(false)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "reorg={reorg}");
            if !closed_bodies.lock().unwrap().is_empty() {
                break;
            }
        }
        let (legs, aborts) = legs_and_aborts(&closed_bodies, 2).await;
        assert_eq!(legs.len(), 2, "reorg={reorg}: {legs:?}");
        assert_ne!(legs[0]["bootstrap_room"], legs[1]["bootstrap_room"]);
        for leg in &legs {
            assert!(aborts.iter().any(|abort| abort["rid"] == leg["rid"]));
        }
        assert!(retries(&ctx) >= 1, "reorg={reorg}");
        let retried = decode.captured_json().await;
        for leg in &legs {
            assert_ne!(leg["bootstrap_room"], retried["bootstrap_room"]);
        }
        assert_eq!(
            prefill.captured_json().await["bootstrap_room"],
            retried["bootstrap_room"]
        );
        assert_eq!(closed_connections(&ctx, &closing_url, "redispatched"), 1);
        assert_eq!(closed_connections(&ctx, &closing_url, "failed"), 1);
    }
}

/// A pair whose rid the caller set is not sent again on a closed connection:
/// the other side may still hold that rid with no abort to clear it, and an
/// engine refuses a rid twice. The close is an ordinary failure, and the retry
/// avoids the whole pair.
#[tokio::test]
async fn pd_leg_closed_with_a_caller_rid_is_retried_on_another_pair() {
    for reorg in [false, true] {
        let prefills = [
            MockWorker::start(vec![]).await,
            MockWorker::start(vec![]).await,
        ];
        let (closing_url, closed_bodies) = start_closing_after_read(usize::MAX).await;
        let decode = MockWorker::start(vec![]).await;
        let ctx = router_ctx(
            &[
                ("p1", &prefills[0].url, WorkerMode::Prefill),
                ("p2", &prefills[1].url, WorkerMode::Prefill),
                ("d-closing", &closing_url, WorkerMode::Decode),
                ("d", &decode.url, WorkerMode::Decode),
            ],
            3,
            reorg,
        );
        let app = build_router(ctx.clone());
        let mut rid = String::new();
        for i in 0..50 {
            rid = format!("caller-rid-{i}");
            let request = chat_with(json!({"rid": rid}));
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "reorg={reorg}");
            if !closed_bodies.lock().unwrap().is_empty() {
                break;
            }
        }
        let (legs, aborts) = legs_and_aborts(&closed_bodies, 0).await;
        assert_eq!(legs.len(), 1, "reorg={reorg}: {legs:?}");
        assert_eq!(legs[0]["rid"], rid, "reorg={reorg}");
        assert!(aborts.is_empty(), "reorg={reorg}: {aborts:?}");
        assert!(retries(&ctx) >= 1, "reorg={reorg}");
        let retried = decode.captured_json().await;
        assert_eq!(retried["rid"], rid, "reorg={reorg}");
        assert_ne!(legs[0]["bootstrap_room"], retried["bootstrap_room"]);
        let mut rooms = Vec::new();
        for prefill in &prefills {
            if hit(prefill) {
                rooms.push(prefill.captured_json().await["bootstrap_room"].clone());
            }
        }
        assert!(rooms.contains(&retried["bootstrap_room"]), "reorg={reorg}");
        assert_eq!(closed_connections(&ctx, &closing_url, "redispatched"), 0);
        assert_eq!(closed_connections(&ctx, &closing_url, "failed"), 1);
    }
}

/// A caller's rid may still be live on the failed pair's prefill, so the retry
/// avoids both sides; with a single prefill there is nothing left to retry on.
#[tokio::test]
async fn pd_retry_with_a_caller_rid_avoids_the_whole_pair() {
    for reorg in [false, true] {
        let prefill = MockWorker::start(vec![]).await;
        let failing_decode =
            MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, rejected()).await;
        let decode = MockWorker::start(vec![]).await;
        let ctx = router_ctx(
            &[
                ("p", &prefill.url, WorkerMode::Prefill),
                ("d-failing", &failing_decode.url, WorkerMode::Decode),
                ("d", &decode.url, WorkerMode::Decode),
            ],
            3,
            reorg,
        );
        let app = build_router(ctx.clone());
        for _ in 0..50 {
            let request = chat_with(json!({"rid": "caller-rid"}));
            let status = app.clone().oneshot(request).await.unwrap().status();
            if hit(&failing_decode) {
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "reorg={reorg}");
                break;
            }
            assert_eq!(status, StatusCode::OK, "reorg={reorg}");
        }
        assert!(
            hit(&failing_decode),
            "reorg={reorg}: failing decode never picked"
        );
        assert_eq!(retries(&ctx), 0, "reorg={reorg}");
    }
}

/// Retries share the request's stale deadline: none starts once it has passed.
#[tokio::test]
async fn retries_stop_at_the_request_deadline() {
    let workers = [
        MockWorker::start_hanging(Duration::from_secs(5)).await,
        MockWorker::start_hanging(Duration::from_secs(5)).await,
        MockWorker::start_hanging(Duration::from_secs(5)).await,
    ];
    let mut ctx = router_ctx(
        &[
            ("a", &workers[0].url, WorkerMode::Plain),
            ("b", &workers[1].url, WorkerMode::Plain),
            ("c", &workers[2].url, WorkerMode::Plain),
        ],
        3,
        false,
    );
    // Each attempt times out after 200 ms; the request may live 300 ms.
    let context = Arc::get_mut(&mut ctx).unwrap();
    context.proxy = Arc::new(Proxy::new(Duration::from_millis(200)).unwrap());
    context.router_inflight_load =
        RouterInflightLoadRegistry::new(Arc::new(SystemTimeClock), Duration::from_millis(300));
    let response = build_router(ctx.clone())
        .oneshot(chat(false))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(workers.iter().filter(|worker| hit(worker)).count(), 2);
    assert_eq!(retries(&ctx), 1);
}

/// A failed /generate attempt must not consume the OpenAI response converter.
#[tokio::test]
async fn retried_completions_keep_the_openai_response_format() {
    use crate::common::streaming::{collect_body, parse_sse_data};
    use sgl_router::workers::{EngineProfile, WireProtocol};

    for streaming in [false, true] {
        let ok = MockWorker::start(vec![
            "data: {\"text\":\"ok\",\"meta_info\":{\"id\":\"r\",\"finish_reason\":{\"type\":\"stop\"}}}\n\n",
            "data: [DONE]\n\n",
        ]).await;
        let unavailable =
            MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, rejected()).await;
        let ctx = router_ctx(&[], 2, false);
        for (id, worker) in [("ok", &ok), ("unavailable", &unavailable)] {
            ctx.registry
                .add_with_cb(
                    spec(id, &worker.url, WorkerMode::Plain),
                    None,
                    EngineProfile {
                        openai: Some(Arc::default()),
                        ..WireProtocol::default().into()
                    },
                )
                .unwrap();
        }
        let app = build_router(ctx.clone());
        // Round robin visits both workers within two requests, regardless of registry order.
        for _ in 0..2 {
            let response = app
                .clone()
                .oneshot(
                    Request::post("/v1/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({"model":"tiny", "prompt":"hi", "stream":streaming}).to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = collect_body(response.into_body()).await;
            let response: Value = if streaming {
                let events = parse_sse_data(&body);
                assert_eq!(events.last().unwrap(), "[DONE]");
                serde_json::from_str(&events[0]).unwrap()
            } else {
                serde_json::from_slice(&body).unwrap()
            };
            assert_eq!(response["object"], "text_completion");
            assert_eq!(response["choices"][0]["text"], "ok");
        }
        assert!(hit(&unavailable));
        assert!(retries(&ctx) > 0);
    }
}

/// A lone failing worker leaves a retry nowhere to go: the failure returns at
/// once. In PD mode the same holds when the failed role has no other worker.
#[tokio::test]
async fn a_retry_with_no_untried_worker_skips_the_backoff() {
    for reorg in [false, true] {
        let failing =
            MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, rejected()).await;
        let ok = MockWorker::start(vec![]).await;
        // Decode waits for KV, as an engine would, so the prefill's failure lands first.
        let waiting = MockWorker::start_hanging(Duration::from_millis(100)).await;
        let pools = [
            vec![("a", failing.url.as_str(), WorkerMode::Plain)],
            vec![
                ("p", failing.url.as_str(), WorkerMode::Prefill),
                ("d", waiting.url.as_str(), WorkerMode::Decode),
            ],
            vec![
                ("p", ok.url.as_str(), WorkerMode::Prefill),
                ("d", failing.url.as_str(), WorkerMode::Decode),
            ],
        ];
        for workers in &pools {
            let mut ctx = router_ctx(workers, 2, reorg);
            let proxy = &mut Arc::get_mut(&mut ctx).unwrap().config.proxy;
            proxy.initial_backoff_ms = 10_000;
            proxy.max_backoff_ms = 10_000;
            let response = tokio::time::timeout(
                Duration::from_secs(2),
                build_router(ctx.clone()).oneshot(chat(false)),
            )
            .await
            .expect("no backoff with nowhere to retry")
            .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "reorg={reorg} workers={workers:?}"
            );
            assert_eq!(retries(&ctx), 0, "reorg={reorg} workers={workers:?}");
        }
    }
}
