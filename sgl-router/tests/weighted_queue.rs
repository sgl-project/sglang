// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, Request, StatusCode},
    response::IntoResponse,
    routing::post,
    Json,
};
use futures::{future::BoxFuture, FutureExt};
use serde_json::{json, Value};
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::proxy::Proxy;
use sgl_router::server::{
    app::build_router,
    app_context::AppContext,
    weighted_queue::{QueueMode, WeightedQueueConfig},
};
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use std::{
    num::NonZeroU32,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};
use tokio::sync::{mpsc, oneshot};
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

struct Arrival {
    forwarded_weight: Option<String>,
    forwarded_tenant: Option<String>,
    id: String,
    release: oneshot::Sender<()>,
}
struct Engine {
    url: String,
    arrivals: mpsc::UnboundedReceiver<Arrival>,
    task: tokio::task::JoinHandle<()>,
}
impl Drop for Engine {
    fn drop(&mut self) {
        self.task.abort();
    }
}
async fn engine() -> Engine {
    engine_status(StatusCode::OK).await
}
async fn engine_status(status: StatusCode) -> Engine {
    let (tx, rx) = mpsc::unbounded_channel();
    let app = axum::Router::new()
        .route("/v1/chat/completions", post(fake_chat))
        .with_state((tx, status));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    Engine {
        url,
        arrivals: rx,
        task,
    }
}
async fn fake_chat(
    State((tx, status)): State<(mpsc::UnboundedSender<Arrival>, StatusCode)>,
    headers: HeaderMap,
    Json(v): Json<Value>,
) -> axum::response::Response {
    let (release, wait) = oneshot::channel();
    tx.send(Arrival {
        forwarded_tenant: headers
            .get("x-sgl-tenant-id")
            .map(|value| value.to_str().unwrap().to_owned()),
        forwarded_weight: headers
            .get("x-sgl-request-weight")
            .map(|value| value.to_str().unwrap().to_owned()),
        id: v["messages"][0]["content"].as_str().unwrap().into(),
        release,
    })
    .unwrap();
    if v["stream"] == true {
        let stream = futures::stream::once(async move {
            let _ = wait.await;
            if status != StatusCode::OK {
                return Err(std::io::Error::other("engine stream failed"));
            }
            Ok::<_, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n"))
        });
        return (
            [("content-type", "text/event-stream")],
            Body::from_stream(stream),
        )
            .into_response();
    }
    let _ = wait.await;
    if status != StatusCode::OK {
        return (status, Json(json!({"error":"retry"}))).into_response();
    }
    Json(json!({"id":"test","object":"chat.completion","model":"tiny","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]})).into_response()
}
fn limits(queued: usize, timeout: u64) -> WeightedQueueConfig {
    WeightedQueueConfig {
        max_inflight: 1,
        max_queued_requests: queued,
        max_queued_body_bytes: 1_000_000,
        queue_timeout_ms: timeout,
        ..Default::default()
    }
}
fn context(engine: &Engine, queue: Option<WeightedQueueConfig>) -> Arc<AppContext> {
    let mut cfg = config(1);
    cfg.server.weighted_queue = queue;
    context_config(engine, cfg)
}
fn context_config(engine: &Engine, cfg: Config) -> Arc<AppContext> {
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    registry
        .add(WorkerSpec {
            id: WorkerId("fake".into()),
            url: engine.url.clone(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        })
        .unwrap();
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    Arc::new(AppContext::new(
        cfg,
        tokenizers,
        Arc::new(Proxy::new(Duration::from_secs(10)).unwrap()),
        registry,
        policies,
    ))
}
fn request(id: &str, weight: Option<&str>, stream: bool) -> Request<Body> {
    let mut req = Request::post("/v1/chat/completions").header("content-type", "application/json");
    if let Some(weight) = weight {
        req = req.header("x-sgl-request-weight", weight);
    }
    req.body(Body::from(
        json!({"model":"tiny", "messages":[{"role":"user","content":id}],"stream":stream})
            .to_string(),
    ))
    .unwrap()
}
type ResponseFuture = BoxFuture<'static, axum::response::Response>;
fn dispatch(ctx: &Arc<AppContext>, req: Request<Body>) -> ResponseFuture {
    let app = build_router(ctx.clone());
    async move { app.oneshot(req).await.unwrap() }.boxed()
}
fn enqueue(ctx: &Arc<AppContext>, id: &str, weight: &str) -> ResponseFuture {
    poll_ingress(dispatch(ctx, request(id, Some(weight), false)))
}
fn poll_ingress(mut future: ResponseFuture) -> ResponseFuture {
    // Poll ingress synchronously through admission; no worker may be selected yet.
    let waker = futures::task::noop_waker();
    assert!(matches!(
        future.as_mut().poll(&mut Context::from_waker(&waker)),
        Poll::Pending
    ));
    future
}
fn tenant_request(id: &str, tenant: &str, weight: &str) -> Request<Body> {
    let mut req = request(id, Some(weight), false);
    req.headers_mut()
        .insert("x-sgl-tenant-id", tenant.parse().unwrap());
    req
}
fn tenant_enqueue(ctx: &Arc<AppContext>, id: &str, tenant: &str, weight: &str) -> ResponseFuture {
    poll_ingress(dispatch(ctx, tenant_request(id, tenant, weight)))
}
fn tenant_limits(queued: usize, timeout: u64) -> WeightedQueueConfig {
    WeightedQueueConfig {
        mode: QueueMode::Tenant,
        max_tenants: 8,
        max_queued_requests_per_tenant: queued,
        max_queued_body_bytes_per_tenant: 1_000_000,
        ..limits(queued * 2, timeout)
    }
}
async fn arrival(engine: &mut Engine) -> Arrival {
    tokio::time::timeout(Duration::from_secs(5), engine.arrivals.recv())
        .await
        .unwrap()
        .unwrap()
}
async fn finish(future: ResponseFuture) {
    let response = tokio::time::timeout(Duration::from_secs(5), future)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
}
fn error(response: &axum::response::Response, status: StatusCode, code: &str) {
    assert_eq!(response.status(), status);
    assert_eq!(response.headers()["x-router-error-code"], code);
}

#[tokio::test]
async fn weighted_public_requests_reorder_and_keep_low_weight_progressing() {
    let mut engine = engine().await;
    let ctx = context(&engine, Some(limits(128, 10_000)));
    let queue = ctx.weighted_queue.as_ref().unwrap();
    let blocker = queue
        .acquire(1, 0, tokio::time::Instant::now() + Duration::from_secs(10))
        .await
        .unwrap();
    let four = enqueue(&ctx, "four", "4");
    let two = enqueue(&ctx, "two", "2");
    let one = enqueue(&ctx, "one", "1");
    let mut tasks = vec![
        tokio::spawn(finish(four)),
        tokio::spawn(finish(two)),
        tokio::spawn(finish(one)),
    ];
    drop(blocker);
    let a = arrival(&mut engine).await;
    assert_eq!(a.id, "four");
    assert_eq!(a.forwarded_weight, None);
    let high = enqueue(&ctx, "high", "100");
    tasks.push(tokio::spawn(finish(high)));
    a.release.send(()).unwrap();
    let a = arrival(&mut engine).await;
    assert_eq!(
        a.id, "high",
        "a fresh high weight may overtake queued weight two"
    );
    let mut trace = vec!["four".to_string(), a.id.clone()];
    let mut current = a;
    let mut saw_two = false;
    let mut saw_one = false;
    // Serving weight two leaves two high requests with the same virtual finish tag.
    // Each subsequent progress step may therefore require two high completions.
    for _ in 0..200 {
        let high = enqueue(&ctx, "high", "100");
        tasks.push(tokio::spawn(finish(high)));
        current.release.send(()).unwrap();
        current = arrival(&mut engine).await;
        trace.push(current.id.clone());
        saw_two |= current.id == "two";
        saw_one |= current.id == "one";
        if saw_two && saw_one {
            break;
        }
    }
    assert!(
        saw_two && saw_one,
        "low weights must progress under continuous high arrivals; saw_two={saw_two}, saw_one={saw_one}, arrivals={trace:?}"
    );
    current.release.send(()).unwrap();
    // The two displaced low-weight requests leave two high requests queued.
    for _ in 0..2 {
        let a = arrival(&mut engine).await;
        a.release.send(()).unwrap();
    }
    for task in tasks {
        task.await.unwrap();
    }
}

#[tokio::test]
async fn public_rejections_and_cancelled_waiters_never_reach_engine() {
    let mut engine = engine().await;
    let ctx = context(&engine, Some(limits(1, 100)));
    let queue = ctx.weighted_queue.as_ref().unwrap();
    let blocker = queue
        .acquire(1, 0, tokio::time::Instant::now() + Duration::from_secs(10))
        .await
        .unwrap();
    for value in ["0", "101", "-1", "1.5", "", "abc"] {
        error(
            &dispatch(&ctx, request("invalid", Some(value), false)).await,
            StatusCode::BAD_REQUEST,
            "invalid_request_weight",
        );
    }
    let mut duplicate = request("duplicate", Some("1"), false);
    duplicate
        .headers_mut()
        .append("x-sgl-request-weight", "2".parse().unwrap());
    error(
        &dispatch(&ctx, duplicate).await,
        StatusCode::BAD_REQUEST,
        "invalid_request_weight",
    );
    let waiter = enqueue(&ctx, "cancelled", "1");
    error(
        &dispatch(&ctx, request("full", Some("1"), false)).await,
        StatusCode::TOO_MANY_REQUESTS,
        "weighted_queue_full",
    );
    drop(waiter);
    let timed = enqueue(&ctx, "timeout", "1");
    error(
        &tokio::time::timeout(Duration::from_secs(3), timed)
            .await
            .unwrap(),
        StatusCode::GATEWAY_TIMEOUT,
        "weighted_queue_timeout",
    );
    let closed = enqueue(&ctx, "closed", "1");
    ctx.mark_not_ready();
    error(
        &closed.await,
        StatusCode::SERVICE_UNAVAILABLE,
        "weighted_queue_unavailable",
    );
    drop(blocker);
    assert!(matches!(
        engine.arrivals.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
}

#[tokio::test]
async fn disabled_queue_ignores_weight_and_preserves_body_limit() {
    let mut engine = engine().await;
    let ctx = context(&engine, None);
    let running = tokio::spawn(finish(dispatch(
        &ctx,
        request("ignored", Some("invalid"), false),
    )));
    let a = arrival(&mut engine).await;
    assert_eq!(a.id, "ignored");
    assert_eq!(a.forwarded_weight.as_deref(), Some("invalid"));
    a.release.send(()).unwrap();
    running.await.unwrap();
    let oversized = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from("x".repeat(1024)))
        .unwrap();
    let response = sgl_router::server::app::build_router_with_body_limit(ctx.clone(), 512)
        .oneshot(oversized)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert!(engine.arrivals.try_recv().is_err());
}

#[tokio::test]
async fn stream_headers_keep_slot_until_eof_or_client_drop() {
    for (cancel, stream_error) in [(false, false), (true, false), (false, true)] {
        let mut engine = engine_status(if stream_error {
            StatusCode::BAD_GATEWAY
        } else {
            StatusCode::OK
        })
        .await;
        let ctx = context(&engine, Some(limits(1, 10_000)));
        let stream = tokio::spawn(dispatch(&ctx, request("stream", None, true)));
        let a = arrival(&mut engine).await;
        let response = tokio::time::timeout(Duration::from_secs(5), stream)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let waiting = enqueue(&ctx, "next", "1");
        error(
            &dispatch(&ctx, request("full", None, false)).await,
            StatusCode::TOO_MANY_REQUESTS,
            "weighted_queue_full",
        );
        assert!(engine.arrivals.try_recv().is_err());
        let next = tokio::spawn(async move {
            let response = waiting.await;
            let expected = if stream_error {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::OK
            };
            assert_eq!(response.status(), expected);
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
        });
        if cancel {
            drop(response);
            let _ = a.release.send(());
        } else {
            a.release.send(()).unwrap();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
            assert_eq!(body.is_err(), stream_error);
        }
        let a = arrival(&mut engine).await;
        assert_eq!(a.id, "next");
        a.release.send(()).unwrap();
        next.await.unwrap();
    }
}

#[tokio::test]
async fn retry_keeps_one_admission_slot_across_worker_attempts() {
    let mut good = engine().await;
    let mut bad = engine_status(StatusCode::SERVICE_UNAVAILABLE).await;
    let mut ctx = context(&good, Some(limits(1, 10_000)));
    Arc::get_mut(&mut ctx).unwrap().config.proxy.max_attempts = NonZeroU32::new(2).unwrap();
    ctx.registry
        .add(WorkerSpec {
            id: WorkerId("retry-failure".into()),
            url: bad.url.clone(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        })
        .unwrap();
    let mut observed_retry = false;
    for _ in 0..4 {
        let running = tokio::spawn(finish(dispatch(&ctx, request("retry", None, false))));
        let (first, failed) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                arrival = good.arrivals.recv() => (arrival.unwrap(), false),
                arrival = bad.arrivals.recv() => (arrival.unwrap(), true),
            }
        })
        .await
        .unwrap();
        let waiting = enqueue(&ctx, "cancelled", "1");
        error(
            &dispatch(&ctx, request("full", None, false)).await,
            StatusCode::TOO_MANY_REQUESTS,
            "weighted_queue_full",
        );
        first.release.send(()).unwrap();
        if failed {
            let second = arrival(&mut good).await;
            assert_eq!(second.id, "retry");
            // Retrying neither releases the original slot nor acquires a second one.
            error(
                &dispatch(&ctx, request("still-full", None, false)).await,
                StatusCode::TOO_MANY_REQUESTS,
                "weighted_queue_full",
            );
            assert!(bad.arrivals.try_recv().is_err());
            drop(waiting);
            second.release.send(()).unwrap();
            observed_retry = true;
        } else {
            drop(waiting);
        }
        running.await.unwrap();
        if observed_retry {
            break;
        }
    }
    assert!(
        observed_retry,
        "round robin must exercise the failing worker"
    );
    let permit = tokio::time::timeout(
        Duration::from_secs(5),
        ctx.weighted_queue.as_ref().unwrap().acquire(
            1,
            0,
            tokio::time::Instant::now() + Duration::from_secs(5),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    drop(permit);
}

#[tokio::test]
async fn request_budget_includes_queue_and_retry_backoff() {
    let mut bad = engine_status(StatusCode::SERVICE_UNAVAILABLE).await;
    let mut ctx = context(&bad, Some(limits(1, 10_000)));
    let mutable = Arc::get_mut(&mut ctx).unwrap();
    mutable.config.proxy.max_attempts = NonZeroU32::new(2).unwrap();
    mutable.config.proxy.initial_backoff_ms = 1_000;
    mutable.config.proxy.max_backoff_ms = 1_000;
    mutable.proxy = Arc::new(Proxy::new(Duration::from_millis(100)).unwrap());
    let blocker = ctx
        .weighted_queue
        .as_ref()
        .unwrap()
        .acquire(1, 0, tokio::time::Instant::now() + Duration::from_secs(5))
        .await
        .unwrap();
    let started = tokio::time::Instant::now();
    let queued = enqueue(&ctx, "budget", "1");
    let running = tokio::spawn(queued);
    // Deliberately consume most of the request's wall-clock budget in admission.
    tokio::time::sleep(Duration::from_millis(80)).await;
    drop(blocker);
    let first = arrival(&mut bad).await;
    assert_eq!(first.id, "budget");
    first.release.send(()).unwrap();
    let response = tokio::time::timeout_at(started + Duration::from_millis(350), running)
        .await
        .expect("queue wait and retry backoff must share the 100ms request budget")
        .unwrap();
    assert!(response.status().is_server_error());
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(bad.arrivals.try_recv().is_err());
}

#[tokio::test]
async fn tenant_backlog_does_not_multiply_share_and_preserves_fifo() {
    let mut engine = engine().await;
    let ctx = context(&engine, Some(tenant_limits(128, 10_000)));
    let blocker = ctx
        .weighted_queue
        .as_ref()
        .unwrap()
        .acquire_for(
            Some("blocker"),
            1,
            0,
            tokio::time::Instant::now() + Duration::from_secs(10),
        )
        .await
        .unwrap();
    let mut tasks = Vec::new();
    for i in 0..100 {
        tasks.push(tokio::spawn(finish(tenant_enqueue(
            &ctx,
            &format!("a-{i}"),
            "a",
            "1",
        ))));
    }
    tasks.push(tokio::spawn(finish(tenant_enqueue(&ctx, "b", "b", "1"))));
    drop(blocker);
    let mut next_a = 0;
    let mut b_position = None;
    for position in 0..101 {
        let a = arrival(&mut engine).await;
        assert_eq!(a.forwarded_weight, None);
        assert_eq!(a.forwarded_tenant, None);
        if a.id == "b" {
            b_position = Some(position);
        } else {
            assert_eq!(a.id, format!("a-{next_a}"));
            next_a += 1;
        }
        a.release.send(()).unwrap();
    }
    assert!(
        b_position.unwrap() <= 3,
        "a tenant's backlog must not buy extra share"
    );
    assert_eq!(next_a, 100);
    for task in tasks {
        task.await.unwrap();
    }
}

#[tokio::test]
async fn tenant_four_to_one_share_is_observed_at_worker_with_both_backlogged() {
    let mut engine = engine().await;
    let ctx = context(&engine, Some(tenant_limits(128, 10_000)));
    let blocker = ctx
        .weighted_queue
        .as_ref()
        .unwrap()
        .acquire_for(
            Some("blocker"),
            1,
            0,
            tokio::time::Instant::now() + Duration::from_secs(10),
        )
        .await
        .unwrap();
    let mut tasks = Vec::new();
    for i in 0..100 {
        tasks.push(tokio::spawn(finish(tenant_enqueue(
            &ctx,
            &format!("a-{i}"),
            "a",
            "4",
        ))));
        tasks.push(tokio::spawn(finish(tenant_enqueue(
            &ctx,
            &format!("b-{i}"),
            "b",
            "1",
        ))));
    }
    drop(blocker);
    let mut first_fifty_a = 0;
    let mut next_a = 0;
    let mut next_b = 0;
    for position in 0..200 {
        let a = arrival(&mut engine).await;
        if a.id.starts_with("a-") {
            assert_eq!(a.id, format!("a-{next_a}"));
            next_a += 1;
            if position < 50 {
                first_fifty_a += 1;
            }
        } else {
            assert_eq!(a.id, format!("b-{next_b}"));
            next_b += 1;
        }
        a.release.send(()).unwrap();
    }
    assert!(
        (39..=41).contains(&first_fifty_a),
        "worker observed {first_fifty_a}:{} instead of 4:1",
        50 - first_fifty_a
    );
    for task in tasks {
        task.await.unwrap();
    }
}

#[tokio::test]
async fn tenant_quota_cancellation_and_timeout_release_tenant_capacity() {
    let mut engine = engine().await;
    let mut cfg = tenant_limits(1, 100);
    cfg.max_tenants = 3;
    let ctx = context(&engine, Some(cfg));
    let blocker = ctx
        .weighted_queue
        .as_ref()
        .unwrap()
        .acquire_for(
            Some("blocker"),
            1,
            0,
            tokio::time::Instant::now() + Duration::from_secs(10),
        )
        .await
        .unwrap();
    let cancelled = tenant_enqueue(&ctx, "cancelled", "a", "1");
    let rejected = dispatch(&ctx, tenant_request("full", "a", "1")).await;
    assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
    let b = tenant_enqueue(&ctx, "b", "b", "1");
    drop(cancelled);
    let timed = tenant_enqueue(&ctx, "timeout", "c", "1");
    error(
        &tokio::time::timeout(Duration::from_secs(3), timed)
            .await
            .unwrap(),
        StatusCode::GATEWAY_TIMEOUT,
        "weighted_queue_timeout",
    );
    drop(b);
    let replacement = tenant_enqueue(&ctx, "replacement", "d", "1");
    let running = tokio::spawn(finish(replacement));
    drop(blocker);
    let a = arrival(&mut engine).await;
    assert_eq!(a.id, "replacement");
    a.release.send(()).unwrap();
    running.await.unwrap();
    assert!(engine.arrivals.try_recv().is_err());
}

#[tokio::test]
async fn tenant_headers_are_validated_and_off_mode_preserves_headers() {
    let engine = engine().await;
    let ctx = context(&engine, Some(tenant_limits(8, 10_000)));
    for tenant in [None, Some(""), Some("a b"), Some("\t")] {
        let mut req = request("invalid", Some("1"), false);
        if let Some(tenant) = tenant {
            req.headers_mut()
                .insert("x-sgl-tenant-id", tenant.parse().unwrap());
        }
        error(
            &dispatch(&ctx, req).await,
            StatusCode::BAD_REQUEST,
            "invalid_tenant_id",
        );
    }
    let long = "a".repeat(129);
    error(
        &dispatch(&ctx, tenant_request("long", &long, "1")).await,
        StatusCode::BAD_REQUEST,
        "invalid_tenant_id",
    );
    let mut duplicate = tenant_request("duplicate", "a", "1");
    duplicate
        .headers_mut()
        .append("x-sgl-tenant-id", "b".parse().unwrap());
    error(
        &dispatch(&ctx, duplicate).await,
        StatusCode::BAD_REQUEST,
        "invalid_tenant_id",
    );
    drop(ctx);
    let mut engine = engine;
    let ctx = context(
        &engine,
        Some(WeightedQueueConfig {
            mode: QueueMode::Off,
            ..limits(1, 100)
        }),
    );
    assert!(ctx.weighted_queue.is_none());
    let running = tokio::spawn(finish(dispatch(
        &ctx,
        tenant_request("off", "a", "invalid"),
    )));
    let a = arrival(&mut engine).await;
    assert_eq!(a.forwarded_weight.as_deref(), Some("invalid"));
    assert_eq!(a.forwarded_tenant.as_deref(), Some("a"));
    a.release.send(()).unwrap();
    running.await.unwrap();
}

fn backend_context(engine: &Engine) -> Arc<AppContext> {
    backend_context_with_queue(engine, tenant_limits(128, 10_000))
}
fn backend_context_with_queue(engine: &Engine, mut queue: WeightedQueueConfig) -> Arc<AppContext> {
    let mut cfg = config(1);
    queue.max_inflight = 8;
    queue.backend = Some(
        sgl_router::server::backend_capacity::BackendCapacityConfig {
            max_inflight_per_worker: 1,
            poll_interval_ms: 20,
            limits: Default::default(),
        },
    );
    cfg.server.weighted_queue = Some(queue);
    context_config(engine, cfg)
}
fn report_load(ctx: &AppContext, engine: &Engine, running: u64, at: std::time::Instant) {
    ctx.engine_reported_load.set(
        &engine.url,
        0,
        sgl_router::state::load_monitor::engine_reported_load::LoadStat {
            num_running_reqs: running,
            num_waiting_reqs: 0,
            num_tokens: 0,
            max_total_num_tokens: 1000,
            native_cache: None,
        },
        at,
    );
}
async fn assert_no_arrival(engine: &mut Engine) {
    assert!(
        tokio::time::timeout(Duration::from_millis(80), engine.arrivals.recv())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn backend_feedback_keeps_requests_queued_and_favors_new_tenant() {
    let mut engine = engine().await;
    let ctx = backend_context(&engine);
    report_load(&ctx, &engine, 1, std::time::Instant::now());
    let mut tasks = Vec::new();
    for i in 0..20 {
        tasks.push(tokio::spawn(finish(tenant_enqueue(
            &ctx,
            &format!("a-{i}"),
            "a",
            "1",
        ))));
    }
    tasks.push(tokio::spawn(finish(tenant_enqueue(&ctx, "b", "b", "100"))));
    assert_no_arrival(&mut engine).await;
    report_load(&ctx, &engine, 0, std::time::Instant::now());
    let first = arrival(&mut engine).await;
    assert_eq!(
        first.id, "b",
        "blocked requests must retain their place in tenant scheduling"
    );
    assert_no_arrival(&mut engine).await;
    first.release.send(()).unwrap();
    for i in 0..20 {
        let a = arrival(&mut engine).await;
        assert_eq!(a.id, format!("a-{i}"));
        a.release.send(()).unwrap();
    }
    for task in tasks {
        task.await.unwrap();
    }
}

#[tokio::test]
async fn backend_stale_feedback_waits_for_refresh_and_stream_drop_releases_capacity() {
    let mut engine = engine().await;
    let ctx = backend_context(&engine);
    report_load(
        &ctx,
        &engine,
        0,
        std::time::Instant::now() - Duration::from_secs(60),
    );
    let mut req = tenant_request("stream", "a", "1");
    *req.body_mut() = Body::from(
        json!({"model":"tiny", "messages":[{"role":"user","content":"stream"}],"stream":true})
            .to_string(),
    );
    let stream = tokio::spawn(dispatch(&ctx, req));
    assert_no_arrival(&mut engine).await;
    report_load(&ctx, &engine, 0, std::time::Instant::now());
    let a = arrival(&mut engine).await;
    let response = tokio::time::timeout(Duration::from_secs(5), stream)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let next = tokio::spawn(finish(tenant_enqueue(&ctx, "next", "b", "1")));
    assert_no_arrival(&mut engine).await;
    drop(response);
    let _ = a.release.send(());
    let a = arrival(&mut engine).await;
    assert_eq!(a.id, "next");
    a.release.send(()).unwrap();
    next.await.unwrap();
}

#[tokio::test]
async fn backend_pd_waits_for_both_workers_without_reserving_half() {
    let mut prefill = engine().await;
    let mut decode = engine().await;
    let ctx = backend_context(&prefill);
    ctx.registry.remove(&WorkerId("fake".into()));
    for (id, engine, mode, bootstrap_port) in [
        ("prefill", &prefill, WorkerMode::Prefill, Some(8997)),
        ("decode", &decode, WorkerMode::Decode, None),
    ] {
        ctx.registry
            .add(WorkerSpec {
                id: WorkerId(id.into()),
                url: engine.url.clone(),
                mode,
                bootstrap_port,
                model_ids: vec![ModelId("tiny".into())],
                ..Default::default()
            })
            .unwrap();
    }
    report_load(&ctx, &prefill, 0, std::time::Instant::now());
    report_load(&ctx, &decode, 1, std::time::Instant::now());
    let running = tokio::spawn(finish(dispatch(&ctx, tenant_request("pd", "a", "1"))));
    assert_no_arrival(&mut prefill).await;
    assert_no_arrival(&mut decode).await;
    assert_eq!(
        ctx.registry
            .get(&WorkerId("prefill".into()))
            .unwrap()
            .router_inflight_load(),
        0
    );
    assert_eq!(
        ctx.registry
            .get(&WorkerId("decode".into()))
            .unwrap()
            .router_inflight_load(),
        0
    );
    report_load(&ctx, &decode, 0, std::time::Instant::now());
    let p = arrival(&mut prefill).await;
    assert_eq!(p.id, "pd");
    p.release.send(()).unwrap();
    let d = arrival(&mut decode).await;
    assert_eq!(d.id, "pd");
    d.release.send(()).unwrap();
    running.await.unwrap();
    assert_eq!(
        ctx.registry
            .get(&WorkerId("prefill".into()))
            .unwrap()
            .router_inflight_load(),
        0
    );
    assert_eq!(
        ctx.registry
            .get(&WorkerId("decode".into()))
            .unwrap()
            .router_inflight_load(),
        0
    );
}

#[tokio::test]
async fn backend_uses_the_load_source_attached_at_startup() {
    let mut engine = engine().await;
    let mut ctx = backend_context(&engine);
    let load =
        sgl_router::state::load_monitor::engine_reported_load::EngineReportedLoadTable::new();
    Arc::get_mut(&mut ctx)
        .unwrap()
        .set_engine_reported_load(load);
    report_load(&ctx, &engine, 0, std::time::Instant::now());
    let running = tokio::spawn(finish(dispatch(&ctx, tenant_request("attached", "a", "1"))));
    let first = arrival(&mut engine).await;
    assert_eq!(first.id, "attached");
    first.release.send(()).unwrap();
    running.await.unwrap();
}

#[tokio::test]
async fn tenant_continuous_arrivals_do_not_multiply_backlogged_tenant_share() {
    let mut engine = engine().await;
    let ctx = context(&engine, Some(tenant_limits(128, 10_000)));
    let blocker = ctx
        .weighted_queue
        .as_ref()
        .unwrap()
        .acquire_for(
            Some("blocker"),
            1,
            0,
            tokio::time::Instant::now() + Duration::from_secs(10),
        )
        .await
        .unwrap();
    let mut tasks = Vec::new();
    for i in 0..40 {
        tasks.push(tokio::spawn(finish(tenant_enqueue(
            &ctx,
            &format!("a-{i}"),
            "a",
            "1",
        ))));
    }
    tasks.push(tokio::spawn(finish(tenant_enqueue(&ctx, "b-0", "b", "1"))));
    drop(blocker);
    let mut next_a = 0;
    let mut next_b = 0;
    let mut a_since_b = 0;
    for _ in 0..60 {
        let a = arrival(&mut engine).await;
        if a.id.starts_with("a-") {
            assert_eq!(a.id, format!("a-{next_a}"));
            next_a += 1;
            a_since_b += 1;
            if next_b < 20 {
                assert!(a_since_b <= 2, "a backlog must not multiply tenant share");
            }
        } else {
            assert_eq!(a.id, format!("b-{next_b}"));
            next_b += 1;
            a_since_b = 0;
            if next_b < 20 {
                // Keep only one request from b pending while a remains backlogged.
                tasks.push(tokio::spawn(finish(tenant_enqueue(
                    &ctx,
                    &format!("b-{next_b}"),
                    "b",
                    "1",
                ))));
            }
        }
        a.release.send(()).unwrap();
    }
    assert_eq!((next_a, next_b), (40, 20));
    for task in tasks {
        task.await.unwrap();
    }
}

#[tokio::test]
async fn backend_waiting_request_reselects_replaced_worker() {
    let mut old = engine().await;
    let mut replacement = engine().await;
    let ctx = backend_context(&old);
    report_load(&ctx, &old, 1, std::time::Instant::now());
    let running = tokio::spawn(finish(tenant_enqueue(&ctx, "replacement", "a", "1")));
    assert_no_arrival(&mut old).await;
    ctx.registry.remove(&WorkerId("fake".into()));
    ctx.registry
        .add(WorkerSpec {
            id: WorkerId("fake".into()),
            url: replacement.url.clone(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        })
        .unwrap();
    report_load(&ctx, &replacement, 0, std::time::Instant::now());
    let a = arrival(&mut replacement).await;
    assert_eq!(a.id, "replacement");
    a.release.send(()).unwrap();
    running.await.unwrap();
    assert_no_arrival(&mut old).await;
}

#[tokio::test]
async fn backend_missing_feedback_timeout_and_cancel_do_not_leak_after_recovery() {
    let mut engine = engine().await;
    let mut ctx = backend_context(&engine);
    Arc::get_mut(&mut ctx).unwrap().proxy =
        Arc::new(Proxy::new(Duration::from_millis(200)).unwrap());
    let cancelled = tenant_enqueue(&ctx, "cancelled", "a", "100");
    let timed = tenant_enqueue(&ctx, "timeout", "b", "100");
    drop(cancelled);
    let response = tokio::time::timeout(Duration::from_secs(3), timed)
        .await
        .unwrap();
    error(
        &response,
        StatusCode::GATEWAY_TIMEOUT,
        "weighted_queue_timeout",
    );
    assert_no_arrival(&mut engine).await;
    // A fresh request must execute after feedback recovers; expired requests cannot revive.
    report_load(&ctx, &engine, 0, std::time::Instant::now());
    let running = tokio::spawn(finish(tenant_enqueue(&ctx, "recovered", "c", "100")));
    let a = arrival(&mut engine).await;
    assert_eq!(a.id, "recovered");
    a.release.send(()).unwrap();
    running.await.unwrap();
    assert_no_arrival(&mut engine).await;
}

#[tokio::test]
async fn backend_full_pool_pending_head_preserves_other_deadlines_and_recovers() {
    for mode in [QueueMode::Request, QueueMode::Tenant] {
        let mut engine = engine().await;
        let mut queue = tenant_limits(2, 10_000);
        queue.mode = mode;
        queue.max_queued_requests = 2;
        let mut ctx = backend_context_with_queue(&engine, queue);
        Arc::get_mut(&mut ctx).unwrap().proxy =
            Arc::new(Proxy::new(Duration::from_millis(1_000)).unwrap());
        report_load(&ctx, &engine, 1, std::time::Instant::now());

        // An older low-weight request expires behind a newer high-weight head.
        let timed = tenant_enqueue(&ctx, "expired", "expired", "1");
        tokio::time::sleep(Duration::from_millis(600)).await;
        let head = tenant_enqueue(&ctx, "cancelled-head", "head", "100");
        error(
            &dispatch(&ctx, tenant_request("full", "full", "1")).await,
            StatusCode::TOO_MANY_REQUESTS,
            "weighted_queue_full",
        );
        let response = tokio::time::timeout(Duration::from_millis(700), timed)
            .await
            .expect("the request behind a Pending head must observe its own deadline");
        error(
            &response,
            StatusCode::GATEWAY_TIMEOUT,
            "weighted_queue_timeout",
        );
        let head = poll_ingress(head);
        // Timeout frees one queue slot even while the full-pool head stays Pending.
        let cancelled_follower = tenant_enqueue(&ctx, "cancelled-follower", "low", "1");
        drop(cancelled_follower);
        // Dropping a follower must also reclaim its slot without scanning past the head.
        let low = tenant_enqueue(&ctx, "low", "low", "1");
        drop(head);
        // Cancellation must reclaim the remaining slot without charging service.
        let high = tenant_enqueue(&ctx, "high", "head", "100");
        assert_no_arrival(&mut engine).await;
        let low = tokio::spawn(finish(low));
        let high = tokio::spawn(finish(high));
        report_load(&ctx, &engine, 0, std::time::Instant::now());
        let first = arrival(&mut engine).await;
        assert_eq!(first.id, "high");
        first.release.send(()).unwrap();
        let second = arrival(&mut engine).await;
        assert_eq!(second.id, "low");
        second.release.send(()).unwrap();
        high.await.unwrap();
        low.await.unwrap();
        assert_no_arrival(&mut engine).await;
    }
}

#[tokio::test]
async fn backend_full_pool_shutdown_releases_pending_head_and_followers() {
    for mode in [QueueMode::Request, QueueMode::Tenant] {
        let mut engine = engine().await;
        let mut queue = tenant_limits(2, 10_000);
        queue.mode = mode;
        let ctx = backend_context_with_queue(&engine, queue);
        report_load(&ctx, &engine, 1, std::time::Instant::now());
        let head = tenant_enqueue(&ctx, "head", "head", "100");
        let follower = tenant_enqueue(&ctx, "follower", "follower", "1");
        assert_no_arrival(&mut engine).await;
        ctx.mark_not_ready();
        for waiter in [head, follower] {
            let response = tokio::time::timeout(Duration::from_secs(1), waiter)
                .await
                .expect("shutdown must wake every full-pool waiter");
            error(
                &response,
                StatusCode::SERVICE_UNAVAILABLE,
                "weighted_queue_unavailable",
            );
        }
        assert_no_arrival(&mut engine).await;
    }
}

#[tokio::test]
async fn backend_tenant_four_to_one_share_reaches_worker_with_both_backlogged() {
    let mut engine = engine().await;
    let ctx = backend_context(&engine);
    report_load(&ctx, &engine, 1, std::time::Instant::now());
    let mut tasks = Vec::new();
    for i in 0..64 {
        tasks.push(tokio::spawn(finish(tenant_enqueue(
            &ctx,
            &format!("low-{i}"),
            "low",
            "1",
        ))));
        tasks.push(tokio::spawn(finish(tenant_enqueue(
            &ctx,
            &format!("high-{i}"),
            "high",
            "4",
        ))));
    }
    assert_no_arrival(&mut engine).await;
    report_load(&ctx, &engine, 0, std::time::Instant::now());
    let mut first_fifty_high = 0;
    let mut next_high = 0;
    let mut next_low = 0;
    let mut trace = Vec::new();
    for position in 0..128 {
        let a = arrival(&mut engine).await;
        if a.id.starts_with("high-") {
            assert_eq!(a.id, format!("high-{next_high}"));
            next_high += 1;
            if position < 50 {
                first_fifty_high += 1;
            }
        } else {
            assert_eq!(a.id, format!("low-{next_low}"));
            next_low += 1;
        }
        if position < 50 {
            trace.push(a.id.clone());
        }
        // Keep the backend feedback fresh throughout the public HTTP workload.
        report_load(&ctx, &engine, 0, std::time::Instant::now());
        a.release.send(()).unwrap();
    }
    for task in tasks {
        task.await.unwrap();
    }
    assert_eq!((next_high, next_low), (64, 64));
    assert!(
        (38..=42).contains(&first_fifty_high),
        "backend worker observed {first_fifty_high}:{} instead of 4:1; first fifty={trace:?}",
        50 - first_fifty_high
    );
}
