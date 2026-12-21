// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::common::mock_worker::MockWorker;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine as _;
use bytes::Bytes;
use serde_json::{json, Value};
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, MmPrefetchConfig, ModelConfig,
    ObservabilityConfig, PolicyKind, ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::server::mm_prefetch::MmPrefetcher;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::{EngineProfile, MediaUrlPolicy, WireProtocol, WorkerRegistry};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tower::ServiceExt;

fn config(mm_prefetch: MmPrefetchConfig) -> Config {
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
            disable_media_input_ids_forwarding: false,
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
            mm_prefetch,
            ..Default::default()
        },
        router_inflight_load: InflightLoadConfig::default(),
    }
}

fn enabled() -> MmPrefetchConfig {
    MmPrefetchConfig {
        timeout_secs: 5,
        ..Default::default()
    }
}

fn policy(domains: &[&str], allow_private: bool) -> Option<MediaUrlPolicy> {
    Some(MediaUrlPolicy {
        allowed_domains: domains.iter().map(|d| d.to_string()).collect(),
        allow_private,
        max_file_bytes: None,
    })
}

fn open() -> Option<MediaUrlPolicy> {
    policy(&[], true)
}

fn public_only() -> Option<MediaUrlPolicy> {
    policy(&[], false)
}

fn disabled() -> MmPrefetchConfig {
    MmPrefetchConfig {
        enabled: false,
        ..Default::default()
    }
}

fn build_ctx(
    mm_prefetch: MmPrefetchConfig,
    policies: &[Option<MediaUrlPolicy>],
    specs: Vec<WorkerSpec>,
) -> Arc<AppContext> {
    build_ctx_with_config(config(mm_prefetch), policies, specs)
}

fn build_ctx_with_config(
    cfg: Config,
    policies: &[Option<MediaUrlPolicy>],
    specs: Vec<WorkerSpec>,
) -> Arc<AppContext> {
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    for (i, spec) in specs.into_iter().enumerate() {
        let profile = EngineProfile {
            media_url_policy: policies[i.min(policies.len() - 1)].clone(),
            supports_image_input_ids: true,
            ..WireProtocol::default().into()
        };
        registry.add_with_cb(spec, None, profile).unwrap();
    }
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    let mut ctx = AppContext::new(cfg, tokenizers, proxy, registry, policies);
    let prefetch = &ctx.config.proxy.mm_prefetch;
    ctx.mm_prefetch = prefetch
        .enabled
        .then(|| Arc::new(MmPrefetcher::new(prefetch.clone(), Arc::clone(&ctx.metrics)).unwrap()));
    Arc::new(ctx)
}

fn plain(worker: &MockWorker) -> Vec<WorkerSpec> {
    vec![WorkerSpec {
        id: WorkerId("w1".into()),
        url: worker.url.clone(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("tiny".into())],
        ..Default::default()
    }]
}

struct ImageHost {
    base: String,
    hits: Arc<AtomicUsize>,
}

async fn image_host(png: Vec<u8>) -> ImageHost {
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let app = axum::Router::new().fallback(move || {
        let counter = Arc::clone(&counter);
        let png = png.clone();
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            ([("content-type", "image/png")], png)
        }
    });
    ImageHost {
        base: serve_media_routes(app).await,
        hits,
    }
}

async fn serve_media_routes(app: axum::Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

fn png(tag: u8) -> Vec<u8> {
    let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
    bytes.extend_from_slice(&[tag; 8]);
    bytes
}

fn png_data_url(bytes: &[u8]) -> String {
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn client_body(image: &str) -> Vec<u8> {
    format!(
        r#"{{ "model" : "tiny", "rid": "client-1",  "messages": [ {{"role":"user", "content": [
            {{"type":"text","text":"what is this?"}},
            {{"type":"image_url", "image_url": {{"url": "{image}"}} }} ] }} ] }}"#
    )
    .into_bytes()
}

async fn post_chat(app: &axum::Router, body: &[u8]) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_vec()))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn last_body(worker: &MockWorker) -> Option<Bytes> {
    worker.captured.lock().unwrap().last_body.clone()
}

async fn await_body(worker: &MockWorker) -> Bytes {
    let start = Instant::now();
    loop {
        if let Some(body) = last_body(worker) {
            return body;
        }
        assert!(start.elapsed() < Duration::from_secs(2), "no body captured");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn prefetch_total(ctx: &AppContext, outcome: &str) -> u64 {
    let needle = format!("sgl_router_mm_prefetch_total{{outcome=\"{outcome}\"}} ");
    ctx.metrics
        .render()
        .lines()
        .find_map(|line| line.strip_prefix(needle.as_str()).map(str::to_owned))
        .map_or(0, |value| value.parse().unwrap())
}

fn with_data_url(body: &[u8], data_url: String) -> Value {
    let mut want: Value = serde_json::from_slice(body).unwrap();
    want["messages"][0]["content"][1]["image_url"]["url"] = json!(data_url);
    want
}

#[tokio::test]
async fn disabled_forwards_the_body_byte_identical() {
    let host = image_host(png(1)).await;
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(disabled(), &[open()], plain(&worker));
    assert!(ctx.mm_prefetch.is_none());
    let app = build_router(ctx);
    let body = client_body(&format!("{}/blobs/a?sig=1", host.base));
    assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK);
    assert_eq!(last_body(&worker), Some(Bytes::from(body)));
    assert_eq!(host.hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn enabled_without_http_images_is_byte_identical() {
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(MmPrefetchConfig::default(), &[open()], plain(&worker));
    assert!(ctx.mm_prefetch.is_some());
    let app = build_router(ctx);
    let body = client_body("data:image/png;base64,iVBORw0KGgo=");
    assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK);
    assert_eq!(last_body(&worker), Some(Bytes::from(body)));
}

#[tokio::test]
async fn http_image_is_forwarded_as_a_data_url_and_cached_by_whole_url() {
    let host = image_host(png(9)).await;
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[open()], plain(&worker));
    let app = build_router(Arc::clone(&ctx));

    for sig in ["s1", "s1", "s2"] {
        let body = client_body(&format!("{}/blobs/k3.A?sig={sig}&exp=1", host.base));
        assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK, "sig={sig}");
        let sent: Value = serde_json::from_slice(&last_body(&worker).unwrap()).unwrap();
        assert_eq!(
            sent,
            with_data_url(&body, png_data_url(&png(9))),
            "sig={sig}"
        );
    }
    assert_eq!(host.hits.load(Ordering::SeqCst), 2);
    assert_eq!(prefetch_total(&ctx, "ok"), 2);
    assert_eq!(prefetch_total(&ctx, "cache_hit"), 1);
}

#[tokio::test]
async fn failed_prefetch_is_400_and_never_dispatches() {
    let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", closed.local_addr().unwrap());
    drop(closed);
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(
        MmPrefetchConfig {
            retries: 1,
            ..enabled()
        },
        &[open()],
        plain(&worker),
    );
    let app = build_router(Arc::clone(&ctx));
    let body = client_body(&format!("{base}/blobs/a?sig=SECRET"));
    let (status, err) = post_chat(&app, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = err["error"]["message"].as_str().unwrap();
    assert!(
        message.starts_with(&format!("Could not load media {base}/blobs/a: ")),
        "{message}"
    );
    assert!(!message.contains("SECRET"), "{message}");
    assert!(!message.contains("os error"), "{message}");
    assert_eq!(err["error"]["code"], "media_load_failed");
    assert!(last_body(&worker).is_none());
    assert_eq!(prefetch_total(&ctx, "failed"), 1);
}

#[tokio::test]
async fn private_target_is_400_and_never_dispatches() {
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[public_only()], plain(&worker));
    let app = build_router(Arc::clone(&ctx));
    let body = client_body("http://127.0.0.1:30000/start_profile?x=1");
    let (status, err) = post_chat(&app, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        err["error"]["message"],
        "Could not load media http://127.0.0.1:30000/start_profile: URL not allowed"
    );
    assert_eq!(err["error"]["code"], "media_load_failed");
    assert!(last_body(&worker).is_none());
    assert_eq!(prefetch_total(&ctx, "blocked"), 1);
}

#[tokio::test]
async fn a_listed_media_domain_may_be_private() {
    let host = image_host(png(3)).await;
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[policy(&["127.0.0.1"], false)], plain(&worker));
    let app = build_router(ctx);
    let body = client_body(&format!("{}/a.png", host.base));
    assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK);
    let sent: Value = serde_json::from_slice(&last_body(&worker).unwrap()).unwrap();
    assert_eq!(sent, with_data_url(&body, png_data_url(&png(3))));
}

#[tokio::test]
async fn an_unlisted_host_is_400_when_media_domains_are_set() {
    let host = image_host(png(4)).await;
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(
        enabled(),
        &[policy(&["images.example.com"], true)],
        plain(&worker),
    );
    let app = build_router(Arc::clone(&ctx));
    let body = client_body(&format!("{}/a.png", host.base));
    let (status, err) = post_chat(&app, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "media_load_failed");
    assert_eq!(host.hits.load(Ordering::SeqCst), 0);
    assert!(last_body(&worker).is_none());
}

#[tokio::test]
async fn escaped_and_unusual_bodies_are_checked_before_dispatch() {
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[public_only()], plain(&worker));
    let app = build_router(Arc::clone(&ctx));
    for (body, code) in [
        (
            &br#"{"model":"tiny","messages":[{"role":"user","content":[
        {"type":"image\u005furl","image\u005furl":{"url":"http\u003a//127.0.0.1:30000/start_profile"}}]}]}"#[..],
            Some("media_load_failed"),
        ),
        (
            &br#"{"model":"tiny","messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"http:/\/127.0.0.1:30000/start_profile"}}]}]}"#[..],
            Some("media_load_failed"),
        ),
        (
            &br#"{"model":"tiny","x":NaN,"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"http://127.0.0.1:30000/start_profile"}}]}]}"#[..],
            None,
        ),
    ] {
        let (status, err) = post_chat(&app, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{err}");
        if let Some(code) = code {
            assert_eq!(err["error"]["code"], code, "{err}");
        }
    }
    assert!(last_body(&worker).is_none());
    assert_eq!(prefetch_total(&ctx, "blocked"), 2);
}

fn pd(prefill: &MockWorker, decode: &MockWorker) -> Vec<WorkerSpec> {
    vec![
        WorkerSpec {
            id: WorkerId("p1".into()),
            url: prefill.url.clone(),
            mode: WorkerMode::Prefill,
            model_ids: vec![ModelId("tiny".into())],
            bootstrap_port: Some(8997),
            ..Default::default()
        },
        WorkerSpec {
            id: WorkerId("d1".into()),
            url: decode.url.clone(),
            mode: WorkerMode::Decode,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        },
    ]
}

#[tokio::test]
async fn pd_legs_receive_one_identical_rewritten_body() {
    let host = image_host(png(5)).await;
    let prefill = MockWorker::start(vec![]).await;
    let decode = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[open()], pd(&prefill, &decode));
    let app = build_router(ctx);
    let body = client_body(&format!("{}/blobs/a?sig=1", host.base));
    assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK);
    let prefill_body = await_body(&prefill).await;
    let decode_body = await_body(&decode).await;
    assert_eq!(prefill_body, decode_body);
    let sent: Value = serde_json::from_slice(&decode_body).unwrap();
    assert_eq!(
        sent["messages"][0]["content"][1]["image_url"]["url"],
        json!(png_data_url(&png(5)))
    );
    assert!(sent.get("bootstrap_room").is_some());
    assert_eq!(host.hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn pd_forwards_rendered_ids_with_prefetched_images() {
    let host = image_host(png(7)).await;
    let prefill = MockWorker::start(vec![]).await;
    let decode = MockWorker::start(vec![]).await;
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(enabled());
    cfg.model.tokenizer_path = Some(crate::common::minimax_m3::image_tokenizer(dir.path()));
    let ctx = build_ctx_with_config(cfg, &[open()], pd(&prefill, &decode));
    let mut chat = json!({"model": "tiny", "messages": [{
        "role": "user", "content": [
            {"type": "image_url", "image_url": {"url": format!("{}/a.png", host.base), "detail": "high"}},
            {"type": "text", "text": "compare with"},
            {"type": "image_url", "image_url": {"url": png_data_url(&png(8))}}
        ]
    }]});
    let tokenizers = ctx.preprocessor.tokenizers();
    let ids = tokenizers.encode_chat("tiny", &chat).unwrap();
    let image = tokenizers.media_token_ids()[0];
    assert_eq!(ids.iter().filter(|&&id| id == image).count(), 2);

    let body = serde_json::to_vec(&chat).unwrap();
    let app = build_router(ctx);
    assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK);
    let sent = await_body(&prefill).await;
    assert_eq!(sent, await_body(&decode).await);
    let sent: Value = serde_json::from_slice(&sent).unwrap();
    chat["messages"][0]["content"][0]["image_url"]["url"] = json!(png_data_url(&png(7)));
    assert_eq!(sent["messages"], chat["messages"]);
    assert_eq!(sent["input_ids"], json!(ids));
    assert!(sent["bootstrap_room"].is_number());
    assert_eq!(host.hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn engines_without_a_reported_policy_get_the_url() {
    let host = image_host(png(6)).await;
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[None], plain(&worker));
    let app = build_router(ctx);
    let body = client_body(&format!("{}/a.png", host.base));
    assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK);
    assert_eq!(last_body(&worker), Some(Bytes::from(body)));
    assert_eq!(host.hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn engines_that_disagree_get_the_url() {
    let host = image_host(png(7)).await;
    let first = MockWorker::start(vec![]).await;
    let second = MockWorker::start(vec![]).await;
    let spec = |id: &str, worker: &MockWorker| WorkerSpec {
        id: WorkerId(id.into()),
        url: worker.url.clone(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("tiny".into())],
        ..Default::default()
    };
    let ctx = build_ctx(
        enabled(),
        &[open(), public_only()],
        vec![spec("w1", &first), spec("w2", &second)],
    );
    let app = build_router(ctx);
    let body = client_body(&format!("{}/a.png", host.base));
    assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK);
    let sent = last_body(&first).or_else(|| last_body(&second));
    assert_eq!(sent, Some(Bytes::from(body)));
    assert_eq!(host.hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_no_store_redirect_is_not_reused_for_another_chat() {
    use axum::routing::get;
    let visits = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&visits);
    let routes = axum::Router::new()
        .route(
            "/latest",
            get(move || {
                let revision = count.fetch_add(1, Ordering::SeqCst);
                async move {
                    (
                        StatusCode::FOUND,
                        [
                            ("location", format!("/version/{revision}")),
                            ("cache-control", "no-store".to_owned()),
                        ],
                    )
                }
            }),
        )
        .route(
            "/version/{revision}",
            get(
                |axum::extract::Path(tag): axum::extract::Path<u8>| async move {
                    (
                        [
                            ("content-type", "image/png"),
                            ("cache-control", "public, max-age=3600"),
                        ],
                        png(tag),
                    )
                },
            ),
        );
    let base = serve_media_routes(routes).await;
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[open()], plain(&worker));
    let app = build_router(ctx);
    let body = client_body(&format!("{base}/latest"));
    for tag in [0, 1] {
        assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK);
        let sent: Value = serde_json::from_slice(&last_body(&worker).unwrap()).unwrap();
        assert_eq!(
            sent,
            with_data_url(&body, png_data_url(&png(tag))),
            "/latest was requested {} time(s)",
            visits.load(Ordering::SeqCst)
        );
    }
    assert_eq!(visits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn an_attempt_has_a_single_timeout_across_redirects() {
    use axum::routing::get;
    let routes = axum::Router::new()
        .route(
            "/first",
            get(|| async {
                tokio::time::sleep(Duration::from_millis(650)).await;
                (StatusCode::FOUND, [("location", "/last")])
            }),
        )
        .route(
            "/last",
            get(|| async {
                tokio::time::sleep(Duration::from_millis(650)).await;
                ([("content-type", "image/png")], png(2))
            }),
        );
    let base = serve_media_routes(routes).await;
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(
        MmPrefetchConfig {
            timeout_secs: 1,
            total_timeout_secs: 5,
            retries: 0,
            ..enabled()
        },
        &[open()],
        plain(&worker),
    );
    let app = build_router(ctx);
    let body = client_body(&format!("{base}/first"));
    let start = Instant::now();
    let (status, response) = post_chat(&app, &body).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "elapsed {:?}",
        start.elapsed()
    );
    assert_eq!(response["error"]["code"], "media_load_failed");
    assert!(last_body(&worker).is_none());
}

#[tokio::test]
async fn a_worker_replaced_during_prefetch_gets_the_original_url_if_policy_is_unknown() {
    let old = MockWorker::start(vec![]).await;
    let new = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[open()], plain(&old));
    let registry = Arc::clone(&ctx.registry);
    let replacement = plain(&new).pop().unwrap();
    let routes = axum::Router::new().fallback(move || {
        let registry = Arc::clone(&registry);
        let spec = replacement.clone();
        async move {
            let profile = EngineProfile {
                media_url_policy: None,
                ..WireProtocol::default().into()
            };
            registry.add_with_cb(spec, None, profile).unwrap();
            ([("content-type", "image/png")], png(3))
        }
    });
    let base = serve_media_routes(routes).await;
    let app = build_router(ctx);
    let url = format!("{base}/img.png");
    let body = client_body(&url);
    let (status, _) = post_chat(&app, &body).await;
    assert_eq!(status, StatusCode::OK);
    assert!(last_body(&old).is_none());
    let sent: Value = serde_json::from_slice(&last_body(&new).unwrap()).unwrap();
    assert_eq!(
        sent["messages"][0]["content"][1]["image_url"]["url"],
        json!(url)
    );
}

#[tokio::test]
async fn a_smaller_engine_download_limit_is_preserved() {
    use axum::routing::get;
    use sgl_router::workers::WorkerIntrospector;

    let engine = serve_media_routes(
        axum::Router::new()
            .route(
                "/model_info",
                get(|| async { axum::Json(json!({"served_model_name": "tiny"})) }),
            )
            .route(
                "/server_info",
                get(|| async {
                    axum::Json(json!({
                        "allow_private_media_hosts": true, "allowed_media_domains": [],
                        "media_url_max_file_size_mb": 1
                    }))
                }),
            ),
    )
    .await;
    let info = WorkerIntrospector::new(Duration::from_secs(2))
        .fetch(&engine)
        .await;
    assert!(info.media_url_policy.is_some());
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[info.media_url_policy], plain(&worker));
    let app = build_router(ctx);
    let mut payload = png(4);
    payload.resize((1 << 20) + 1, 0);
    let host = image_host(payload).await;
    let url = format!("{}/large.png", host.base);
    let body = client_body(&url);
    let (status, err) = post_chat(&app, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{err}");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("over the 1048576-byte limit"),
        "{err}"
    );
    assert!(last_body(&worker).is_none());
}

#[tokio::test]
async fn an_initial_server_info_outage_does_not_disable_prefetch_after_recovery() {
    use axum::routing::get;
    use sgl_router::discovery::DiscoveryEvent;
    use sgl_router::workers::{manager::run_with_introspector_and_reconcile, WorkerIntrospector};
    use std::sync::atomic::AtomicBool;

    let ready = Arc::new(AtomicBool::new(false));
    let available = Arc::clone(&ready);
    let recovered_hits = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&recovered_hits);
    let engine = serve_media_routes(
        axum::Router::new()
            .route(
                "/model_info",
                get(|| async { axum::Json(json!({"served_model_name": "tiny"})) }),
            )
            .route(
                "/server_info",
                get(move || {
                    let ready = available.load(Ordering::SeqCst);
                    let hits = Arc::clone(&count);
                    async move {
                        if ready {
                            hits.fetch_add(1, Ordering::SeqCst);
                            (
                                StatusCode::OK,
                                axum::Json(json!({
                                    "allowed_media_domains": [], "allow_private_media_hosts": false
                                })),
                            )
                        } else {
                            (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({})))
                        }
                    }
                }),
            ),
    )
    .await;

    let registry = Arc::new(WorkerRegistry::default());
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    let manager = tokio::spawn(run_with_introspector_and_reconcile(
        rx,
        Arc::clone(&registry),
        None,
        None,
        None,
        Arc::new(WorkerIntrospector::new(Duration::from_secs(1))),
        Duration::from_millis(25),
    ));
    let id = WorkerId("warming".to_owned());
    tx.send(DiscoveryEvent::Added(WorkerSpec {
        id: id.clone(),
        url: engine,
        mode: WorkerMode::Plain,
        model_ids: Vec::new(),
        ..Default::default()
    }))
    .await
    .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while registry.workers_for(&ModelId("tiny".to_owned())).is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("model_info should already be usable");
    ready.store(true, Ordering::SeqCst);
    let recovered = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if registry
                .get(&id)
                .is_some_and(|w| w.media_url_policy().is_some())
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    drop(tx);
    manager.await.unwrap();
    assert!(
        recovered.is_ok(),
        "successful /server_info calls after recovery: {}",
        recovered_hits.load(Ordering::SeqCst)
    );
}

#[tokio::test]
async fn a_short_redirect_ttl_can_expire_during_the_image_download() {
    use axum::routing::get;
    let visits = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&visits);
    let routes = axum::Router::new()
        .route(
            "/latest",
            get(move || {
                let revision = count.fetch_add(1, Ordering::SeqCst);
                async move {
                    (
                        StatusCode::FOUND,
                        [
                            ("location", format!("/version/{revision}")),
                            ("cache-control", "public, max-age=1".to_owned()),
                        ],
                    )
                }
            }),
        )
        .route(
            "/version/{revision}",
            get(
                |axum::extract::Path(tag): axum::extract::Path<u8>| async move {
                    if tag == 0 {
                        tokio::time::sleep(Duration::from_millis(1250)).await;
                    }
                    (
                        [
                            ("content-type", "image/png"),
                            ("cache-control", "public, max-age=3600"),
                        ],
                        png(tag),
                    )
                },
            ),
        );
    let base = serve_media_routes(routes).await;
    let worker = MockWorker::start(vec![]).await;
    let ctx = build_ctx(enabled(), &[open()], plain(&worker));
    let app = build_router(ctx);
    let body = client_body(&format!("{base}/latest"));
    for tag in [0, 1] {
        assert_eq!(post_chat(&app, &body).await.0, StatusCode::OK);
        let sent: Value = serde_json::from_slice(&last_body(&worker).unwrap()).unwrap();
        assert_eq!(
            sent,
            with_data_url(&body, png_data_url(&png(tag))),
            "/latest was requested {} time(s)",
            visits.load(Ordering::SeqCst)
        );
    }
    assert_eq!(visits.load(Ordering::SeqCst), 2);
}
