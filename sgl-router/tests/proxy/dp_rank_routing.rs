// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `--dp-aware` forwards the chosen DP rank as `X-Data-Parallel-Rank` and `routed_dp_rank`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::json;
use sgl_router::config::{Config, DpRankPolicy, PolicyKind, StickyConfig, StickyFallbackKind};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry;
use sgl_router::policies_reorg::factory::build_resolver;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::{AppContext, ChatRouting};
use sgl_router::state::kv_events::{
    compute_block_hashes, BlockSizeOracle, HashTree, KvEventIndex, KvWorkerId,
    RadixTreePrefixProvider,
};
use sgl_router::state::load_monitor::engine_reported_load::{EngineReportedLoadTable, LoadStat};
use sgl_router::state::load_monitor::router_inflight_load::{
    RouterInflightLoadRegistry, SystemTimeClock,
};
use sgl_router::tokenizer::prompt::request_tokens_for;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::{EngineProfile, WireProtocol, WorkerRegistry};
use tower::ServiceExt;

use crate::common::cache_aware_fixture::{config, MODEL};
use crate::common::mock_worker::MockWorker;

const RANK: &str = "x-data-parallel-rank";
const KEY: &str = "x-conversation-id";

fn sticky_config() -> Config {
    let mut cfg = config();
    cfg.model.dp_aware = true;
    cfg.model.policy = PolicyKind::Sticky;
    cfg.model.cache_aware = None;
    cfg.model.sticky = Some(StickyConfig {
        header_name: KEY.into(),
        fallback_policy: StickyFallbackKind::RoundRobin,
        idle_secs: 3600,
        eviction_interval_secs: 3600,
    });
    cfg
}

/// Builds a router over `(worker, mode, dp_ranks)`, with `tree` as its local KV index.
fn router(
    cfg: Config,
    workers: &[(&MockWorker, WorkerMode, u32)],
    tree: Arc<HashTree>,
) -> axum::Router {
    router_with_load(cfg, workers, tree, EngineReportedLoadTable::new())
}

/// [`router`] reading engine-reported load from `load`.
fn router_with_load(
    cfg: Config,
    workers: &[(&MockWorker, WorkerMode, u32)],
    tree: Arc<HashTree>,
    load: Arc<EngineReportedLoadTable>,
) -> axum::Router {
    build_router(Arc::new(context(cfg, workers, tree, load)))
}

/// The context behind [`router_with_load`], on the legacy routing path.
fn context(
    cfg: Config,
    workers: &[(&MockWorker, WorkerMode, u32)],
    tree: Arc<HashTree>,
    load: Arc<EngineReportedLoadTable>,
) -> AppContext {
    let urls: Vec<_> = workers
        .iter()
        .map(|&(worker, mode, dp_ranks)| (worker.url.as_str(), mode, dp_ranks))
        .collect();
    context_for_urls(cfg, &urls, tree, load)
}

fn context_for_urls(
    cfg: Config,
    workers: &[(&str, WorkerMode, u32)],
    tree: Arc<HashTree>,
    load: Arc<EngineReportedLoadTable>,
) -> AppContext {
    let registry = Arc::new(WorkerRegistry::default());
    for &(url, mode, dp_ranks) in workers {
        let spec = WorkerSpec {
            id: WorkerId(url.to_owned()),
            url: url.to_owned(),
            mode,
            model_ids: vec![ModelId(MODEL.into())],
            bootstrap_port: (mode == WorkerMode::Prefill).then_some(8998),
            version_group: None,
            services: Default::default(),
        };
        let profile = EngineProfile {
            protocol: WireProtocol::default(),
            dp_ranks,
            openai: None,
            grpc_port: None,
            supports_inline_system: false,
            prefill_answers_alone: false,
            media_url_policy: None,
            server_info_missing: false,
        };
        registry.add_with_cb(spec, None, profile).unwrap();
    }
    let oracle = BlockSizeOracle::new();
    oracle.try_set(1).unwrap();
    let policies = Arc::new(build_registry(&cfg, Arc::clone(&tree), Arc::clone(&oracle)).unwrap());
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    let stale = Duration::from_secs(cfg.router_inflight_load.stale_request_timeout_secs);
    let inflight = RouterInflightLoadRegistry::new(Arc::new(SystemTimeClock), stale);
    let mut ctx =
        AppContext::with_router_inflight_load(cfg, tokenizers, proxy, registry, policies, inflight);
    ctx.dp_rank_prefix_provider = Some(RadixTreePrefixProvider::new(tree, oracle));
    ctx.engine_reported_load = load;
    ctx
}

/// Switches `ctx` to the default bucket routing path.
fn reorg(mut ctx: AppContext) -> AppContext {
    let state = KvEventIndex::new();
    let (resolver, _) = build_resolver(&ctx.config.model, &state, None).unwrap();
    ctx.chat_routing = ChatRouting::Reorg([(ModelId(MODEL.into()), resolver)].into());
    ctx
}

fn body() -> serde_json::Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})
}

/// Sends one chat request and returns the rank header `worker` received.
async fn send(app: &axum::Router, worker: &MockWorker, headers: &[(&str, &str)]) -> Option<String> {
    let mut request =
        Request::post("/v1/chat/completions").header("content-type", "application/json");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let request = request.body(Body::from(body().to_string())).unwrap();
    worker.captured.lock().unwrap().headers.clear();
    assert!(app
        .clone()
        .oneshot(request)
        .await
        .unwrap()
        .status()
        .is_success());
    worker.captured.lock().unwrap().headers.get(RANK).cloned()
}

#[tokio::test]
async fn sticky_key_pins_a_rank_and_overrides_the_client() {
    let worker = MockWorker::start(vec![]).await;
    let app = router(
        sticky_config(),
        &[(&worker, WorkerMode::Plain, 4)],
        Default::default(),
    );
    let rank = send(&app, &worker, &[(KEY, "conv-a")]).await.unwrap();
    for _ in 0..3 {
        let spoofed = [(KEY, "conv-a"), (RANK, "9")];
        assert_eq!(send(&app, &worker, &spoofed).await.as_ref(), Some(&rank));
    }
}

#[tokio::test]
async fn no_rank_without_the_flag_or_for_a_single_rank_worker() {
    let worker = MockWorker::start(vec![]).await;
    let mut off = sticky_config();
    off.model.dp_aware = false;
    let app = router(off, &[(&worker, WorkerMode::Plain, 4)], Default::default());
    assert_eq!(send(&app, &worker, &[(RANK, "2")]).await, None);
    let app = router(
        sticky_config(),
        &[(&worker, WorkerMode::Plain, 1)],
        Default::default(),
    );
    assert_eq!(send(&app, &worker, &[]).await, None);
}

#[tokio::test]
async fn pd_room_maps_decode_to_the_prefill_rank() {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let workers = [
        (&prefill, WorkerMode::Prefill, 4),
        (&decode, WorkerMode::Decode, 2),
    ];
    let app = router(sticky_config(), &workers, Default::default());
    assert!(send(&app, &decode, &[(KEY, "conv-pd")]).await.is_some());

    let start = Instant::now();
    let (body, rank) = loop {
        let captured = {
            let captured = prefill.captured.lock().unwrap();
            captured
                .last_body
                .clone()
                .zip(captured.headers.get(RANK).cloned())
        };
        if let Some(captured) = captured {
            break captured;
        }
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "no prefill request"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    let room = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["bootstrap_room"]
        .as_u64()
        .unwrap();
    assert_eq!(room % 4, rank.parse::<u64>().unwrap());
}

async fn send_together(app: &axum::Router, count: usize, stream: bool) -> Vec<StatusCode> {
    let send = |_| async move {
        let mut body = body();
        body["stream"] = json!(stream);
        let request = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .header(KEY, "conv")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        status
    };
    futures::future::join_all((0..count).map(send)).await
}

fn one_decode_slot() -> Config {
    let mut cfg = sticky_config();
    cfg.proxy.decode_dispatch_limit = std::num::NonZeroU32::new(1);
    cfg
}

#[tokio::test]
async fn decode_dispatch_limit_gates_decode_per_prefill_rank() {
    let prefill = MockWorker::start_hanging(Duration::from_millis(800)).await;
    let decode = MockWorker::start(vec!["data: chunk\n\n"]).await;
    let workers = [
        (&prefill, WorkerMode::Prefill, 2),
        (&decode, WorkerMode::Decode, 2),
    ];
    for (stream, waits) in [(false, true), (true, false)] {
        let app = router(one_decode_slot(), &workers, Default::default());
        let start = Instant::now();
        let statuses = send_together(&app, 2, stream).await;
        assert!(statuses.iter().all(StatusCode::is_success));
        let waited = start.elapsed() >= Duration::from_millis(700);
        assert_eq!(waited, waits, "stream={stream}");
    }
}

#[tokio::test]
async fn a_request_expiring_before_decode_aborts_its_prefill() {
    let prefill = MockWorker::start_hanging(Duration::from_secs(2)).await;
    let decode = MockWorker::start(vec![]).await;
    let workers = [
        (&prefill, WorkerMode::Prefill, 2),
        (&decode, WorkerMode::Decode, 2),
    ];
    let mut cfg = one_decode_slot();
    cfg.router_inflight_load.stale_request_timeout_secs = 1;
    let app = router(cfg, &workers, Default::default());
    assert_eq!(send_together(&app, 1, false).await, [StatusCode::OK]);
    assert_eq!(
        send_together(&app, 1, false).await,
        [StatusCode::GATEWAY_TIMEOUT]
    );
    let start = Instant::now();
    while prefill.abort_log.lock().unwrap().is_empty() {
        assert!(start.elapsed() < Duration::from_secs(2), "no prefill abort");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let aborted = prefill.abort_log.lock().unwrap().clone();
    assert_eq!(aborted.len(), 1);
    assert_eq!(aborted[0]["rid"], prefill.captured_json().await["rid"]);
    assert_ne!(aborted[0]["rid"], decode.captured_json().await["rid"]);
}

#[tokio::test]
async fn a_failed_decode_frees_its_slot() {
    let prefill = MockWorker::start_hanging(Duration::from_secs(2)).await;
    let decode =
        MockWorker::start_returning_error(StatusCode::INTERNAL_SERVER_ERROR, json!({})).await;
    let workers = [
        (&prefill, WorkerMode::Prefill, 2),
        (&decode, WorkerMode::Decode, 2),
    ];
    let app = router(one_decode_slot(), &workers, Default::default());
    let start = Instant::now();
    for _ in 0..2 {
        assert_eq!(
            send_together(&app, 1, false).await,
            [StatusCode::INTERNAL_SERVER_ERROR]
        );
    }
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "a failed decode kept its slot"
    );
}

fn assert_two_rounds(ranks: &[String]) {
    let start = ranks[0].parse::<usize>().unwrap();
    let expected: Vec<_> = (0..8).map(|i| ((start + i) % 4).to_string()).collect();
    assert_eq!(ranks, expected);
}

#[tokio::test]
async fn round_robin_gives_decode_ranks_turns() {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let workers = [
        (&prefill, WorkerMode::Prefill, 4),
        (&decode, WorkerMode::Decode, 4),
    ];
    let mut cfg = sticky_config();
    cfg.model.dp_rank_policy = DpRankPolicy::RoundRobin;
    let app = router(cfg, &workers, Default::default());
    let mut ranks = Vec::new();
    for _ in 0..8 {
        ranks.push(send(&app, &decode, &[(KEY, "conv-pd")]).await.unwrap());
    }
    assert_two_rounds(&ranks);
}

/// `--decode-dp-rank-policy` ranks decode on its own: the prefill rank still
/// follows `--dp-rank-policy`, here round robin, while decode follows the feed.
#[tokio::test]
async fn decode_dp_rank_policy_is_separate_from_the_prefill_policy() {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let workers = [
        (&prefill, WorkerMode::Prefill, 4),
        (&decode, WorkerMode::Decode, 4),
    ];
    let mut cfg = sticky_config();
    cfg.model.dp_rank_policy = DpRankPolicy::RoundRobin;
    cfg.model.decode_dp_rank_policy = Some(DpRankPolicy::LeastTokens);
    let load = EngineReportedLoadTable::new();
    let app = router_with_load(cfg, &workers, Default::default(), Arc::clone(&load));
    for (rank, num_tokens) in [(0, 400), (1, 100), (2, 900), (3, 250)] {
        let stat = LoadStat {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            num_tokens,
            max_total_num_tokens: 1_000,
            native_cache: None,
            telemetry: None,
        };
        load.set(&decode.url, rank, stat, Instant::now());
    }
    let (mut prefill_ranks, mut decode_ranks) = (Vec::new(), Vec::new());
    for _ in 0..8 {
        prefill.captured.lock().unwrap().headers.clear();
        // No key: the prefill rank has nothing but the policy to go on.
        decode_ranks.push(send(&app, &decode, &[]).await.unwrap());
        // Prefill runs in the background and may land after decode's reply.
        let started = Instant::now();
        let prefill_rank = loop {
            if let Some(rank) = prefill.captured.lock().unwrap().headers.get(RANK).cloned() {
                break rank;
            }
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "prefill never called"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        prefill_ranks.push(prefill_rank);
    }
    assert_two_rounds(&prefill_ranks);
    // Decode never lands on the heaviest rank; round robin would have.
    assert!(!decode_ranks.contains(&"2".to_string()), "{decode_ranks:?}");
}

#[tokio::test]
async fn least_tokens_sends_decode_to_the_rank_expected_to_hold_the_fewest_kv_tokens() {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let workers = [
        (&prefill, WorkerMode::Prefill, 2),
        (&decode, WorkerMode::Decode, 4),
    ];
    let mut cfg = sticky_config();
    cfg.model.dp_rank_policy = DpRankPolicy::LeastTokens;
    let load = EngineReportedLoadTable::new();
    let app = router_with_load(cfg, &workers, Default::default(), Arc::clone(&load));
    let publish = |rank: u32, num_tokens: u64| {
        let stat = LoadStat {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            num_tokens,
            max_total_num_tokens: 1_000,
            native_cache: None,
            telemetry: None,
        };
        load.set(&decode.url, rank, stat, Instant::now());
    };
    for (rank, num_tokens) in [(0, 400), (1, 100), (2, 900), (3, 250)] {
        publish(rank, num_tokens);
    }
    for _ in 0..3 {
        let rank = send(&app, &decode, &[(KEY, "conv-pd")]).await;
        assert_eq!(rank.as_deref(), Some("1"));
    }
    // The pick follows the feed.
    publish(1, 950);
    let rank = send(&app, &decode, &[(KEY, "conv-pd")]).await;
    assert_eq!(rank.as_deref(), Some("3"));
    // Without a reading the policy still places the request.
    load.forget_worker(&decode.url);
    assert!(send(&app, &decode, &[(KEY, "conv-pd")]).await.is_some());
}

/// Every request a rank holds, and every one this router sent it since the
/// engine's reading, counts as a typical request's KV, so a rank with few
/// tokens but many young requests is not the lightest, and a burst between
/// two reports spreads instead of herding.
#[tokio::test]
async fn least_tokens_charges_in_flight_requests_to_their_rank() {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start_hanging(Duration::from_secs(30)).await,
    );
    let workers = [
        (&prefill, WorkerMode::Prefill, 1),
        (&decode, WorkerMode::Decode, 2),
    ];
    let mut cfg = sticky_config();
    cfg.model.dp_rank_policy = DpRankPolicy::LeastTokens;
    let load = EngineReportedLoadTable::new();
    let app = router_with_load(cfg, &workers, Default::default(), Arc::clone(&load));
    // Per-rank means 400 and 100; the lower median charges 100 per request.
    // Rank 0 is expected to hold 400 + 100 = 500, rank 1 100 + 100 = 200.
    for (rank, num_tokens, num_reqs) in [(0, 400, 1), (1, 100, 1)] {
        let stat = LoadStat {
            num_running_reqs: num_reqs,
            num_waiting_reqs: 0,
            num_tokens,
            max_total_num_tokens: 1_000,
            native_cache: None,
            telemetry: None,
        };
        load.set(&decode.url, rank, stat, Instant::now());
    }
    let mut ranks = Vec::new();
    let mut in_flight = Vec::new();
    for _ in 0..4 {
        decode.captured.lock().unwrap().headers.clear();
        let app = app.clone();
        in_flight.push(tokio::spawn(async move {
            let request = Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .header(KEY, "conv-pd")
                .body(Body::from(body().to_string()))
                .unwrap();
            let _ = app.oneshot(request).await;
        }));
        let started = Instant::now();
        let rank = loop {
            if let Some(rank) = decode.captured.lock().unwrap().headers.get(RANK).cloned() {
                break rank;
            }
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "decode never called"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        ranks.push(rank);
    }
    // Rank 1 at 200, then 300, 400 and 500 as each request is charged; at
    // 500 it ties rank 0, whose router in-flight count is lower.
    assert_eq!(ranks, ["1", "1", "1", "0"]);
    for task in in_flight {
        task.abort();
    }
}

#[tokio::test]
async fn any_policy_picks_the_rank_with_the_deepest_prefix() {
    for bucket_routing in [false, true] {
        let worker = MockWorker::start(vec![]).await;
        let mut cfg = config();
        cfg.model.dp_aware = true;
        // Neither the policy nor input_ids forwarding asks for tokens.
        cfg.model.policy = PolicyKind::PowerOfTwo;
        cfg.model.cache_aware = None;
        cfg.model.disable_input_ids_forwarding = true;
        let tokenizers = TokenizerRegistry::load_from_config(&cfg).unwrap();
        let tokens = request_tokens_for(&tokenizers, &ModelId(MODEL.into()), &body()).unwrap();
        let hashes = compute_block_hashes(&tokens.ids, 1);
        let tree = Arc::new(HashTree::new());
        tree.insert(&KvWorkerId::new(worker.url.clone(), 1), None, &hashes[..1]);
        tree.insert(&KvWorkerId::new(worker.url.clone(), 3), None, &hashes);

        let workers = [(&worker, WorkerMode::Plain, 4)];
        let mut ctx = context(cfg, &workers, tree, EngineReportedLoadTable::new());
        if bucket_routing {
            ctx = reorg(ctx);
        }
        let app = build_router(Arc::new(ctx));
        for _ in 0..3 {
            assert_eq!(
                send(&app, &worker, &[]).await.as_deref(),
                Some("3"),
                "bucket_routing={bucket_routing}"
            );
        }
    }
}

/// Sends `body` to `path` under a sticky key over a PD pair with 4 prefill and 2 decode ranks,
/// returning the prefill and decode bodies.
async fn send_pd(path: &str, body: serde_json::Value) -> (serde_json::Value, serde_json::Value) {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let workers = [
        (&prefill, WorkerMode::Prefill, 4),
        (&decode, WorkerMode::Decode, 2),
    ];
    let request = Request::post(path)
        .header("content-type", "application/json")
        .header(KEY, "conv-pd")
        .body(Body::from(body.to_string()))
        .unwrap();
    let app = router(sticky_config(), &workers, Default::default());
    assert!(app.oneshot(request).await.unwrap().status().is_success());
    (prefill.captured_json().await, decode.captured_json().await)
}

/// Native `/generate` ignores the rank header, so each PD worker gets its rank in its own body.
#[tokio::test]
async fn pd_generate_carries_each_rank_in_its_body() {
    let (p, d) = send_pd("/generate", json!({"text": "hi"})).await;
    assert_eq!(
        p["routed_dp_rank"],
        p["bootstrap_room"].as_u64().unwrap() % 4
    );
    assert!(d["routed_dp_rank"].as_u64().is_some_and(|rank| rank < 2));
    assert_eq!(d["disagg_prefill_dp_rank"], p["routed_dp_rank"]);
}

/// The engine gives fan-out item i the room `room + i`, so one pinned prefill rank would break decode.
#[tokio::test]
async fn pd_fan_out_leaves_the_prefill_rank_to_the_engine() {
    let mut chat = body();
    chat["n"] = 2.into();
    for (path, mut body) in [
        ("/v1/chat/completions", chat),
        ("/generate", json!({"text": ["a", "b"]})),
        (
            "/v1/completions",
            json!({"model": MODEL, "prompt": ["a", "b"]}),
        ),
    ] {
        // A caller's rank is replaced too.
        body["routed_dp_rank"] = 3.into();
        let (p, d) = send_pd(path, body).await;
        assert!(p["routed_dp_rank"].is_null(), "{path}");
        assert!(
            d["routed_dp_rank"].as_u64().is_some_and(|rank| rank < 2)
                && d.get("disagg_prefill_dp_rank").is_none(),
            "{path}"
        );
    }
}

/// The engine's `/v1/embeddings`, `/v1/classify` and `/v1/rerank` read no rank,
/// so the router pins none.
#[tokio::test]
async fn embedding_like_endpoints_leave_the_rank_to_the_engine() {
    let worker = MockWorker::start(vec![]).await;
    let app = router(
        sticky_config(),
        &[(&worker, WorkerMode::Plain, 4)],
        Default::default(),
    );
    for (path, body) in [
        ("/v1/embeddings", json!({"model": MODEL, "input": "hi"})),
        ("/v1/classify", json!({"model": MODEL, "input": "hi"})),
        ("/v1/rerank", json!({"query": "hi", "documents": ["yo"]})),
    ] {
        let request = Request::post(path)
            .header("content-type", "application/json")
            .header(KEY, "conv-a")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert!(response.status().is_success());
        assert_eq!(worker.captured.lock().unwrap().headers.get(RANK), None);
        assert!(worker.captured_json().await.get("routed_dp_rank").is_none());
    }
}

/// Under `--policy cache_aware --dp-aware` (both reorg and legacy), `x-session-id`
/// must not hash-pin DP ranks; a simultaneous cold burst spreads 1-per-rank across
/// all 8 DP ranks, while a cached prefix still attracts warm requests.
#[tokio::test]
async fn cache_aware_cold_burst_ignores_session_id_and_preserves_warm_prefix_affinity() {
    use axum::http::HeaderMap;
    use axum::routing::post;
    use std::sync::Mutex;

    for bucket_routing in [false, true] {
        let ranks_seen: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&ranks_seen);
        let mock = axum::Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap| {
                let seen = Arc::clone(&seen_clone);
                async move {
                    if let Some(rank) = headers
                        .get(RANK)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.parse::<u32>().ok())
                    {
                        seen.lock().unwrap().push(rank);
                    }
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    axum::Json(json!({"choices": []}))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, mock).await;
        });

        let mut cfg = config();
        cfg.model.dp_aware = true;
        cfg.model.policy = PolicyKind::CacheAware;
        cfg.model.affinity = Some(Default::default());
        cfg.model.disable_input_ids_forwarding = true;

        let url = format!("http://{addr}");
        let tree = Arc::new(HashTree::new());
        let tokenizers = TokenizerRegistry::load_from_config(&cfg).unwrap();
        let mut ctx = context_for_urls(
            cfg,
            &[(url.as_str(), WorkerMode::Plain, 8)],
            Arc::clone(&tree),
            EngineReportedLoadTable::new(),
        );
        if bucket_routing {
            ctx = reorg(ctx);
        }
        let app = build_router(Arc::new(ctx));

        // 8 simultaneous cold requests all carrying the SAME x-session-id must
        // spread 1-per-rank across DP 0..8 instead of colliding on one hash bucket.
        let statuses = futures::future::join_all((0..8).map(|_| {
            let app = app.clone();
            async move {
                let request = Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-session-id", "colliding-session")
                    .body(Body::from(body().to_string()))
                    .unwrap();
                app.oneshot(request).await.unwrap().status()
            }
        }))
        .await;
        assert!(statuses.iter().all(StatusCode::is_success));
        let mut cold_ranks = std::mem::take(&mut *ranks_seen.lock().unwrap());
        cold_ranks.sort_unstable();
        assert_eq!(
            cold_ranks,
            [0, 1, 2, 3, 4, 5, 6, 7],
            "bucket_routing={bucket_routing}"
        );

        // Once rank 5 caches the prompt prefix, warm requests with x-session-id
        // still hit rank 5.
        let tokens = request_tokens_for(&tokenizers, &ModelId(MODEL.into()), &body()).unwrap();
        let hashes = compute_block_hashes(&tokens.ids, 1);
        tree.insert(&KvWorkerId::new(url, 5), None, &hashes);
        for _ in 0..3 {
            let request = Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-session-id", "colliding-session")
                .body(Body::from(body().to_string()))
                .unwrap();
            assert!(app
                .clone()
                .oneshot(request)
                .await
                .unwrap()
                .status()
                .is_success());
        }
        assert_eq!(
            *ranks_seen.lock().unwrap(),
            [5, 5, 5],
            "bucket_routing={bucket_routing}"
        );
        server.abort();
    }
}
