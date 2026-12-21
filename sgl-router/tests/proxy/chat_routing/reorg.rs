// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::common::mock_worker::MockWorker;
use futures::future::BoxFuture;
use sgl_router::buckets_reorg::{Bucket, BucketGroups, BucketResolver, EngineGroup};
use sgl_router::policies::PolicyRegistry;
use sgl_router::policies_reorg::admission::{
    AdmissionLimits, Decision, EngineAdmission, EngineMetrics,
};
use sgl_router::policies_reorg::{Pick, PickError, PickRequest, Policy, Rejection, Stage};
use sgl_router::server::app_context::ChatRouting;
use std::sync::Mutex;

mod session_aware;
mod slo;

type PickCall = (String, Stage, u64, Option<u64>);

#[derive(Debug)]
struct FirstPolicy {
    calls: Mutex<Vec<PickCall>>,
    admission: Arc<dyn EngineAdmission>,
    miss: bool,
    invalid: bool,
}

impl Default for FirstPolicy {
    fn default() -> Self {
        Self {
            admission: Arc::new(AdmissionLimits::default()),
            miss: false,
            invalid: false,
            calls: Mutex::new(Vec::new()),
        }
    }
}

impl Policy for FirstPolicy {
    fn pick<'a>(
        &'a self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        Box::pin(async move {
            self.calls.lock().unwrap().push((
                request.bucket.to_owned(),
                request.stage,
                request.input_tokens,
                request.expected_peak_tokens,
            ));
            if self.invalid {
                return Err(PickError::InvalidSignal("invalid policy input".into()));
            }
            if self.miss {
                return Err(PickError::NoCandidates);
            }
            if engines.is_empty() {
                return Err(PickError::NoCandidates);
            }
            let engine = engines[0].clone();
            if let Decision::Reject(reason) =
                self.admission.check(&engine, &EngineMetrics::default())?
            {
                return Err(PickError::AdmissionRejected(Rejection {
                    engine: engine.id.clone(),
                    reason,
                }));
            }
            Ok(Pick {
                engine,
                reason: "test",
            })
        })
    }
}

#[derive(Debug)]
struct RejectAll;

impl EngineAdmission for RejectAll {
    fn check(&self, _: &Worker, _: &EngineMetrics) -> Result<Decision, PickError> {
        Ok(Decision::Reject("full".into()))
    }
}

fn rejecting_policy() -> Arc<FirstPolicy> {
    Arc::new(FirstPolicy {
        admission: Arc::new(RejectAll),
        ..Default::default()
    })
}

fn group(id: &str, policy: Arc<FirstPolicy>) -> EngineGroup {
    EngineGroup {
        worker_services: None,
        worker_ids: Some([WorkerId(id.into())].into_iter().collect()),
        policy,
    }
}

fn context(workers: &[(&str, Stage, &MockWorker)], buckets: Vec<Bucket>) -> Arc<AppContext> {
    let config = config_for("");
    let registry = Arc::new(WorkerRegistry::default());
    for &(id, mode, worker) in workers {
        registry
            .add(WorkerSpec {
                id: WorkerId(id.into()),
                url: worker.url.clone(),
                mode,
                model_ids: vec![ModelId("tiny".into())],
                bootstrap_port: Some(8998),
                ..Default::default()
            })
            .unwrap();
    }
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&config).unwrap());
    let mut ctx = AppContext::new(
        config,
        tokenizers,
        Arc::new(Proxy::new(TEST_TIMEOUT).unwrap()),
        registry,
        // The reorg route must not require the legacy policy registry.
        Arc::new(PolicyRegistry::default()),
    );
    ctx.chat_routing = ChatRouting::Reorg(
        [(
            ModelId("tiny".into()),
            BucketResolver::new(buckets).unwrap(),
        )]
        .into_iter()
        .collect(),
    );
    Arc::new(ctx)
}

fn request(value: serde_json::Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&value).unwrap()))
        .unwrap()
}

fn body(content: &str) -> serde_json::Value {
    serde_json::json!({"model": "tiny", "messages": [{"role": "user", "content": content}]})
}

#[tokio::test]
async fn bucket_config_limits_reject_before_dispatch_and_admit_after_load_drops() {
    use sgl_router::policies_reorg::factory::build_resolver;
    use sgl_router::state::kv_events::KvEventIndex;
    use sgl_router::state::load_monitor::engine_reported_load::{LoadStat, NativeCacheRankLoad};
    use std::time::Instant;

    let worker = MockWorker::start(vec![]).await;
    let mut ctx = Arc::try_unwrap(context(&[("w", Stage::Plain, &worker)], vec![]))
        .unwrap_or_else(|_| panic!("context is not shared yet"));
    let state = KvEventIndex::new();
    ctx.engine_reported_load = state.engine_reported_load();
    ctx.config.model.policy = PolicyKind::PowerOfTwo;
    // The group sets its usages; the CLI in-flight default still applies.
    ctx.config.model.reorg_admission.max_inflight_requests = Some(1);
    ctx.config.model.reorg_buckets = Some(
        serde_json::from_value(serde_json::json!({"buckets": [{
            "id": "default",
            "plain": {
                "worker_ids": ["w"],
                "admission": {"max_running_usage": 0.1, "max_kv_usage": 0.1}
            }
        }]}))
        .unwrap(),
    );
    let (resolver, _) = build_resolver(&ctx.config.model, &state, None).unwrap();
    ctx.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
    let ctx = Arc::new(ctx);
    let engine = ctx.registry.get(&WorkerId("w".into())).unwrap();
    let app = build_router(ctx.clone());
    for (running, kv_tokens, inflight, expected) in [
        (1, 0, 0, StatusCode::SERVICE_UNAVAILABLE),
        (0, 100, 0, StatusCode::SERVICE_UNAVAILABLE),
        (0, 0, 1, StatusCode::SERVICE_UNAVAILABLE),
        (0, 0, 0, StatusCode::OK),
    ] {
        engine
            .active_requests
            .store(inflight, std::sync::atomic::Ordering::Relaxed);
        ctx.engine_reported_load.set(
            &worker.url,
            0,
            LoadStat {
                num_running_reqs: running,
                num_waiting_reqs: 0,
                num_tokens: 0,
                max_total_num_tokens: 1000,
                native_cache: Some(NativeCacheRankLoad {
                    num_waiting_uncached_tokens: 0,
                    num_total_tokens: kv_tokens,
                    max_running_requests: 10,
                    total_prefill_uncached_tokens: 0,
                    total_prefill_busy_us: 0,
                }),
                telemetry: None,
            },
            Instant::now(),
        );
        let response = app.clone().oneshot(request(body("hi"))).await.unwrap();
        assert_eq!(response.status(), expected);
        response.into_body().collect().await.unwrap();
        assert_eq!(
            worker.captured.lock().unwrap().last_body.is_some(),
            expected == StatusCode::OK
        );
        assert_eq!(ctx.router_inflight_load.inflight_count(), 0);
    }
}

#[tokio::test]
async fn length_selects_plain_bucket_before_engine_selection() {
    let short_worker = MockWorker::start(vec![]).await;
    let long_worker = MockWorker::start(vec![]).await;
    let policy = Arc::new(FirstPolicy::default());
    let mut short = Bucket::new("short", BucketGroups::Plain(group("short", policy.clone())));
    short.limits.max = Some(4);
    let long = Bucket::new("long", BucketGroups::Plain(group("long", policy.clone())));
    let ctx = context(
        &[
            ("short", Stage::Plain, &short_worker),
            ("long", Stage::Plain, &long_worker),
        ],
        vec![long, short],
    );
    let app = build_router(ctx);
    let response = app.clone().oneshot(request(body("hi"))).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let _ = response.into_body().collect().await.unwrap();
    let forwarded: serde_json::Value = serde_json::from_slice(
        short_worker
            .captured
            .lock()
            .unwrap()
            .last_body
            .as_ref()
            .unwrap(),
    )
    .unwrap();
    assert!(crate::common::is_engine_shaped_rid(
        forwarded["rid"].as_str().unwrap()
    ));
    assert!(long_worker.captured.lock().unwrap().last_body.is_none());

    let response = app
        .oneshot(request(body(&"hello ".repeat(30))))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let _ = response.into_body().collect().await.unwrap();
    assert!(long_worker.captured.lock().unwrap().last_body.is_some());
    let calls = policy.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!((&*calls[0].0, calls[0].1), ("short", Stage::Plain));
    assert_eq!((&*calls[1].0, calls[1].1), ("long", Stage::Plain));
}

#[tokio::test]
async fn pd_picks_both_groups_from_selected_bucket_and_shares_bootstrap() {
    let prefill = MockWorker::start(vec![]).await;
    let decode = MockWorker::start(vec![]).await;
    let policy = Arc::new(FirstPolicy::default());
    let mut selected = Bucket::new(
        "selected",
        BucketGroups::Pd {
            prefill: group("p", policy.clone()),
            decode: group("d", policy.clone()),
        },
    );
    selected.limits.max = Some(100);
    let other_policy = Arc::new(FirstPolicy::default());
    let other = Bucket::new(
        "other",
        BucketGroups::Pd {
            prefill: group("p", other_policy.clone()),
            decode: group("d", other_policy.clone()),
        },
    );
    let ctx = context(
        &[
            ("p", Stage::Prefill, &prefill),
            ("d", Stage::Decode, &decode),
        ],
        vec![other, selected],
    );
    let mut body = body("hello");
    body["max_completion_tokens"] = 10.into();
    let response = build_router(ctx).oneshot(request(body)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["x-sgl-decode-url"], decode.url);
    let _ = response.into_body().collect().await.unwrap();
    tokio::time::timeout(TEST_TIMEOUT, async {
        while prefill.captured.lock().unwrap().last_body.is_none() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let p: serde_json::Value =
        serde_json::from_slice(prefill.captured.lock().unwrap().last_body.as_ref().unwrap())
            .unwrap();
    let d: serde_json::Value =
        serde_json::from_slice(decode.captured.lock().unwrap().last_body.as_ref().unwrap())
            .unwrap();
    assert!(p["rid"].is_string());
    assert_eq!(p["rid"], d["rid"]);
    assert!(p["bootstrap_room"].is_number());
    assert_eq!(p["bootstrap_room"], d["bootstrap_room"]);
    let calls = policy.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!((&*calls[0].0, calls[0].1), ("selected", Stage::Prefill));
    assert_eq!((&*calls[1].0, calls[1].1), ("selected", Stage::Decode));
    assert_eq!(calls[0].3, Some(calls[0].2 + 10));
    assert_eq!(calls[1].3, calls[0].3);
    assert!(other_policy.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn missing_decode_in_all_buckets_does_not_dispatch_prefill() {
    let prefill = MockWorker::start(vec![]).await;
    let decode = MockWorker::start(vec![]).await;
    let policy = Arc::new(FirstPolicy::default());
    let mut selected = Bucket::new(
        "selected",
        BucketGroups::Pd {
            prefill: group("p", policy.clone()),
            decode: group("missing", policy.clone()),
        },
    );
    selected.limits.max = Some(100);
    let other = Bucket::new(
        "other",
        BucketGroups::Pd {
            prefill: group("p", policy.clone()),
            decode: group("also-missing", policy.clone()),
        },
    );
    let ctx = context(
        &[
            ("p", Stage::Prefill, &prefill),
            ("d", Stage::Decode, &decode),
        ],
        vec![other, selected],
    );
    let response = build_router(ctx.clone())
        .oneshot(request(body("hi")))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.headers()["x-router-error-code"],
        "no_decode_workers_available"
    );
    assert!(prefill.captured.lock().unwrap().last_body.is_none());
    assert!(decode.captured.lock().unwrap().last_body.is_none());
    assert!(policy.calls.lock().unwrap().is_empty());
    assert_eq!(ctx.router_inflight_load.inflight_count(), 0);
    assert_eq!(
        ctx.registry
            .get(&WorkerId("p".into()))
            .unwrap()
            .router_inflight_load(),
        0
    );
}

/// A `/generate` batch fits by each prompt's own peak, not max(input) + max(output) = 120.
#[tokio::test]
async fn generate_batch_context_limit_pairs_each_prompt_with_its_output_budget() {
    let worker = MockWorker::start(vec![]).await;
    let policy = Arc::new(FirstPolicy::default());
    let mut bucket = Bucket::new("short", BucketGroups::Plain(group("w", policy)));
    bucket.max_context_tokens = Some(64);
    let app = build_router(context(&[("w", Stage::Plain, &worker)], vec![bucket]));
    for (first_output, status) in [(1, StatusCode::OK), (5, StatusCode::BAD_REQUEST)] {
        let body = serde_json::json!({
            "input_ids": [vec![1; 60], vec![1]],
            "sampling_params": [{"max_new_tokens": first_output}, {"max_new_tokens": 60}]
        });
        let request = Request::post("/generate")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        assert_eq!(app.clone().oneshot(request).await.unwrap().status(), status);
    }
}

#[tokio::test]
async fn rejects_unsupported_length_and_overflow_before_policy() {
    let worker = MockWorker::start(vec![]).await;
    let policy = Arc::new(FirstPolicy::default());
    let mut bucket = Bucket::new("short", BucketGroups::Plain(group("w", policy.clone())));
    bucket.max_context_tokens = Some(4);
    let app = build_router(context(&[("w", Stage::Plain, &worker)], vec![bucket]));
    let mut long = body("hi");
    long["max_tokens"] = 100.into();
    let mut overflow = body("hi");
    overflow["max_tokens"] = u64::MAX.into();
    for (body, status) in [
        (long, StatusCode::BAD_REQUEST),
        (overflow, StatusCode::BAD_REQUEST),
        (serde_json::json!({}), StatusCode::BAD_REQUEST),
    ] {
        let response = app.clone().oneshot(request(body)).await.unwrap();
        assert_eq!(response.status(), status);
    }
    assert!(policy.calls.lock().unwrap().is_empty());
    assert!(worker.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn streaming_uses_existing_forwarder() {
    let worker = MockWorker::start(vec!["data: {\"choices\":[]}\n\n", "data: [DONE]\n\n"]).await;
    let policy = Arc::new(FirstPolicy::default());
    let bucket = Bucket::new("plain", BucketGroups::Plain(group("w", policy)));
    let app = build_router(context(&[("w", Stage::Plain, &worker)], vec![bucket]));
    let mut body = body("hi");
    body["stream"] = true.into();
    let response = app.oneshot(request(body)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers()["content-type"]
        .to_str()
        .unwrap()
        .starts_with("text/event-stream"));
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&bytes).contains("data: [DONE]"));
}

#[tokio::test]
async fn reorg_route_keeps_chat_body_limit() {
    let app = build_router(context(&[], vec![]));
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(vec![b' '; max_chat_body_bytes() + 1]))
        .unwrap();
    assert_eq!(
        app.oneshot(request).await.unwrap().status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[tokio::test]
async fn plain_fallback_skips_empty_missed_and_rejected_buckets_then_stops_on_success() {
    let rejected_worker = MockWorker::start(vec![]).await;
    let winner = MockWorker::start(vec![]).await;
    let skipped = Arc::new(FirstPolicy::default());
    let rejected = rejecting_policy();
    let missed = Arc::new(FirstPolicy {
        miss: true,
        ..Default::default()
    });
    let accepted = Arc::new(FirstPolicy::default());
    let buckets = vec![
        Bucket::new(
            "a-empty",
            BucketGroups::Plain(group("missing", skipped.clone())),
        ),
        Bucket::new(
            "b-miss",
            BucketGroups::Plain(group("rejected", missed.clone())),
        ),
        Bucket::new(
            "c-rejected",
            BucketGroups::Plain(group("rejected", rejected.clone())),
        ),
        Bucket::new(
            "d-winner",
            BucketGroups::Plain(group("winner", accepted.clone())),
        ),
        Bucket::new(
            "e-unused",
            BucketGroups::Plain(group("winner", skipped.clone())),
        ),
    ];
    let ctx = context(
        &[
            ("rejected", Stage::Plain, &rejected_worker),
            ("winner", Stage::Plain, &winner),
        ],
        buckets,
    );
    let response = build_router(ctx)
        .oneshot(request(body("hi")))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let _ = response.into_body().collect().await.unwrap();
    assert!(rejected_worker.captured.lock().unwrap().last_body.is_none());
    assert!(winner.captured.lock().unwrap().last_body.is_some());
    assert!(skipped.calls.lock().unwrap().is_empty());
    assert_eq!(missed.calls.lock().unwrap().len(), 1);
    assert_eq!(rejected.calls.lock().unwrap().len(), 1);
    assert_eq!(accepted.calls.lock().unwrap()[0].0, "d-winner");
}

#[tokio::test]
async fn decode_failure_retries_both_groups_in_next_bucket_without_dispatching_first_prefill() {
    // Cover an empty decode group and rejection of a selected decode engine.
    for reject_decode in [false, true] {
        let first_prefill = MockWorker::start(vec![]).await;
        let second_prefill = MockWorker::start(vec![]).await;
        let decode = MockWorker::start(vec![]).await;
        let first = Arc::new(FirstPolicy::default());
        let rejected = rejecting_policy();
        let accepted = Arc::new(FirstPolicy::default());
        let buckets = vec![
            Bucket::new(
                "a-first",
                BucketGroups::Pd {
                    prefill: group("p1", first.clone()),
                    decode: group(if reject_decode { "d" } else { "missing" }, rejected),
                },
            ),
            Bucket::new(
                "b-second",
                BucketGroups::Pd {
                    prefill: group("p2", accepted.clone()),
                    decode: group("d", accepted.clone()),
                },
            ),
        ];
        let ctx = context(
            &[
                ("p1", Stage::Prefill, &first_prefill),
                ("p2", Stage::Prefill, &second_prefill),
                ("d", Stage::Decode, &decode),
            ],
            buckets,
        );
        let response = build_router(ctx.clone())
            .oneshot(request(body("hi")))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let _ = response.into_body().collect().await.unwrap();
        tokio::time::timeout(TEST_TIMEOUT, async {
            while second_prefill.captured.lock().unwrap().last_body.is_none() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(first_prefill.captured.lock().unwrap().last_body.is_none());
        assert!(decode.captured.lock().unwrap().last_body.is_some());
        assert_eq!(
            ctx.registry
                .get(&WorkerId("p1".into()))
                .unwrap()
                .router_inflight_load(),
            0
        );
        assert_eq!(
            first.calls.lock().unwrap().len(),
            usize::from(reject_decode)
        );
        let calls = accepted.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!((&*calls[0].0, calls[0].1), ("b-second", Stage::Prefill));
        assert_eq!((&*calls[1].0, calls[1].1), ("b-second", Stage::Decode));
    }
}

#[tokio::test]
async fn admission_exhaustion_is_preserved_when_later_buckets_are_empty() {
    let worker = MockWorker::start(vec![]).await;
    let first = rejecting_policy();
    let second = rejecting_policy();
    let empty = Arc::new(FirstPolicy::default());
    let ctx = context(
        &[("w", Stage::Plain, &worker)],
        vec![
            Bucket::new("a-first", BucketGroups::Plain(group("w", first.clone()))),
            Bucket::new("b-second", BucketGroups::Plain(group("w", second.clone()))),
            Bucket::new(
                "c-empty",
                BucketGroups::Plain(group("missing", empty.clone())),
            ),
        ],
    );
    let response = build_router(ctx.clone())
        .oneshot(request(body("hi")))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.headers()["x-router-error-code"],
        "policy_selection_failed"
    );
    assert_eq!(first.calls.lock().unwrap().len(), 1);
    assert_eq!(second.calls.lock().unwrap().len(), 1);
    assert!(empty.calls.lock().unwrap().is_empty());
    assert!(worker.captured.lock().unwrap().last_body.is_none());
    assert_eq!(ctx.router_inflight_load.inflight_count(), 0);
}

#[tokio::test]
async fn invalid_policy_signal_stops_bucket_iteration() {
    let worker = MockWorker::start(vec![]).await;
    let invalid = Arc::new(FirstPolicy {
        invalid: true,
        ..Default::default()
    });
    let later = Arc::new(FirstPolicy::default());
    let ctx = context(
        &[("w", Stage::Plain, &worker)],
        vec![
            Bucket::new(
                "a-invalid",
                BucketGroups::Plain(group("w", invalid.clone())),
            ),
            Bucket::new("b-later", BucketGroups::Plain(group("w", later.clone()))),
        ],
    );
    let response = build_router(ctx)
        .oneshot(request(body("hi")))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(invalid.calls.lock().unwrap().len(), 1);
    assert!(later.calls.lock().unwrap().is_empty());
    assert!(worker.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn cache_aware_routes_tokenized_prompt_and_rechecks_the_next_bucket() {
    use sgl_router::config::AffinityConfig;
    use sgl_router::policies_reorg::cache_aware::{CacheAwarePolicy, CacheSource};
    use sgl_router::state::kv_events::{
        compute_block_hashes, BlockSizeOracle, HashTree, KvWorkerId, RadixTreePrefixProvider,
    };
    use sgl_router::state::load_monitor::engine_reported_load::EngineReportedLoadTable;

    let rejected = MockWorker::start(vec![]).await;
    let owner = MockWorker::start(vec![]).await;
    let cold = MockWorker::start(vec![]).await;
    let value = body("hello world");
    let config = config_for("");
    let tokenizers = TokenizerRegistry::load_from_config(&config).unwrap();
    let ids = sgl_router::tokenizer::prompt::request_tokens_for(
        &tokenizers,
        &ModelId("tiny".into()),
        &value,
    )
    .unwrap()
    .ids;
    let hashes = compute_block_hashes(&ids, 1);
    let tree = Arc::new(HashTree::new());
    for worker in [&rejected, &owner] {
        tree.insert(&KvWorkerId::new(worker.url.clone(), 0), None, &hashes);
    }
    let oracle = BlockSizeOracle::new();
    oracle.try_set(1).unwrap();
    let source = Arc::new(CacheSource::Local(RadixTreePrefixProvider::new(
        tree, oracle,
    )));
    let table = EngineReportedLoadTable::new();
    let config = AffinityConfig {
        cache_affinity_min_matched_tokens: Some(1),
        ..Default::default()
    };
    let mut rejecting =
        CacheAwarePolicy::new(source.clone(), table.clone(), config.clone()).unwrap();
    rejecting.admission = Arc::new(RejectAll);
    let mut first = Bucket::new(
        "first",
        BucketGroups::Plain(EngineGroup {
            worker_services: None,
            worker_ids: Some([WorkerId("rejected".into())].into_iter().collect()),
            policy: Arc::new(rejecting),
        }),
    );
    first.rank = 0;
    let mut second = Bucket::new(
        "second",
        BucketGroups::Plain(EngineGroup {
            worker_services: None,
            worker_ids: Some(
                [WorkerId("owner".into()), WorkerId("cold".into())]
                    .into_iter()
                    .collect(),
            ),
            policy: Arc::new(CacheAwarePolicy::new(source, table, config).unwrap()),
        }),
    );
    second.rank = 1;
    let ctx = context(
        &[
            ("rejected", Stage::Plain, &rejected),
            ("owner", Stage::Plain, &owner),
            ("cold", Stage::Plain, &cold),
        ],
        vec![first, second],
    );
    let app = build_router(ctx);
    let response = app.oneshot(request(value)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let _ = response.into_body().collect().await.unwrap();
    assert!(rejected.captured.lock().unwrap().last_body.is_none());
    assert!(cold.captured.lock().unwrap().last_body.is_none());
    assert!(owner.captured.lock().unwrap().last_body.is_some());
}

#[tokio::test]
async fn default_pd_groups_apply_configured_inflight_admission() {
    use sgl_router::config::PolicyKind;
    use std::sync::atomic::Ordering;

    let prefill = MockWorker::start(vec![]).await;
    let decode = MockWorker::start(vec![]).await;
    let mut ctx = context(
        &[
            ("p", Stage::Prefill, &prefill),
            ("d", Stage::Decode, &decode),
        ],
        vec![],
    );
    let mutable = Arc::get_mut(&mut ctx).unwrap();
    mutable.config.model.policy = PolicyKind::PowerOfTwo;
    mutable.config.model.reorg_admission.max_inflight_requests = Some(1);
    let state = sgl_router::state::kv_events::KvEventIndex::new();
    let (resolver, _) =
        sgl_router::policies_reorg::factory::build_resolver(&mutable.config.model, &state, None)
            .unwrap();
    mutable.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
    let worker = ctx.registry.get(&WorkerId("d".into())).unwrap();
    let app = build_router(ctx);
    for (inflight, expected) in [(1, StatusCode::SERVICE_UNAVAILABLE), (0, StatusCode::OK)] {
        worker.active_requests.store(inflight, Ordering::Relaxed);
        let response = app.clone().oneshot(request(body("hi"))).await.unwrap();
        assert_eq!(response.status(), expected);
        response.into_body().collect().await.unwrap();
        if expected == StatusCode::OK {
            // Prefill is dispatched in the background, so wait for it before checking.
            tokio::time::timeout(TEST_TIMEOUT, async {
                while prefill.captured.lock().unwrap().last_body.is_none() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }
        assert_eq!(
            prefill.captured.lock().unwrap().last_body.is_some(),
            expected == StatusCode::OK
        );
        assert_eq!(
            decode.captured.lock().unwrap().last_body.is_some(),
            expected == StatusCode::OK
        );
    }
}

/// Runs on both routing paths: the portless-prefill exclusion lives in the
/// registry both of them read.
#[tokio::test]
async fn portless_prefill_is_not_dispatched_until_bootstrap_is_resolved() {
    for reorg in [true, false] {
        let prefill = MockWorker::start(vec![]).await;
        let decode = MockWorker::start(vec![]).await;
        let policy = Arc::new(FirstPolicy::default());
        let mut ctx = context(
            &[
                ("p", Stage::Prefill, &prefill),
                ("d", Stage::Decode, &decode),
            ],
            vec![Bucket::new(
                "pd",
                BucketGroups::Pd {
                    prefill: group("p", policy.clone()),
                    decode: group("d", policy.clone()),
                },
            )],
        );
        if !reorg {
            ctx = Arc::new(AppContext::new(
                ctx.config.clone(),
                ctx.preprocessor.tokenizers().clone(),
                ctx.proxy.clone(),
                ctx.registry.clone(),
                Arc::new(build_policy_registry(&ctx.config).unwrap()),
            ));
        }
        let mut spec = WorkerSpec {
            id: WorkerId("p".into()),
            url: prefill.url.clone(),
            mode: Stage::Prefill,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        };
        ctx.registry.add(spec.clone()).unwrap();
        let app = build_router(ctx.clone());
        let response = app.clone().oneshot(request(body("hello"))).await.unwrap();
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "reorg={reorg}"
        );
        assert!(policy.calls.lock().unwrap().is_empty());
        assert!(prefill.captured.lock().unwrap().last_body.is_none());
        assert!(decode.captured.lock().unwrap().last_body.is_none());
        spec.bootstrap_port = Some(8997);
        ctx.registry.add(spec).unwrap();
        let response = app.oneshot(request(body("hello"))).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "reorg={reorg}");
        let d: serde_json::Value =
            serde_json::from_slice(decode.captured.lock().unwrap().last_body.as_ref().unwrap())
                .unwrap();
        assert_eq!(d["bootstrap_port"], 8997, "reorg={reorg}");
    }
}

#[tokio::test]
async fn load_only_routing_forwards_messages_without_a_tokenizer() {
    for (reorg, pd) in [(false, false), (false, true), (true, false), (true, true)] {
        let prefill = MockWorker::start(vec![]).await;
        let decode = MockWorker::start(vec![]).await;
        let workers: &[_] = if pd {
            &[
                ("p", Stage::Prefill, &prefill),
                ("d", Stage::Decode, &decode),
            ]
        } else {
            &[("d", Stage::Plain, &decode)]
        };
        let mut ctx = context(workers, vec![]);
        let mutable = Arc::get_mut(&mut ctx).unwrap();
        mutable.config.model.policy = PolicyKind::PowerOfTwo;
        mutable.config.model.tokenizer_path = None;
        mutable.preprocessor = sgl_router::server::routes::chat::Preprocessor::new(
            &mutable.config.model,
            Arc::new(TokenizerRegistry::load_from_config(&mutable.config).unwrap()),
            Arc::clone(&mutable.metrics),
        );
        if reorg {
            let state = sgl_router::state::kv_events::KvEventIndex::new();
            let (resolver, _) = sgl_router::policies_reorg::factory::build_resolver(
                &mutable.config.model,
                &state,
                None,
            )
            .unwrap();
            mutable.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
        } else {
            mutable.chat_routing = ChatRouting::Legacy;
            mutable.policies = Arc::new(build_policy_registry(&mutable.config).unwrap());
        }
        let response = build_router(ctx)
            .oneshot(request(body("hello")))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "reorg={reorg} pd={pd}");
        let forwarded: serde_json::Value =
            serde_json::from_slice(decode.captured.lock().unwrap().last_body.as_ref().unwrap())
                .unwrap();
        assert_eq!(forwarded["messages"], body("hello")["messages"]);
        assert!(
            forwarded.get("input_ids").is_none(),
            "reorg={reorg} pd={pd}"
        );
    }
}

#[tokio::test]
async fn only_prefix_reading_routing_needs_request_tokens() {
    for (policy, needs) in [
        (PolicyKind::PowerOfTwo, false),
        (PolicyKind::SessionAware, false),
        (PolicyKind::CacheAware, true),
    ] {
        let mut cfg = config_for("");
        cfg.model.policy = policy;
        let legacy = build_policy_registry(&cfg).unwrap();
        assert_eq!(
            ChatRouting::Legacy.needs_request_tokens(&legacy),
            needs,
            "legacy {policy:?}"
        );
        let state = sgl_router::state::kv_events::KvEventIndex::new();
        let (resolver, _) =
            sgl_router::policies_reorg::factory::build_resolver(&cfg.model, &state, None).unwrap();
        let reorg = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
        assert_eq!(
            reorg.needs_request_tokens(&PolicyRegistry::default()),
            needs,
            "reorg {policy:?}"
        );
    }
}

#[tokio::test]
async fn reorg_readiness_cannot_pair_workers_across_buckets() {
    let prefill = MockWorker::start(vec![]).await;
    let decode = MockWorker::start(vec![]).await;
    let policy = Arc::new(FirstPolicy::default());
    let ctx = context(
        &[
            ("p", Stage::Prefill, &prefill),
            ("d", Stage::Decode, &decode),
        ],
        vec![
            Bucket::new(
                "prefill-only",
                BucketGroups::Pd {
                    prefill: group("p", policy.clone()),
                    decode: group("missing", policy.clone()),
                },
            ),
            Bucket::new(
                "decode-only",
                BucketGroups::Pd {
                    prefill: group("missing", policy.clone()),
                    decode: group("d", policy.clone()),
                },
            ),
        ],
    );
    ctx.mark_ready();
    let app = build_router(ctx);
    assert_eq!(
        app.clone()
            .oneshot(Request::get("/readyz").body(Body::empty()).unwrap())
            .await
            .unwrap()
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        app.oneshot(request(body("hello"))).await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert!(policy.calls.lock().unwrap().is_empty());
}

/// Rejects every engine in one version group.
#[derive(Debug)]
struct RejectGroup(&'static str);

impl EngineAdmission for RejectGroup {
    fn check(&self, engine: &Worker, _: &EngineMetrics) -> Result<Decision, PickError> {
        Ok(match engine.version_group() == Some(self.0) {
            true => Decision::Reject("full".into()),
            false => Decision::Allow,
        })
    }
}

/// A version group whose decodes are full falls back to another group.
#[tokio::test]
async fn full_decode_group_falls_back_to_another_version_group() {
    let workers: Vec<_> =
        futures::future::join_all((0..4).map(|_| MockWorker::start(vec![]))).await;
    let decode_policy = Arc::new(FirstPolicy {
        admission: Arc::new(RejectGroup("v1")),
        ..FirstPolicy::default()
    });
    let ctx = context(
        &[],
        vec![Bucket::new(
            "pd",
            BucketGroups::Pd {
                prefill: EngineGroup::new(Arc::new(FirstPolicy::default())),
                decode: EngineGroup::new(decode_policy),
            },
        )],
    );
    for ((id, mode, group), worker) in [
        ("p-v1", Stage::Prefill, "v1"),
        ("p-v2", Stage::Prefill, "v2"),
        ("d-v1", Stage::Decode, "v1"),
        ("d-v2", Stage::Decode, "v2"),
    ]
    .into_iter()
    .zip(&workers)
    {
        ctx.registry
            .add(WorkerSpec {
                id: WorkerId(id.into()),
                url: worker.url.clone(),
                mode,
                model_ids: vec![ModelId("tiny".into())],
                bootstrap_port: Some(8998),
                version_group: Some(group.into()),
                services: Default::default(),
            })
            .unwrap();
    }
    let response = build_router(ctx)
        .oneshot(request(body("hello")))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    // Prefill is dispatched in the background, so wait for it before checking.
    tokio::time::timeout(TEST_TIMEOUT, async {
        while workers[1].captured.lock().unwrap().last_body.is_none() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let dispatched: Vec<_> = workers
        .iter()
        .map(|w| w.captured.lock().unwrap().last_body.is_some())
        .collect();
    assert_eq!(dispatched, [false, true, false, true]);
}

#[tokio::test]
async fn rerank_instructions_count_toward_bucket_context_limits() {
    let short_worker = MockWorker::start(vec![]).await;
    let long_worker = MockWorker::start(vec![]).await;
    let policy = Arc::new(FirstPolicy::default());
    let mut short = Bucket::new("short", BucketGroups::Plain(group("short", policy.clone())));
    short.max_context_tokens = Some(1024);
    let long = Bucket::new("long", BucketGroups::Plain(group("long", policy)));
    let app = build_router(context(
        &[
            ("short", Stage::Plain, &short_worker),
            ("long", Stage::Plain, &long_worker),
        ],
        vec![long, short],
    ));

    // Qwen rerankers include the instruction in every query-document prompt.
    for (instruct, worker) in [
        ("Rank relevant documents.".to_owned(), &short_worker),
        ("instruction ".repeat(8192), &long_worker),
    ] {
        let body = serde_json::json!({"query": "hi", "documents": ["yo"], "instruct": instruct});
        let req = Request::post("/v1/rerank")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        response.into_body().collect().await.unwrap();
        assert_eq!(worker.captured_json().await, body);
    }
}

#[tokio::test]
async fn embeddings_fallback_batches_use_per_prompt_context_limits() {
    let worker = MockWorker::start(vec![]).await;
    let policy = Arc::new(FirstPolicy::default());
    let mut bucket = Bucket::new("small", BucketGroups::Plain(group("w", policy)));
    bucket.max_context_tokens = Some(128);
    let mut ctx = Arc::try_unwrap(context(&[("w", Stage::Plain, &worker)], vec![bucket]))
        .unwrap_or_else(|_| panic!("context is shared"));
    // A loadable tokenizer whose engine tokenization cannot be reproduced.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::copy("tests/fixtures/tiny_tokenizer.json", &path).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"tokenizer_class":"CodeLlamaTokenizerFast"}"#,
    )
    .unwrap();
    ctx.config.model.tokenizer_path = Some(path.to_str().unwrap().into());
    ctx.preprocessor = sgl_router::server::routes::chat::Preprocessor::new(
        &ctx.config.model,
        Arc::new(TokenizerRegistry::load_from_config(&ctx.config).unwrap()),
        Arc::clone(&ctx.metrics),
    );
    assert!(ctx
        .preprocessor
        .tokenizers()
        .encode_prompt("tiny", "hello")
        .is_none());
    let app = build_router(Arc::new(ctx));
    for (input, expected) in [
        (serde_json::json!("hello"), StatusCode::OK),
        (serde_json::json!(vec!["hello"; 128]), StatusCode::OK),
        (
            serde_json::json!(["hello", "x".repeat(600)]),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let req = Request::post("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({"model":"tiny", "input":input}).to_string(),
            ))
            .unwrap();
        let response = app.clone().oneshot(req).await.unwrap();
        let status = response.status();
        let body = crate::common::streaming::collect_body(response.into_body()).await;
        assert_eq!(status, expected, "{}", String::from_utf8_lossy(&body));
    }
}

#[tokio::test]
async fn reorg_admission_and_policy_metrics_exposed_for_partial_fallback_and_full_rejection() {
    use sgl_router::policies_reorg::admission::AdmissionObserver;
    use sgl_router::policies_reorg::factory::build_resolver_with_observer;
    use sgl_router::state::kv_events::KvEventIndex;
    use sgl_router::state::load_monitor::engine_reported_load::{LoadStat, NativeCacheRankLoad};
    use std::time::Instant;

    let w1 = MockWorker::start(vec![]).await;
    let w2 = MockWorker::start(vec![]).await;
    let mut ctx = Arc::try_unwrap(context(
        &[("w1", Stage::Plain, &w1), ("w2", Stage::Plain, &w2)],
        vec![],
    ))
    .unwrap_or_else(|_| panic!("context is not shared yet"));
    let state = KvEventIndex::new();
    ctx.engine_reported_load = state.engine_reported_load();
    ctx.config.model.policy = PolicyKind::PowerOfTwo;
    ctx.config.model.reorg_admission.max_waiting_requests = Some(2);
    ctx.config.model.reorg_admission.max_kv_usage = Some(0.5);
    let observer: Arc<dyn AdmissionObserver> =
        Arc::clone(&ctx.metrics) as Arc<dyn AdmissionObserver>;
    let (resolver, _) =
        build_resolver_with_observer(&ctx.config.model, &state, None, Some(observer)).unwrap();
    ctx.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
    let app = build_router(Arc::new(ctx));

    let load = |waiting, kv_tokens| LoadStat {
        num_running_reqs: 0,
        num_waiting_reqs: waiting,
        num_tokens: kv_tokens,
        max_total_num_tokens: 1000,
        native_cache: Some(NativeCacheRankLoad {
            num_waiting_uncached_tokens: 0,
            num_total_tokens: kv_tokens,
            max_running_requests: 10,
            total_prefill_uncached_tokens: 0,
            total_prefill_busy_us: 0,
        }),
        telemetry: None,
    };

    // 1. Partial rejection + fallback success: w1 rejected on max_waiting_requests, w2 serves 200.
    let now = Instant::now();
    state
        .engine_reported_load()
        .set(&w1.url, 0, load(3, 100), now);
    state
        .engine_reported_load()
        .set(&w2.url, 0, load(0, 100), now);
    let response = app.clone().oneshot(request(body("hi"))).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    response.into_body().collect().await.unwrap();
    assert!(w2.captured.lock().unwrap().last_body.is_some());
    assert!(w1.captured.lock().unwrap().last_body.is_none());

    let metrics_resp = app
        .clone()
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_text = String::from_utf8(
        crate::common::streaming::collect_body(metrics_resp.into_body())
            .await
            .to_vec(),
    )
    .unwrap();
    for series in [
        r#"sgl_router_admission_evaluated_total{stage="plain"} 2"#,
        r#"sgl_router_admission_rejections_total{stage="plain",reason="max_waiting_requests"} 1"#,
        r#"sgl_router_policy_decisions_total{policy="power_of_two",reason="power_of_two"} 1"#,
    ] {
        assert!(
            metrics_text.contains(series),
            "missing {series}; got:\n{metrics_text}"
        );
    }
    assert!(
        !metrics_text.contains("sgl_router_policy_selection_failures_total{"),
        "fallback success must not record a selection failure:\n{metrics_text}"
    );

    // 2. Full rejection: both workers exceed max_kv_usage -> 503 + failure metric.
    state
        .engine_reported_load()
        .set(&w1.url, 0, load(0, 600), now);
    state
        .engine_reported_load()
        .set(&w2.url, 0, load(0, 700), now);
    let response = app.clone().oneshot(request(body("hi"))).await.unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    response.into_body().collect().await.unwrap();

    let metrics_resp = app
        .clone()
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let metrics_text = String::from_utf8(
        crate::common::streaming::collect_body(metrics_resp.into_body())
            .await
            .to_vec(),
    )
    .unwrap();
    for series in [
        r#"sgl_router_admission_evaluated_total{stage="plain"} 4"#,
        r#"sgl_router_admission_rejections_total{stage="plain",reason="max_kv_usage"} 2"#,
        r#"sgl_router_policy_selection_failures_total{policy="power_of_two",reason="prefill_admission_exhausted"} 1"#,
    ] {
        assert!(
            metrics_text.contains(series),
            "missing {series}; got:\n{metrics_text}"
        );
    }
}

#[tokio::test]
async fn reorg_pd_decode_admission_rejection_exposes_stage_and_failure_metrics() {
    use sgl_router::policies_reorg::admission::AdmissionObserver;
    use sgl_router::policies_reorg::factory::build_resolver_with_observer;
    use sgl_router::state::kv_events::KvEventIndex;
    use sgl_router::state::load_monitor::engine_reported_load::{LoadStat, NativeCacheRankLoad};
    use std::time::Instant;

    let prefill = MockWorker::start(vec![]).await;
    let decode = MockWorker::start(vec![]).await;
    let mut ctx = Arc::try_unwrap(context(
        &[
            ("p1", Stage::Prefill, &prefill),
            ("d1", Stage::Decode, &decode),
        ],
        vec![],
    ))
    .unwrap_or_else(|_| panic!("context is not shared yet"));
    let state = KvEventIndex::new();
    ctx.engine_reported_load = state.engine_reported_load();
    ctx.config.model.policy = PolicyKind::PowerOfTwo;
    ctx.config.model.reorg_admission.max_running_usage = Some(0.5);
    let observer: Arc<dyn AdmissionObserver> =
        Arc::clone(&ctx.metrics) as Arc<dyn AdmissionObserver>;
    let (resolver, _) =
        build_resolver_with_observer(&ctx.config.model, &state, None, Some(observer)).unwrap();
    ctx.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
    let app = build_router(Arc::new(ctx));

    let now = Instant::now();
    state.engine_reported_load().set(
        &prefill.url,
        0,
        LoadStat {
            num_running_reqs: 1,
            num_waiting_reqs: 0,
            num_tokens: 0,
            max_total_num_tokens: 1000,
            native_cache: Some(NativeCacheRankLoad {
                num_waiting_uncached_tokens: 0,
                num_total_tokens: 0,
                max_running_requests: 10,
                total_prefill_uncached_tokens: 0,
                total_prefill_busy_us: 0,
            }),
            telemetry: None,
        },
        now,
    );
    state.engine_reported_load().set(
        &decode.url,
        0,
        LoadStat {
            num_running_reqs: 6,
            num_waiting_reqs: 0,
            num_tokens: 0,
            max_total_num_tokens: 1000,
            native_cache: Some(NativeCacheRankLoad {
                num_waiting_uncached_tokens: 0,
                num_total_tokens: 0,
                max_running_requests: 10,
                total_prefill_uncached_tokens: 0,
                total_prefill_busy_us: 0,
            }),
            telemetry: None,
        },
        now,
    );

    let response = app.clone().oneshot(request(body("hi"))).await.unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    response.into_body().collect().await.unwrap();

    let metrics_resp = app
        .clone()
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let metrics_text = String::from_utf8(
        crate::common::streaming::collect_body(metrics_resp.into_body())
            .await
            .to_vec(),
    )
    .unwrap();
    for series in [
        r#"sgl_router_admission_evaluated_total{stage="prefill"} 1"#,
        r#"sgl_router_admission_evaluated_total{stage="decode"} 1"#,
        r#"sgl_router_admission_rejections_total{stage="decode",reason="max_running_usage"} 1"#,
        r#"sgl_router_policy_selection_failures_total{policy="power_of_two",reason="decode_admission_exhausted"} 1"#,
    ] {
        assert!(
            metrics_text.contains(series),
            "missing {series}; got:\n{metrics_text}"
        );
    }
}

#[tokio::test]
async fn reorg_policy_decision_metric_records_winning_bucket_override_policy() {
    use sgl_router::policies_reorg::power_of_two::PowerOfTwoPolicy;
    use sgl_router::state::kv_events::KvEventIndex;

    let w1 = MockWorker::start(vec![]).await;
    let state = KvEventIndex::new();
    let mut ctx = Arc::try_unwrap(context(
        &[("w1", Stage::Plain, &w1)],
        vec![Bucket::new(
            "override",
            BucketGroups::Plain(EngineGroup::new(Arc::new(PowerOfTwoPolicy::new(
                state.engine_reported_load(),
            )))),
        )],
    ))
    .unwrap_or_else(|_| panic!("context is not shared yet"));
    // Model default differs from the winning bucket's plain/prefill group policy.
    ctx.config.model.policy = PolicyKind::LoadBased;
    let app = build_router(Arc::new(ctx));

    let response = app.clone().oneshot(request(body("hi"))).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    response.into_body().collect().await.unwrap();

    let metrics_resp = app
        .clone()
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_text = String::from_utf8(
        crate::common::streaming::collect_body(metrics_resp.into_body())
            .await
            .to_vec(),
    )
    .unwrap();
    let expected =
        r#"sgl_router_policy_decisions_total{policy="power_of_two",reason="power_of_two"} 1"#;
    assert!(
        metrics_text.contains(expected),
        "missing {expected}; got:
{metrics_text}"
    );
    assert!(
        !metrics_text.contains(r#"sgl_router_policy_decisions_total{policy="load_based""#),
        "must not label winning bucket override with model default policy:
{metrics_text}"
    );
}
