// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use sgl_router::buckets_reorg::{
    Bucket, BucketGroups, BucketRequest, BucketResolver, EngineGroup, TokenLimits,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerSpec};
use sgl_router::policies_reorg::admission::{
    AdmissionLimits, Decision, EngineAdmission, EngineMetrics,
};
use sgl_router::policies_reorg::{Pick, PickError, PickRequest, Policy, Rejection, Stage};
use sgl_router::state::kv_events::CacheNamespace;
use sgl_router::workers::{WireProtocol, Worker, WorkerRegistry};

#[derive(Debug)]
struct TestPolicy {
    admission: Arc<dyn EngineAdmission>,
    result: Option<Arc<Worker>>,
    miss: bool,
    invalid: bool,
    calls: Mutex<Vec<String>>,
}

impl Default for TestPolicy {
    fn default() -> Self {
        Self {
            admission: Arc::new(AdmissionLimits::default()),
            result: None,
            miss: false,
            invalid: false,
            calls: Mutex::new(Vec::new()),
        }
    }
}

impl Policy for TestPolicy {
    fn pick<'a>(
        &'a self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        Box::pin(async move {
            self.calls.lock().unwrap().push(request.bucket.to_owned());
            if self.invalid {
                return Err(PickError::InvalidSignal("test signal".into()));
            }
            if self.miss {
                return Err(PickError::NoCandidates);
            }
            if engines.is_empty() {
                return Err(PickError::NoCandidates);
            }
            let engine = self.result.clone().unwrap_or_else(|| engines[0].clone());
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
struct Reject(&'static str);

impl EngineAdmission for Reject {
    fn check(&self, engine: &Worker, _: &EngineMetrics) -> Result<Decision, PickError> {
        Ok(if engine.id.0 == self.0 {
            Decision::Reject("full".into())
        } else {
            Decision::Allow
        })
    }
}

fn spec(id: &str, mode: Stage, model: &str) -> WorkerSpec {
    WorkerSpec {
        id: WorkerId(id.into()),
        url: format!("http://{id}"),
        mode,
        model_ids: vec![ModelId(model.into())],
        bootstrap_port: (mode == Stage::Prefill).then_some(8997),
        ..Default::default()
    }
}

fn registry() -> Arc<WorkerRegistry> {
    let workers = Arc::new(WorkerRegistry::default());
    for (id, mode, model) in [
        ("a", Stage::Plain, "m"),
        ("b", Stage::Plain, "m"),
        ("unhealthy", Stage::Plain, "m"),
        ("other", Stage::Plain, "other"),
        ("p", Stage::Prefill, "pd"),
        ("d", Stage::Decode, "pd"),
    ] {
        let cb = Some(Default::default());
        workers
            .add_with_cb(spec(id, mode, model), cb, WireProtocol::default())
            .unwrap();
    }
    let unhealthy = workers.get(&WorkerId("unhealthy".into())).unwrap();
    for _ in 0..3 {
        unhealthy.breaker.record_failure();
    }
    workers
}

fn group(members: &[&str], policy: Arc<dyn Policy>) -> EngineGroup {
    EngineGroup {
        worker_services: None,
        worker_ids: Some(members.iter().map(|id| WorkerId((*id).into())).collect()),
        policy,
    }
}

fn bucket(id: &str, max: Option<u64>, policy: Arc<dyn Policy>) -> Bucket {
    let mut bucket = Bucket::new(id, BucketGroups::Plain(EngineGroup::new(policy)));
    bucket.limits.max = max;
    bucket
}

#[tokio::test]
async fn groups_isolate_model_health_stage_and_membership() {
    let workers = registry();
    let model = ModelId("m".into());
    let request = PickRequest::new(&model, Stage::Plain, 10);
    let group = EngineGroup::new(Arc::new(TestPolicy::default()));
    assert_eq!(
        group.pick(&workers, &request).await.unwrap().engine.id.0,
        "a"
    );
    workers.remove(&WorkerId("a".into()));
    assert_eq!(
        group.pick(&workers, &request).await.unwrap().engine.id.0,
        "b"
    );
    workers.remove(&WorkerId("b".into()));
    // Only the breaker-open worker is left: the registry fails open to it
    // rather than answering no candidates (`WorkerRegistry::healthy_workers_for`).
    assert_eq!(
        group.pick(&workers, &request).await.unwrap().engine.id.0,
        "unhealthy"
    );
    workers.remove(&WorkerId("unhealthy".into()));
    assert!(matches!(
        group.pick(&workers, &request).await,
        Err(PickError::NoCandidates)
    ));

    let pd = ModelId("pd".into());
    for (stage, expected) in [(Stage::Prefill, "p"), (Stage::Decode, "d")] {
        let request = PickRequest::new(&pd, stage, 10);
        let group = self::group(
            &["p", "d", "other", "unhealthy"],
            Arc::new(TestPolicy::default()),
        );
        assert_eq!(
            group.pick(&workers, &request).await.unwrap().engine.id.0,
            expected
        );
    }
    let empty = self::group(&[], Arc::new(TestPolicy::default()));
    assert!(matches!(
        empty.pick(&workers, &request).await,
        Err(PickError::NoCandidates)
    ));
}

#[test]
fn max_uncached_tokens_admits_up_to_its_bound() {
    let policy = Arc::new(TestPolicy::default());
    let mut warm = bucket("warm", None, policy.clone());
    warm.max_uncached_tokens = Some(16_384);
    assert!(warm.admits_uncached(0));
    assert!(warm.admits_uncached(16_384));
    assert!(!warm.admits_uncached(16_385));
    // A bucket without the field admits any amount of new work.
    assert!(bucket("cold", None, policy).admits_uncached(u64::MAX));
}

#[test]
fn max_uncached_tokens_keeps_input_and_context_limits_on_the_whole_request() {
    let policy = Arc::new(TestPolicy::default());
    // However much of the prompt is cached, it still occupies the sequence: a
    // 20k-context or 40k-input warm bucket never takes a 100k prompt.
    let mut warm_ctx = bucket("warm-ctx", None, policy.clone());
    warm_ctx.max_uncached_tokens = Some(16_384);
    warm_ctx.max_context_tokens = Some(20_000);
    let mut warm_short = bucket("warm-short", Some(40_000), policy.clone());
    warm_short.max_uncached_tokens = Some(16_384);
    let mut long = bucket("long", None, policy);
    long.rank = 1;
    let resolver = BucketResolver::new(vec![warm_ctx, warm_short, long]).unwrap();
    let ids = |buckets: Vec<&Bucket>| buckets.iter().map(|b| b.id.clone()).collect::<Vec<_>>();
    assert_eq!(
        ids(resolver
            .resolve(100_000, Some(110_000), None, None)
            .unwrap()),
        ["long"]
    );
    // Length alone does not apply the bound: a 15k prompt still lists the
    // bounded buckets, and the router checks the bound when it tries each one.
    assert_eq!(
        ids(resolver.resolve(15_000, Some(19_000), None, None).unwrap()),
        ["warm-ctx", "warm-short", "long"]
    );
}

#[test]
fn first_stage_urls_are_the_engines_the_pick_may_choose() {
    let workers = registry();
    let grouped = |id: &str, mode, group: &str| WorkerSpec {
        version_group: Some(group.into()),
        ..spec(id, mode, "pd")
    };
    // p-old's version group has no decode, so the P/D pick can never choose it.
    workers
        .add(grouped("p-new", Stage::Prefill, "new"))
        .unwrap();
    workers
        .add(grouped("p-old", Stage::Prefill, "old"))
        .unwrap();
    workers.add(grouped("d-new", Stage::Decode, "new")).unwrap();
    let policy = || -> Arc<dyn Policy> { Arc::new(TestPolicy::default()) };
    let request = |model, excluded| BucketRequest {
        prefix: None,
        model,
        input_tokens: 10,
        total_input_tokens: 10,
        expected_peak_tokens: None,
        token_ids: None,
        cache_namespace: CacheNamespace::NONE,
        session_key: None,
        routing_key: None,
        excluded,
    };
    let urls = |list: &[&str]| -> std::collections::HashSet<String> {
        list.iter().map(|id| format!("http://{id}")).collect()
    };

    let model = ModelId("m".into());
    let plain = Bucket::new("plain", BucketGroups::Plain(group(&["a", "b"], policy())));
    let excluded = [WorkerId("a".into())];
    assert_eq!(
        plain.first_stage_urls(&workers, &request(&model, &excluded)),
        urls(&["b"])
    );

    let model = ModelId("pd".into());
    let pd = Bucket::new(
        "pd",
        BucketGroups::Pd {
            prefill: group(&["p-new", "p-old"], policy()),
            decode: group(&["d-new"], policy()),
        },
    );
    assert_eq!(
        pd.first_stage_urls(&workers, &request(&model, &[])),
        urls(&["p-new"])
    );
    // Without a decode candidate, no prefill is offered.
    let excluded = [WorkerId("d-new".into())];
    assert!(pd
        .first_stage_urls(&workers, &request(&model, &excluded))
        .is_empty());
}

#[test]
fn resolve_orders_all_length_fits_by_capacity_rank_and_id() {
    let policy = Arc::new(TestPolicy::default());
    let mut z = bucket("z", Some(20), policy.clone());
    z.rank = 1;
    let mut a = bucket("a", Some(20), policy.clone());
    a.rank = 1;
    let mut later = bucket("later", Some(20), policy.clone());
    later.rank = 2;
    let mut min = bucket("min", Some(15), policy.clone());
    min.limits.min = Some(11);
    let resolver = BucketResolver::new(vec![
        bucket("catch-all", None, policy.clone()),
        bucket("too-small", Some(9), policy),
        z,
        later,
        a,
        min,
    ])
    .unwrap();
    assert_eq!(
        resolver
            .resolve(10, None, None, None)
            .unwrap()
            .iter()
            .map(|bucket| bucket.id.as_str())
            .collect::<Vec<_>>(),
        ["a", "z", "later", "catch-all"]
    );
    assert_eq!(resolver.resolve(11, None, None, None).unwrap()[0].id, "min");
    assert_eq!(resolver.resolve(15, None, None, None).unwrap()[0].id, "min");
    assert_eq!(resolver.resolve(20, None, None, None).unwrap()[0].id, "a");
    assert_eq!(
        resolver.resolve(21, None, None, None).unwrap()[0].id,
        "catch-all"
    );
}

#[test]
fn context_capacity_checks_peak_when_known_and_input_otherwise() {
    let policy = Arc::new(TestPolicy::default());
    let mut short = bucket("short", None, policy.clone());
    short.max_context_tokens = Some(20);
    let mut long = bucket("long", None, policy);
    long.max_context_tokens = Some(30);
    let resolver = BucketResolver::new(vec![long, short]).unwrap();
    assert_eq!(
        resolver.resolve(10, None, None, None).unwrap()[0].id,
        "short"
    );
    assert_eq!(
        resolver.resolve(10, Some(20), None, None).unwrap()[0].id,
        "short"
    );
    assert_eq!(
        resolver.resolve(10, Some(21), None, None).unwrap()[0].id,
        "long"
    );
    assert!(resolver
        .resolve(10, Some(31), None, None)
        .unwrap()
        .is_empty());
    assert!(resolver.resolve(31, None, None, None).unwrap().is_empty());
    assert!(matches!(
        resolver.resolve(10, Some(9), None, None),
        Err(PickError::InvalidSignal(_))
    ));
    assert!(BucketResolver::default()
        .resolve(1, None, None, None)
        .unwrap()
        .is_empty());
}

#[tokio::test]
async fn selected_pd_bucket_owns_both_memberships_and_policies() {
    let workers = registry();
    workers.add(spec("p2", Stage::Prefill, "pd")).unwrap();
    workers.add(spec("d2", Stage::Decode, "pd")).unwrap();
    let model = ModelId("pd".into());
    let prefill_policy = Arc::new(TestPolicy::default());
    let decode_policy = Arc::new(TestPolicy::default());
    let resolver = BucketResolver::new(vec![Bucket::new(
        "shared",
        BucketGroups::Pd {
            prefill: group(&["p2", "d", "a"], prefill_policy.clone()),
            decode: group(&["d2", "p", "other"], decode_policy.clone()),
        },
    )])
    .unwrap();
    let bucket = resolver.resolve(10, Some(20), None, None).unwrap()[0];
    let request = BucketRequest {
        prefix: None,
        model: &model,
        input_tokens: 10,
        total_input_tokens: 10,
        expected_peak_tokens: Some(20),
        token_ids: None,
        cache_namespace: CacheNamespace::NONE,
        session_key: None,
        routing_key: None,
        excluded: &[],
    };
    let picks = bucket.pick_engines(&workers, &request).await.unwrap();
    assert_eq!(picks.prefill.engine.id.0, "p2");
    assert_eq!(picks.decode.unwrap().engine.id.0, "d2");
    assert_eq!(*prefill_policy.calls.lock().unwrap(), ["shared"]);
    assert_eq!(*decode_policy.calls.lock().unwrap(), ["shared"]);
}

#[tokio::test]
async fn excluded_engines_are_never_offered() {
    let workers = registry();
    workers.add(spec("d2", Stage::Decode, "pd")).unwrap();
    let ids =
        |ids: &[&str]| -> Vec<WorkerId> { ids.iter().map(|id| WorkerId((*id).into())).collect() };
    let policy = || -> Arc<dyn Policy> { Arc::new(TestPolicy::default()) };
    let request = |model, excluded| BucketRequest {
        prefix: None,
        model,
        input_tokens: 10,
        total_input_tokens: 10,
        expected_peak_tokens: None,
        token_ids: None,
        cache_namespace: CacheNamespace::NONE,
        session_key: None,
        routing_key: None,
        excluded,
    };

    let model = ModelId("m".into());
    let plain = Bucket::new("plain", BucketGroups::Plain(group(&["a", "b"], policy())));
    let excluded = ids(&["a"]);
    let picks = plain
        .pick_engines(&workers, &request(&model, &excluded))
        .await
        .unwrap();
    assert_eq!(picks.prefill.engine.id.0, "b");
    let excluded = ids(&["a", "b"]);
    assert!(matches!(
        plain
            .pick_engines(&workers, &request(&model, &excluded))
            .await,
        Err((Stage::Plain, PickError::NoCandidates))
    ));

    let model = ModelId("pd".into());
    let pd = Bucket::new(
        "pd",
        BucketGroups::Pd {
            prefill: group(&["p"], policy()),
            decode: group(&["d", "d2"], policy()),
        },
    );
    let excluded = ids(&["d"]);
    let picks = pd
        .pick_engines(&workers, &request(&model, &excluded))
        .await
        .unwrap();
    assert_eq!(picks.prefill.engine.id.0, "p");
    assert_eq!(picks.decode.unwrap().engine.id.0, "d2");
}

#[tokio::test]
async fn resolver_includes_empty_groups_without_invoking_policies() {
    let workers = registry();
    let model = ModelId("m".into());
    let policy = Arc::new(TestPolicy::default());
    let mut empty = Bucket::new(
        "empty",
        BucketGroups::Plain(group(&["missing"], policy.clone())),
    );
    empty.limits = TokenLimits {
        min: None,
        max: Some(10),
    };
    let resolver =
        BucketResolver::new(vec![empty, bucket("available", Some(20), policy.clone())]).unwrap();
    let buckets = resolver.resolve(10, None, None, None).unwrap();
    assert_eq!(
        buckets
            .iter()
            .map(|bucket| bucket.id.as_str())
            .collect::<Vec<_>>(),
        ["empty", "available"]
    );
    let bucket = buckets[0];
    let BucketGroups::Plain(group) = &bucket.groups else {
        panic!("expected plain")
    };
    let request = PickRequest {
        bucket: &bucket.id,
        ..PickRequest::new(&model, Stage::Plain, 10)
    };
    assert!(matches!(
        group.pick(&workers, &request).await,
        Err(PickError::NoCandidates)
    ));
    assert!(policy.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn group_propagates_rejections_misses_and_invalid_signals() {
    let workers = registry();
    let model = ModelId("m".into());
    let request = PickRequest::new(&model, Stage::Plain, 10);
    let rejected = group(
        &["a"],
        Arc::new(TestPolicy {
            admission: Arc::new(Reject("a")),
            ..Default::default()
        }),
    );
    assert!(matches!(
        rejected.pick(&workers, &request).await,
        Err(PickError::AdmissionRejected(_))
    ));
    let miss = group(
        &["a"],
        Arc::new(TestPolicy {
            miss: true,
            ..Default::default()
        }),
    );
    assert!(matches!(
        miss.pick(&workers, &request).await,
        Err(PickError::NoCandidates)
    ));
    let invalid = group(
        &["a"],
        Arc::new(TestPolicy {
            invalid: true,
            ..Default::default()
        }),
    );
    assert!(matches!(
        invalid.pick(&workers, &request).await,
        Err(PickError::InvalidSignal(_))
    ));
}

#[tokio::test]
async fn group_rejects_foreign_pick_even_with_same_worker_id() {
    let workers = registry();
    let model = ModelId("m".into());
    let request = PickRequest::new(&model, Stage::Plain, 10);
    let group = group(
        &["a"],
        Arc::new(TestPolicy {
            result: Some(Arc::new(Worker::new(spec("a", Stage::Plain, "m")))),
            ..Default::default()
        }),
    );
    assert!(matches!(
        group.pick(&workers, &request).await,
        Err(PickError::OutsideCandidates(_))
    ));
}

#[tokio::test]
async fn selected_engine_rejection_does_not_try_an_alternative() {
    let model = ModelId("m".into());
    let request = PickRequest::new(&model, Stage::Plain, 10);
    let engines = [
        Arc::new(Worker::new(spec("a", Stage::Plain, "m"))),
        Arc::new(Worker::new(spec("b", Stage::Plain, "m"))),
    ];
    let policy = TestPolicy {
        admission: Arc::new(Reject("a")),
        ..Default::default()
    };
    assert!(matches!(
        policy.pick(&engines, &request).await,
        Err(PickError::AdmissionRejected(_))
    ));
    assert!(matches!(
        policy.pick(&[], &request).await,
        Err(PickError::NoCandidates)
    ));
}

#[tokio::test]
async fn bucket_scopes_plain_pick_and_preserves_request_facts() {
    #[derive(Debug)]
    struct InspectRequest;

    impl Policy for InspectRequest {
        fn pick<'a>(
            &'a self,
            engines: &'a [Arc<Worker>],
            request: &'a PickRequest<'a>,
        ) -> BoxFuture<'a, Result<Pick, PickError>> {
            Box::pin(async move {
                assert_eq!(request.model.0, "m");
                assert_eq!(request.bucket, "plain-bucket");
                assert_eq!(request.stage, Stage::Plain);
                assert_eq!(request.input_tokens, 2);
                assert_eq!(request.expected_peak_tokens, Some(12));
                assert_eq!(request.token_ids, Some([7, 9].as_slice()));
                assert_eq!(request.session_key, Some("session"));
                assert_eq!(request.routing_key, Some("routing"));
                Ok(Pick {
                    engine: engines[0].clone(),
                    reason: "inspected",
                })
            })
        }
    }

    let workers = registry();
    let model = ModelId("m".into());
    let bucket = Bucket::new(
        "plain-bucket",
        BucketGroups::Plain(group(&["b"], Arc::new(InspectRequest))),
    );
    let request = BucketRequest {
        prefix: None,
        model: &model,
        input_tokens: 2,
        total_input_tokens: 2,
        expected_peak_tokens: Some(12),
        token_ids: Some(&[7, 9]),
        cache_namespace: CacheNamespace::NONE,
        session_key: Some("session"),
        routing_key: Some("routing"),
        excluded: &[],
    };
    let picks = bucket.pick_engines(&workers, &request).await.unwrap();
    assert_eq!(picks.prefill.engine.id.0, "b");
    assert_eq!(picks.prefill.reason, "inspected");
    assert!(picks.decode.is_none());
}

#[tokio::test]
async fn power_of_two_samples_only_admitted_engines() {
    use sgl_router::policies_reorg::power_of_two::PowerOfTwoPolicy;
    use sgl_router::state::load_monitor::engine_reported_load::EngineReportedLoadTable;

    #[derive(Debug)]
    struct Check {
        calls: Mutex<Vec<WorkerId>>,
        reject: Vec<WorkerId>,
        invalid: bool,
    }

    impl EngineAdmission for Check {
        fn check(&self, engine: &Worker, _: &EngineMetrics) -> Result<Decision, PickError> {
            self.calls.lock().unwrap().push(engine.id.clone());
            if self.invalid {
                Err(PickError::InvalidSignal("admission input".into()))
            } else if self.reject.contains(&engine.id) {
                Ok(Decision::Reject("full".into()))
            } else {
                Ok(Decision::Allow)
            }
        }
    }

    let model = ModelId("m".into());
    let request = PickRequest::new(&model, Stage::Plain, 10);
    let idle = Arc::new(Worker::new(spec("a", Stage::Plain, "m")));
    let busy = Arc::new(Worker::new(spec("b", Stage::Plain, "m")));
    let _busy = busy.load_guard();
    let engines = [busy.clone(), idle.clone()];
    let policy = |check: &Arc<Check>| {
        let mut policy = PowerOfTwoPolicy::new(EngineReportedLoadTable::new());
        policy.admission = check.clone();
        policy
    };
    let check = |reject: &[&Arc<Worker>], invalid| {
        Arc::new(Check {
            calls: Mutex::new(Vec::new()),
            reject: reject.iter().map(|e| e.id.clone()).collect(),
            invalid,
        })
    };
    let all_ids = [busy.id.clone(), idle.id.clone()];

    // No candidates: nothing to check.
    let none = check(&[], false);
    assert!(matches!(
        policy(&none).pick(&[], &request).await,
        Err(PickError::NoCandidates)
    ));
    assert!(none.calls.lock().unwrap().is_empty());

    // Every candidate is checked before sampling; with all admitted the less
    // loaded one wins.
    let open = check(&[], false);
    let pick = policy(&open).pick(&engines, &request).await.unwrap();
    assert!(Arc::ptr_eq(&pick.engine, &idle));
    assert_eq!(open.calls.lock().unwrap().as_slice(), all_ids.as_slice());

    // A rejected engine is skipped even when it is the less loaded one.
    let idle_full = check(&[&idle], false);
    let pick = policy(&idle_full).pick(&engines, &request).await.unwrap();
    assert!(Arc::ptr_eq(&pick.engine, &busy));

    // The pick fails only when no engine is admitted, naming every rejection.
    let all_full = check(&[&busy, &idle], false);
    let result = policy(&all_full).pick(&engines, &request).await;
    assert!(
        matches!(&result, Err(PickError::NoAdmissibleEngine(rejections))
        if rejections.iter().map(|r| &r.engine).eq(all_ids.iter())
            && rejections.iter().all(|r| r.reason == "full"))
    );

    // An invalid admission signal stops the pick at the first engine.
    let invalid = check(&[], true);
    let result = policy(&invalid).pick(&engines, &request).await;
    assert!(matches!(result, Err(PickError::InvalidSignal(_))));
    assert_eq!(
        invalid.calls.lock().unwrap().as_slice(),
        std::slice::from_ref(&busy.id)
    );
}
