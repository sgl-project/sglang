// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Instant;

use sgl_router::discovery::{ModelId, WorkerId, WorkerSpec};
use sgl_router::policies_reorg::admission::AdmissionLimits;
use sgl_router::policies_reorg::media::{MediaAffinity, MediaRequest, Shape};
use sgl_router::policies_reorg::{Pick, PickError, PickRequest, Policy, Stage};
use sgl_router::state::load_monitor::engine_reported_load::{EngineReportedLoadTable, LoadStat};
use sgl_router::workers::Worker;

fn engines(n: usize) -> Vec<Arc<Worker>> {
    (0..n)
        .map(|i| {
            Arc::new(Worker::new(WorkerSpec {
                id: WorkerId(i.to_string()),
                url: format!("http://worker-{i}"),
                mode: Stage::Plain,
                ..Default::default()
            }))
        })
        .collect()
}

fn shape(frames: u32) -> Shape {
    Shape {
        width: 832,
        height: 480,
        frames,
        quality_scope: 0,
    }
}

async fn pick(
    policy: &MediaAffinity,
    pool: &[Arc<Worker>],
    media: &MediaRequest,
) -> Result<Pick, PickError> {
    let model = ModelId("m".into());
    let mut request = PickRequest::new(&model, Stage::Plain, 0);
    request.media = Some(media);
    policy.pick(pool, &request).await
}

fn policy() -> MediaAffinity {
    MediaAffinity::new(
        EngineReportedLoadTable::new(),
        Arc::new(AdmissionLimits::default()),
    )
}

#[tokio::test]
async fn exact_pair_beats_separate_owners_and_frames_are_distinct() {
    let pool = engines(3);
    let policy = policy();
    for (i, f, c) in [(0, 17, 1), (1, 17, 2), (2, 33, 1)] {
        let media = MediaRequest::new(Some(shape(f)), Some(c));
        pick(&policy, &pool[i..=i], &media).await.unwrap();
        media.record_success();
    }
    for (f, c, i) in [
        (Some(17), Some(1), 0),
        (Some(17), None, 1),
        (Some(33), None, 2),
        (None, Some(1), 2),
    ] {
        let media = MediaRequest::new(f.map(shape), c);
        let chosen = pick(&policy, &pool, &media).await.unwrap();
        assert!(Arc::ptr_eq(&chosen.engine, &pool[i]));
    }
}

#[tokio::test]
async fn no_hints_after_failure_or_replacement() {
    let policy = policy();
    let pool = engines(2);
    let request = || MediaRequest::new(Some(shape(9)), Some(1));
    pick(&policy, &pool, &request()).await.unwrap();
    assert_eq!(
        pick(&policy, &pool, &request()).await.unwrap().reason,
        "media_least_loaded"
    );
    let success = request();
    pick(&policy, &pool, &success).await.unwrap();
    success.record_success();
    assert_eq!(
        pick(&policy, &engines(2), &request()).await.unwrap().reason,
        "media_least_loaded"
    );
    assert!(matches!(
        pick(&policy, &[], &request()).await,
        Err(PickError::NoCandidates)
    ));
    assert!(!policy.supports(Stage::Decode));
    assert!(!policy.supports(Stage::Prefill));
}

#[tokio::test]
async fn admission_and_fresh_worker_pressure_override_hits() {
    let pool = engines(2);
    let table = EngineReportedLoadTable::new();
    let policy = MediaAffinity::new(
        table.clone(),
        Arc::new(AdmissionLimits {
            max_inflight_requests: Some(1),
            ..Default::default()
        }),
    );
    let request = || MediaRequest::new(None, Some(42));
    let first = request();
    let chosen = pick(&policy, &pool, &first).await.unwrap().engine;
    first.record_success();
    let second = request();
    let other = pick(&policy, &pool, &second).await.unwrap().engine;
    assert_ne!(chosen.id, other.id);
    assert!(matches!(
        pick(&policy, &pool, &request()).await,
        Err(PickError::NoAdmissibleEngine(_))
    ));
    drop((first, second));
    assert_eq!(chosen.router_inflight_load(), 0);
    table.set(
        &chosen.url,
        0,
        LoadStat {
            num_running_reqs: 1,
            num_waiting_reqs: 2,
            num_tokens: 0,
            max_total_num_tokens: 0,
            native_cache: None,
            telemetry: None,
        },
        Instant::now(),
    );
    assert_eq!(
        pick(&policy, &pool, &request()).await.unwrap().engine.id,
        other.id
    );
}

#[tokio::test]
async fn burst_reservations_spill_and_release() {
    let policy = policy();
    let pool = engines(4);
    let burst: Vec<_> = (0..96).map(|_| MediaRequest::new(None, Some(1))).collect();
    for request in &burst {
        pick(&policy, &pool, request).await.unwrap();
        request.record_success();
        let loads: Vec<_> = pool.iter().map(|w| w.router_inflight_load()).collect();
        assert!(loads.iter().max().unwrap() - loads.iter().min().unwrap() <= 2);
    }
    assert_eq!(
        pool.iter().map(|w| w.router_inflight_load()).sum::<usize>(),
        96
    );
    drop(burst);
    assert!(pool.iter().all(|w| w.router_inflight_load() == 0));
}

#[tokio::test]
async fn interleaved_shapes_reuse_small_worker_caches() {
    let policy = policy();
    let pool = engines(4);
    let mut cached = std::collections::HashMap::new();
    let mut hits = 0;
    for frame in [17, 33, 49, 65].into_iter().cycle().take(128) {
        let request = MediaRequest::new(Some(shape(frame)), None);
        let id = pick(&policy, &pool, &request)
            .await
            .unwrap()
            .engine
            .id
            .clone();
        hits += usize::from(cached.insert(id, frame) == Some(frame));
        request.record_success();
    }
    assert_eq!(cached.len(), 4);
    assert_eq!(hits, 124);
}
