// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! End-to-end integration tests for the Global KVCM backend (`KvcmIndexerBackend`)
//! and the Mooncake Store object-event ZMQ bridge (`MooncakeEventConfig`).

#[allow(dead_code)]
#[path = "common/kv.rs"]
mod test_kv;
#[path = "common/net.rs"]
mod test_net;

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use omq_tokio::{Message, Options, Socket, SocketType};
use rmpv::encode::write_value;
use rmpv::Value;
use sgl_kv_indexer::bridge::{run_bridge_until, BridgeConfig, MooncakeEventConfig};
use sgl_kv_indexer::kvcm_pb::event_item::EventParams;
use sgl_kv_indexer::kvcm_pb::meta_service_server::{MetaService, MetaServiceServer};
use sgl_kv_indexer::kvcm_pb::{
    CommonResponseHeader, ErrorCode, GetHostCacheStateRequest, GetHostCacheStateResponse,
    HostCacheMatch, QueryType, RegisterInstanceRequest, RegisterInstanceResponse,
    ReportEventRequest, ReportEventResponse, ReportEventType, Status as KvcmStatus, StorageType,
};
use sgl_kv_indexer::pb::kv_indexer_client::KvIndexerClient;
use sgl_kv_indexer::pb::{
    ApplyExternalKvBatchRequest, ExternalKvAction, ExternalKvActionType, MatchExternalKvRequest,
    TierType, WorkerCacheSpec,
};
use sgl_kv_indexer::{
    server_builder, GrpcPrefixIndex, KvIndexerService, KvcmAutoRegister, KvcmBackendConfig,
    KvcmIndexerBackend, PrefixIndex, PrefixIndexConfig, PrefixOutcome, COMPONENT_FULL,
    COMPONENT_MAMBA, COMPONENT_SWA,
};
use test_kv::{action, apply_request, dram, hbm};
use test_net::free_addr;
use tokio::sync::oneshot;
use tonic::transport::Server;
use tonic::{Code, Request, Response, Status};

#[derive(Default)]
struct FakeKvcmState {
    registrations: Vec<RegisterInstanceRequest>,
    report_requests: Vec<ReportEventRequest>,
    /// `(host, medium, block_key) -> resident spec names ("full", "mamba", ...)`
    placements: HashMap<(String, String, i64), BTreeSet<String>>,
    /// Queued header error codes to inject into the next `ReportEvent` calls.
    injected_report_errors: VecDeque<ErrorCode>,
}

#[derive(Clone, Default)]
struct FakeKvcmMetaService {
    state: Arc<Mutex<FakeKvcmState>>,
}

impl FakeKvcmMetaService {
    fn ok_header() -> Option<CommonResponseHeader> {
        Some(CommonResponseHeader {
            status: Some(KvcmStatus {
                code: ErrorCode::Ok as i32,
                message: String::new(),
            }),
            request_id: String::new(),
            tracer_result: String::new(),
        })
    }

    fn err_header(code: ErrorCode, msg: &str) -> Option<CommonResponseHeader> {
        Some(CommonResponseHeader {
            status: Some(KvcmStatus {
                code: code as i32,
                message: msg.to_string(),
            }),
            request_id: String::new(),
            tracer_result: String::new(),
        })
    }

    fn queue_report_error(&self, code: ErrorCode) {
        self.state
            .lock()
            .unwrap()
            .injected_report_errors
            .push_back(code);
    }

    fn registrations(&self) -> Vec<RegisterInstanceRequest> {
        self.state.lock().unwrap().registrations.clone()
    }

    fn report_requests(&self) -> Vec<ReportEventRequest> {
        self.state.lock().unwrap().report_requests.clone()
    }
}

#[tonic::async_trait]
impl MetaService for FakeKvcmMetaService {
    async fn register_instance(
        &self,
        request: Request<RegisterInstanceRequest>,
    ) -> Result<Response<RegisterInstanceResponse>, Status> {
        let req = request.into_inner();
        self.state.lock().unwrap().registrations.push(req);
        Ok(Response::new(RegisterInstanceResponse {
            header: Self::ok_header(),
            storage_configs: String::new(),
            extra_info: String::new(),
        }))
    }

    async fn report_event(
        &self,
        request: Request<ReportEventRequest>,
    ) -> Result<Response<ReportEventResponse>, Status> {
        let req = request.into_inner();
        let mut state = self.state.lock().unwrap();
        state.report_requests.push(req.clone());

        if let Some(code) = state.injected_report_errors.pop_front() {
            return Ok(Response::new(ReportEventResponse {
                header: Self::err_header(code, "injected error"),
                item_results: Vec::new(),
                committed_snapshot_version: String::new(),
                retry_after_ms: 1,
                snapshot_required: false,
                extra_info: String::new(),
            }));
        }

        let has_snapshot = req
            .events
            .iter()
            .any(|e| e.event_type == ReportEventType::EventBlockSnapshot as i32);
        let has_delta = req.events.iter().any(|e| {
            e.event_type == ReportEventType::EventBlockAdd as i32
                || e.event_type == ReportEventType::EventBlockDelete as i32
        });
        if has_snapshot && has_delta {
            return Ok(Response::new(ReportEventResponse {
                header: Self::err_header(
                    ErrorCode::InvalidArgument,
                    "snapshot must not be mixed with delta events",
                ),
                item_results: Vec::new(),
                committed_snapshot_version: String::new(),
                retry_after_ms: 0,
                snapshot_required: false,
                extra_info: String::new(),
            }));
        }

        let host = req.host_ip_port.clone();
        for event in &req.events {
            match event.event_params.as_ref() {
                Some(EventParams::NodeRegister(_)) | Some(EventParams::Heartbeat(_)) => {}
                Some(EventParams::BlockAdd(add)) => {
                    let key: i64 = add.block_key.parse().expect("numeric block key");
                    let entry = state
                        .placements
                        .entry((host.clone(), add.medium.clone(), key))
                        .or_default();
                    for spec in &add.specs {
                        entry.insert(spec.name.clone());
                    }
                }
                Some(EventParams::BlockDelete(del)) => {
                    let key: i64 = del.block_key.parse().expect("numeric block key");
                    let k = (host.clone(), del.medium.clone(), key);
                    if let Some(specs) = state.placements.get_mut(&k) {
                        for name in &del.spec_names {
                            specs.remove(name);
                        }
                        if specs.is_empty() {
                            state.placements.remove(&k);
                        }
                    }
                }
                Some(EventParams::BlockSnapshot(snapshot)) => {
                    state.placements.retain(|(h, _, _), _| h != &host);
                    for block in &snapshot.blocks {
                        let key: i64 = block.block_key.parse().expect("numeric block key");
                        let entry = state
                            .placements
                            .entry((host.clone(), block.medium.clone(), key))
                            .or_default();
                        for spec in &block.specs {
                            entry.insert(spec.name.clone());
                        }
                    }
                }
                Some(EventParams::HostDown(_)) => {
                    state.placements.retain(|(h, _, _), _| h != &host);
                }
                None => {}
            }
        }

        Ok(Response::new(ReportEventResponse {
            header: Self::ok_header(),
            item_results: Vec::new(),
            committed_snapshot_version: "1".to_string(),
            retry_after_ms: 0,
            snapshot_required: false,
            extra_info: String::new(),
        }))
    }

    async fn get_host_cache_state(
        &self,
        request: Request<GetHostCacheStateRequest>,
    ) -> Result<Response<GetHostCacheStateResponse>, Status> {
        let req = request.into_inner();
        let state = self.state.lock().unwrap();
        let mamba_mode = req.query_type == QueryType::QtPrefixMatchWithMamba as i32;

        let mut all_hosts: BTreeSet<String> = BTreeSet::new();
        for (h, _, _) in state.placements.keys() {
            all_hosts.insert(h.clone());
        }

        let mut hosts = Vec::new();
        for host in all_hosts {
            let mut full_prefix = 0usize;
            let mut best_mamba_prefix = 0usize;
            for (idx, key) in req.block_cache_keys.iter().copied().enumerate() {
                let mut combined = BTreeSet::new();
                for ((h, medium, k), specs) in &state.placements {
                    if h == &host
                        && *k == key
                        && (req.medium.is_empty() || req.medium.iter().any(|m| m == medium))
                    {
                        for s in specs {
                            combined.insert(s.as_str());
                        }
                    }
                }
                if !combined.contains("full") {
                    break;
                }
                full_prefix = idx + 1;
                if combined.contains("mamba") {
                    best_mamba_prefix = idx + 1;
                }
            }
            let matched = if mamba_mode {
                best_mamba_prefix
            } else {
                full_prefix
            };
            if matched > 0 {
                hosts.push(HostCacheMatch {
                    host_ip_port: host,
                    local: matched as i64,
                    p2p_1_fetch: 0,
                    p2p_1_total_match: matched as i64,
                });
            }
        }

        Ok(Response::new(GetHostCacheStateResponse {
            header: Self::ok_header(),
            hosts,
        }))
    }
}

async fn start_fake_kvcm() -> (FakeKvcmMetaService, String, tokio::task::JoinHandle<()>) {
    let service = FakeKvcmMetaService::default();
    let addr = free_addr();
    let svc = MetaServiceServer::new(service.clone());
    let handle = tokio::spawn(async move {
        Server::builder()
            .add_service(svc)
            .serve(addr)
            .await
            .expect("fake kvcm server serve");
    });
    let endpoint = format!("http://{addr}");
    for _ in 0..50 {
        if tokio::net::TcpStream::connect(addr).await.is_ok() {
            return (service, endpoint, handle);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("fake kvcm failed to start on {addr}");
}

async fn start_kvcm_indexer(
    config: KvcmBackendConfig,
) -> (
    String,
    KvIndexerClient<tonic::transport::Channel>,
    tokio::task::JoinHandle<()>,
) {
    let backend = KvcmIndexerBackend::new(config).expect("kvcm backend init");
    let svc = KvIndexerService::new(backend).into_server();
    let addr = free_addr();
    let handle = tokio::spawn(async move {
        server_builder()
            .add_service(svc)
            .serve(addr)
            .await
            .expect("kv indexer server serve");
    });
    let endpoint = format!("http://{addr}");
    for _ in 0..50 {
        if let Ok(client) = KvIndexerClient::connect(endpoint.clone()).await {
            return (endpoint, client, handle);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("kv indexer failed to connect to {endpoint}");
}

fn mooncake_hash_hex(hash: i64) -> String {
    format!("{:016x}{:048x}", hash as u64, 0u64)
}

fn encode_mooncake_batch(events: Vec<Value>) -> Vec<u8> {
    let batch = Value::Array(vec![Value::F64(0.0), Value::Array(events), Value::Nil]);
    let mut buf = Vec::new();
    write_value(&mut buf, &batch).expect("encode msgpack");
    buf
}

fn mooncake_event(event_type: &str, tenant: &str, medium: &str, object_key: &str) -> Value {
    Value::Map(vec![
        (Value::from("type"), Value::from(event_type)),
        (Value::from("tenant_id"), Value::from(tenant)),
        (Value::from("medium"), Value::from(medium)),
        (Value::from("object_key"), Value::from(object_key)),
    ])
}

fn mooncake_clear_event(tenant: &str) -> Value {
    Value::Map(vec![
        (Value::from("type"), Value::from("AllBlocksCleared")),
        (Value::from("tenant_id"), Value::from(tenant)),
    ])
}

fn zmq_multipart(seq: u64, payload: Vec<u8>) -> Message {
    Message::multipart([
        Bytes::new(),
        Bytes::copy_from_slice(&seq.to_be_bytes()),
        Bytes::from(payload),
    ])
}

async fn bind_zmq_pub() -> (Socket, String) {
    let pub_sock = Socket::new(SocketType::Pub, Options::default());
    let endpoint = pub_sock.bind("tcp://127.0.0.1:0").await.unwrap();
    (pub_sock, endpoint.to_string())
}

async fn wait_prefix_blocks(
    prefix_index: &GrpcPrefixIndex,
    hashes: &[i64],
    expected_worker: Option<(&str, u32)>,
) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        match prefix_index.match_prefix(hashes.to_vec()).await {
            Ok(PrefixOutcome::Empty) if expected_worker.is_none() => return,
            Ok(PrefixOutcome::Matched { matches, .. }) => {
                if let Some((addr, blocks)) = expected_worker {
                    if matches
                        .iter()
                        .any(|m| m.address == addr && m.matched_prefix_blocks == blocks)
                    {
                        return;
                    }
                }
            }
            _ => {}
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for prefix match {expected_worker:?} on {hashes:?}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn kvcm_auto_register_report_placement_revoke_and_prefix_query() {
    let (kvcm, kvcm_endpoint, kvcm_handle) = start_fake_kvcm().await;
    let mut cfg = KvcmBackendConfig::new(kvcm_endpoint, "inst-e2e");
    cfg.storage_type = StorageType::StEventReportL1p5;
    cfg.report_tiers = vec![TierType::TierHbm];
    cfg.heartbeat_interval = None;
    cfg.auto_register = Some(KvcmAutoRegister {
        instance_group: "group-a".to_string(),
        block_size: 64,
        model_name: "test-model".to_string(),
        dtype: "BF16".to_string(),
    });
    let (indexer_endpoint, mut client, indexer_handle) = start_kvcm_indexer(cfg).await;

    // Worker 1 reports blocks 10, 20, 30 via standard ActionReport.
    client
        .apply_external_kv_batch(apply_request(
            "w1",
            "http://10.0.0.1:8000",
            1,
            vec![action(
                ExternalKvActionType::ActionReport,
                hbm(),
                &[10, 20, 30],
            )],
        ))
        .await
        .expect("w1 report");

    // Worker 2 reports blocks 10, 20 via ActionReportPlacement (placement-only).
    client
        .apply_external_kv_batch(apply_request(
            "w2",
            "http://10.0.0.2:8000",
            1,
            vec![action(
                ExternalKvActionType::ActionReportPlacement,
                hbm(),
                &[10, 20],
            )],
        ))
        .await
        .expect("w2 placement report");

    // Auto-registration must fire exactly once with matching metadata.
    let regs = kvcm.registrations();
    assert_eq!(regs.len(), 1);
    assert_eq!(regs[0].instance_group, "group-a");
    assert_eq!(regs[0].instance_id, "inst-e2e");
    assert_eq!(regs[0].block_size, 64);

    // Query prefix through GrpcPrefixIndex (the router's exact client).
    let prefix_index = GrpcPrefixIndex::new(PrefixIndexConfig {
        endpoint: indexer_endpoint,
        query_deadline: Duration::from_secs(2),
        max_inflight: 4,
    })
    .expect("prefix index client");
    let Ok(PrefixOutcome::Matched {
        matches,
        best_prefix_blocks,
    }) = prefix_index.match_prefix(vec![10, 20, 30, 40]).await
    else {
        panic!("expected matched prefix outcome");
    };
    assert_eq!(best_prefix_blocks, 3);
    assert_eq!(matches.len(), 2);
    assert_eq!(matches[0].address, "http://10.0.0.1:8000");
    assert_eq!(matches[0].matched_prefix_blocks, 3);
    assert_eq!(matches[1].address, "http://10.0.0.2:8000");
    assert_eq!(matches[1].matched_prefix_blocks, 2);

    // Revoking block 20 on w1 shrinks its strict prefix from 3 to 1.
    client
        .apply_external_kv_batch(apply_request(
            "w1",
            "http://10.0.0.1:8000",
            2,
            vec![action(ExternalKvActionType::ActionRevoke, hbm(), &[20])],
        ))
        .await
        .expect("w1 revoke");
    wait_prefix_blocks(
        &prefix_index,
        &[10, 20, 30],
        Some(("http://10.0.0.1:8000", 1)),
    )
    .await;
    wait_prefix_blocks(
        &prefix_index,
        &[10, 20, 30],
        Some(("http://10.0.0.2:8000", 2)),
    )
    .await;

    // MatchExternalKv is explicitly unimplemented on the KVCM backend.
    let err = client
        .match_external_kv(MatchExternalKvRequest {
            hashes: vec![10],
            count_as_hit: false,
        })
        .await
        .expect_err("match_external_kv must be unimplemented");
    assert_eq!(err.code(), Code::Unimplemented);

    indexer_handle.abort();
    kvcm_handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn kvcm_clear_all_at_tier_emits_isolated_empty_snapshot_fence() {
    let (kvcm, kvcm_endpoint, kvcm_handle) = start_fake_kvcm().await;
    let mut cfg = KvcmBackendConfig::new(kvcm_endpoint, "inst-clear");
    cfg.report_tiers = vec![TierType::TierHbm];
    cfg.heartbeat_interval = None;
    let (indexer_endpoint, mut client, indexer_handle) = start_kvcm_indexer(cfg).await;

    client
        .apply_external_kv_batch(apply_request(
            "w1",
            "http://10.0.0.1:8000",
            1,
            vec![
                action(ExternalKvActionType::ActionReport, hbm(), &[1, 2]),
                action(ExternalKvActionType::ActionClearAllAtTier, hbm(), &[]),
                action(ExternalKvActionType::ActionReport, hbm(), &[3]),
            ],
        ))
        .await
        .expect("batch with clear fence");

    let reports = kvcm.report_requests();
    assert_eq!(
        reports.len(),
        3,
        "delta + isolated snapshot + post-clear delta"
    );
    assert_eq!(
        reports[0].events[0].event_type,
        ReportEventType::EventNodeRegister as i32
    );
    assert_eq!(reports[1].events.len(), 1);
    assert_eq!(
        reports[1].events[0].event_type,
        ReportEventType::EventBlockSnapshot as i32
    );
    assert_eq!(reports[2].events.len(), 1);
    assert_eq!(
        reports[2].events[0].event_type,
        ReportEventType::EventBlockAdd as i32
    );

    let prefix_index = GrpcPrefixIndex::new(PrefixIndexConfig {
        endpoint: indexer_endpoint,
        query_deadline: Duration::from_secs(2),
        max_inflight: 4,
    })
    .unwrap();
    wait_prefix_blocks(&prefix_index, &[1, 2], None).await;
    wait_prefix_blocks(&prefix_index, &[3], Some(("http://10.0.0.1:8000", 1))).await;

    indexer_handle.abort();
    kvcm_handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn kvcm_fail_closed_swa_worker_and_transient_recovery() {
    let (kvcm, kvcm_endpoint, kvcm_handle) = start_fake_kvcm().await;
    let mut cfg = KvcmBackendConfig::new(kvcm_endpoint, "inst-recovery");
    cfg.report_tiers = vec![TierType::TierHbm];
    cfg.heartbeat_interval = None;
    let (indexer_endpoint, mut client, indexer_handle) = start_kvcm_indexer(cfg).await;

    // 1. SWA-declaring worker must fail closed: no ReportEvent sent and excluded from queries.
    let swa_req = ApplyExternalKvBatchRequest {
        worker_id: "w-swa".to_string(),
        worker_address: "http://10.0.0.9:8000".to_string(),
        seq: 1,
        actions: vec![ExternalKvAction {
            r#type: ExternalKvActionType::ActionReport as i32,
            tier: hbm(),
            hashes: vec![77],
            component_masks: vec![COMPONENT_FULL | COMPONENT_SWA],
            block_sizes: vec![64],
            parent_block_hash: None,
        }],
        cache_spec: Some(WorkerCacheSpec {
            version: 1,
            components: COMPONENT_FULL | COMPONENT_SWA,
            full_tier_mask: 1 << hbm(),
            swa_tier_mask: 1 << hbm(),
            mamba_tier_mask: 0,
            swa_window_tokens: 4096,
        }),
    };
    client
        .apply_external_kv_batch(swa_req)
        .await
        .expect("ineligible batch is accepted and ignored");
    assert!(kvcm.report_requests().is_empty());

    // 2. NODE_NOT_REGISTERED resets registration so the next report re-sends NODE_REGISTER.
    client
        .apply_external_kv_batch(apply_request(
            "w1",
            "http://10.0.0.1:8000",
            1,
            vec![action(ExternalKvActionType::ActionReport, hbm(), &[100])],
        ))
        .await
        .expect("initial register + report");

    kvcm.queue_report_error(ErrorCode::NodeNotRegistered);
    let err = client
        .apply_external_kv_batch(apply_request(
            "w1",
            "http://10.0.0.1:8000",
            2,
            vec![action(ExternalKvActionType::ActionReport, hbm(), &[101])],
        ))
        .await
        .expect_err("NODE_NOT_REGISTERED surfaces as unavailable");
    assert_eq!(err.code(), Code::Unavailable);

    client
        .apply_external_kv_batch(apply_request(
            "w1",
            "http://10.0.0.1:8000",
            3,
            vec![action(ExternalKvActionType::ActionReport, hbm(), &[101])],
        ))
        .await
        .expect("re-registered report succeeds");
    let reports = kvcm.report_requests();
    let last = reports.last().expect("at least 3 reports");
    assert_eq!(
        last.events[0].event_type,
        ReportEventType::EventNodeRegister as i32
    );

    // 3. SNAPSHOT_IN_PROGRESS on ClearAllAtTier retries and succeeds on next attempt.
    kvcm.queue_report_error(ErrorCode::SnapshotInProgress);
    client
        .apply_external_kv_batch(apply_request(
            "w1",
            "http://10.0.0.1:8000",
            4,
            vec![action(
                ExternalKvActionType::ActionClearAllAtTier,
                hbm(),
                &[],
            )],
        ))
        .await
        .expect("flush retries after SNAPSHOT_IN_PROGRESS");

    let prefix_index = GrpcPrefixIndex::new(PrefixIndexConfig {
        endpoint: indexer_endpoint,
        query_deadline: Duration::from_secs(2),
        max_inflight: 4,
    })
    .unwrap();
    wait_prefix_blocks(&prefix_index, &[100, 101], None).await;

    indexer_handle.abort();
    kvcm_handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mooncake_zmq_bridge_to_kvcm_indexer_end_to_end_hybrid_mamba() {
    let (kvcm, kvcm_endpoint, kvcm_handle) = start_fake_kvcm().await;
    let mut kvcm_cfg = KvcmBackendConfig::new(kvcm_endpoint, "inst-mooncake");
    kvcm_cfg.storage_type = StorageType::StEventReportL2;
    kvcm_cfg.report_tiers = vec![TierType::TierDram];
    kvcm_cfg.hybrid_mamba = true;
    kvcm_cfg.heartbeat_interval = None;
    let (indexer_endpoint, _client, indexer_handle) = start_kvcm_indexer(kvcm_cfg).await;

    let (pub_sock, zmq_endpoint) = bind_zmq_pub().await;
    let worker_address = "http://10.0.0.5:8000";
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let bridge_cfg = BridgeConfig {
        worker_id: "mooncake-node-0".to_string(),
        worker_address: worker_address.to_string(),
        event_endpoint: zmq_endpoint.clone(),
        event_topic: String::new(),
        indexer_endpoint: indexer_endpoint.clone(),
        clear_tiers: vec![dram()],
        cache_spec: Some(WorkerCacheSpec {
            version: 1,
            components: COMPONENT_FULL | COMPONENT_MAMBA,
            full_tier_mask: 1 << dram(),
            swa_tier_mask: 0,
            mamba_tier_mask: 1 << dram(),
            swa_window_tokens: 0,
        }),
        mooncake: Some(MooncakeEventConfig {
            namespace: "ns/".to_string(),
            tenant: "default".to_string(),
            block_size: 256,
            full_suffixes: vec!["_k".to_string(), "_v".to_string()],
            mamba_suffixes: vec!["_m".to_string()],
        }),
    };
    let bridge_handle = tokio::spawn(async move {
        let _ = run_bridge_until(bridge_cfg, async move {
            let _ = shutdown_rx.await;
        })
        .await;
    });

    // Wait for ZMQ SUB slow-joiner handshake by sending AllBlocksCleared probes
    // until KVCM records the bridge's first ReportEvent.
    let mut seq = 0u64;
    let handshake_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while kvcm.report_requests().is_empty() {
        assert!(
            tokio::time::Instant::now() < handshake_deadline,
            "bridge never connected to ZMQ publisher"
        );
        seq += 1;
        let payload = encode_mooncake_batch(vec![mooncake_clear_event("default")]);
        pub_sock.send(zmq_multipart(seq, payload)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let prefix_index = GrpcPrefixIndex::new(PrefixIndexConfig {
        endpoint: indexer_endpoint,
        query_deadline: Duration::from_secs(2),
        max_inflight: 4,
    })
    .unwrap();

    let h1: i64 = 0x1122_3344_5566_7788u64 as i64;
    let h2: i64 = 0x8877_6655_4433_2211u64 as i64;
    let k1 = format!("ns/{}", mooncake_hash_hex(h1));
    let k2 = format!("ns/{}", mooncake_hash_hex(h2));

    // 1. Unrelated tenant, non-cpu medium, wrong namespace, and partial `_k` only must not match.
    seq += 1;
    let noise_and_partial = encode_mooncake_batch(vec![
        mooncake_event("BlockStored", "other-tenant", "cpu", &format!("{k1}_k")),
        mooncake_event("BlockStored", "default", "ssd", &format!("{k1}_k")),
        mooncake_event(
            "BlockStored",
            "default",
            "cpu",
            &format!("wrong/{}_k", mooncake_hash_hex(h1)),
        ),
        mooncake_event("BlockStored", "default", "cpu", &format!("{k1}_k")),
    ]);
    pub_sock
        .send(zmq_multipart(seq, noise_and_partial))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;
    wait_prefix_blocks(&prefix_index, &[h1, h2], None).await;

    // 2. Complete full + mamba suffixes for h1 and h2 -> both blocks match (prefix = 2).
    seq += 1;
    let ready_both = encode_mooncake_batch(vec![
        mooncake_event("BlockStored", "default", "cpu", &format!("{k1}_v")),
        mooncake_event("BlockStored", "default", "cpu", &format!("{k1}_m")),
        mooncake_event("BlockStored", "default", "cpu", &format!("{k2}_k")),
        mooncake_event("BlockStored", "default", "cpu", &format!("{k2}_v")),
        mooncake_event("BlockStored", "default", "cpu", &format!("{k2}_m")),
    ]);
    pub_sock.send(zmq_multipart(seq, ready_both)).await.unwrap();
    wait_prefix_blocks(&prefix_index, &[h1, h2], Some((worker_address, 2))).await;

    // 3. Removing `_m` on h2 downgrades h2 to FULL-only (withdraws mamba spec in KVCM),
    //    so hybrid_mamba prefix query shrinks from 2 to 1.
    seq += 1;
    let drop_mamba_h2 = encode_mooncake_batch(vec![mooncake_event(
        "BlockRemoved",
        "default",
        "cpu",
        &format!("{k2}_m"),
    )]);
    pub_sock
        .send(zmq_multipart(seq, drop_mamba_h2))
        .await
        .unwrap();
    wait_prefix_blocks(&prefix_index, &[h1, h2], Some((worker_address, 1))).await;

    // 4. AllBlocksCleared fences all placements in KVCM -> prefix drops to 0.
    seq += 1;
    let clear_all = encode_mooncake_batch(vec![mooncake_clear_event("default")]);
    pub_sock.send(zmq_multipart(seq, clear_all)).await.unwrap();
    wait_prefix_blocks(&prefix_index, &[h1, h2], None).await;

    // 5. A restarted publisher has a new state, also when its first batch
    //    continues the sequence -> h1 is gone.
    let stored = |key: &str| {
        encode_mooncake_batch(
            ["_k", "_v", "_m"]
                .map(|suffix| {
                    mooncake_event("BlockStored", "default", "cpu", &format!("{key}{suffix}"))
                })
                .to_vec(),
        )
    };
    seq += 1;
    pub_sock
        .send(zmq_multipart(seq, stored(&k1)))
        .await
        .unwrap();
    wait_prefix_blocks(&prefix_index, &[h1], Some((worker_address, 1))).await;
    pub_sock.unbind(&zmq_endpoint).await.unwrap(); // `close` does not wait for the port
    pub_sock.close().await.unwrap();

    let pub_sock = Socket::new(SocketType::Pub, Options::default());
    pub_sock.bind(&zmq_endpoint).await.unwrap();
    pub_sock
        .wait_subscribed(1, Duration::from_secs(5))
        .await
        .unwrap();
    seq += 1;
    pub_sock
        .send(zmq_multipart(seq, stored(&k2)))
        .await
        .unwrap();
    wait_prefix_blocks(&prefix_index, &[h2], Some((worker_address, 1))).await;
    wait_prefix_blocks(&prefix_index, &[h1], None).await;

    let _ = shutdown_tx.send(());
    let _ = bridge_handle.await;
    indexer_handle.abort();
    kvcm_handle.abort();
}
