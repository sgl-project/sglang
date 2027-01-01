// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Full HTTP routing path backed by real Indexer gRPC servers (in-memory,
//! Global KVCM backend, and Mooncake object-event ZMQ bridge).

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use bytes::Bytes;
use rmp::encode as mp;
use serde_json::json;
use sgl_kv_indexer::bridge::{run_bridge_until, BridgeConfig, MooncakeEventConfig};
use sgl_kv_indexer::kvcm_pb::event_item::EventParams;
use sgl_kv_indexer::kvcm_pb::meta_service_server::{MetaService, MetaServiceServer};
use sgl_kv_indexer::kvcm_pb::{
    CommonResponseHeader, ErrorCode, GetHostCacheStateRequest, GetHostCacheStateResponse,
    HostCacheMatch, RegisterInstanceRequest, RegisterInstanceResponse, ReportEventRequest,
    ReportEventResponse, Status as KvcmStatus, StorageType,
};
use sgl_kv_indexer::pb::kv_indexer_client::KvIndexerClient;
use sgl_kv_indexer::pb::{
    ApplyExternalKvBatchRequest, ExternalKvAction, ExternalKvActionType, TierType, WorkerCacheSpec,
};
use sgl_kv_indexer::{
    server_builder, GrpcPrefixIndex, InMemoryKvIndexerBackend, KvIndexerService, KvcmBackendConfig,
    KvcmIndexerBackend, PrefixIndex, PrefixIndexConfig, PrefixOutcome, COMPONENT_FULL,
};
use sgl_router::config::{AffinityConfig, CachePrefixProvider, PolicyKind};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::state::kv_events::{compute_block_hashes, BlockSizeOracle, HashTree};
use sgl_router::tokenizer::prompt::request_tokens_for;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;
use tonic::{Request as TonicRequest, Response as TonicResponse, Status};
use tower::ServiceExt;
use zeromq::{Endpoint, PubSocket, Socket, SocketSend, ZmqMessage};

use crate::common::cache_aware_fixture::{config, MODEL};
use crate::common::mock_worker::MockWorker;

#[derive(Default)]
struct FakeKvcmState {
    seen_hosts: BTreeSet<String>,
    placements: HashMap<(String, String, i64), BTreeSet<String>>,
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

    fn has_seen_host(&self, host: &str) -> bool {
        self.state.lock().unwrap().seen_hosts.contains(host)
    }
}

#[tonic::async_trait]
impl MetaService for FakeKvcmMetaService {
    async fn register_instance(
        &self,
        _request: TonicRequest<RegisterInstanceRequest>,
    ) -> Result<TonicResponse<RegisterInstanceResponse>, Status> {
        Ok(TonicResponse::new(RegisterInstanceResponse {
            header: Self::ok_header(),
            storage_configs: String::new(),
            extra_info: String::new(),
        }))
    }

    async fn report_event(
        &self,
        request: TonicRequest<ReportEventRequest>,
    ) -> Result<TonicResponse<ReportEventResponse>, Status> {
        let req = request.into_inner();
        let mut state = self.state.lock().unwrap();
        let host = req.host_ip_port;
        state.seen_hosts.insert(host.clone());
        for event in req.events {
            match event.event_params {
                Some(EventParams::BlockAdd(add)) => {
                    let key: i64 = add.block_key.parse().expect("numeric block key");
                    let entry = state
                        .placements
                        .entry((host.clone(), add.medium, key))
                        .or_default();
                    for spec in add.specs {
                        entry.insert(spec.name);
                    }
                }
                Some(EventParams::BlockDelete(del)) => {
                    let key: i64 = del.block_key.parse().expect("numeric block key");
                    let k = (host.clone(), del.medium, key);
                    if let Some(specs) = state.placements.get_mut(&k) {
                        for name in del.spec_names {
                            specs.remove(&name);
                        }
                        if specs.is_empty() {
                            state.placements.remove(&k);
                        }
                    }
                }
                Some(EventParams::BlockSnapshot(snapshot)) => {
                    state.placements.retain(|(h, _, _), _| h != &host);
                    for block in snapshot.blocks {
                        let key: i64 = block.block_key.parse().expect("numeric block key");
                        let entry = state
                            .placements
                            .entry((host.clone(), block.medium, key))
                            .or_default();
                        for spec in block.specs {
                            entry.insert(spec.name);
                        }
                    }
                }
                Some(EventParams::HostDown(_)) => {
                    state.placements.retain(|(h, _, _), _| h != &host);
                }
                Some(EventParams::NodeRegister(_)) | Some(EventParams::Heartbeat(_)) | None => {}
            }
        }
        Ok(TonicResponse::new(ReportEventResponse {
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
        request: TonicRequest<GetHostCacheStateRequest>,
    ) -> Result<TonicResponse<GetHostCacheStateResponse>, Status> {
        let req = request.into_inner();
        let state = self.state.lock().unwrap();
        let mut all_hosts = BTreeSet::new();
        for (h, _, _) in state.placements.keys() {
            all_hosts.insert(h.clone());
        }
        let mut hosts = Vec::new();
        for host in all_hosts {
            let mut matched = 0usize;
            for (idx, key) in req.block_cache_keys.iter().copied().enumerate() {
                let present = state.placements.iter().any(|((h, medium, k), specs)| {
                    h == &host
                        && *k == key
                        && (req.medium.is_empty() || req.medium.iter().any(|m| m == medium))
                        && specs.contains("full")
                });
                if !present {
                    break;
                }
                matched = idx + 1;
            }
            if matched > 0 {
                hosts.push(HostCacheMatch {
                    host_ip_port: host,
                    local: matched as i64,
                    p2p_1_fetch: 0,
                    p2p_1_total_match: matched as i64,
                });
            }
        }
        Ok(TonicResponse::new(GetHostCacheStateResponse {
            header: Self::ok_header(),
            hosts,
        }))
    }
}

async fn start_fake_kvcm() -> (FakeKvcmMetaService, String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let service = FakeKvcmMetaService::default();
    let svc = MetaServiceServer::new(service.clone());
    let handle = tokio::spawn(async move {
        Server::builder()
            .add_service(svc)
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
            .unwrap();
    });
    (service, endpoint, handle)
}

fn build_indexer_app(
    indexer_endpoint: String,
    workers: &[&str],
) -> (
    axum::Router,
    Arc<GrpcPrefixIndex>,
    serde_json::Value,
    Vec<i64>,
) {
    let mut cfg = config();
    cfg.model.policy = PolicyKind::CacheAware;
    cfg.model
        .cache_aware
        .as_mut()
        .expect("fixture includes cache-aware configuration")
        .prefix_provider = CachePrefixProvider::Indexer;
    cfg.model.affinity = Some(AffinityConfig {
        cache_affinity_min_matched_tokens: Some(0),
        cache_candidate_min_workers: 1,
        cache_candidate_ratio: 1.0,
        cache_candidate_max_workers: 1,
        ..Default::default()
    });
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello there friend"}],
    });
    let tokens = request_tokens_for(&tokenizers, &ModelId(MODEL.into()), &body)
        .expect("test prompt tokenizes");
    let hashes = compute_block_hashes(&tokens.ids, 1);
    assert!(!hashes.is_empty());

    let registry = Arc::new(WorkerRegistry::default());
    for url in workers {
        registry
            .add_with_cb(
                WorkerSpec {
                    id: WorkerId((*url).to_string()),
                    url: (*url).to_string(),
                    mode: WorkerMode::Plain,
                    model_ids: vec![ModelId(MODEL.into())],
                    ..Default::default()
                },
                None,
                crate::common::chat_worker_profile(),
            )
            .unwrap();
    }
    let oracle = BlockSizeOracle::new();
    oracle.try_set(1).unwrap();
    let policies =
        Arc::new(build_registry(&cfg, Arc::new(HashTree::new()), Arc::clone(&oracle)).unwrap());
    let mut ctx = AppContext::new(
        cfg,
        tokenizers,
        Arc::new(Proxy::new(Duration::from_secs(5)).unwrap()),
        registry,
        policies,
    );
    let prefix_index = Arc::new(
        GrpcPrefixIndex::new(PrefixIndexConfig {
            endpoint: indexer_endpoint,
            query_deadline: Duration::from_secs(2),
            max_inflight: 4,
        })
        .unwrap(),
    );
    ctx.prefix_index = Some(Arc::clone(&prefix_index) as Arc<dyn PrefixIndex>);
    ctx.block_size_oracle = oracle;
    (build_router(Arc::new(ctx)), prefix_index, body, hashes)
}

async fn send_chat(app: &axum::Router, body: &serde_json::Value) -> StatusCode {
    app.clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap()
        .status()
}

fn encode_mooncake_event(event_type: &str, tenant: &str, medium: &str, key: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    mp::write_map_len(&mut buf, 4).unwrap();
    mp::write_str(&mut buf, "type").unwrap();
    mp::write_str(&mut buf, event_type).unwrap();
    mp::write_str(&mut buf, "tenant_id").unwrap();
    mp::write_str(&mut buf, tenant).unwrap();
    mp::write_str(&mut buf, "medium").unwrap();
    mp::write_str(&mut buf, medium).unwrap();
    mp::write_str(&mut buf, "object_key").unwrap();
    mp::write_str(&mut buf, key).unwrap();
    buf
}

fn encode_mooncake_clear(tenant: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    mp::write_map_len(&mut buf, 2).unwrap();
    mp::write_str(&mut buf, "type").unwrap();
    mp::write_str(&mut buf, "AllBlocksCleared").unwrap();
    mp::write_str(&mut buf, "tenant_id").unwrap();
    mp::write_str(&mut buf, tenant).unwrap();
    buf
}

fn encode_mooncake_batch(events: Vec<Vec<u8>>) -> Vec<u8> {
    let mut buf = Vec::new();
    mp::write_array_len(&mut buf, 3).unwrap();
    mp::write_f64(&mut buf, 0.0).unwrap();
    mp::write_array_len(&mut buf, events.len() as u32).unwrap();
    for ev in events {
        buf.extend_from_slice(&ev);
    }
    mp::write_nil(&mut buf).unwrap();
    buf
}

fn zmq_multipart(seq: u64, payload: Vec<u8>) -> ZmqMessage {
    let mut msg = ZmqMessage::from(Bytes::new());
    msg.push_back(Bytes::copy_from_slice(&seq.to_be_bytes()));
    msg.push_back(Bytes::from(payload));
    msg
}

async fn bind_zmq_pub() -> (PubSocket, String) {
    let mut pub_sock = PubSocket::new();
    let ep = pub_sock.bind("tcp://127.0.0.1:0").await.unwrap();
    let port = match ep {
        Endpoint::Tcp(_, port) => port,
        other => panic!("unexpected ZMQ endpoint: {other:?}"),
    };
    (pub_sock, format!("tcp://127.0.0.1:{port}"))
}

async fn wait_prefix_winner(
    prefix_index: &GrpcPrefixIndex,
    hashes: &[i64],
    expected_url: &str,
    expected_blocks: u32,
) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if let Ok(PrefixOutcome::Matched { matches, .. }) =
            prefix_index.match_prefix(hashes.to_vec()).await
        {
            if matches.first().is_some_and(|m| {
                m.address == expected_url && m.matched_prefix_blocks == expected_blocks
            }) {
                return;
            }
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for prefix winner {expected_url} ({expected_blocks} blocks)"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[tokio::test]
async fn external_kvcm_indexer_routes_to_the_cached_worker() {
    let worker_a = MockWorker::start(vec![]).await;
    let worker_b = MockWorker::start(vec![]).await;
    let (_kvcm, kvcm_endpoint, kvcm_server) = start_fake_kvcm().await;

    let mut kvcm_cfg = KvcmBackendConfig::new(kvcm_endpoint, "router-kvcm-e2e");
    kvcm_cfg.report_tiers = vec![TierType::TierHbm];
    kvcm_cfg.heartbeat_interval = None;
    let backend = KvcmIndexerBackend::new(kvcm_cfg).unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let indexer_endpoint = format!("http://{}", listener.local_addr().unwrap());
    let indexer_server = tokio::spawn(async move {
        server_builder()
            .add_service(KvIndexerService::new(backend).into_server())
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
            .unwrap();
    });

    let (app, prefix_index, body, hashes) =
        build_indexer_app(indexer_endpoint.clone(), &[&worker_a.url, &worker_b.url]);

    let mut indexer = KvIndexerClient::connect(indexer_endpoint).await.unwrap();
    indexer
        .apply_external_kv_batch(ApplyExternalKvBatchRequest {
            worker_id: "worker-a".into(),
            seq: 1,
            actions: vec![ExternalKvAction {
                r#type: ExternalKvActionType::ActionReport as i32,
                tier: TierType::TierHbm as i32,
                hashes: hashes.clone(),
                component_masks: Vec::new(),
                block_sizes: Vec::new(),
                parent_block_hash: None,
            }],
            worker_address: worker_a.url.clone(),
            cache_spec: None,
        })
        .await
        .unwrap();

    wait_prefix_winner(&prefix_index, &hashes, &worker_a.url, hashes.len() as u32).await;
    assert_eq!(send_chat(&app, &body).await, StatusCode::OK);
    assert!(worker_a.captured.lock().unwrap().last_body.is_some());
    assert!(worker_b.captured.lock().unwrap().last_body.is_none());

    // Fence worker-a via ClearAllAtTier and publish placement on worker-b -> router flips to worker-b.
    worker_a.captured.lock().unwrap().last_body = None;
    worker_b.captured.lock().unwrap().last_body = None;
    indexer
        .apply_external_kv_batch(ApplyExternalKvBatchRequest {
            worker_id: "worker-a".into(),
            seq: 2,
            actions: vec![ExternalKvAction {
                r#type: ExternalKvActionType::ActionClearAllAtTier as i32,
                tier: TierType::TierHbm as i32,
                hashes: Vec::new(),
                component_masks: Vec::new(),
                block_sizes: Vec::new(),
                parent_block_hash: None,
            }],
            worker_address: worker_a.url.clone(),
            cache_spec: None,
        })
        .await
        .unwrap();
    indexer
        .apply_external_kv_batch(ApplyExternalKvBatchRequest {
            worker_id: "worker-b".into(),
            seq: 1,
            actions: vec![ExternalKvAction {
                r#type: ExternalKvActionType::ActionReportPlacement as i32,
                tier: TierType::TierHbm as i32,
                hashes: hashes.clone(),
                component_masks: Vec::new(),
                block_sizes: Vec::new(),
                parent_block_hash: None,
            }],
            worker_address: worker_b.url.clone(),
            cache_spec: None,
        })
        .await
        .unwrap();

    wait_prefix_winner(&prefix_index, &hashes, &worker_b.url, hashes.len() as u32).await;
    assert_eq!(send_chat(&app, &body).await, StatusCode::OK);
    assert!(worker_b.captured.lock().unwrap().last_body.is_some());
    assert!(worker_a.captured.lock().unwrap().last_body.is_none());

    indexer_server.abort();
    kvcm_server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn external_kvcm_indexer_mooncake_bridge_routes_to_the_cached_worker() {
    let worker_a = MockWorker::start(vec![]).await;
    let worker_b = MockWorker::start(vec![]).await;
    let (kvcm, kvcm_endpoint, kvcm_server) = start_fake_kvcm().await;

    let mut kvcm_cfg = KvcmBackendConfig::new(kvcm_endpoint, "router-mooncake-e2e");
    kvcm_cfg.storage_type = StorageType::StEventReportL2;
    kvcm_cfg.report_tiers = vec![TierType::TierDram];
    kvcm_cfg.heartbeat_interval = None;
    let backend = KvcmIndexerBackend::new(kvcm_cfg).unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let indexer_endpoint = format!("http://{}", listener.local_addr().unwrap());
    let indexer_server = tokio::spawn(async move {
        server_builder()
            .add_service(KvIndexerService::new(backend).into_server())
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
            .unwrap();
    });

    let (app, prefix_index, body, hashes) =
        build_indexer_app(indexer_endpoint.clone(), &[&worker_a.url, &worker_b.url]);

    let (mut pub_a, zmq_a) = bind_zmq_pub().await;
    let (mut pub_b, zmq_b) = bind_zmq_pub().await;
    let make_bridge_cfg =
        |worker_id: &str, worker_addr: &str, event_endpoint: String| BridgeConfig {
            worker_id: worker_id.to_string(),
            worker_address: worker_addr.to_string(),
            event_endpoint,
            event_topic: String::new(),
            indexer_endpoint: indexer_endpoint.clone(),
            clear_tiers: vec![TierType::TierDram as i32],
            cache_spec: Some(WorkerCacheSpec {
                version: 1,
                components: COMPONENT_FULL,
                full_tier_mask: 1 << (TierType::TierDram as i32),
                swa_tier_mask: 0,
                mamba_tier_mask: 0,
                swa_window_tokens: 0,
            }),
            mooncake: Some(MooncakeEventConfig {
                namespace: "mc/".to_string(),
                tenant: "default".to_string(),
                block_size: 1,
                full_suffixes: vec!["_k".to_string(), "_v".to_string()],
                mamba_suffixes: Vec::new(),
            }),
        };

    let (tx_a, rx_a) = oneshot::channel::<()>();
    let cfg_a = make_bridge_cfg("mc-worker-a", &worker_a.url, zmq_a);
    let bridge_a = tokio::spawn(async move {
        let _ = run_bridge_until(cfg_a, async move {
            let _ = rx_a.await;
        })
        .await;
    });

    let (tx_b, rx_b) = oneshot::channel::<()>();
    let cfg_b = make_bridge_cfg("mc-worker-b", &worker_b.url, zmq_b);
    let bridge_b = tokio::spawn(async move {
        let _ = run_bridge_until(cfg_b, async move {
            let _ = rx_b.await;
        })
        .await;
    });

    // Complete ZMQ PUB/SUB handshakes for both bridges before sending placement events.
    let mut seq_a = 0u64;
    let mut seq_b = 0u64;
    let handshake_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !(kvcm.has_seen_host("mc-worker-a") && kvcm.has_seen_host("mc-worker-b")) {
        assert!(
            tokio::time::Instant::now() < handshake_deadline,
            "Mooncake bridges did not connect to ZMQ publishers"
        );
        seq_a += 1;
        pub_a
            .send(zmq_multipart(
                seq_a,
                encode_mooncake_batch(vec![encode_mooncake_clear("default")]),
            ))
            .await
            .unwrap();
        seq_b += 1;
        pub_b
            .send(zmq_multipart(
                seq_b,
                encode_mooncake_batch(vec![encode_mooncake_clear("default")]),
            ))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // Publish all prompt blocks' `_k` and `_v` Mooncake objects on worker-a.
    let store_events = |block_hashes: &[i64]| -> Vec<Vec<u8>> {
        let mut events = Vec::with_capacity(block_hashes.len() * 2);
        for &h in block_hashes {
            let hex = format!("{:016x}{:048x}", h as u64, 0u64);
            events.push(encode_mooncake_event(
                "BlockStored",
                "default",
                "cpu",
                &format!("mc/{hex}_k"),
            ));
            events.push(encode_mooncake_event(
                "BlockStored",
                "default",
                "cpu",
                &format!("mc/{hex}_v"),
            ));
        }
        events
    };

    seq_a += 1;
    pub_a
        .send(zmq_multipart(
            seq_a,
            encode_mooncake_batch(store_events(&hashes)),
        ))
        .await
        .unwrap();
    wait_prefix_winner(&prefix_index, &hashes, &worker_a.url, hashes.len() as u32).await;

    assert_eq!(send_chat(&app, &body).await, StatusCode::OK);
    assert!(worker_a.captured.lock().unwrap().last_body.is_some());
    assert!(worker_b.captured.lock().unwrap().last_body.is_none());

    // Evict block 0's `_k` suffix on worker-a and publish full prompt on worker-b -> router shifts to worker-b.
    worker_a.captured.lock().unwrap().last_body = None;
    worker_b.captured.lock().unwrap().last_body = None;
    let first_hex = format!("{:016x}{:048x}", hashes[0] as u64, 0u64);
    seq_a += 1;
    pub_a
        .send(zmq_multipart(
            seq_a,
            encode_mooncake_batch(vec![encode_mooncake_event(
                "BlockRemoved",
                "default",
                "cpu",
                &format!("mc/{first_hex}_k"),
            )]),
        ))
        .await
        .unwrap();
    seq_b += 1;
    pub_b
        .send(zmq_multipart(
            seq_b,
            encode_mooncake_batch(store_events(&hashes)),
        ))
        .await
        .unwrap();
    wait_prefix_winner(&prefix_index, &hashes, &worker_b.url, hashes.len() as u32).await;

    assert_eq!(send_chat(&app, &body).await, StatusCode::OK);
    assert!(worker_b.captured.lock().unwrap().last_body.is_some());
    assert!(worker_a.captured.lock().unwrap().last_body.is_none());

    let _ = tx_a.send(());
    let _ = tx_b.send(());
    let _ = bridge_a.await;
    let _ = bridge_b.await;
    indexer_server.abort();
    kvcm_server.abort();
}

#[tokio::test]
async fn external_indexer_routes_to_the_cached_worker() {
    let cached = MockWorker::start(vec![]).await;
    let uncached = MockWorker::start(vec![]).await;
    let mut cfg = config();
    cfg.model.policy = PolicyKind::CacheAware;
    cfg.model
        .cache_aware
        .as_mut()
        .expect("fixture includes cache-aware configuration")
        .prefix_provider = CachePrefixProvider::Indexer;
    cfg.model.affinity = Some(AffinityConfig {
        cache_affinity_min_matched_tokens: Some(0),
        cache_candidate_min_workers: 1,
        cache_candidate_ratio: 1.0,
        cache_candidate_max_workers: 1,
        ..Default::default()
    });
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello there friend"}],
    });
    let tokens = request_tokens_for(&tokenizers, &ModelId(MODEL.into()), &body)
        .expect("test prompt tokenizes");
    let hashes = compute_block_hashes(&tokens.ids, 1);
    assert!(!hashes.is_empty());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        server_builder()
            .add_service(KvIndexerService::new(InMemoryKvIndexerBackend::new()).into_server())
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
            .unwrap();
    });

    let mut indexer = KvIndexerClient::connect(endpoint.clone()).await.unwrap();
    indexer
        .apply_external_kv_batch(ApplyExternalKvBatchRequest {
            worker_id: "cached-worker".into(),
            seq: 1,
            actions: vec![ExternalKvAction {
                r#type: ExternalKvActionType::ActionReport as i32,
                tier: TierType::TierHbm as i32,
                hashes: hashes.clone(),
                component_masks: Vec::new(),
                block_sizes: Vec::new(),
                parent_block_hash: None,
            }],
            worker_address: cached.url.clone(),
            cache_spec: None,
        })
        .await
        .unwrap();

    let registry = Arc::new(WorkerRegistry::default());
    for url in [&cached.url, &uncached.url] {
        registry
            .add_with_cb(
                WorkerSpec {
                    id: WorkerId(url.clone()),
                    url: url.clone(),
                    mode: WorkerMode::Plain,
                    model_ids: vec![ModelId(MODEL.into())],
                    ..Default::default()
                },
                None,
                crate::common::chat_worker_profile(),
            )
            .unwrap();
    }
    let oracle = BlockSizeOracle::new();
    oracle.try_set(1).unwrap();
    let policies =
        Arc::new(build_registry(&cfg, Arc::new(HashTree::new()), Arc::clone(&oracle)).unwrap());
    let mut ctx = AppContext::new(
        cfg,
        tokenizers,
        Arc::new(Proxy::new(Duration::from_secs(5)).unwrap()),
        registry,
        policies,
    );
    ctx.prefix_index = Some(Arc::new(
        GrpcPrefixIndex::new(PrefixIndexConfig {
            endpoint,
            query_deadline: Duration::from_secs(1),
            max_inflight: 4,
        })
        .unwrap(),
    ));
    ctx.block_size_oracle = oracle;

    let app = build_router(Arc::new(ctx));
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert!(cached.captured.lock().unwrap().last_body.is_some());
    assert!(uncached.captured.lock().unwrap().last_body.is_none());

    server.abort();
}
