// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::common::cache_aware_fixture::{config, MODEL};
use axum::{
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use reqwest::{Client, RequestBuilder};
use ring::hmac;
use serde_json::{json, Value};
use sgl_router::{
    policies::factory::build_registry,
    proxy::Proxy,
    server::{app::build_router, app_context::AppContext},
    state::kv_events::KvEventIndex,
    tokenizer::TokenizerRegistry,
    workers::WorkerRegistry,
};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Barrier;
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout, Instant};
use zeromq::{DealerSocket, Socket, SocketOptions, SocketRecv, SocketSend, ZmqMessage};

const WAIT: Duration = Duration::from_secs(3);
const CONTROL: &str = "/v1/kv/control";
const CAPS: &str = "/v1/kv/capabilities";
const AUTH: &str = "x-kv-control-authorization";
const READ: &str = "sglang.prefetch";
const PIN: &str = "sglang.pin";

struct Server(String, JoinHandle<()>);

impl Drop for Server {
    fn drop(&mut self) {
        self.1.abort();
    }
}

async fn serve(app: Router) -> Server {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Server(url, task)
}

async fn worker() -> Server {
    let generate = post(|headers: HeaderMap, Json(body): Json<Value>| async move {
        assert!(!headers.contains_key(AUTH));
        assert!(body.get("kv_context").is_none());
        Json(body)
    });
    serve(Router::new().route("/generate", generate)).await
}

struct Receiver {
    task: JoinHandle<()>,
    actions: Arc<Mutex<Vec<Value>>>,
}

impl Drop for Receiver {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn signed(identity: &[u8], body: Value) -> ZmqMessage {
    let payload = serde_json::to_vec(&body).unwrap();
    let key = hmac::Key::new(hmac::HMAC_SHA256, b"test-key");
    let tag = hmac::sign(&key, &[identity, &payload].concat());
    let mut message = ZmqMessage::from(tag.as_ref().to_vec());
    message.push_back(payload.into());
    message
}

struct Fixture {
    endpoint: String,
    server: Server,
    client: Client,
}

impl Fixture {
    async fn new(workers: &[&Server], max_ops: usize) -> Self {
        let mut cfg = config();
        let endpoint = format!(
            "tcp://{}",
            std::net::TcpListener::bind("127.0.0.1:0")
                .unwrap()
                .local_addr()
                .unwrap()
        );
        cfg.server.orchestration = Some(
            serde_json::from_value(json!({
                "caller_id": "router",
                "hint_endpoint": endpoint,
                "hint_secret": "test-key",
                "control_bearer": "secret",
                "queue_capacity": 16,
                "max_operations": max_ops,
                "max_workers": 4,
                "max_engine_bytes": 65536,
                "rpc_timeout_ms": 10000,
                "poll_ms": 10,
                "operation_ttl_ms": 4000,
                "limits": {
                    "max_sessions": 4,
                    "max_branches": 4,
                    "max_requests": 16,
                    "max_token_material_bytes": 8192,
                    "max_claims": 16,
                    "max_intents": 16,
                    "max_identifier_bytes": 128,
                    "max_components": 2,
                },
            }))
            .unwrap(),
        );
        let registry = Arc::new(WorkerRegistry::default());
        for worker in workers {
            let spec = json!({
                "id": worker.0,
                "url": worker.0,
                "mode": "plain",
                "model_ids": [MODEL],
            });
            registry.add(serde_json::from_value(spec).unwrap()).unwrap();
        }
        let index = KvEventIndex::new();
        let policies = build_registry(&cfg, index.tree(), index.block_size_oracle()).unwrap();
        let tokens = TokenizerRegistry::load_from_config(&cfg).unwrap().into();
        let proxy = Proxy::new(WAIT).unwrap().into();
        let ctx = AppContext::new(cfg, tokens, proxy, registry, policies.into())
            .with_orchestration()
            .await
            .unwrap();
        let server = serve(build_router(Arc::new(ctx))).await;
        let client = Client::builder().timeout(WAIT).build().unwrap();
        let fixture = Self {
            server,
            client,
            endpoint,
        };
        fixture.api(event("task_started", 0)).await;
        fixture
    }

    async fn receiver(
        &self,
        worker: &Server,
        backend: &'static str,
        gate: Option<Arc<Barrier>>,
    ) -> Receiver {
        let mut options = SocketOptions::default();
        let identity = backend.as_bytes();
        options.peer_identity(identity.try_into().unwrap());
        let mut socket = DealerSocket::with_options(options);
        socket.connect(&self.endpoint).await.unwrap();
        let registration = json!({
            "kind": "register",
            "workers": [worker.0],
            "backend": backend,
            "actions": [
                "prefetch", "pin", "attach", "session_pin", "session_prefetch",
                "unpin", "close"
            ],
            "domain": {
                "pool": "local",
                "tenant": "default",
                "namespace": "weights",
                "layout_id": "full",
                "page_size": 1,
                "windows": {"kv": 0}
            }
        });
        socket.send(signed(identity, registration)).await.unwrap();
        let actions = Arc::new(Mutex::new(Vec::new()));
        let log = actions.clone();
        let task = tokio::spawn(async move {
            let mut gate = gate;
            while let Ok(message) = socket.recv().await {
                let frames = message.into_vec();
                let body: Value = serde_json::from_slice(&frames[1]).unwrap();
                let key = hmac::Key::new(hmac::HMAC_SHA256, b"test-key");
                hmac::verify(&key, &[identity, &frames[1]].concat(), &frames[0]).unwrap();
                log.lock().unwrap().push(body.clone());
                let update = if let Some(gate) = gate.take() {
                    gate.wait().await;
                    gate.wait().await;
                    json!({"status": "deferred", "code": "queue_pressure"})
                } else {
                    json!({"status": "completed"})
                };
                let reply = json!({"kind": "reply", "id": body["id"], "update": update});
                socket.send(signed(identity, reply.clone())).await.unwrap();
                socket.send(signed(identity, reply)).await.unwrap();
            }
        });
        let deadline = Instant::now() + WAIT;
        loop {
            let caps = self.api(json!({"kind": "capabilities"})).await;
            if caps["owners"]
                .as_array()
                .unwrap()
                .iter()
                .any(|owner| owner["backend"] == backend)
            {
                break;
            }
            assert!(Instant::now() < deadline, "missing registration: {caps}");
            sleep(Duration::from_millis(10)).await;
        }
        Receiver { task, actions }
    }

    fn post(&self, path: &str, body: Value) -> RequestBuilder {
        let url = format!("{}{path}", self.server.0);
        self.client.post(url).json(&body)
    }

    fn control(&self, mut body: Value) -> RequestBuilder {
        body["session_id"] = json!("s");
        body["incarnation"] = json!("i");
        self.post(CONTROL, body).bearer_auth("secret")
    }

    async fn api(&self, body: Value) -> Value {
        data(self.control(body)).await
    }

    async fn infer(&self, revision: u64, token: &str) -> reqwest::Response {
        let body = json!({
            "input_ids": [1, 2, 3, 4],
            "cache_salt": "raw",
            "kv_context": {
                "session_id": "s",
                "incarnation": "i",
                "branch_id": "main",
                "revision": revision,
                "branch_revision": revision,
                "request_id": "r",
                "request_incarnation": "i",
            },
        });
        let request = self.post("/generate", body).header(AUTH, token);
        request.send().await.unwrap().error_for_status().unwrap()
    }

    async fn completed(&self, id: &str) -> Value {
        let deadline = Instant::now() + WAIT;
        loop {
            let view = self.api(json!({"kind": "query", "message_id": id})).await;
            let op = &view["operations"][0];
            if op["result"]["update"]["status"] == "completed" {
                return op.clone();
            }
            assert!(Instant::now() < deadline, "{view}");
            sleep(Duration::from_millis(10)).await;
        }
    }
}

async fn data(response: RequestBuilder) -> Value {
    let reply: Value = response.send().await.unwrap().json().await.unwrap();
    assert_eq!(reply["success"], true, "{reply}");
    reply["data"].clone()
}

fn event(name: &str, rev: u64) -> Value {
    json!({
        "kind": "session_event",
        "event": name,
        "event_id": name,
        "revision": rev,
    })
}

fn pin(id: &str, condition: &str) -> Value {
    json!({
        "kind": "submit",
        "message_id": id,
        "action": PIN,
        "mode": "acquire",
        "claim_id": id,
        "revision": 1,
        condition: 10,
        "target": {"kind": "request", "request_id": "r", "request_incarnation": "i"},
    })
}

#[tokio::test]
async fn invalid_events_and_conflicting_replays_return_control_errors() {
    let fixture = Fixture::new(&[], 4).await;
    let invalid = fixture
        .post("/v1/kv/session/events", json!([]))
        .bearer_auth("secret");
    let conflict = fixture.control(event("task_started", 1));
    for (request, code) in [(invalid, "invalid_payload"), (conflict, "conflict")] {
        let response = request.send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["success"], false);
        assert_eq!(body["error"]["code"], code);
    }
}

#[tokio::test]
async fn passive_association_and_mooncake_preference() {
    let engine = worker().await;
    let fixture = Fixture::new(&[&engine], 16).await;
    let linker = fixture.receiver(&engine, "linker", None).await;
    let store = fixture.receiver(&engine, "mooncake", None).await;
    let response = fixture.infer(1, "Bearer wrong").await;
    assert!(!response.headers().contains_key("x-sgl-worker-url"));
    let forwarded: Value = response.json().await.unwrap();
    assert_eq!(forwarded["input_ids"], json!([1, 2, 3, 4]));
    let mut prepare = event("prepare", 2);
    prepare["worker_url"] = json!(engine.0);
    fixture.api(prepare.clone()).await;
    let op = fixture.completed("prepare").await;
    assert_eq!(fixture.api(prepare).await["operations"][0], op);
    let actions = store.actions.lock().unwrap().clone();
    assert_eq!(actions.len(), 1);
    assert!(linker.actions.lock().unwrap().is_empty());
    assert_eq!(actions[0]["action"], "prefetch");
    assert_eq!(actions[0]["pages"].as_array().unwrap().len(), 4);
    assert_eq!(
        actions[0]["pages"][0],
        "7c340aa99d3972471a03c433efe0daefd946c970be67e75c09326a62ab011fa0"
    );
    assert_eq!(forwarded["session_id"], "s");
    fixture.api(event("resume", 3)).await;
    assert_eq!(fixture.completed("resume").await["action"], READ);
    let mut rejected = pin("unsupported", "priority");
    rejected["worker_url"] = json!(engine.0);
    let gap = fixture.api(rejected).await;
    assert_eq!(gap["operations"], json!([]));
    assert_eq!(gap["admission_gaps"].as_array().unwrap().len(), 1);
    let wrong_path = json!({
        "kind": "submit",
        "message_id": "wrong-path",
        "worker_url": engine.0,
        "action": READ,
        "source": {"tier": "storage"},
        "destination": {"tier": "host"},
    });
    assert_eq!(fixture.api(wrong_path).await["operations"], json!([]));
    fixture.api(pin("ttl_seconds", "ttl_seconds")).await;
    let pinned = fixture.completed("ttl_seconds").await;
    assert_eq!(pinned["worker_url"], engine.0);
    assert_eq!(pinned["claim"]["state"], "active");
    let release = json!({
        "kind": "submit",
        "action": PIN,
        "mode": "release",
        "claim_id": "ttl_seconds",
        "revision": 2,
        "message_id": "release",
        "target": {"kind": "request", "request_id": "r", "request_incarnation": "i"},
    });
    fixture.api(release).await;
    fixture.completed("release").await;
    let query = json!({"kind": "query", "message_id": "ttl_seconds"});
    assert_eq!(fixture.api(query).await["released"], true);
    let url = format!("{}{CAPS}", fixture.server.0);
    let caps = data(fixture.client.get(&url).bearer_auth("secret")).await;
    let owners = caps["owners"].as_array().unwrap();
    assert_eq!(owners.len(), 2);
    assert_eq!(
        store.actions.lock().unwrap().last().unwrap()["deadlines"]["kv"],
        json!([0, 0, 0, 0])
    );
    for req in [
        fixture.client.get(url),
        fixture
            .post(CONTROL, event("resume", 3))
            .bearer_auth("wrong"),
    ] {
        assert_eq!(req.send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
    }
}

#[tokio::test]
async fn inference_survives_pending_control_and_deferred_prefetch_releases_capacity() {
    let gate = Arc::new(Barrier::new(2));
    let engine = worker().await;
    let fixture = Fixture::new(&[&engine], 1).await;
    let receiver = fixture
        .receiver(&engine, "linker", Some(gate.clone()))
        .await;
    let response = fixture.infer(1, "Bearer secret").await;
    assert_eq!(response.headers()["x-sgl-worker-url"], engine.0);
    timeout(WAIT, gate.wait()).await.unwrap();
    let denied = fixture.control(event("prepare", 2)).send().await.unwrap();
    assert_eq!(denied.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        denied.json::<Value>().await.unwrap()["error"]["code"],
        "capacity"
    );
    fixture.infer(2, "Bearer wrong").await;
    timeout(WAIT, gate.wait()).await.unwrap();
    let prepare = event("resume", 3);
    let deadline = Instant::now() + WAIT;
    loop {
        let response = fixture.control(prepare.clone()).send().await.unwrap();
        if response.status() == StatusCode::OK {
            break;
        }
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(Instant::now() < deadline, "operation slot still occupied");
        sleep(Duration::from_millis(10)).await;
    }
    fixture.completed("resume").await;
    let actions = receiver.actions.lock().unwrap();
    assert_eq!(actions.len(), 2);
    assert_eq!(actions[0]["pages"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn unavailable_capabilities_leave_inference_available() {
    let offline = get(|| async { StatusCode::SERVICE_UNAVAILABLE });
    let generate = post(|| async { Json(json!({"text": "ok"})) });
    let app = Router::new().route(CAPS, offline);
    let app = app.route("/generate", generate);
    let engine = serve(app).await;
    let fixture = Fixture::new(&[&engine], 1).await;
    let response = fixture.infer(1, "Bearer secret").await;
    assert_eq!(response.json::<Value>().await.unwrap()["text"], "ok");
}

#[tokio::test]
async fn whole_session_events_preserve_order_and_scope() {
    let engine = worker().await;
    let fixture = Fixture::new(&[&engine], 16).await;
    let receiver = fixture.receiver(&engine, "linker", None).await;
    for (index, event) in [
        "tool_wait",
        "prepare",
        "request_started",
        "session_finished",
    ]
    .into_iter()
    .enumerate()
    {
        let command = json!({
            "session_id": "coarse",
            "event": event,
            "event_id": format!("reverse-{}", 4 - index),
        });
        let receipt = data(
            fixture
                .post("/v1/kv/session/events", command)
                .bearer_auth("secret"),
        )
        .await;
        if event == "session_finished" {
            assert_eq!(receipt["intents"].as_array().unwrap().len(), 1);
        } else {
            assert_eq!(receipt["known_scope"], json!([]));
            let query = json!({
                "session_id": "coarse",
                "kind": "query",
                "message_id": receipt["intent_id"]
            });
            let deadline = Instant::now() + WAIT;
            loop {
                let view = data(fixture.post(CONTROL, query.clone()).bearer_auth("secret")).await;
                if view["quiescent"] == true {
                    break;
                }
                assert!(Instant::now() < deadline);
                sleep(Duration::from_millis(5)).await;
            }
        }
    }
    let deadline = Instant::now() + WAIT;
    while receiver.actions.lock().unwrap().len() < 4 {
        assert!(Instant::now() < deadline);
        sleep(Duration::from_millis(5)).await;
    }
    let actions = receiver.actions.lock().unwrap();
    for (command, action) in
        actions
            .iter()
            .zip(["session_pin", "session_prefetch", "unpin", "close"])
    {
        assert_eq!(command["action"], action);
        assert_eq!(command["session_id"], "coarse");
        assert_eq!(command["pages"], json!([]));
    }
}

#[tokio::test]
async fn overlapping_claims_renew_release_and_reject_stale_revisions() {
    let engine = worker().await;
    let fixture = Fixture::new(&[&engine], 16).await;
    let receiver = fixture.receiver(&engine, "linker", None).await;
    fixture.infer(1, "Bearer wrong").await;
    for (id, ttl) in [("long", 20), ("short", 5)] {
        let mut command = pin(id, "ttl_seconds");
        command["ttl_seconds"] = json!(ttl);
        fixture.api(command).await;
        fixture.completed(id).await;
    }
    let mut renew = pin("renew", "ttl_seconds");
    renew["mode"] = json!("renew");
    renew["claim_id"] = json!("short");
    renew["revision"] = json!(2);
    fixture.api(renew.clone()).await;
    fixture.completed("renew").await;
    renew["message_id"] = json!("stale");
    assert_eq!(
        fixture.control(renew).send().await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    for id in ["renew", "long"] {
        fixture
            .api(json!({"kind": "cancel", "message_id": id}))
            .await;
        let deadline = Instant::now() + WAIT;
        loop {
            let query = fixture
                .api(json!({"kind": "query", "message_id": id}))
                .await;
            if query["released"] == true {
                break;
            }
            assert!(Instant::now() < deadline, "{query}");
            sleep(Duration::from_millis(5)).await;
        }
    }
    let actions = receiver.actions.lock().unwrap();
    assert_eq!(actions.len(), 5);
    for command in &actions[1..4] {
        assert_eq!(command["deadlines"], actions[0]["deadlines"]);
    }
    assert_eq!(actions[4]["deadlines"]["kv"], json!([0, 0, 0, 0]));
}

#[tokio::test]
async fn task_cleanup_freezes_request_and_cascades_to_children() {
    let engine = worker().await;
    let fixture = Fixture::new(&[&engine], 16).await;
    let _receiver = fixture.receiver(&engine, "linker", None).await;
    fixture.infer(1, "Bearer wrong").await;
    fixture.api(pin("claim", "ttl_seconds")).await;
    fixture.completed("claim").await;
    let mut unbind = event("request_finished", 2);
    unbind["request_id"] = json!("r");
    unbind["request_incarnation"] = json!("i");
    fixture.api(unbind).await;
    let snapshot = fixture
        .api(json!({"kind": "query", "message_id": "claim"}))
        .await;
    assert_eq!(snapshot["known_scope"][0]["controlled_end"], 4);
    let mut child = event("task_started", 0);
    child["task"] = json!({"session_id": "child", "incarnation": "i"});
    child["parent"] = json!({"session_id": "s", "incarnation": "i"});
    fixture.api(child).await;
    let mut finish = event("task_finished", 3);
    finish["cascade"] = json!(true);
    let view = fixture.api(finish.clone()).await;
    assert_eq!(view["tasks"].as_array().unwrap().len(), 2);
    assert_eq!(view["claims"][0]["claim_id"], "claim");
    assert_eq!(fixture.api(finish).await, view);
    for intent in view["intents"].as_array().unwrap() {
        let id = intent["intent_id"].as_str().unwrap();
        fixture.completed(id).await;
    }
    let feedback = fixture.api(json!({"kind": "feedback"})).await;
    assert_eq!(feedback["index"]["sessions"], 0);
    assert_eq!(feedback["active"], 0);
}

#[tokio::test]
async fn expired_claim_and_delayed_receipt_are_not_reissued() {
    let engine = worker().await;
    let fixture = Fixture::new(&[&engine], 12).await;
    let gate = Arc::new(Barrier::new(2));
    let receiver = fixture
        .receiver(&engine, "linker", Some(gate.clone()))
        .await;
    fixture.infer(1, "Bearer wrong").await;
    let mut read = event("prepare", 2);
    read["timeout_ms"] = json!(80);
    fixture.api(read.clone()).await;
    timeout(WAIT, gate.wait()).await.unwrap();
    sleep(Duration::from_millis(160)).await;
    let timed_out = fixture.api(read).await;
    assert_eq!(
        timed_out["operations"][0]["result"]["update"]["status"],
        "unknown"
    );
    timeout(WAIT, gate.wait()).await.unwrap();

    let mut acquire = pin("brief", "ttl_seconds");
    acquire["ttl_seconds"] = json!(0.15);
    fixture.api(acquire).await;
    fixture.completed("brief").await;
    sleep(Duration::from_millis(180)).await;
    let view = fixture
        .api(json!({"kind": "query", "message_id": "brief"}))
        .await;
    assert_eq!(view["operations"][0]["claim"]["state"], "expired");
    assert_eq!(receiver.actions.lock().unwrap().len(), 2);
}
