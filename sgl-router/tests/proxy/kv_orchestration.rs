// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use reqwest::{Client, RequestBuilder, StatusCode};
use ring::hmac;
use serde_json::{json, Value};
use sgl_router::{
    discovery::WorkerMode,
    policies::factory::build_registry,
    proxy::Proxy,
    server::{app::build_router, app_context::AppContext},
    state::kv_events::KvEventIndex,
    tokenizer::TokenizerRegistry,
};
use tokio::{
    task::JoinHandle,
    time::{sleep, timeout, Instant},
};
use zeromq::{DealerSocket, Socket, SocketOptions, SocketRecv, SocketSend, ZmqMessage};

use crate::common::{
    cache_aware_fixture::{config, registry_of},
    mock_worker::MockWorker,
};

const WAIT: Duration = Duration::from_secs(3);
const CONTROL: &str = "/v1/kv/control";
const EVENTS: &str = "/v1/kv/session/events";
const CAPS: &str = "/v1/kv/capabilities";
const AUTH: &str = "x-kv-control-authorization";
const READ: &str = "sglang.prefetch";
const PIN: &str = "sglang.pin";
const SECRET: &str = "test-key";

// The test drives the real DEALER socket. Holding a hint delays its reply.
struct Receiver {
    socket: DealerSocket,
    identity: &'static [u8],
    key: hmac::Key,
}

impl Receiver {
    async fn send(&mut self, body: &Value) {
        let payload = serde_json::to_vec(body).unwrap();
        let tag = hmac::sign(&self.key, &[self.identity, &payload].concat());
        let mut message = ZmqMessage::from(tag.as_ref().to_vec());
        message.push_back(payload.into());
        self.socket.send(message).await.unwrap();
    }

    async fn recv(&mut self) -> Value {
        let message = timeout(WAIT, self.socket.recv()).await.unwrap().unwrap();
        let frames = message.into_vec();
        assert_eq!(frames.len(), 2);
        hmac::verify(&self.key, &[self.identity, &frames[1]].concat(), &frames[0]).unwrap();
        serde_json::from_slice(&frames[1]).unwrap()
    }

    async fn reply(&mut self, hint: &Value, update: Value) {
        let reply = json!({"kind": "reply", "id": hint["id"], "update": update});
        self.send(&reply).await;
        self.send(&reply).await; // Duplicate receipts must be harmless.
    }

    async fn defer(&mut self, hint: &Value) {
        let update = json!({"status": "deferred", "code": "queue_pressure"});
        self.reply(hint, update).await;
    }

    async fn ack(&mut self) -> Value {
        let hint = self.recv().await;
        self.reply(&hint, json!({"status": "completed"})).await;
        hint
    }

    async fn assert_idle(&mut self) {
        assert!(timeout(Duration::from_millis(30), self.socket.recv())
            .await
            .is_err());
    }
}

struct Fixture {
    endpoint: String,
    worker: MockWorker,
    url: String,
    server: JoinHandle<()>,
    client: Client,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl Fixture {
    async fn new(max_ops: usize) -> Self {
        let mut cfg = config();
        let hint_port = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("tcp://{}", hint_port.local_addr().unwrap());
        cfg.server.orchestration = Some(
            serde_json::from_value(json!({
                "caller_id": "router",
                "hint_endpoint": endpoint,
                "hint_secret": SECRET,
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
        let worker = MockWorker::start(vec![]).await;
        let registry = registry_of(&[(&worker, WorkerMode::Plain)], None);
        let index = KvEventIndex::new();
        let policies = build_registry(&cfg, index.tree(), index.block_size_oracle()).unwrap();
        let tokens = TokenizerRegistry::load_from_config(&cfg).unwrap().into();
        let proxy = Proxy::new(WAIT).unwrap().into();
        drop(hint_port);
        let ctx = AppContext::new(cfg, tokens, proxy, registry.into(), policies.into())
            .with_orchestration()
            .await
            .unwrap();
        let app = build_router(Arc::new(ctx));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fixture = Self {
            url: format!("http://{}", listener.local_addr().unwrap()),
            server: tokio::spawn(async move { axum::serve(listener, app).await.unwrap() }),
            client: Client::builder().timeout(WAIT).build().unwrap(),
            worker,
            endpoint,
        };
        fixture.api(event("task_started", 0)).await;
        fixture
    }

    async fn linker(&self) -> Receiver {
        let actions = [
            "prefetch",
            "pin",
            "attach",
            "session_pin",
            "session_prefetch",
            "unpin",
            "close",
        ];
        self.receiver("linker", &actions).await
    }

    async fn receiver(&self, role: &'static str, actions: &[&str]) -> Receiver {
        let mut options = SocketOptions::default();
        let identity = role.as_bytes();
        options.peer_identity(identity.try_into().unwrap());
        let mut socket = DealerSocket::with_options(options);
        socket.connect(&self.endpoint).await.unwrap();
        let mut receiver = Receiver {
            socket,
            identity,
            key: hmac::Key::new(hmac::HMAC_SHA256, SECRET.as_bytes()),
        };
        let registration = json!({
            "kind": "register",
            "workers": [self.worker.url],
            "backend": "test-cache",
            "role": role,
            "actions": actions,
            "tiers": {
                "source": "disk",
                "destination": if role == "linker" { "ram" } else { "other" },
                "location": "remote",
            },
            "domain": {
                "pool": "local",
                "tenant": "default",
                "namespace": "weights",
                "layout_id": "full",
                "page_size": 1,
                "windows": {"kv": 0}
            }
        });
        receiver.send(&registration).await;
        self.wait_for(json!({"kind": "capabilities"}), |caps| {
            caps["owners"]
                .as_array()
                .unwrap()
                .iter()
                .any(|owner| owner["role"] == role)
        })
        .await;
        receiver
    }

    fn post(&self, path: &str, body: &Value) -> RequestBuilder {
        self.client.post(format!("{}{path}", self.url)).json(body)
    }

    fn control(&self, mut body: Value) -> RequestBuilder {
        let fields = body.as_object_mut().unwrap();
        if !fields.contains_key("session_id") && !fields.contains_key("task") {
            fields.insert("session_id".into(), json!("s"));
            fields.insert("incarnation".into(), json!("i"));
        }
        self.post(CONTROL, &body).bearer_auth("secret")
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
        let request = self.post("/generate", &body).header(AUTH, token);
        let response = request.send().await.unwrap().error_for_status().unwrap();
        assert!(!self.worker.captured.lock().unwrap().seen.contains(AUTH));
        let forwarded = self.worker.captured_json().await;
        assert!(forwarded.get("kv_context").is_none());
        assert_eq!(forwarded["input_ids"], body["input_ids"]);
        assert_eq!(forwarded["session_id"], "s");
        response
    }

    async fn wait_for(&self, body: Value, ready: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + WAIT;
        loop {
            let view = self.api(body.clone()).await;
            if ready(&view) {
                return view;
            }
            assert!(Instant::now() < deadline, "{view}");
            sleep(Duration::from_millis(5)).await;
        }
    }

    async fn completed(&self, receipt: &Value) -> Value {
        let id = receipt["intent_id"].as_str().unwrap();
        let view = self
            .wait_for(query(id), |view| {
                view["operations"][0]["result"]["update"]["status"] == "completed"
            })
            .await;
        view["operations"][0].clone()
    }

    async fn run(&self, receiver: &mut Receiver, command: Value) -> (Value, Value) {
        let receipt = self.api(command).await;
        let hint = receiver.ack().await;
        let operation = self.completed(&receipt).await;
        (hint, operation)
    }
}

async fn data(request: RequestBuilder) -> Value {
    let response = request.send().await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut reply: Value = response.json().await.unwrap();
    assert_eq!(reply["success"], true, "{reply}");
    reply["data"].take()
}

async fn expect_error(request: RequestBuilder, status: StatusCode, code: &str) {
    let response = request.send().await.unwrap();
    assert_eq!(response.status(), status);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["success"], false);
    assert_eq!(body["error"]["code"], code);
}

fn query(id: &str) -> Value {
    json!({"kind": "query", "message_id": id})
}

fn event(name: &str, revision: u64) -> Value {
    json!({
        "kind": "session_event",
        "event": name,
        "event_id": name,
        "revision": revision,
    })
}

fn acquire(id: &str, ttl: f64) -> Value {
    pin(id, id, "acquire", 1, Some(ttl))
}

fn pin(message: &str, claim: &str, mode: &str, revision: u64, ttl: Option<f64>) -> Value {
    json!({
        "kind": "submit",
        "message_id": message,
        "action": PIN,
        "mode": mode,
        "claim_id": claim,
        "revision": revision,
        "ttl_seconds": ttl,
        "target": {"kind": "request", "request_id": "r", "request_incarnation": "i"},
    })
}

#[tokio::test]
async fn invalid_events_and_conflicting_replays_return_control_errors() {
    let fixture = Fixture::new(4).await;
    let invalid = fixture.post(EVENTS, &json!([])).bearer_auth("secret");
    let conflict = fixture.control(event("task_started", 1));
    expect_error(invalid, StatusCode::BAD_REQUEST, "invalid_payload").await;
    expect_error(conflict, StatusCode::BAD_REQUEST, "conflict").await;
    let caps = fixture.client.get(format!("{}{CAPS}", fixture.url));
    let wrong = fixture
        .post(CONTROL, &event("resume", 3))
        .bearer_auth("wrong");
    for request in [caps, wrong] {
        expect_error(request, StatusCode::UNAUTHORIZED, "unauthorized").await;
    }
}

#[tokio::test]
async fn passive_association_and_receiver_selection() {
    let fixture = Fixture::new(16).await;
    let mut linker = fixture.linker().await;
    let mut store = fixture.receiver("store", &["prefetch"]).await;
    let caps = fixture.client.get(format!("{}{CAPS}", fixture.url));
    let capabilities = data(caps.bearer_auth("secret")).await;
    assert_eq!(capabilities["owners"].as_array().unwrap().len(), 2);
    let response = fixture.infer(1, "Bearer wrong").await;
    assert!(!response.headers().contains_key("x-sgl-worker-url"));

    let mut prepare = event("prepare", 2);
    prepare["worker_url"] = json!(fixture.worker.url);
    let (hint, operation) = fixture.run(&mut store, prepare.clone()).await;
    assert_eq!(fixture.api(prepare).await["operations"][0], operation);
    assert_eq!(hint["action"], "prefetch");
    assert_eq!(hint["pages"].as_array().unwrap().len(), 4);
    assert_eq!(
        hint["pages"][0],
        "7c340aa99d3972471a03c433efe0daefd946c970be67e75c09326a62ab011fa0"
    );
    let (_, resumed) = fixture.run(&mut store, event("resume", 3)).await;
    assert_eq!(resumed["action"], READ);

    let mut rejected = acquire("unsupported", 10.0);
    rejected["priority"] = json!(10);
    rejected["worker_url"] = json!(fixture.worker.url);
    let gap = fixture.api(rejected).await;
    assert_eq!(gap["operations"], json!([]));
    assert_eq!(gap["admission_gaps"].as_array().unwrap().len(), 1);
    let wrong_path = json!({
        "kind": "submit",
        "message_id": "wrong-path",
        "worker_url": fixture.worker.url,
        "action": READ,
        "source": {"tier": "storage"},
        "destination": {"tier": "host"},
    });
    assert_eq!(fixture.api(wrong_path).await["operations"], json!([]));

    let specific = json!({
        "message_id": "specific",
        "action": READ,
        "source": {"backend": "test-cache", "tier": "disk"},
        "destination": {"tier": "ram"},
    });
    let (hint, _) = fixture.run(&mut linker, specific).await;
    assert_eq!(hint["action"], "prefetch");

    let (_, pinned) = fixture.run(&mut linker, acquire("claim", 10.0)).await;
    assert_eq!(pinned["worker_url"], fixture.worker.url);
    assert_eq!(pinned["claim"]["state"], "active");
    let release = pin("release", "claim", "release", 2, None);
    let (released, _) = fixture.run(&mut linker, release).await;
    assert_eq!(fixture.api(query("claim")).await["released"], true);
    assert_eq!(released["deadlines"]["kv"], json!([0, 0, 0, 0]));
    store.assert_idle().await;
    linker.assert_idle().await;
}

#[tokio::test]
async fn inference_survives_pending_control_and_deferred_prefetch_releases_capacity() {
    let fixture = Fixture::new(1).await;
    let mut linker = fixture.linker().await;
    let response = fixture.infer(1, "Bearer secret").await;
    assert_eq!(response.headers()["x-sgl-worker-url"], fixture.worker.url);
    let pending = linker.recv().await;
    assert_eq!(pending["pages"].as_array().unwrap().len(), 3);
    let denied = fixture.control(event("prepare", 2));
    expect_error(denied, StatusCode::TOO_MANY_REQUESTS, "capacity").await;
    fixture.infer(2, "Bearer wrong").await;

    linker.defer(&pending).await;
    let feedback = json!({"kind": "feedback"});
    let stats = fixture.wait_for(feedback, |view| view["active"] == 0).await;
    assert_eq!(stats["feedback"]["deferred"], 1);
    fixture.run(&mut linker, event("resume", 3)).await;
    linker.assert_idle().await;
}

#[tokio::test]
async fn unavailable_capabilities_leave_inference_available() {
    let fixture = Fixture::new(1).await;
    let prepare = json!({"session_id": "offline", "event": "prepare"});
    let request = fixture.post(EVENTS, &prepare).bearer_auth("secret");
    expect_error(request, StatusCode::SERVICE_UNAVAILABLE, "unknown").await;
    let response = fixture.infer(1, "Bearer secret").await;
    assert_eq!(response.json::<Value>().await.unwrap()["text"], "ok");
}

#[tokio::test]
async fn whole_session_events_preserve_order_and_scope() {
    let fixture = Fixture::new(16).await;
    let actions = ["session_pin", "session_prefetch", "unpin", "close"];
    let mut linker = fixture.receiver("linker", &actions).await;
    fixture.infer(1, "Bearer wrong").await;
    let unsupported = fixture.api(acquire("no-ttl-pin", 1.0)).await;
    assert_eq!(unsupported["operations"], json!([]));
    assert_eq!(unsupported["admission_gaps"].as_array().unwrap().len(), 1);
    for (event, id, action) in [
        ("tool_wait", "4", "session_pin"),
        ("prepare", "3", "session_prefetch"),
        ("request_started", "2", "unpin"),
        ("session_finished", "1", "close"),
    ] {
        let command = json!({
            "session_id": "coarse",
            "event": event,
            "event_id": id,
        });
        let receipt = data(fixture.post(EVENTS, &command).bearer_auth("secret")).await;
        let hint = linker.ack().await;
        assert_eq!(hint["action"], action);
        assert_eq!(hint["session_id"], "coarse");
        assert_eq!(hint["pages"], json!([]));
        let intent = if event == "session_finished" {
            assert_eq!(receipt["intents"].as_array().unwrap().len(), 1);
            &receipt["intents"][0]
        } else {
            assert_eq!(receipt["known_scope"], json!([]));
            &receipt
        };
        let query = json!({
            "session_id": "coarse",
            "kind": "query",
            "message_id": intent["intent_id"]
        });
        fixture
            .wait_for(query, |view| view["quiescent"] == true)
            .await;
    }
}

#[tokio::test]
async fn overlapping_claims_renew_release_and_reject_stale_revisions() {
    let fixture = Fixture::new(16).await;
    let mut linker = fixture.linker().await;
    fixture.infer(1, "Bearer wrong").await;
    let (long, _) = fixture.run(&mut linker, acquire("long", 20.0)).await;
    let (short, _) = fixture.run(&mut linker, acquire("short", 5.0)).await;
    assert_eq!(short["deadlines"], long["deadlines"]);
    let mut renew = pin("renew", "short", "renew", 2, Some(10.0));
    let (renewed, _) = fixture.run(&mut linker, renew.clone()).await;
    assert_eq!(renewed["deadlines"], long["deadlines"]);
    renew["message_id"] = json!("stale");
    expect_error(fixture.control(renew), StatusCode::BAD_REQUEST, "conflict").await;

    for (id, expected) in [
        ("renew", long["deadlines"]["kv"].clone()),
        ("long", json!([0, 0, 0, 0])),
    ] {
        let cancel = json!({"kind": "cancel", "message_id": id});
        fixture.api(cancel).await;
        let hint = linker.ack().await;
        assert_eq!(hint["deadlines"]["kv"], expected);
        fixture
            .wait_for(query(id), |view| view["released"] == true)
            .await;
    }
    linker.assert_idle().await;
}

#[tokio::test]
async fn task_cleanup_freezes_request_and_cascades_to_children() {
    let fixture = Fixture::new(16).await;
    let mut linker = fixture.linker().await;
    fixture.infer(1, "Bearer wrong").await;
    fixture.run(&mut linker, acquire("claim", 10.0)).await;
    let mut unbind = event("request_finished", 2);
    unbind["request_id"] = json!("r");
    unbind["request_incarnation"] = json!("i");
    fixture.api(unbind).await;
    let snapshot = fixture.api(query("claim")).await;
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
    let intents = view["intents"].as_array().unwrap();
    assert_eq!(intents.len(), 2);
    for (intent, action) in intents.iter().zip(["pin", "close"]) {
        assert_eq!(linker.ack().await["action"], action);
        fixture.completed(intent).await;
    }
    let feedback = fixture.api(json!({"kind": "feedback"})).await;
    assert_eq!(feedback["index"]["sessions"], 0);
    assert_eq!(feedback["active"], 0);
}

#[tokio::test]
async fn expired_claim_and_delayed_receipt_are_not_reissued() {
    let fixture = Fixture::new(12).await;
    let mut linker = fixture.linker().await;
    fixture.infer(1, "Bearer wrong").await;
    let mut read = event("prepare", 2);
    read["timeout_ms"] = json!(80);
    fixture.api(read.clone()).await;
    let late = linker.recv().await;
    let timed_out = fixture
        .wait_for(query("prepare"), |view| {
            view["operations"][0]["result"]["update"]["status"] == "unknown"
        })
        .await;
    assert_eq!(fixture.api(read).await, timed_out);
    linker.defer(&late).await;

    let (hint, _) = fixture.run(&mut linker, acquire("brief", 0.15)).await;
    assert_eq!(hint["action"], "pin");
    fixture
        .wait_for(query("brief"), |view| {
            view["operations"][0]["claim"]["state"] == "expired"
        })
        .await;
    linker.assert_idle().await;
}
