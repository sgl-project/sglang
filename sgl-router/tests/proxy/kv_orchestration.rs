// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::common::cache_aware_fixture::{config, MODEL};
use axum::{
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use reqwest::{Client, RequestBuilder};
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

fn ok(data: Value) -> Json<Value> {
    Json(json!({"success": true, "data": data}))
}

struct Engine {
    server: Server,
    actions: Arc<Mutex<Vec<Value>>>,
}

impl Engine {
    async fn start(linker: bool, gate: Option<Arc<Barrier>>) -> Self {
        let (tier, condition, from, to) = if linker {
            ("gpu", "eviction_exclusion", "storage_ssd", "storage_dram")
        } else {
            ("host", "eviction_priority", "storage", "host")
        };
        let public = json!({
            "actions": {PIN: ["1.0"], READ: ["1.0"]},
            "paths": {READ: [[from, to]]},
            "pin_protections": [{"tier": tier, "condition": condition}],
            "storage_backend": "mooncake",
            "backend_namespace": "pool",
            "prefix": {
                "layout_id": "full",
                "page_size": 1,
                "components": ["full"],
                "hash_scheme": "sglang.sha256.u32le.i64.v1",
            },
        });
        let actions = Arc::new(Mutex::new(Vec::new()));
        let log = actions.clone();
        let command = post(move |Json(body): Json<Value>| {
            let (log, gate) = (log.clone(), gate.clone());
            async move {
                let submit = body["kind"] == "submit";
                let envelope = &body["envelope"];
                let mut update = json!({"status": "completed", "quiescent": true});
                let id = if submit {
                    let action = &envelope["actions"][0];
                    if action["payload"]["mode"] == "release" {
                        update["completed_steps"] = json!(["protection_released"]);
                    }
                    log.lock().unwrap().push(action.clone());
                    &envelope["message_id"]
                } else {
                    assert_eq!(body["kind"], "query");
                    &body["message_id"]
                };
                if let Some(gate) = gate.filter(|_| submit && log.lock().unwrap().len() == 1) {
                    gate.wait().await; // Signal that the worker received the submit.
                    gate.wait().await; // Hold its response while inference runs.
                    update =
                        json!({"status": "deferred", "code": "queue_pressure", "quiescent": true});
                }
                ok(json!({
                    "claim": {"active": true, "revision": 1},
                    "results": [{
                        "ref": {
                            "context": body["context"],
                            "action_id": "transfer",
                            "message_id": id,
                            "operation_id": id,
                        },
                        "sequence": 1,
                        "update": update,
                    }],
                }))
            }
        });
        let advertised = json!({
            "engine_id": tier,
            "engine_epoch": "1",
            "namespace": "weights",
            "public_protocol": public,
        });
        let caps = get(move || async move { ok(advertised) });
        let generate = post(|headers: HeaderMap, Json(body): Json<Value>| async move {
            assert!(!headers.contains_key(AUTH));
            assert!(body.get("kv_context").is_none());
            Json(body)
        });
        let app = Router::new()
            .route(CAPS, caps)
            .route(CONTROL, command)
            .route("/generate", generate);
        let server = serve(app).await;
        Self { server, actions }
    }
}

struct Fixture {
    server: Server,
    client: Client,
}

impl Fixture {
    async fn new(workers: &[&Server], max_ops: usize) -> Self {
        let mut cfg = config();
        cfg.server.orchestration = Some(
            serde_json::from_value(json!({
                "caller_id": "router",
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
            .unwrap();
        let server = serve(build_router(Arc::new(ctx))).await;
        let client = Client::builder().timeout(WAIT).build().unwrap();
        let fixture = Self { server, client };
        fixture.api(event("task_started", 0)).await;
        fixture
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
async fn passive_association_and_mixed_worker_admission() {
    let linker = Engine::start(true, None).await;
    let host = Engine::start(false, None).await;
    let fixture = Fixture::new(&[&linker.server, &host.server], 16).await;
    let response = fixture.infer(1, "Bearer wrong").await;
    assert!(!response.headers().contains_key("x-sgl-worker-url"));
    let forwarded: Value = response.json().await.unwrap();
    assert_eq!(forwarded["input_ids"], json!([1, 2, 3, 4]));
    let mut prepare = event("prepare", 2);
    prepare["worker_url"] = json!(linker.server.0);
    fixture.api(prepare.clone()).await;
    let op = fixture.completed("prepare").await;
    assert_eq!(fixture.api(prepare).await["operations"][0], op);
    let actions = linker.actions.lock().unwrap().clone();
    assert_eq!(actions.len(), 1);
    assert!(host.actions.lock().unwrap().is_empty());
    assert_eq!(actions[0]["action_type"], READ);
    let payload = &actions[0]["payload"];
    assert_eq!(payload["target"]["token_ids"], json!([1, 2, 3, 4]));
    assert_eq!(payload["target"]["compatibility"]["cache_salt"], "raw");
    assert_eq!(payload["source"]["tier"], "storage_ssd");
    assert_eq!(payload["destination"]["tier"], "storage_dram");
    fixture.api(event("resume", 3)).await;
    assert_eq!(fixture.completed("resume").await["action"], READ);
    let mut rejected = pin("unsupported", "priority");
    rejected["worker_url"] = json!(linker.server.0);
    let gap = fixture.api(rejected).await;
    assert_eq!(gap["operations"], json!([]));
    assert_eq!(gap["admission_gaps"].as_array().unwrap().len(), 1);
    let wrong_path = json!({
        "kind": "submit",
        "message_id": "wrong-path",
        "worker_url": linker.server.0,
        "action": READ,
        "source": {"tier": "storage"},
        "destination": {"tier": "host"},
    });
    assert_eq!(fixture.api(wrong_path).await["operations"], json!([]));
    for (field, worker, tier) in [("ttl_seconds", &linker, "gpu"), ("priority", &host, "host")] {
        fixture.api(pin(field, field)).await;
        assert_eq!(
            fixture.completed(field).await["worker_url"],
            worker.server.0
        );
        let actions = worker.actions.lock().unwrap();
        let action = actions.last().unwrap();
        assert_eq!(action["action_type"], PIN);
        assert_eq!(action["payload"]["location"]["tier"], tier);
    }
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
    for (worker, tier, from, to) in [
        (&linker, "gpu", "storage_ssd", "storage_dram"),
        (&host, "host", "storage", "host"),
    ] {
        let url = &worker.server.0;
        let owner = owners
            .iter()
            .find(|owner| owner["worker_url"] == *url)
            .unwrap();
        let public = &owner["public_protocol"];
        assert_eq!(public["pin_protections"][0]["tier"], tier);
        assert_eq!(public["paths"][READ], json!([[from, to]]));
    }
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
    let engine = Engine::start(true, Some(gate.clone())).await;
    let fixture = Fixture::new(&[&engine.server], 1).await;
    let response = fixture.infer(1, "Bearer secret").await;
    assert_eq!(response.headers()["x-sgl-worker-url"], engine.server.0);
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
    assert_eq!(engine.actions.lock().unwrap().len(), 2);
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
