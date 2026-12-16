//! Real Router + real HTTP Engine mocks; no live GPU or external services.
use crate::common::cache_aware_fixture::{config, MODEL};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use sgl_router::{
    config::{AffinityConfig, CachePrefixProvider},
    discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec},
    orchestration::OrchestrationConfig,
    policies::factory::build_registry,
    policies_reorg::factory::build_resolver,
    proxy::Proxy,
    server::{
        app::build_router,
        app_context::{AppContext, ChatRouting},
    },
    state::kv_events::{
        compute_block_hashes, HashTree, KvEventIndex, KvWorkerId, RadixTreePrefixProvider,
    },
    tokenizer::TokenizerRegistry,
    workers::WorkerRegistry,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};
use tokio::task::JoinHandle;

type DemoteOverride = (String, Vec<(u64, u64)>, Vec<String>);

#[derive(Default)]
struct EngineState {
    operations: BTreeMap<String, Value>,
    claims: BTreeMap<String, Value>,
    commands: Vec<Value>,
    inference: Vec<Value>,
    epoch: String,
    page_size: Option<u64>,
    running: bool,
    fail_capabilities: bool,
    legacy_paths: bool,
    pin_missing: bool,
    include_claim: bool,
    fail_claim: bool,
    fail_release_once: bool,
    delayed_capabilities: Option<Arc<Delay>>,
    delayed_submit: Option<Arc<Delay>>,
    capacity_reply: Option<Value>,
    capacity_queries: usize,
    demote_overrides: BTreeMap<Vec<u32>, DemoteOverride>,
    demote_reasons: BTreeMap<Vec<u32>, String>,
}
#[derive(Default)]
struct Delay {
    started: tokio::sync::Notify,
    release: tokio::sync::Notify,
}
impl Delay {
    async fn pause(&self) {
        self.started.notify_one();
        self.release.notified().await;
    }

    async fn entered(&self) {
        within(self.started.notified()).await;
    }

    fn unblock(&self) {
        self.release.notify_one();
    }
}

struct Engine {
    url: String,
    state: Arc<Mutex<EngineState>>,
    server: JoinHandle<()>,
}
impl Drop for Engine {
    fn drop(&mut self) {
        self.server.abort();
    }
}
type SharedEngine = Arc<Mutex<EngineState>>;
type EngineReply = (StatusCode, Json<Value>);

fn reply(data: Value) -> EngineReply {
    (StatusCode::OK, Json(json!({"success":true,"data":data})))
}

fn error(status: StatusCode, code: &str) -> EngineReply {
    (status, Json(json!({"success":false,"error":{"code":code}})))
}

async fn capabilities(State(state): State<SharedEngine>) -> EngineReply {
    let delayed = state.lock().unwrap().delayed_capabilities.take();
    if let Some(delayed) = delayed {
        delayed.pause().await;
    }
    let s = state.lock().unwrap();
    if s.fail_capabilities {
        return error(StatusCode::SERVICE_UNAVAILABLE, "unavailable");
    }
    let mut data = json!({"engine_id":"mock-engine","engine_epoch":s.epoch,"namespace":"weights-v1",
        "executor":{"cache_generation":1},"public_protocol":{"actions":{"sglang.prefetch":["1.0"],"sglang.demote":["1.0"],"sglang.pin":["1.0"]},
        "transfer_paths":{"sglang.prefetch":[["storage","host"]],"sglang.demote":[["host","storage"]]},
        "pin_protections":[{"tier":"host","condition":"eviction_exclusion"},{"tier":"host","condition":"eviction_priority"}],
        "storage_backend":"mooncake","backend_namespace":"pool-a","prefix":{"layout_id":"full:p1","page_size":s.page_size.unwrap_or(1),"components":["full"],"hash_scheme":"sglang.sha256.u32le.i64.v1"}}});
    if s.legacy_paths {
        let paths = data["public_protocol"]
            .as_object_mut()
            .unwrap()
            .remove("transfer_paths")
            .unwrap();
        data["public_protocol"]["paths"] = paths;
    }
    reply(data)
}
async fn command(State(state): State<SharedEngine>, Json(body): Json<Value>) -> EngineReply {
    let (delay, response) = {
        let mut state = state.lock().unwrap();
        let delay = match body["kind"].as_str() {
            Some("submit") => state.delayed_submit.take(),
            _ => None,
        };
        (delay, command_now(&mut state, body))
    };
    if let Some(delay) = delay {
        delay.pause().await;
    }
    response
}

fn command_now(s: &mut EngineState, body: Value) -> EngineReply {
    let context = if s.legacy_paths && body["kind"] == "cancel" {
        assert!(body.get("context").is_none());
        &body["ref"]["context"]
    } else {
        &body["context"]
    };
    assert_eq!(context["caller_id"], "trusted-router");
    assert_eq!(context["engine_id"], "mock-engine");
    assert_eq!(context["namespace"], "weights-v1");
    if context["engine_epoch"] != s.epoch {
        return error(StatusCode::CONFLICT, "stale_epoch");
    }
    if body["kind"] == "capacity" {
        s.capacity_queries += 1;
        let data = s.capacity_reply.clone().unwrap_or_else(
            || json!({"operations":{"active":0},"storage_reads":null,"protection":null}),
        );
        return reply(data);
    }
    s.commands.push(body.clone());
    match body["kind"].as_str().unwrap() {
        "claim" => {
            if s.fail_claim {
                return error(StatusCode::SERVICE_UNAVAILABLE, "unavailable");
            }
            match s.claims.get(body["claim_id"].as_str().unwrap()) {
                Some(claim) => reply(claim.clone()),
                None => error(StatusCode::NOT_FOUND, "missing"),
            }
        }
        "submit" => {
            let envelope = &body["envelope"];
            assert_eq!(envelope["protocol_version"], "0.1");
            let id = envelope["message_id"].as_str().unwrap();
            if let Some(receipt) = s.operations.get(id) {
                return reply(json!({"results":[receipt]}));
            }
            let action = action(&body);
            let payload = &action["payload"];
            assert_eq!(action["action_id"], "transfer");
            assert_eq!(action["action_version"], "1.0");
            assert_eq!(payload["target"]["kind"], "prefix");
            let end = payload["target"]["end_token"].as_u64().unwrap();
            let pin = action["action_type"] == "sglang.pin";
            let release = payload["mode"] == "release";
            if release && std::mem::take(&mut s.fail_release_once) {
                return error(StatusCode::SERVICE_UNAVAILABLE, "unavailable");
            }
            let status = if pin && s.pin_missing {
                "missing"
            } else if s.running {
                "running"
            } else {
                "completed"
            };
            let mut result = json!({"ref":{"context":context,"message_id":id,"action_id":"transfer","operation_id":format!("op-{id}")},
                "sequence":1,"update":{"status":status,"quiescent":status!="running"},
                "public_result":{"ready_scope":[{"coverage":{"component":"full","start_token":0,"end_token":end}}]}});
            if action["action_type"] == "sglang.demote" {
                let toks: Vec<u32> = serde_json::from_value(payload["target"]["token_ids"].clone())
                    .unwrap_or_default();
                if let Some((ov_status, reclaimed, blocked_codes)) = s.demote_overrides.get(&toks) {
                    let reason = s.demote_reasons.get(&toks).cloned().unwrap_or_default();
                    result["update"] =
                        json!({"status": ov_status, "reason": reason, "quiescent": true});
                    let rec_items: Vec<Value> = reclaimed
                        .iter()
                        .map(|&(st, en)| {
                            json!({"coverage":{"component":"full","start_token":st,"end_token":en},"status":"completed"})
                        })
                        .collect();
                    let blk_items: Vec<Value> = blocked_codes
                        .iter()
                        .map(|code| {
                            json!({"code":code,"coverage":{"component":"full","start_token":0,"end_token":end},"status":ov_status})
                        })
                        .collect();
                    result["public_result"]["preserved_scope"] =
                        json!([{"coverage":{"component":"full","start_token":0,"end_token":end}}]);
                    result["public_result"]["reclaimed_scope"] = json!(rec_items);
                    result["public_result"]["blocked_scope"] = json!(blk_items);
                }
            }
            if pin && !s.pin_missing {
                let claim = json!({"owner_epoch":s.epoch,"revision":payload["revision"],"active":!release,
                    "state":if release {"released"} else {"active"},"priority":payload["priority"]});
                if release {
                    result["update"]["completed_steps"] = json!(["protection_released"]);
                    result["public_result"]["claim"] = claim.clone();
                }
                s.claims
                    .insert(payload["claim_id"].as_str().unwrap().into(), claim);
            }
            s.operations.insert(id.into(), result.clone());
            reply(json!({"results":[result]}))
        }
        "query" => {
            let id = body["message_id"].as_str().unwrap();
            let Some(receipt) = s.operations.get_mut(id) else {
                return error(StatusCode::NOT_FOUND, "missing");
            };
            if receipt["update"]["status"] == "cancelling" {
                receipt["sequence"] = json!(3);
                receipt["update"] = json!({"status":"cancelled","quiescent":true});
            }
            let mut data = json!({"results":[receipt]});
            if let Some(id) = body["include_claim_id"]
                .as_str()
                .filter(|_| s.include_claim)
            {
                data["claim"] = json!(s.claims.get(id));
            }
            reply(data)
        }
        "cancel" => {
            assert_eq!(body["ref"]["context"], *context);
            let id = body["ref"]["message_id"].as_str().unwrap();
            let receipt = s.operations.get_mut(id).unwrap();
            receipt["sequence"] = json!(2);
            receipt["update"] = json!({"status":"cancelling","quiescent":false});
            reply(receipt.clone())
        }
        kind => panic!("unexpected command {kind}"),
    }
}

async fn inference(
    State(state): State<SharedEngine>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Json<Value> {
    assert!(!headers.contains_key("x-kv-control-authorization"));
    state.lock().unwrap().inference.push(body);
    Json(
        json!({"id":"mock","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":1,"total_tokens":5}}),
    )
}
impl Engine {
    fn state(&self) -> MutexGuard<'_, EngineState> {
        self.state.lock().unwrap()
    }

    fn has_active_claim(&self) -> bool {
        self.state().claims.values().any(|c| c["active"] == true)
    }

    async fn start() -> Self {
        let state = Arc::new(Mutex::new(EngineState {
            epoch: "epoch-1".into(),
            ..Default::default()
        }));
        let app = Router::new()
            .route("/v1/kv/capabilities", get(capabilities))
            .route("/v1/kv/control", post(command))
            .route("/generate", post(inference))
            .route("/v1/chat/completions", post(inference))
            .with_state(state.clone());
        let (url, server) = serve(app).await;
        Self { url, state, server }
    }
}
struct TestRouter {
    tree: Arc<HashTree>,
    url: String,
    server: JoinHandle<()>,
    client: reqwest::Client,
}
impl Drop for TestRouter {
    fn drop(&mut self) {
        self.server.abort();
    }
}
fn orchestration() -> OrchestrationConfig {
    serde_json::from_value(json!({"caller_id":"trusted-router","control_bearer":"test-control",
    "queue_capacity":32,"max_operations":64,"max_workers":4,"max_engine_bytes":1048576,"rpc_timeout_ms":1000,"poll_ms":50,"operation_ttl_ms":10000,
    "limits":{"max_sessions":16,"max_branches":32,"max_requests":64,"max_token_material_bytes":1048576,
        "max_claims":32,"max_intents":64,"max_identifier_bytes":128,"max_components":8}})).unwrap()
}
async fn router(engine: &Engine) -> TestRouter {
    router_with(&[engine], false, orchestration()).await
}

async fn router_with(
    engines: &[&Engine],
    reorg: bool,
    orchestration: OrchestrationConfig,
) -> TestRouter {
    let mut cfg = config();
    cfg.server.orchestration = Some(orchestration);
    let model = ModelId(cfg.model.id.clone());
    cfg.model.cache_aware.as_mut().unwrap().prefix_provider = CachePrefixProvider::RadixTree;
    cfg.model.affinity = Some(AffinityConfig {
        cache_affinity_min_matched_tokens: Some(0),
        cache_candidate_min_workers: 1,
        cache_candidate_ratio: 1.0,
        cache_candidate_max_workers: 1,
        ..Default::default()
    });
    let registry = Arc::new(WorkerRegistry::default());
    for (i, e) in engines.iter().enumerate() {
        registry
            .add(WorkerSpec {
                id: WorkerId(format!("engine-{i}")),
                url: e.url.clone(),
                model_ids: vec![model.clone()],
                mode: WorkerMode::Plain,
                ..Default::default()
            })
            .unwrap();
    }
    let state = KvEventIndex::new();
    let tree = state.tree();
    let oracle = state.block_size_oracle();
    oracle.try_set(1).unwrap();
    let policies = build_registry(&cfg, tree.clone(), oracle.clone()).unwrap();
    let mut ctx = AppContext::new(
        cfg.clone(),
        Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap()),
        Arc::new(Proxy::new(Duration::from_secs(3)).unwrap()),
        registry,
        Arc::new(policies),
    );
    if reorg {
        let (resolver, _) = build_resolver(&cfg.model, &state, None).unwrap();
        ctx.chat_routing = ChatRouting::Reorg([(model, resolver)].into());
    }
    ctx.radix_tree_prefix_provider = Some(RadixTreePrefixProvider::new(tree.clone(), oracle));
    let (url, server) = serve(build_router(Arc::new(ctx))).await;
    TestRouter {
        tree,
        url,
        server,
        client: reqwest::Client::new(),
    }
}

async fn serve(app: Router) -> (String, JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (url, server)
}
const READ: &str = "prepare";
const PIN: &str = "keep";
const TOKENS: [u32; 4] = [1, 2, 3, 4];

async fn within<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(3), future)
        .await
        .expect("request or poll timed out")
}

async fn poll<T>(mut check: impl AsyncFnMut() -> Option<T>) -> T {
    within(async {
        loop {
            if let Some(value) = check().await {
                return value;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
}

impl TestRouter {
    fn post(&self, path: &str, body: Value) -> reqwest::RequestBuilder {
        self.client.post(format!("{}{path}", self.url)).json(&body)
    }

    fn control(&self, body: Value) -> reqwest::RequestBuilder {
        self.post("/v1/kv/control", body)
            .bearer_auth("test-control")
    }

    async fn api(&self, body: Value) -> Value {
        control_data(self.control(body)).await
    }

    fn generate(&self, task: &Value, revision: u64, ids: &[u32]) -> reqwest::RequestBuilder {
        self.post(
            "/generate",
            json!({"input_ids":ids,"kv_context":context(task, revision)}),
        )
    }

    async fn drained(&self, task: &Value, message: &str) {
        poll(async || {
            (self.operation("query", task, message).await["quiescent"] == true).then_some(())
        })
        .await;
    }

    async fn operation(&self, kind: &str, task: &Value, message: &str) -> Value {
        self.api(operation(kind, task, message)).await
    }

    async fn event(&self, task: &Value, event: &str, revision: u64) -> Value {
        self.api(lifecycle(task, event, revision)).await
    }

    async fn completed(&self, task: &Value, message: &str) -> Value {
        poll(async || {
            let view = self.operation("query", task, message).await;
            (op(&view)["result"]["update"]["status"] == "completed").then_some(view)
        })
        .await
    }
}

fn task(id: &str) -> Value {
    json!({"session_id":id,"incarnation":"task-1"})
}

fn context(task: &Value, revision: u64) -> Value {
    let mut context = json!({"branch_id":"main","revision":revision,"branch_revision":revision,
        "request_id":"r","request_incarnation":format!("request-{revision}")});
    context
        .as_object_mut()
        .unwrap()
        .extend(task.as_object().unwrap().clone());
    context
}

fn lifecycle(task: &Value, event: &str, revision: u64) -> Value {
    json!({"kind":"session_event","event":event,"task":task,"revision":revision,"event_id":event})
}

fn operation(kind: &str, task: &Value, message: &str) -> Value {
    json!({"kind":kind,"task":task,"message_id":message})
}

fn prefix(tokens: &[u32]) -> Value {
    json!({"kind":"prefix","compatibility":{"namespace":"weights-v1","cache_salt":null,"layout_id":"full:p1",
        "page_size":1,"components":["full"],"hash_scheme":"sglang.sha256.u32le.i64.v1"},
        "start_token":0,"end_token":tokens.len(),"token_ids":tokens})
}

fn prefetch(task: &Value, message: &str, target: Value, engine: &Engine) -> Value {
    json!({"kind":"submit","task":task,"message_id":message,"action":"sglang.prefetch","target":target,
        "worker_url":engine.url,"source":{"tier":"storage"},"destination":{"tier":"host"}})
}

fn pin(task: &Value, target: Value, priority: i32) -> Value {
    json!({"kind":"submit","task":task,"message_id":PIN,"action":"sglang.pin","target":target,
        "location":{"tier":"host"},"mode":"acquire","claim_id":PIN,"revision":1,"priority":priority})
}

fn action(command: &Value) -> &Value {
    &command["envelope"]["actions"][0]
}

fn op(view: &Value) -> &Value {
    &view["operations"][0]
}

fn gated_config() -> OrchestrationConfig {
    OrchestrationConfig {
        rpc_timeout_ms: 8_000,
        ..orchestration()
    }
}

async fn json_reply(request: reqwest::RequestBuilder) -> Value {
    within(request.send()).await.unwrap().json().await.unwrap()
}

async fn control_data(request: reqwest::RequestBuilder) -> Value {
    let mut reply = json_reply(request).await;
    assert_eq!(reply["success"], true, "{reply}");
    reply["data"].take()
}

async fn inference_ok(request: reqwest::RequestBuilder) -> reqwest::Response {
    within(request.send())
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
}

#[tokio::test]
async fn passive_association_drives_lifecycle_actions_and_request_unbinding() {
    let engine = Engine::start().await;
    let router = router(&engine).await;
    let task = task("chat");
    router.event(&task, "task_started", 0).await;
    inference_ok(router.generate(&task, 1, &TOKENS)).await;
    {
        let state = engine.state();
        assert_eq!(state.inference[0]["input_ids"], json!(TOKENS));
        assert!(state.inference[0].get("kv_context").is_none());
        assert!(state.commands.is_empty());
    }
    for (event, revision, action_type, source, destination) in [
        ("tool_wait", 2, "sglang.demote", "host", "storage"),
        ("prepare", 3, "sglang.prefetch", "storage", "host"),
        ("resume", 4, "sglang.prefetch", "storage", "host"),
    ] {
        let mut body = lifecycle(&task, event, revision);
        body["pressure"] = json!(true);
        body["worker_url"] = json!(engine.url);
        let request = || {
            router
                .post("/v1/kv/session/events", body.clone())
                .bearer_auth("test-control")
        };
        control_data(request()).await;
        let receipt = router.completed(&task, event).await;
        assert_eq!(control_data(request()).await, receipt);
        let state = engine.state();
        let dispatched = state
            .commands
            .iter()
            .map(action)
            .rfind(|a| a["action_type"] == action_type)
            .unwrap();
        assert_eq!(dispatched["payload"]["source"]["tier"], source);
        assert_eq!(dispatched["payload"]["destination"]["tier"], destination);
        assert_eq!(dispatched["payload"]["target"]["token_ids"], json!(TOKENS));
    }

    let mut unbind = lifecycle(&task, "request_finished", 5);
    unbind["request_id"] = json!("r");
    unbind["request_incarnation"] = json!("request-1");
    assert_eq!(router.api(unbind).await["task_state"], "active");
    let target = json!({"kind":"request","request_id":"r","request_incarnation":"request-1"});
    let rejected = json_reply(router.control(prefetch(&task, "unbound", target, &engine))).await;
    assert_eq!(rejected["error"]["reason"], "unknown request");
    let ended = lifecycle(&task, "task_finished", 6);
    let receipt = router.api(ended.clone()).await;
    assert_eq!(receipt["state"], "cleanup_requested");
    assert_eq!(router.api(ended.clone()).await, receipt);
    let mut conflict = ended;
    conflict["cascade"] = json!(true);
    assert_eq!(
        json_reply(router.control(conflict)).await["error"]["code"],
        "conflict"
    );
    let rejected =
        json_reply(router.control(prefetch(&task, "inactive", json!(null), &engine))).await;
    assert_eq!(rejected["error"]["reason"], "task_started required");
}

#[tokio::test]
async fn responses_conversion_strips_metadata_and_associates_rendered_tokens() {
    let engine = Engine::start().await;
    let router = router(&engine).await;
    let task = task("response");
    router.event(&task, "task_started", 0).await;
    let body = json!({"model":MODEL,"input":"reply OK","kv_context":context(&task, 1)});
    let response = inference_ok(router.post("/v1/responses", body)).await;
    let response: Value = response.json().await.unwrap();
    assert_eq!(response["object"], "response");
    assert_eq!(response["output"][0]["content"][0]["text"], "ok");
    {
        let state = engine.state();
        assert_eq!(state.inference[0]["messages"][0]["content"], "reply OK");
        assert!(state.inference[0].get("kv_context").is_none());
    }
    let target = json!({"kind":"request","request_id":"r","request_incarnation":"request-1"});
    let receipt = router.api(prefetch(&task, READ, target, &engine)).await;
    assert!(
        receipt["known_scope"][0]["controlled_end"]
            .as_u64()
            .unwrap()
            > 0
    );
    router.completed(&task, READ).await;
}

#[tokio::test]
async fn long_input_prefetch_is_clipped_asynchronously_and_worker_url_requires_control_auth() {
    let engine = Engine::start().await;
    let delay = Arc::new(Delay::default());
    engine.state().page_size = Some(96);
    let router = router_with(&[&engine], false, gated_config()).await;
    let task = task("long");
    router.event(&task, "task_started", 0).await;
    for credential in [None, Some("Bearer wrong")] {
        let mut request = router.post("/generate", json!({"input_ids":TOKENS}));
        if let Some(credential) = credential {
            request = request.header("x-kv-control-authorization", credential);
        }
        assert!(!inference_ok(request)
            .await
            .headers()
            .contains_key("x-sgl-worker-url"));
    }
    engine.state().delayed_submit = Some(delay.clone());
    let ids: Vec<u32> = (0..70_000).collect();
    let response = inference_ok(
        router
            .generate(&task, 1, &ids)
            .header("x-kv-control-authorization", "Bearer test-control"),
    )
    .await;
    assert_eq!(response.headers()["x-sgl-worker-url"], engine.url);
    delay.entered().await;
    const END: usize = 65_472;
    {
        let state = engine.state();
        assert_eq!(state.inference.last().unwrap()["input_ids"], json!(ids));
        assert!(state.inference.last().unwrap().get("kv_context").is_none());
        let target = &action(&state.commands[0])["payload"]["target"];
        assert_eq!(target["end_token"], END);
        assert_eq!(target["token_ids"], json!(ids[..END]));
    }
    delay.unblock();
    let view = router
        .api(prefetch(
            &task,
            "inspect",
            json!({"kind":"branch","branch_id":"main"}),
            &engine,
        ))
        .await;
    assert_eq!(view["known_scope"][0]["controlled_end"], END);
    assert_eq!(view["known_scope"][0]["original_end"], ids.len());
}

#[tokio::test]
async fn cascade_releases_pins_and_retries_unconfirmed_cleanup() {
    for (batched, missing, retry) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let engine = Engine::start().await;
        {
            let mut state = engine.state();
            state.pin_missing = missing;
            state.include_claim = batched;
        }
        let router = router(&engine).await;
        let parent = task("parent");
        let child = task("child");
        router.event(&parent, "task_started", 0).await;
        let mut start = lifecycle(&child, "task_started", 0);
        start["parent"] = parent.clone();
        router.api(start).await;
        router.api(pin(&child, prefix(&TOKENS), 3)).await;
        poll(async || {
            let engine_observed = {
                let state = engine.state();
                state
                    .commands
                    .iter()
                    .any(|c| c["include_claim_id"].is_string())
                    && (batched || state.commands.iter().any(|c| c["kind"] == "claim"))
            };
            let view = router.operation("query", &child, PIN).await;
            (engine_observed && (missing || op(&view)["claim"]["active"] == true)).then_some(())
        })
        .await;
        if batched {
            assert!(!engine.state().commands.iter().any(|c| c["kind"] == "claim"));
        }
        if retry {
            let mut state = engine.state();
            state.fail_claim = true;
            state.fail_release_once = true;
        }
        let previous_lookups = engine
            .state()
            .commands
            .iter()
            .filter(|c| c["kind"] == "claim")
            .count();
        let mut end = lifecycle(&parent, "task_finished", 1);
        end["cascade"] = json!(true);
        let ended = router.api(end).await;
        let tasks = ended["tasks"].as_array().unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0]["session_id"], parent["session_id"]);
        assert_eq!(tasks[1]["session_id"], child["session_id"]);
        assert_eq!(ended["claims"].as_array().unwrap().len(), 1);
        if retry {
            poll(async || {
                let view = router.operation("query", &child, PIN).await;
                (view["quiescent"] == false
                    && op(&view)["error"]
                        .as_str()
                        .is_some_and(|e| e.contains("unavailable")))
                .then_some(())
            })
            .await;
            assert!(engine.has_active_claim());
            engine.state().fail_claim = false;
        }
        router.drained(&child, PIN).await;
        assert!(!engine.has_active_claim());
        let state = engine.state();
        let payloads: Vec<_> = state
            .commands
            .iter()
            .filter(|c| c["kind"] == "submit")
            .map(|c| &action(c)["payload"])
            .collect();
        assert_eq!(
            payloads.len(),
            if missing {
                1
            } else if retry {
                3
            } else {
                2
            }
        );
        for release in &payloads[1..] {
            assert_eq!(release["mode"], "release");
            assert_eq!(release["claim_id"], payloads[0]["claim_id"]);
            assert_eq!(release["revision"], 2);
            assert!(release.get("priority").is_none());
        }
        assert!(
            state
                .commands
                .iter()
                .filter(|c| c["kind"] == "claim")
                .count()
                > previous_lookups
        );
    }
}

#[tokio::test]
async fn explicit_renew_and_release_target_the_same_engine_claim() {
    let engine = Engine::start().await;
    engine.state().include_claim = true;
    let mut config = orchestration();
    config.limits.max_claims = 1;
    let router = router_with(&[&engine], false, config).await;
    let task = task("explicit-pin");
    router.event(&task, "task_started", 0).await;
    let mut command = pin(&task, prefix(&TOKENS), 5);
    router.api(command.clone()).await;
    router.completed(&task, PIN).await;
    let mut extra = pin(&task, prefix(&TOKENS), 5);
    extra["message_id"] = json!("new-pin");
    extra["claim_id"] = json!("independent-pin");
    assert_eq!(
        router.control(extra.clone()).send().await.unwrap().status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    command["message_id"] = json!("renew");
    command["mode"] = json!("renew");
    command["revision"] = json!(2);
    router.api(command.clone()).await;
    router.completed(&task, "renew").await;
    command["message_id"] = json!("release");
    command["mode"] = json!("release");
    command["revision"] = json!(3);
    command.as_object_mut().unwrap().remove("priority");
    router.api(command).await;
    router.completed(&task, "release").await;
    assert_eq!(
        router.operation("query", &task, PIN).await["released"],
        true
    );
    assert_eq!(
        router.operation("query", &task, "renew").await["released"],
        true
    );
    {
        let state = engine.state();
        assert_eq!(state.claims.len(), 1);
        assert_eq!(state.claims.values().next().unwrap()["revision"], 3);
        assert_eq!(state.claims.values().next().unwrap()["state"], "released");
    }
    router.api(extra).await;
    router.completed(&task, "new-pin").await;
}

#[tokio::test]
async fn only_confirmed_epoch_replacement_marks_owner_lost() {
    let engine = Engine::start().await;
    engine.state().running = true;
    let router = router(&engine).await;
    let task = task("owner");
    router.event(&task, "task_started", 0).await;
    router
        .api(prefetch(&task, READ, prefix(&TOKENS), &engine))
        .await;
    let running = poll(async || {
        let view = router.operation("query", &task, READ).await;
        (op(&view)["result"]["update"]["status"] == "running").then_some(view)
    })
    .await;
    {
        let mut state = engine.state();
        state.fail_capabilities = true;
        state.epoch = "epoch-2".into();
    }
    poll(async || {
        let view = router.operation("query", &task, READ).await;
        assert_eq!(op(&view)["owner_lost"], false);
        assert_eq!(view["quiescent"], false);
        op(&view)["error"]
            .as_str()
            .is_some_and(|e| e.contains("stale_epoch"))
            .then_some(())
    })
    .await;
    let owners = router.api(json!({"kind":"feedback"})).await;
    assert_eq!(owners["owners"][0]["engine_epoch"], "epoch-1");
    engine.state().fail_capabilities = false;
    let lost = poll(async || {
        let view = router.operation("query", &task, READ).await;
        (op(&view)["owner_lost"] == true).then_some(view)
    })
    .await;
    assert_eq!(lost["quiescent"], true);
    assert_eq!(op(&lost)["result"], op(&running)["result"]);
}

#[tokio::test]
async fn changed_route_cancels_only_obsolete_prefetch_on_the_old_worker() {
    for legacy_paths in [false, true] {
        let old = Engine::start().await;
        let new = Engine::start().await;
        {
            let mut state = old.state();
            state.running = true;
            state.legacy_paths = legacy_paths;
        }
        let router = router_with(&[&old, &new], false, orchestration()).await;
        let task = task("moving");
        router.event(&task, "task_started", 0).await;
        let blocks = compute_block_hashes(&TOKENS, 1);
        let old_id = KvWorkerId::new(old.url.clone(), 0);
        router.tree.insert(&old_id, None, &blocks);
        inference_ok(router.generate(&task, 1, &TOKENS)).await;
        router
            .api(prefetch(&task, READ, prefix(&TOKENS), &old))
            .await;
        poll(async || {
            let view = router.operation("query", &task, READ).await;
            (op(&view)["result"]["update"]["status"] == "running").then_some(())
        })
        .await;
        router.tree.remove(&old_id, &blocks);
        router
            .tree
            .insert(&KvWorkerId::new(new.url.clone(), 0), None, &blocks);
        inference_ok(router.generate(&task, 2, &TOKENS)).await;
        router.drained(&task, READ).await;
        let view = router.operation("query", &task, READ).await;
        assert_eq!(op(&view)["cancel_requested"], true);
        assert_eq!(op(&view)["result"]["update"]["status"], "cancelled");
        assert_eq!(
            old.state()
                .commands
                .iter()
                .filter(|c| c["kind"] == "cancel")
                .count(),
            1
        );
        assert_eq!(new.state().inference.len(), 1);
        assert!(new.state().commands.is_empty());
    }
}

#[tokio::test]
async fn slow_discovery_and_control_rpcs_do_not_block_a_healthy_worker() {
    for reorg in [false, true] {
        let slow = Engine::start().await;
        let fast = Engine::start().await;
        let discovery = Arc::new(Delay::default());
        let submit = Arc::new(Delay::default());
        {
            let mut state = slow.state();
            state.delayed_capabilities = Some(discovery.clone());
            state.delayed_submit = Some(submit.clone());
        }
        let router = router_with(&[&slow, &fast], reorg, gated_config()).await;
        let slow_task = task("slow");
        let fast_task = task("fast");
        router.event(&slow_task, "task_started", 0).await;
        router.event(&fast_task, "task_started", 0).await;
        router.tree.insert(
            &KvWorkerId::new(fast.url.clone(), 0),
            None,
            &compute_block_hashes(&TOKENS, 1),
        );
        let healthy = async |id| {
            router
                .api(prefetch(&fast_task, id, prefix(&TOKENS), &fast))
                .await;
            assert_eq!(
                op(&router.completed(&fast_task, id).await)["worker_url"],
                fast.url
            );
            inference_ok(router.post("/generate", json!({"input_ids":TOKENS}))).await;
        };
        let during_discovery = async {
            discovery.entered().await;
            healthy("during-discovery").await;
            discovery.unblock();
        };
        let (view, ()) = tokio::join!(
            router.api(prefetch(&slow_task, READ, prefix(&TOKENS), &slow)),
            during_discovery,
        );
        assert_eq!(op(&view)["worker_url"], slow.url);
        submit.entered().await;
        healthy("during-submit").await;
        submit.unblock();
        router.completed(&slow_task, READ).await;
        assert_eq!(fast.state().inference.len(), 2);
    }
}

#[tokio::test]
async fn terminal_intents_expire_automatically_and_capacity_stays_bounded() {
    let engine = Engine::start().await;
    let cfg = OrchestrationConfig {
        max_operations: 2,
        operation_ttl_ms: 600,
        ..orchestration()
    };
    let router = router_with(&[&engine], false, cfg).await;
    let task = task("bounded");
    router.event(&task, "task_started", 0).await;
    let first = prefetch(&task, "first", prefix(&TOKENS), &engine);
    let second = prefetch(&task, "second", prefix(&TOKENS), &engine);
    router.api(first.clone()).await;
    router.api(second).await;
    let first_receipt = router.completed(&task, "first").await;
    let second_receipt = router.completed(&task, "second").await;
    assert_ne!(
        op(&first_receipt)["child_id"],
        op(&second_receipt)["child_id"]
    );
    assert_eq!(
        op(&first_receipt)["result"]["public_result"]["ready_scope"][0]["coverage"]["end_token"],
        4
    );
    assert_eq!(router.api(first.clone()).await, first_receipt);
    let mut conflict = first;
    conflict["ttl_ms"] = json!(100);
    assert_eq!(
        json_reply(router.control(conflict)).await["error"]["code"],
        "conflict"
    );

    let third = prefetch(&task, "third", prefix(&TOKENS), &engine);
    assert_eq!(
        router.control(third.clone()).send().await.unwrap().status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    poll(async || {
        let view = json_reply(router.control(operation("query", &task, "first"))).await;
        (view["error"]["reason"] == "unknown intent").then_some(())
    })
    .await;
    poll(async || {
        let reply = json_reply(router.control(third.clone())).await;
        (reply["success"] == true).then_some(())
    })
    .await;
    router.completed(&task, "third").await;
}

#[tokio::test]
async fn completed_request_prefetch_makes_room_at_admission() {
    let engine = Engine::start().await;
    let router = router_with(
        &[&engine],
        false,
        OrchestrationConfig {
            max_operations: 1,
            ..orchestration()
        },
    )
    .await;
    let task = task("opportunistic");
    router.event(&task, "task_started", 0).await;
    inference_ok(
        router
            .generate(&task, 1, &TOKENS)
            .header("x-kv-control-authorization", "Bearer test-control"),
    )
    .await;
    poll(async || (!engine.state().operations.is_empty()).then_some(())).await;
    let submit = prefetch(&task, "explicit", prefix(&TOKENS), &engine);
    poll(async || {
        let reply = json_reply(router.control(submit.clone())).await;
        (reply["success"] == true).then_some(())
    })
    .await;
    router.completed(&task, "explicit").await;
}

fn policy_orchestration(cap_tokens: u64) -> OrchestrationConfig {
    serde_json::from_value(json!({
        "caller_id": "trusted-router",
        "control_bearer": "test-control",
        "queue_capacity": 32,
        "max_operations": 64,
        "max_workers": 4,
        "max_engine_bytes": 1048576,
        "rpc_timeout_ms": 1000,
        "poll_ms": 20,
        "operation_ttl_ms": 10000,
        "limits": {
            "max_sessions": 16,
            "max_branches": 32,
            "max_requests": 64,
            "max_token_material_bytes": 1048576,
            "max_claims": 32,
            "max_intents": 64,
            "max_identifier_bytes": 128,
            "max_components": 8
        },
        "policy": {
            "fallback_host_capacity_tokens": cap_tokens,
            "lead_margin_ms": 20,
            "prefetch_overhead_ms": 10,
            "demote_overhead_ms": 10,
            "use_hold_floor_ms": 10,
            "initial_prefetch_tokens_per_sec": 100,
            "l2_loadback_tokens_per_sec": 1000,
            "default_wait_ms": 600
        }
    }))
    .unwrap()
}

fn submit_actions(engine: &Engine, action_type: &str) -> Vec<Vec<u32>> {
    engine
        .state()
        .commands
        .iter()
        .filter(|c| c["kind"] == "submit" && action(c)["action_type"] == action_type)
        .filter_map(|c| {
            serde_json::from_value::<Vec<u32>>(action(c)["payload"]["target"]["token_ids"].clone())
                .ok()
        })
        .collect()
}

#[tokio::test]
async fn gpu_resident_demote_deferred() {
    let engine = Engine::start().await;
    let toks_a = [10, 11, 12, 13];
    let toks_b = [20, 21, 22, 23];
    engine.state().demote_overrides.insert(
        toks_b.to_vec(),
        (
            "deferred".into(),
            vec![],
            vec!["source_gpu_resident".into()],
        ),
    );
    // Pool holds 4 tokens; A (4) + B (4) = 8 > 4.
    let router = router_with(&[&engine], false, policy_orchestration(4)).await;
    let task_a = task("gpu-a");
    let task_b = task("gpu-b");
    router.event(&task_a, "task_started", 0).await;
    router.event(&task_b, "task_started", 0).await;
    inference_ok(router.generate(&task_a, 1, &toks_a)).await;
    inference_ok(router.generate(&task_b, 1, &toks_b)).await;

    router
        .api(json!({
            "kind": "session_event", "event": "tool_wait", "task": task_a,
            "revision": 2, "event_id": "tw-a", "expected_wait_ms": 400
        }))
        .await;
    router
        .api(json!({
            "kind": "session_event", "event": "tool_wait", "task": task_b,
            "revision": 2, "event_id": "tw-b", "expected_wait_ms": 2500
        }))
        .await;

    // Router tries DEMOTE on B first (longest wait); once B reports `source_gpu_resident` (0 reclaimed),
    // Router must NOT spin retrying DEMOTE on B and instead demote A (or fall back cleanly).
    poll(async || {
        let demotes = submit_actions(&engine, "sglang.demote");
        (demotes.contains(&toks_b.to_vec()) && demotes.contains(&toks_a.to_vec())).then_some(())
    })
    .await;

    tokio::time::sleep(Duration::from_millis(80)).await;
    let b_demote_count = submit_actions(&engine, "sglang.demote")
        .into_iter()
        .filter(|t| t == &toks_b)
        .count();
    assert_eq!(
        b_demote_count, 1,
        "GPU-resident branch B must not be retried in a tight loop"
    );
}

#[tokio::test]
async fn partial_demote_reclamation() {
    let engine = Engine::start().await;
    let toks_1 = [1, 1, 1, 1];
    let toks_2 = [2, 2, 2, 2];
    let toks_3 = [3, 3, 3, 3];
    // S3 (4 tokens) only reclaims its 2-token leaf `[2..4]` due to `structural_dependency`!
    engine.state().demote_overrides.insert(
        toks_3.to_vec(),
        (
            "partial".into(),
            vec![(2, 4)],
            vec!["structural_dependency".into()],
        ),
    );
    // Pool capacity = 8 tokens. S1 (4) + S2 (4) + S3 (4) = 12 tokens => deficit = 4 tokens!
    let router = router_with(&[&engine], false, policy_orchestration(8)).await;
    let s1 = task("part-1");
    let s2 = task("part-2");
    let s3 = task("part-3");
    for s in [&s1, &s2, &s3] {
        router.event(s, "task_started", 0).await;
    }
    // S1 (4 tokens <= 8) and S2 (4 + 4 = 8 <= 8) fit in host without eviction.
    inference_ok(router.generate(&s1, 1, &toks_1)).await;
    router
        .api(json!({"kind":"session_event","event":"tool_wait","task":s1,"revision":2,"event_id":"w1","expected_wait_ms":800}))
        .await;
    inference_ok(router.generate(&s2, 1, &toks_2)).await;
    router
        .api(json!({"kind":"session_event","event":"tool_wait","task":s2,"revision":2,"event_id":"w2","expected_wait_ms":2000}))
        .await;
    // Now S3 arrives (4 + 4 + 4 = 12 > 8 => deficit = 4 tokens).
    inference_ok(router.generate(&s3, 1, &toks_3)).await;
    router
        .api(json!({"kind":"session_event","event":"tool_wait","task":s3,"revision":2,"event_id":"w3","expected_wait_ms":4000}))
        .await;

    // Because S3 only freed 2 of the 4 needed tokens, Router MUST continue and also demote S2,
    // while keeping urgent S1 pinned in host!
    poll(async || {
        let demotes = submit_actions(&engine, "sglang.demote");
        (demotes.contains(&toks_3.to_vec()) && demotes.contains(&toks_2.to_vec())).then_some(())
    })
    .await;
    let demotes = submit_actions(&engine, "sglang.demote");
    assert!(
        !demotes.contains(&toks_1.to_vec()),
        "urgent S1 must remain retained in host"
    );
}

#[tokio::test]
async fn stale_prefetch_after_resume() {
    let engine = Engine::start().await;
    let toks_fast = [5, 6, 7, 8];
    let toks_slow = [9, 10, 11, 12];
    let router = router_with(&[&engine], false, policy_orchestration(4)).await;
    let fast = task("fast-s");
    let slow = task("slow-s");
    router.event(&fast, "task_started", 0).await;
    router.event(&slow, "task_started", 0).await;
    inference_ok(router.generate(&fast, 1, &toks_fast)).await;
    inference_ok(router.generate(&slow, 1, &toks_slow)).await;

    router
        .api(json!({"kind":"session_event","event":"tool_wait","task":fast,"revision":2,"event_id":"wf","expected_wait_ms":150}))
        .await;
    router
        .api(json!({"kind":"session_event","event":"tool_wait","task":slow,"revision":2,"event_id":"ws","expected_wait_ms":600}))
        .await;

    // Wait for `slow` to be demoted (which arms a deferred JIT prefetch around ~450ms).
    poll(async || {
        submit_actions(&engine, "sglang.demote")
            .contains(&toks_slow.to_vec())
            .then_some(())
    })
    .await;

    // Before the deferred prefetch fires, `slow` resumes early with an updated branch prefix!
    let updated_slow = [9, 10, 11, 12, 13, 14];
    inference_ok(router.generate(&slow, 3, &updated_slow)).await;

    // Wait well past the 600ms window and verify the disarmed timer never prefetched `toks_slow`!
    tokio::time::sleep(Duration::from_millis(650)).await;
    let prefetches = submit_actions(&engine, "sglang.prefetch");
    assert!(
        !prefetches.contains(&toks_slow.to_vec()),
        "stale deferred prefetch must not fire after branch resumed and advanced revision"
    );
}

#[tokio::test]
async fn marginal_retention_demotes_and_jit_prefetches_with_learned_tool_waits() {
    let engine = Engine::start().await;
    // Live `capacity` RPC advertises 4 total host tokens.
    engine.state().capacity_reply = Some(json!({
        "operations": {"active": 0},
        "storage_reads": {
            "native_host_capacity_tokens": 4,
            "native_host_available_tokens": 4,
            "native_loaded_tokens": 0,
            "native_restore_seconds": 0.0
        },
        "protection": {"active_claims": 0, "protected_tokens": 0}
    }));

    let router = router_with(&[&engine], false, policy_orchestration(4)).await;
    let learner = task("learner");
    router.event(&learner, "task_started", 0).await;

    // Train `"tool_name": "web_crawl"` with two ~380ms observed tool waits (no `expected_wait_ms`!).
    for turn in 0..2u64 {
        let base_rev = turn * 2 + 1;
        inference_ok(router.generate(&learner, base_rev, &[31, 32, 33, 34])).await;
        router
            .api(json!({
                "kind": "session_event", "event": "tool_wait", "task": learner,
                "revision": base_rev + 1, "event_id": format!("learn-{turn}"),
                "tool_name": "web_crawl"
            }))
            .await;
        tokio::time::sleep(Duration::from_millis(380)).await;
    }
    // Complete the 2nd observed interval.
    inference_ok(router.generate(&learner, 5, &[31, 32, 33, 34])).await;

    // Now introduce a competing urgent session `urgent` (`expected_wait_ms = 120ms`) and set live free=0!
    let urgent = task("urgent");
    router.event(&urgent, "task_started", 0).await;
    inference_ok(router.generate(&urgent, 1, &[41, 42, 43, 44])).await;
    engine.state().capacity_reply = Some(json!({
        "operations": {"active": 0},
        "storage_reads": {
            "native_host_capacity_tokens": 4,
            "native_host_available_tokens": 0,
            "native_loaded_tokens": 4,
            "native_restore_seconds": 0.04
        },
        "protection": {"active_claims": 0, "protected_tokens": 0}
    }));

    router
        .api(json!({
            "kind": "session_event", "event": "tool_wait", "task": urgent,
            "revision": 2, "event_id": "u-wait", "expected_wait_ms": 120
        }))
        .await;
    // `learner` enters `tool_wait` ONLY passing `"tool_name": "web_crawl"` (predicted ~380ms > 120ms)!
    router
        .api(json!({
            "kind": "session_event", "event": "tool_wait", "task": learner,
            "revision": 6, "event_id": "l-wait", "tool_name": "web_crawl"
        }))
        .await;

    // 1. `learner` (predicted ~380ms) is demoted while `urgent` (120ms) is kept with PIN.
    poll(async || {
        submit_actions(&engine, "sglang.demote")
            .contains(&vec![31, 32, 33, 34])
            .then_some(())
    })
    .await;

    // Simulate `urgent` finishing and freeing the 4 host tokens on the Engine so `learner`'s
    // timed JIT prefetch has room before ~380ms!
    engine.state().capacity_reply = Some(json!({
        "operations": {"active": 0},
        "storage_reads": {
            "native_host_capacity_tokens": 4,
            "native_host_available_tokens": 4,
            "native_loaded_tokens": 4,
            "native_restore_seconds": 0.04
        },
        "protection": {"active_claims": 0, "protected_tokens": 0}
    }));

    // 2. Router automatically fires timed `sglang.prefetch` for `learner` using learned wait time!
    poll(async || {
        submit_actions(&engine, "sglang.prefetch")
            .contains(&vec![31, 32, 33, 34])
            .then_some(())
    })
    .await;
    assert!(engine.state().capacity_queries >= 1);
}

#[tokio::test]
async fn gpu_unpublished_demote_backs_off_without_prefetching() {
    let engine = Engine::start().await;
    let toks_a = [61, 62, 63, 64];
    let toks_b = [71, 72, 73, 74];
    engine
        .state()
        .demote_overrides
        .insert(toks_b.to_vec(), ("missing".into(), vec![], vec![]));
    engine
        .state()
        .demote_reasons
        .insert(toks_b.to_vec(), "Host source is not fully published".into());

    let router = router_with(&[&engine], false, policy_orchestration(4)).await;
    let task_a = task("unpub-a");
    let task_b = task("unpub-b");
    router.event(&task_a, "task_started", 0).await;
    router.event(&task_b, "task_started", 0).await;
    inference_ok(router.generate(&task_a, 1, &toks_a)).await;
    inference_ok(router.generate(&task_b, 1, &toks_b)).await;

    router
        .api(json!({
            "kind": "session_event", "event": "tool_wait", "task": task_a,
            "revision": 2, "event_id": "tw-a", "expected_wait_ms": 400
        }))
        .await;
    router
        .api(json!({
            "kind": "session_event", "event": "tool_wait", "task": task_b,
            "revision": 2, "event_id": "tw-b", "expected_wait_ms": 2500
        }))
        .await;

    // Router tries DEMOTE on B; seeing `"Host source is not fully published"`, it treats B as
    // GPU-L1-only (backing off 400ms, keeping host residency intact so no bogus PREFETCH fires,
    // and NOT unnecessarily evicting Host-L2 branch A which now fits within capacity = 4).
    poll(async || {
        submit_actions(&engine, "sglang.demote")
            .contains(&toks_b.to_vec())
            .then_some(())
    })
    .await;
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(
        !submit_actions(&engine, "sglang.prefetch").contains(&toks_b.to_vec()),
        "GPU-unpublished branch B must not be misclassified as cold L3 and prefetched"
    );
    assert!(
        !submit_actions(&engine, "sglang.demote").contains(&toks_a.to_vec()),
        "Host-L2 branch A fits once GPU-unpublished B is excluded from Host L2 occupancy"
    );
    let b_demotes = submit_actions(&engine, "sglang.demote")
        .into_iter()
        .filter(|t| t == &toks_b)
        .count();
    assert_eq!(
        b_demotes, 1,
        "GPU-unpublished branch B must back off instead of retrying demote in a tight loop"
    );
}

#[tokio::test]
async fn lazy_eviction_unpins_and_jit_prefetches_when_headroom_exists() {
    let engine = Engine::start().await;
    let toks_cold = [81, 82, 83, 84];
    let toks_slow = [91, 92, 93, 94];
    // Live capacity reports 2 free host tokens (> reserve=0 => lazy_eviction=true),
    // which is too small for the 4-token cold branch while `slow` (4 tokens) stays kept.
    engine.state().capacity_reply = Some(json!({
        "operations": {"active": 0},
        "storage_reads": {
            "native_host_capacity_tokens": 8,
            "native_host_available_tokens": 2,
            "native_loaded_tokens": 4,
            "native_restore_seconds": 0.04
        },
        "protection": {"active_claims": 0, "protected_tokens": 0}
    }));

    let router = router_with(&[&engine], false, policy_orchestration(8)).await;
    let cold = task("lazy-cold");
    let slow = task("lazy-slow");
    router.event(&cold, "task_started", 0).await;
    router.event(&slow, "task_started", 0).await;
    inference_ok(router.generate(&cold, 1, &toks_cold)).await;
    inference_ok(router.generate(&slow, 1, &toks_slow)).await;

    // First, put `slow` into tool_wait so it acquires a host PIN while live headroom > reserve.
    router
        .api(json!({
            "kind": "session_event", "event": "tool_wait", "task": slow,
            "revision": 2, "event_id": "tw-slow", "expected_wait_ms": 420
        }))
        .await;
    poll(async || {
        submit_actions(&engine, "sglang.pin")
            .contains(&toks_slow.to_vec())
            .then_some(())
    })
    .await;

    // Now `cold` enters tool_wait and is evicted from host (`pin_missing`), needing 4 tokens > 2 free.
    // With `lazy_eviction = true`, `slow` is unpinned (no eager `sglang.demote`) and JIT-prefetched.
    engine.state().pin_missing = true;
    router
        .api(json!({
            "kind": "session_event", "event": "tool_wait", "task": cold,
            "revision": 2, "event_id": "tw-cold", "expected_wait_ms": 180
        }))
        .await;

    poll(async || {
        let prefetches = submit_actions(&engine, "sglang.prefetch");
        (prefetches.contains(&toks_cold.to_vec()) && prefetches.contains(&toks_slow.to_vec()))
            .then_some(())
    })
    .await;
    assert!(
        !submit_actions(&engine, "sglang.demote").contains(&toks_slow.to_vec()),
        "lazy_eviction must not submit eager sglang.demote when live headroom exceeds reserve"
    );
}
