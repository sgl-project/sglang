// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Compare cache-policy input and the HTTP body received by the worker against
//! the same Python-generated prompts used in the Rust server intake tests.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use sgl_router::config::Config;
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry;
use sgl_router::policies::{Policy, SelectionContext};
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::state::kv_events::{BlockSizeOracle, HashTree};
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use sgl_router::workers::{EngineProfile, WireProtocol, Worker};
use sglang_processor::openai::OpenAiSettings;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;
use tower::ServiceExt;

use crate::common::cache_aware_fixture::{config, MODEL};
use crate::common::mock_worker::MockWorker;

fn build_ctx(url: String) -> Arc<AppContext> {
    context(url, config(), Some(OpenAiSettings::default()))
}

fn context(url: String, cfg: Config, settings: Option<OpenAiSettings>) -> Arc<AppContext> {
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    let spec = WorkerSpec {
        id: WorkerId(url.clone()),
        url,
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId(cfg.model.id.clone())],
        ..Default::default()
    };
    registry
        .add_with_cb(
            spec,
            None,
            EngineProfile {
                openai: settings.map(Arc::new),
                ..WireProtocol::default().into()
            },
        )
        .unwrap();
    // Use the configured tokenizer so the chat path can emit input_ids.
    let policies =
        Arc::new(build_registry(&cfg, Arc::new(HashTree::new()), BlockSizeOracle::new()).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies))
}

async fn send(ctx: Arc<AppContext>, body: Value) -> StatusCode {
    let app = build_router(ctx);
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    app.oneshot(req).await.unwrap().status()
}

fn captured(mock: &MockWorker) -> Value {
    let b = mock
        .captured
        .lock()
        .unwrap()
        .last_body
        .clone()
        .expect("worker captured a request body");
    serde_json::from_slice(&b).expect("captured body is valid JSON")
}

#[derive(Debug, Default)]
struct RoutingTokens(Mutex<Vec<Option<Vec<u32>>>>);

impl Policy for RoutingTokens {
    fn needs_request_tokens(&self) -> bool {
        true
    }

    fn select(&self, workers: &[Arc<Worker>], ctx: &SelectionContext<'_>) -> Option<Arc<Worker>> {
        self.0
            .lock()
            .unwrap()
            .push(ctx.request_tokens().map(<[u32]>::to_vec));
        workers.first().cloned()
    }
}

#[path = "../../../rust/sglang-processor/tests/fixtures/host_parity.rs"]
mod reference;
const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rust/sglang-processor/tests/fixtures/tiny-chat"
);

/// Capture the policy input from the actual selection, without invoking the tokenizer again.
#[tokio::test]
async fn policy_and_worker_use_python_prompt_ids() {
    let worker = MockWorker::start(vec![]).await;
    let fixture = reference::fixture("shared-jinja");
    let file = reference::tokenizer_file(&fixture, TINY).unwrap();
    let mut cfg = config();
    cfg.model.id = "model".into();
    cfg.model.tokenizer_path = Some(file.display().to_string());
    let ctx = context(
        worker.url.clone(),
        cfg,
        Some(OpenAiSettings {
            frontend: Some("rust".into()),
            ..Default::default()
        }),
    );
    let tokens = Arc::new(RoutingTokens::default());
    ctx.policies.insert(ModelId("model".into()), tokens.clone());
    for name in [
        "checkpoint_verbatim",
        "schema_pattern_declines",
        "text_parts_continuation",
    ] {
        let case = reference::case(&fixture, name);
        let mut request = case["request"].clone();
        request["model"] = "model".into();
        assert_eq!(send(ctx.clone(), request.clone()).await, StatusCode::OK);
        let selected = std::mem::take(&mut *tokens.0.lock().unwrap())
            .pop()
            .unwrap();
        let outgoing = captured(&worker);
        if case.get("render_fallback").is_some() {
            assert!(selected.is_none(), "{name}");
            assert!(outgoing.get("input_ids").is_none(), "{name}");
            assert_eq!(outgoing["messages"], request["messages"]);
            continue;
        }
        let ids = selected.expect(name);
        reference::assert_ids(&ids, case);
        if request["continue_final_message"] == true {
            assert!(outgoing.get("input_ids").is_none(), "{name}");
        } else {
            assert_eq!(outgoing["input_ids"], json!(ids), "{name}");
        }
        assert_eq!(outgoing["messages"], request["messages"], "{name}");
    }

    // A forwarding-eligible `AllText` chat (MiniMax-M3 with a tool regex schema)
    // that declines via `NeedsRenderFallback` records `outcome="ineligible"` with
    // 0 `ingress_tokenize_errors_total` alerts (mutating Fallback -> Failed flips
    // it to `tokenize_failed` and increments the error counter).
    let m3_dir = std::env::temp_dir().join(format!("m3-fallback-{}", std::process::id()));
    std::fs::create_dir_all(&m3_dir).unwrap();
    std::fs::copy(
        std::path::Path::new(TINY).join("tokenizer.json"),
        m3_dir.join("tokenizer.json"),
    )
    .unwrap();
    std::fs::write(
        m3_dir.join("config.json"),
        json!({"model_type": "minimax_m3_vl"}).to_string(),
    )
    .unwrap();
    std::fs::write(
        m3_dir.join("tokenizer_config.json"),
        json!({"chat_template": "{% if thinking_mode %}<mm:think>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"}).to_string(),
    )
    .unwrap();
    let mut m3_cfg = config();
    m3_cfg.model.id = "m3".into();
    m3_cfg.model.tokenizer_path = Some(m3_dir.join("tokenizer.json").display().to_string());
    let m3_ctx = context(
        worker.url.clone(),
        m3_cfg,
        Some(OpenAiSettings {
            frontend: Some("rust".into()),
            ..Default::default()
        }),
    );
    let _ = std::fs::remove_dir_all(&m3_dir);
    let mut declined = reference::case(&fixture, "schema_pattern_declines")["request"].clone();
    declined["model"] = "m3".into();
    assert_eq!(send(m3_ctx.clone(), declined).await, StatusCode::OK);
    assert!(captured(&worker).get("input_ids").is_none());
    let metrics = m3_ctx.metrics.render();
    assert!(
        metrics.contains(
            r#"sgl_router_input_ids_forwarding_total{model_id="m3",outcome="ineligible"} 1"#
        ),
        "{metrics}"
    );
    assert!(
        !metrics.contains("sgl_router_ingress_tokenize_errors_total{"),
        "{metrics}"
    );
}

#[tokio::test]
async fn retry_reuses_the_prepared_prompt() {
    #[derive(Debug)]
    struct RetryPolicy {
        failed_url: String,
        selections: Mutex<Vec<(usize, Vec<u32>)>>,
    }
    impl Policy for RetryPolicy {
        fn needs_request_tokens(&self) -> bool {
            true
        }
        fn select(
            &self,
            workers: &[Arc<Worker>],
            ctx: &SelectionContext<'_>,
        ) -> Option<Arc<Worker>> {
            let ids = ctx.request_tokens().unwrap();
            self.selections
                .lock()
                .unwrap()
                .push((ids.as_ptr() as usize, ids.to_vec()));
            workers
                .iter()
                .find(|w| w.url == self.failed_url)
                .or_else(|| workers.first())
                .cloned()
        }
    }
    let failed =
        MockWorker::start_returning_error(StatusCode::SERVICE_UNAVAILABLE, json!({"error":"busy"}))
            .await;
    let ok = MockWorker::start(vec![]).await;
    let mut cfg = config();
    cfg.model.id = "model".into();
    cfg.model.tokenizer_path = Some(format!("{TINY}/tokenizer.json"));
    cfg.proxy.max_attempts = 2.try_into().unwrap();
    let settings = OpenAiSettings::default();
    let ctx = context(failed.url.clone(), cfg, Some(settings.clone()));
    let spec = WorkerSpec {
        id: WorkerId(ok.url.clone()),
        url: ok.url.clone(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("model".into())],
        ..Default::default()
    };
    let profile = EngineProfile {
        openai: Some(Arc::new(settings)),
        ..WireProtocol::default().into()
    };
    ctx.registry.add_with_cb(spec, None, profile).unwrap();
    let policy = Arc::new(RetryPolicy {
        failed_url: failed.url.clone(),
        selections: Default::default(),
    });
    ctx.policies.insert(ModelId("model".into()), policy.clone());
    let fixture = reference::fixture("shared-jinja");
    let case = reference::case(&fixture, "checkpoint_verbatim");
    let mut request = case["request"].clone();
    request["model"] = "model".into();
    assert_eq!(send(ctx, request).await, StatusCode::OK);
    let selections = policy.selections.lock().unwrap();
    assert_eq!(selections.len(), 2);
    assert_eq!(selections[0], selections[1]);
    assert_eq!(captured(&failed)["input_ids"], case["token_ids"]);
    assert_eq!(captured(&ok)["input_ids"], case["token_ids"]);
}

#[tokio::test]
async fn incompatible_worker_settings_preserve_messages_and_caller_input_ids() {
    let mock = MockWorker::start(vec![]).await;
    let plain = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    let with_ids = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}], "input_ids": [7, 8]});
    let defaults = OpenAiSettings {
        frontend: Some("rust".into()),
        ..Default::default()
    };
    let differing = OpenAiSettings {
        reasoning_parser: Some("qwen3".into()),
        ..defaults.clone()
    };
    for (settings, second, expected_outcome) in [
        (
            OpenAiSettings {
                tool_call_parser: Some("deepseekv4".into()),
                ..defaults.clone()
            },
            None,
            "worker_chat_encoder_differs",
        ),
        (defaults, Some(differing), "engine_settings_differ"),
    ] {
        let ctx = context(mock.url.clone(), config(), Some(settings));
        if let Some(second_openai) = second {
            let spec = WorkerSpec {
                id: WorkerId("second-worker".into()),
                url: mock.url.clone(),
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId(MODEL.into())],
                ..Default::default()
            };
            let profile = EngineProfile {
                openai: Some(Arc::new(second_openai)),
                ..WireProtocol::default().into()
            };
            ctx.registry.add_with_cb(spec, None, profile).unwrap();
        }
        let selected = Arc::new(RoutingTokens::default());
        ctx.policies.insert(ModelId(MODEL.into()), selected.clone());
        assert_eq!(send(ctx.clone(), plain.clone()).await, StatusCode::OK);
        assert_eq!(*selected.0.lock().unwrap(), [None]);
        assert!(ctx
            .metrics
            .render()
            .contains(&format!("outcome=\"{expected_outcome}\"")));
        let outgoing = captured(&mock);
        assert!(outgoing.get("input_ids").is_none());
        assert_eq!(outgoing["messages"], plain["messages"]);

        // Caller-supplied `input_ids` remain available for cache-aware routing even on `scope.is_err()`.
        selected.0.lock().unwrap().clear();
        assert_eq!(send(ctx, with_ids.clone()).await, StatusCode::OK);
        assert_eq!(*selected.0.lock().unwrap(), [Some(vec![7, 8])]);
        assert_eq!(captured(&mock)["input_ids"], json!([7, 8]));
    }
}

#[tokio::test]
async fn multimodal_request_omits_input_ids() {
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx(mock.url.clone());
    for part in [
        json!({"type": "image_url", "image_url": "x"}),
        json!({"type": "input_image", "image_url": "x"}),
        json!({"type": "file", "file": {"file_data": "x"}}),
    ] {
        let status = send(
            ctx.clone(),
            json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": [part.clone()]}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{part}");

        let body = captured(&mock);
        assert!(
            body.get("input_ids").is_none(),
            "multimodal requests ({part}) must not forward input_ids; got {body}"
        );
    }
}

/// Caller-supplied `input_ids` are never re-rendered or replaced: a flat u32
/// array (empty included) drives routing, anything else yields no routing
/// tokens, and the body reaches the engine byte-for-byte for validation.
#[tokio::test]
async fn caller_input_ids_are_used_for_routing_and_preserved() {
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx(mock.url.clone());
    for (ids, expected) in [
        (json!([7, 8]), Some(vec![7, 8])),
        (json!([]), Some(vec![])),
        (json!([7, -1]), None),
        (json!("bad"), None),
    ] {
        let request = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "input_ids": ids,
        });
        let tokens = sgl_router::tokenizer::prompt::request_tokens_for(
            ctx.preprocessor.tokenizers(),
            &ModelId(MODEL.into()),
            &request,
        );
        assert!(!tokens.as_ref().is_some_and(|t| t.rendered_from_chat));
        assert_eq!(tokens.map(|t| t.ids), expected, "input_ids: {ids}");
        assert_eq!(
            send(Arc::clone(&ctx), request.clone()).await,
            StatusCode::OK
        );
        let mut forwarded = captured(&mock);
        let rid = forwarded
            .as_object_mut()
            .expect("a forwarded chat body is an object")
            .remove("rid");
        assert!(
            rid.as_ref()
                .and_then(Value::as_str)
                .is_some_and(crate::common::is_engine_shaped_rid),
            "plain mode must mint an abort rid; got {rid:?}",
        );
        assert_eq!(forwarded, request, "body must be forwarded untouched");
    }
    // Bypasses are not rendering failures.
    assert!(!ctx
        .metrics
        .render()
        .contains("sgl_router_ingress_tokenize_errors_total{"));
}

/// `input_ids: null` is the same as absent: the router renders and forwards.
#[tokio::test]
async fn null_input_ids_keep_normal_rendering() {
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx(mock.url.clone());
    let status = send(
        ctx,
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello there friend"}],
            "input_ids": null,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let body = captured(&mock);
    assert!(
        body["input_ids"].as_array().is_some_and(|a| !a.is_empty()),
        "null input_ids must not suppress rendering; got {body}"
    );
}
