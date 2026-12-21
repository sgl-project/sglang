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
    for (fixture_name, cases) in [
        (
            "shared-jinja",
            &["checkpoint_verbatim", "text_parts_continuation"][..],
        ),
        (
            "kimi-k3",
            &[
                "default",
                "kwargs_truncation",
                "long_input",
                "long_continuation",
                "nested_arguments",
            ],
        ),
        ("qwen3.5-9b", &["plain", "continued_parts", "late_system"]),
        ("legacy-bos", &["legacy_bos"]),
    ] {
        let fixture = reference::fixture(fixture_name);
        let Some(file) = reference::tokenizer_file(&fixture, TINY) else {
            continue;
        };
        let mut cfg = config();
        cfg.model.id = "model".into();
        cfg.model.tokenizer_path = Some(file.display().to_string());
        let ctx = context(
            worker.url.clone(),
            cfg,
            Some(OpenAiSettings {
                frontend: Some("rust".into()),
                chat_template: fixture["chat_template_name"].as_str().map(str::to_owned),
                ..Default::default()
            }),
        );
        let tokens = Arc::new(RoutingTokens::default());
        ctx.policies.insert(ModelId("model".into()), tokens.clone());
        for &name in cases {
            let case = reference::case(&fixture, name);
            let mut request = case["request"].clone();
            request["model"] = "model".into();
            assert_eq!(
                send(ctx.clone(), request.clone()).await,
                StatusCode::OK,
                "{name}"
            );
            let mut selections = std::mem::take(&mut *tokens.0.lock().unwrap());
            assert_eq!(selections.len(), 1, "{name}");
            let selected = selections.pop().unwrap();
            let outgoing = captured(&worker);
            if fixture_name == "legacy-bos" {
                // Worker overrides `--chat-template llama-2`: router's Jinja IDs do not
                // match the worker's cached llama-2 IDs, so both scoring and forwarding
                // are omitted and the original messages reach the worker.
                assert!(selected.is_none(), "{name}");
                assert!(outgoing.get("input_ids").is_none(), "{name}");
                assert_eq!(outgoing["messages"], request["messages"]);
                continue;
            }
            if case.get("render_fallback").is_some() || case.get("error").is_some() {
                assert!(selected.is_none(), "{name}");
                assert!(outgoing.get("input_ids").is_none(), "{name}");
                assert_eq!(outgoing["messages"], request["messages"]);
                continue;
            }
            let ids = selected.expect(name);
            reference::assert_ids(&ids, case);
            if fixture_name != "kimi-k3" && request["continue_final_message"] == true {
                // The generic forwarding guard keeps the original continuation.
                assert!(outgoing.get("input_ids").is_none());
            } else {
                assert_eq!(outgoing["input_ids"], json!(ids), "{name}");
            }
            if fixture_name == "kimi-k3" && name == "default" {
                assert!(outgoing.get("sampling_params").is_some(), "{name}");
                assert!(outgoing.get("messages").is_none(), "{name}");
            } else if fixture_name != "kimi-k3" || outgoing.get("sampling_params").is_none() {
                assert_eq!(outgoing["messages"], request["messages"], "{name}");
            } else {
                assert!(outgoing.get("messages").is_none(), "{name}");
            }
        }
    }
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
    ctx.registry
        .add_with_cb(
            WorkerSpec {
                id: WorkerId(ok.url.clone()),
                url: ok.url.clone(),
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("model".into())],
                ..Default::default()
            },
            None,
            EngineProfile {
                openai: Some(Arc::new(settings)),
                ..WireProtocol::default().into()
            },
        )
        .unwrap();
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
    assert_eq!(
        selections[0], selections[1],
        "retry must retain the original token buffer"
    );
    reference::assert_ids(&selections[0].1, case);
    assert_eq!(captured(&failed)["input_ids"], case["token_ids"]);
    assert_eq!(captured(&ok)["input_ids"], case["token_ids"]);
}

#[tokio::test]
async fn incompatible_worker_settings_preserve_messages_for_any_selected_worker() {
    let mock = MockWorker::start(vec![]).await;
    let request = json!({"model":MODEL, "messages":[{"role":"user","content":"hello"}]});
    let defaults = OpenAiSettings {
        frontend: Some("rust".into()),
        ..Default::default()
    };
    let differing_second = OpenAiSettings {
        reasoning_parser: Some("qwen3".into()),
        ..defaults.clone()
    };
    for (settings, second_worker_settings, expected_outcome) in [
        (
            OpenAiSettings {
                chat_template: Some("llama-2".into()),
                ..defaults.clone()
            },
            None,
            "worker_chat_template_override",
        ),
        (
            OpenAiSettings {
                default_chat_template_kwargs: Some(
                    serde_json::from_value(json!({"thinking":false})).unwrap(),
                ),
                ..defaults.clone()
            },
            None,
            "default_chat_template_kwargs_differ",
        ),
        (
            OpenAiSettings {
                hf_chat_template_name: Some("tool_use".into()),
                ..defaults.clone()
            },
            None,
            "worker_chat_template_override",
        ),
        (
            OpenAiSettings {
                tool_call_parser: Some("deepseekv4".into()),
                ..defaults.clone()
            },
            None,
            "worker_chat_encoder_differs",
        ),
        (defaults.clone(), Some(None), "engine_settings_differ"),
        (
            defaults,
            Some(Some(differing_second)),
            "engine_settings_differ",
        ),
    ] {
        let ctx = context(mock.url.clone(), config(), Some(settings));
        if let Some(second_openai) = second_worker_settings {
            // A second worker with unknown or differing OpenAI settings makes the fleet mixed.
            ctx.registry
                .add_with_cb(
                    WorkerSpec {
                        id: WorkerId("second-worker".into()),
                        url: mock.url.clone(),
                        mode: WorkerMode::Plain,
                        model_ids: vec![ModelId(MODEL.into())],
                        ..Default::default()
                    },
                    None,
                    EngineProfile {
                        openai: second_openai.map(Arc::new),
                        ..WireProtocol::default().into()
                    },
                )
                .unwrap();
        }
        let selected = Arc::new(RoutingTokens::default());
        ctx.policies.insert(ModelId(MODEL.into()), selected.clone());
        assert_eq!(send(ctx.clone(), request.clone()).await, StatusCode::OK);
        // When worker settings are incompatible or mixed, omit router-generated
        // routing tokens so the cache policy never scores against mismatched IDs.
        assert!(
            selected
                .0
                .lock()
                .unwrap()
                .first()
                .is_some_and(Option::is_none),
            "incompatible or mixed worker settings must not score with local IDs ({expected_outcome})"
        );
        let metrics = ctx.metrics.render();
        assert!(
            metrics.contains(&format!("outcome=\"{expected_outcome}\"")),
            "expected outcome={expected_outcome:?}, got:\n{metrics}"
        );
        let outgoing = captured(&mock);
        assert!(outgoing.get("input_ids").is_none());
        assert_eq!(outgoing["messages"], request["messages"]);
    }
}

#[tokio::test]
async fn caller_input_ids_preserved_for_cache_aware_routing_when_worker_settings_incompatible() {
    let mock = MockWorker::start(vec![]).await;
    let request = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "input_ids": [7, 8],
    });
    for settings in [
        Some(OpenAiSettings {
            chat_template: Some("llama-2".into()),
            ..Default::default()
        }),
        None,
    ] {
        let ctx = context(mock.url.clone(), config(), settings);
        let selected = Arc::new(RoutingTokens::default());
        ctx.policies.insert(ModelId(MODEL.into()), selected.clone());
        assert_eq!(send(ctx, request.clone()).await, StatusCode::OK);
        assert_eq!(
            selected.0.lock().unwrap().as_slice(),
            &[Some(vec![7, 8])],
            "caller-supplied input_ids must stay available for cache-aware routing even when scope.is_err()"
        );
        let outgoing = captured(&mock);
        assert_eq!(outgoing["input_ids"], json!([7, 8]));
    }
}

#[tokio::test]
async fn disable_input_ids_forwarding_keeps_exact_cache_aware_tokens() {
    let worker = MockWorker::start(vec![]).await;
    let fixture = reference::fixture("shared-jinja");
    let case = reference::case(&fixture, "checkpoint_verbatim");
    let mut cfg = config();
    cfg.model.id = "model".into();
    cfg.model.tokenizer_path = Some(format!("{TINY}/tokenizer.json"));
    cfg.model.disable_input_ids_forwarding = true;
    let ctx = context(worker.url.clone(), cfg, Some(OpenAiSettings::default()));
    let selected = Arc::new(RoutingTokens::default());
    ctx.policies
        .insert(ModelId("model".into()), selected.clone());
    let mut request = case["request"].clone();
    request["model"] = "model".into();
    assert_eq!(send(ctx, request.clone()).await, StatusCode::OK);
    let ids = selected
        .0
        .lock()
        .unwrap()
        .pop()
        .flatten()
        .expect("compatible settings with forwarding disabled still score with local IDs");
    reference::assert_ids(&ids, case);
    let outgoing = captured(&worker);
    assert!(outgoing.get("input_ids").is_none());
    assert_eq!(outgoing["messages"], request["messages"]);
}

#[tokio::test]
async fn schema_regex_patterns_decline_and_forward_raw_messages() {
    let worker = MockWorker::start(vec![]).await;
    let fixture = reference::fixture("shared-jinja");
    let mut cfg = config();
    cfg.model.id = "model".into();
    cfg.model.tokenizer_path = Some(format!("{TINY}/tokenizer.json"));
    let ctx = context(worker.url.clone(), cfg, Some(OpenAiSettings::default()));
    let selected = Arc::new(RoutingTokens::default());
    ctx.policies
        .insert(ModelId("model".into()), selected.clone());
    for name in [
        "schema_pattern_declines",
        "schema_pattern_then_invalid_tool",
    ] {
        let case = reference::case(&fixture, name);
        let mut request = case["request"].clone();
        request["model"] = "model".into();
        assert_eq!(
            send(ctx.clone(), request.clone()).await,
            StatusCode::OK,
            "{name}"
        );
        let tokens = selected.0.lock().unwrap().pop().unwrap();
        assert!(tokens.is_none(), "{name} must omit local scoring tokens");
        let outgoing = captured(&worker);
        assert!(outgoing.get("input_ids").is_none(), "{name}");
        assert_eq!(outgoing["messages"], request["messages"], "{name}");
    }
    let lookbehind = json!({
        "model": "model",
        "messages": [{"role": "user", "content": "red"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "string", "pattern": "(?<=a)b"}}
                }
            }
        }],
    });
    assert_eq!(send(ctx.clone(), lookbehind.clone()).await, StatusCode::OK);
    assert!(
        selected.0.lock().unwrap().pop().unwrap().is_none(),
        "lookbehind schema regex must omit local scoring tokens"
    );
    let outgoing = captured(&worker);
    assert!(outgoing.get("input_ids").is_none());
    assert_eq!(outgoing["messages"], lookbehind["messages"]);
}

#[tokio::test]
async fn template_operations_are_checked_before_scoring_and_forwarding() {
    let worker = MockWorker::start(vec![]).await;
    let fixture = reference::fixture("shared-jinja");
    let dir = tempfile::tempdir().unwrap();
    for name in ["tokenizer.json", "tokenizer_config.json", "config.json"] {
        std::fs::copy(std::path::Path::new(TINY).join(name), dir.path().join(name)).unwrap();
    }
    // Reuse a loaded checkpoint across different request shapes. Repeat the
    // first request after a shape change to detect a cached request decision.
    let existing = [
        "checkpoint_verbatim",
        "default-string-display",
        "default-map-tojson",
        "schema_pattern_declines",
    ];
    let mut groups = std::collections::BTreeMap::<_, Vec<_>>::new();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        if existing.contains(&name) {
            let defaults_key = case
                .get("default_chat_template_kwargs")
                .map(ToString::to_string);
            groups
                .entry((case["chat_template"].as_str(), defaults_key))
                .or_default()
                .push(name);
        }
    }
    assert!(!groups.is_empty());
    for labels in groups.values_mut() {
        if labels.len() > 1 {
            labels.push(labels[0]);
        }
        let case = reference::case(&fixture, labels[0]);
        let template = case["chat_template"]
            .as_str()
            .unwrap_or_else(|| fixture["chat_template"].as_str().unwrap());
        std::fs::write(dir.path().join("chat_template.jinja"), template).unwrap();
        let mut cfg = config();
        cfg.model.id = "model".into();
        cfg.model.tokenizer_path = Some(dir.path().join("tokenizer.json").display().to_string());
        let mut settings = OpenAiSettings::default();
        if let Some(defaults) = case["default_chat_template_kwargs"].as_object() {
            cfg.model.default_chat_template_kwargs = defaults
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            settings.default_chat_template_kwargs = Some(defaults.clone());
        }
        let ctx = context(worker.url.clone(), cfg, Some(settings));
        let selected = Arc::new(RoutingTokens::default());
        ctx.policies
            .insert(ModelId("model".into()), selected.clone());
        for &label in labels.iter() {
            let case = reference::case(&fixture, label);
            let mut request = case["request"].clone();
            request["model"] = "model".into();
            assert_eq!(
                send(ctx.clone(), request.clone()).await,
                StatusCode::OK,
                "{label}"
            );
            let outgoing = captured(&worker);
            let selections = std::mem::take(&mut *selected.0.lock().unwrap());
            assert_eq!(selections.len(), 1, "{label}");
            if case["known_gap"].is_string() || case["render_fallback"].is_string() {
                assert!(selections[0].is_none(), "{label}");
                assert!(outgoing.get("input_ids").is_none(), "{label}");
                assert_eq!(outgoing["messages"], request["messages"], "{label}");
            } else {
                assert_eq!(json!(selections[0]), case["token_ids"], "{label}");
                if request.get("chat_template_kwargs").is_some() {
                    assert!(outgoing.get("input_ids").is_none(), "{label}");
                    assert_eq!(outgoing["messages"], request["messages"], "{label}");
                } else {
                    assert_eq!(outgoing["input_ids"], case["token_ids"], "{label}");
                }
            }
        }
    }
}

#[tokio::test]
async fn a_worker_tokenizer_with_an_unreproducible_normalizer_keeps_the_messages() {
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::copy(
        std::path::Path::new(TINY).join("tokenizer.json"),
        &tokenizer,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"tokenizer_class":"CodeLlamaTokenizer","chat_template":"{{ messages[0].content }}"}"#,
    )
    .unwrap();
    let mut cfg = config();
    cfg.model.id = "model".into();
    cfg.model.tokenizer_path = Some(tokenizer.display().to_string());
    let mock = MockWorker::start(vec![]).await;
    let ctx = context(mock.url.clone(), cfg, Some(OpenAiSettings::default()));
    let selected = Arc::new(RoutingTokens::default());
    ctx.policies
        .insert(ModelId("model".into()), selected.clone());
    let request = json!({"model":"model", "messages":[{"role":"user","content":"red blue"}]});
    assert_eq!(send(ctx, request.clone()).await, StatusCode::OK);
    assert_eq!(*selected.0.lock().unwrap(), [None]);
    let outgoing = captured(&mock);
    assert!(outgoing.get("input_ids").is_none());
    assert_eq!(outgoing["messages"], request["messages"]);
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
