// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! OpenAI chat and completions served through the engine's `/generate`; exact
//! parity with SGLang is checked by `rust/sglang-processor/tests/openai_parity.rs`.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use sgl_router::discovery::WorkerMode;
use sgl_router::state::kv_events::HashTree;
use std::time::Duration;
use tower::ServiceExt;

use crate::common::cache_aware_fixture::{openai_router, radix_router_with, MODEL};
use crate::common::mock_worker::MockWorker;
use crate::common::streaming::{collect_body, parse_sse_data};

async fn complete(app: &Router, body: Value) -> (StatusCode, Vec<u8>) {
    post(app, "/v1/completions", body).await
}

async fn post(app: &Router, uri: &str, body: Value) -> (StatusCode, Vec<u8>) {
    let request = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    (
        response.status(),
        collect_body(response.into_body()).await.to_vec(),
    )
}

#[tokio::test]
async fn completions_go_through_generate() {
    let engine = MockWorker::start(vec![]).await;
    let app = openai_router(&[(&engine, WorkerMode::Plain)]);

    let (status, body) = complete(
        &app,
        json!({"model": MODEL, "prompt": "hi", "max_tokens": 4}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sent = engine.captured_json().await;
    assert_eq!(sent["sampling_params"]["max_new_tokens"], 4);
    assert_eq!(sent["return_text_in_logprobs"], true);
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["object"], "text_completion");
    assert_eq!(response["id"], sent["rid"]);
    assert_eq!(response["choices"][0]["text"], "ok");
    assert_eq!(response["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn streamed_generate_frames_become_completion_chunks() {
    let frames = vec![
        "data: {\"text\":\"o\",\"meta_info\":{\"id\":\"r\",\"finish_reason\":null}}\n\n",
        "data: {\"text\":\"ok\",\"meta_info\":{\"id\":\"r\",\"finish_reason\":{\"type\":\"stop\"}}}\n\n",
        "data: [DONE]\n\n",
    ];
    let engine = MockWorker::start(frames).await;
    let app = openai_router(&[(&engine, WorkerMode::Plain)]);

    let request = json!({"model": MODEL, "prompt": "hi", "stream": true});
    let (status, body) = complete(&app, request).await;
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse_data(&body);
    let chunk = |i: usize| serde_json::from_str::<Value>(&events[i]).unwrap();
    assert_eq!(chunk(0)["choices"][0]["text"], "o");
    assert_eq!(chunk(1)["choices"][0]["text"], "k");
    assert_eq!(chunk(1)["choices"][0]["finish_reason"], "stop");
    assert_eq!(events[2], "[DONE]");
}

/// Python ends the stream at an aborted choice, without waiting for the others.
#[tokio::test]
async fn an_aborted_choice_ends_the_stream_at_once() {
    let abort = "data: {\"index\":1,\"text\":\"\",\"meta_info\":{\"id\":\"r\",\
        \"finish_reason\":{\"type\":\"abort\",\"message\":\"OOM\",\"status_code\":503}}}\n\n";
    let pending = "data: {\"text\":\"o\",\"meta_info\":{\"id\":\"r\",\"finish_reason\":null}}\n\n";
    let frames = [vec![abort], vec![pending; 20], vec!["data: [DONE]\n\n"]].concat();
    let engine = MockWorker::start_slow_stream(frames, Duration::from_millis(100)).await;
    let app = openai_router(&[(&engine, WorkerMode::Plain)]);

    let request = json!({"model": MODEL, "prompt": "hi", "n": 2, "stream": true});
    let reply = tokio::time::timeout(Duration::from_secs(1), complete(&app, request));
    let (status, body) = reply.await.expect("the stream outlived the abort");
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse_data(&body);
    assert_eq!(
        serde_json::from_str::<Value>(&events[0]).unwrap()["error"]["code"],
        503
    );
    assert_eq!(events[1..], ["[DONE]"]);
}

/// The engine's `[DONE]` finishes the request, so its stream is read to the
/// end rather than dropped, which would abort the finished request.
#[tokio::test]
async fn a_finished_stream_sends_no_abort() {
    let frames = vec![
        "data: {\"text\":\"ok\",\"meta_info\":{\"id\":\"r\",\"finish_reason\":{\"type\":\"stop\"}}}\n\n",
        "data: [DONE]\n\n",
        "", // the engine closes its body a moment after `[DONE]`
    ];
    let engine = MockWorker::start_slow_stream(frames, Duration::from_millis(50)).await;
    let app = openai_router(&[(&engine, WorkerMode::Plain)]);

    let request = json!({"model": MODEL, "prompt": "hi", "stream": true});
    let (status, body) = complete(&app, request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(parse_sse_data(&body).last().unwrap(), "[DONE]");
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(engine.abort_log.lock().unwrap().is_empty());
}

#[tokio::test]
async fn completions_go_to_the_engine_route_when_unsupported() {
    let engine = MockWorker::start(vec![]).await;
    // Without OpenAI settings from `/server_info`, the router cannot match SGLang.
    let app = radix_router_with(
        &[(&engine, WorkerMode::Plain)],
        HashTree::new(),
        None,
        false,
    );
    let request = json!({"model": MODEL, "prompt": "hi"});
    assert_eq!(complete(&app, request.clone()).await.0, StatusCode::OK);
    let mut sent = engine.captured_json().await;
    sent.as_object_mut().unwrap().remove("rid"); // for abort-on-disconnect, as chat
    assert_eq!(sent, request);
}

#[tokio::test]
async fn strict_lowering_returns_before_dispatch_and_still_serves_supported_requests() {
    let engine = MockWorker::start(vec![]).await;
    let workers = [(&engine, WorkerMode::Plain)];
    let request = json!({"model": MODEL, "prompt": "hi"});
    let starting = radix_router_with(&workers, HashTree::new(), None, true);
    let (status, body) = complete(&starting, request.clone()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(error["error"]["code"], "openai_lowering_failed");
    assert!(engine.captured.lock().unwrap().last_body.is_none());

    let ready = radix_router_with(&workers, HashTree::new(), Some(Default::default()), true);
    let unsupported = json!({"model": MODEL, "prompt": "hi", "return_hidden_states": true});
    let (status, body) = complete(&ready, unsupported).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(error["error"]["code"], "openai_lowering_failed");
    assert!(engine.captured.lock().unwrap().last_body.is_none());

    assert_eq!(complete(&ready, request).await.0, StatusCode::OK);
    assert!(engine.captured_json().await["sampling_params"].is_object());
}

#[tokio::test]
async fn strict_lowering_returns_service_unavailable_on_mixed_worker_settings() {
    use sgl_router::discovery::{ModelId, WorkerId, WorkerSpec};
    use sgl_router::policies::factory::build_registry;
    use sgl_router::proxy::Proxy;
    use sgl_router::server::app::build_router;
    use sgl_router::server::app_context::AppContext;
    use sgl_router::state::kv_events::BlockSizeOracle;
    use sgl_router::tokenizer::TokenizerRegistry;
    use sgl_router::workers::{EngineProfile, WireProtocol, WorkerRegistry};
    use sglang_processor::openai::OpenAiSettings;
    use std::sync::Arc;

    let (w1, w2) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let mut cfg = crate::common::cache_aware_fixture::config();
    cfg.server.strict_openai_lowering = true;
    let registry = WorkerRegistry::default();
    let add = |id: &str, url: String, openai: Option<Arc<OpenAiSettings>>| {
        registry
            .add_with_cb(
                WorkerSpec {
                    id: WorkerId(id.into()),
                    url,
                    mode: WorkerMode::Plain,
                    model_ids: vec![ModelId(MODEL.into())],
                    ..Default::default()
                },
                None,
                EngineProfile {
                    openai,
                    ..WireProtocol::default().into()
                },
            )
            .unwrap();
    };
    add("w1", w1.url.clone(), Some(Arc::default()));
    // Second worker has not been introspected yet (or disagrees on OpenAI settings).
    add("w2", w2.url.clone(), None);

    let (tree, oracle) = (Arc::new(HashTree::new()), BlockSizeOracle::new());
    oracle.try_set(1).unwrap();
    let policies = build_registry(&cfg, tree, oracle).unwrap();
    let ctx = AppContext::new(
        cfg.clone(),
        Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap()),
        Arc::new(Proxy::new(Duration::from_secs(5)).unwrap()),
        Arc::new(registry),
        Arc::new(policies),
    );
    let app = build_router(Arc::new(ctx));

    for (uri, body) in [
        ("/v1/completions", json!({"model": MODEL, "prompt": "hi"})),
        (
            "/v1/chat/completions",
            json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
        ),
    ] {
        let (status, resp) = post(&app, uri, body).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{uri}");
        let error: Value = serde_json::from_slice(&resp).unwrap();
        assert_eq!(error["error"]["code"], "openai_lowering_failed", "{uri}");
    }
    assert!(w1.captured.lock().unwrap().last_body.is_none());
    assert!(w2.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn strict_lowering_returns_service_unavailable_for_incompatible_chat_forwarding_scopes() {
    use sgl_router::discovery::{ModelId, WorkerId, WorkerSpec};
    use sgl_router::policies::factory::build_registry;
    use sgl_router::proxy::Proxy;
    use sgl_router::server::app::build_router;
    use sgl_router::server::app_context::AppContext;
    use sgl_router::state::kv_events::BlockSizeOracle;
    use sgl_router::tokenizer::TokenizerRegistry;
    use sgl_router::workers::{EngineProfile, WireProtocol, WorkerRegistry};
    use sglang_processor::openai::OpenAiSettings;
    use std::sync::Arc;

    struct ScopeCase {
        label: &'static str,
        router_defaults: serde_json::Map<String, Value>,
        worker_settings: OpenAiSettings,
        expected_outcome: Option<&'static str>,
    }

    let thinking_false: serde_json::Map<String, Value> =
        serde_json::from_value(json!({"thinking": false})).unwrap();
    let thinking_true: serde_json::Map<String, Value> =
        serde_json::from_value(json!({"thinking": true})).unwrap();
    let empty_map = serde_json::Map::new();

    let cases = [
        ScopeCase {
            label: "encoder_differs_tool_parser",
            router_defaults: empty_map.clone(),
            worker_settings: OpenAiSettings {
                tool_call_parser: Some("deepseekv4".into()),
                ..Default::default()
            },
            expected_outcome: Some("worker_chat_encoder_differs"),
        },
        ScopeCase {
            label: "template_override_chat_template",
            router_defaults: empty_map.clone(),
            worker_settings: OpenAiSettings {
                chat_template: Some("llama-2".into()),
                ..Default::default()
            },
            expected_outcome: Some("worker_chat_template_override"),
        },
        ScopeCase {
            label: "template_override_hf_name",
            router_defaults: empty_map.clone(),
            worker_settings: OpenAiSettings {
                hf_chat_template_name: Some("tool_use".into()),
                ..Default::default()
            },
            expected_outcome: Some("worker_chat_template_override"),
        },
        ScopeCase {
            label: "defaults_differ_router_empty_worker_nonempty",
            router_defaults: empty_map.clone(),
            worker_settings: OpenAiSettings {
                default_chat_template_kwargs: Some(thinking_false.clone()),
                ..Default::default()
            },
            expected_outcome: Some("default_chat_template_kwargs_differ"),
        },
        ScopeCase {
            label: "defaults_differ_router_nonempty_worker_none",
            router_defaults: thinking_false.clone(),
            worker_settings: OpenAiSettings {
                default_chat_template_kwargs: None,
                ..Default::default()
            },
            expected_outcome: Some("default_chat_template_kwargs_differ"),
        },
        ScopeCase {
            label: "defaults_differ_router_nonempty_worker_mismatch",
            router_defaults: thinking_false.clone(),
            worker_settings: OpenAiSettings {
                default_chat_template_kwargs: Some(thinking_true),
                ..Default::default()
            },
            expected_outcome: Some("default_chat_template_kwargs_differ"),
        },
        ScopeCase {
            label: "defaults_match_router_empty_worker_empty_map",
            router_defaults: empty_map,
            worker_settings: OpenAiSettings {
                default_chat_template_kwargs: Some(serde_json::Map::new()),
                ..Default::default()
            },
            expected_outcome: None,
        },
    ];

    for case in cases {
        let engine = MockWorker::start(vec![]).await;
        let mut cfg = crate::common::cache_aware_fixture::config();
        cfg.server.strict_openai_lowering = true;
        cfg.model.default_chat_template_kwargs = case.router_defaults.into_iter().collect();
        let registry = WorkerRegistry::default();
        registry
            .add_with_cb(
                WorkerSpec {
                    id: WorkerId("w1".into()),
                    url: engine.url.clone(),
                    mode: WorkerMode::Plain,
                    model_ids: vec![ModelId(MODEL.into())],
                    ..Default::default()
                },
                None,
                EngineProfile {
                    openai: Some(Arc::new(case.worker_settings)),
                    ..WireProtocol::default().into()
                },
            )
            .unwrap();
        let (tree, oracle) = (Arc::new(HashTree::new()), BlockSizeOracle::new());
        oracle.try_set(1).unwrap();
        let policies = build_registry(&cfg, tree, oracle).unwrap();
        let ctx = Arc::new(AppContext::new(
            cfg.clone(),
            Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap()),
            Arc::new(Proxy::new(Duration::from_secs(5)).unwrap()),
            Arc::new(registry),
            Arc::new(policies),
        ));
        let app = build_router(ctx.clone());

        let chat_req = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
        let (status, resp) = post(&app, "/v1/chat/completions", chat_req).await;
        if let Some(expected_outcome) = case.expected_outcome {
            assert_eq!(
                status,
                StatusCode::SERVICE_UNAVAILABLE,
                "{}: {}",
                case.label,
                String::from_utf8_lossy(&resp)
            );
            let error: Value = serde_json::from_slice(&resp).unwrap();
            assert_eq!(
                error["error"]["code"], "openai_lowering_failed",
                "{}",
                case.label
            );
            let metrics = ctx.metrics.render();
            assert!(
                metrics.contains(&format!("outcome=\"{expected_outcome}\"")),
                "{}: expected outcome={expected_outcome:?} in:\n{metrics}",
                case.label
            );
            assert!(
                engine.captured.lock().unwrap().last_body.is_none(),
                "{}: failed strict chat lowering must not contact worker",
                case.label
            );

            // `/v1/completions` does not depend on chat forwarding scope and still succeeds 200.
            let (comp_status, _) = complete(&app, json!({"model": MODEL, "prompt": "hi"})).await;
            assert_eq!(
                comp_status,
                StatusCode::OK,
                "{}: /v1/completions",
                case.label
            );
            assert!(engine.captured_json().await["sampling_params"].is_object());
        } else {
            assert_eq!(
                status,
                StatusCode::OK,
                "{}: {}",
                case.label,
                String::from_utf8_lossy(&resp)
            );
            assert!(engine.captured_json().await["input_ids"].is_array());
        }
    }
}

#[tokio::test]
async fn chat_goes_through_generate_with_rendered_ids() {
    let engine = MockWorker::start(vec![]).await;
    let app = openai_router(&[(&engine, WorkerMode::Plain)]);

    let messages = json!([{"role": "user", "content": "hi"}]);
    // No `max_tokens`: the fixture has no `config.json` to check it against.
    let request = json!({"model": MODEL, "messages": messages});
    let (status, body) = post(&app, "/v1/chat/completions", request).await;
    assert_eq!(status, StatusCode::OK);
    let sent = engine.captured_json().await;
    assert!(sent["input_ids"]
        .as_array()
        .is_some_and(|ids| !ids.is_empty()));
    assert_eq!(sent["require_reasoning"], false);
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["object"], "chat.completion");
    assert_eq!(response["choices"][0]["message"]["content"], "ok");
}

#[tokio::test]
async fn an_engine_stream_without_frames_ends_the_response() {
    let engine = MockWorker::start(vec![]).await;
    let app = openai_router(&[(&engine, WorkerMode::Plain)]);
    let request = json!({"model": MODEL, "prompt": "hi", "stream": true});
    let (status, body) = complete(&app, request).await;
    assert_eq!((status, body.len()), (StatusCode::OK, 0));
}

#[tokio::test]
async fn pd_legs_both_get_the_lowered_body() {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let app = openai_router(&[
        (&prefill, WorkerMode::Prefill),
        (&decode, WorkerMode::Decode),
    ]);
    let (status, _) = complete(&app, json!({"model": MODEL, "prompt": "hi"})).await;
    assert_eq!(status, StatusCode::OK);
    let (p, d) = (prefill.captured_json().await, decode.captured_json().await);
    assert_eq!(p, d);
    assert_eq!(
        (
            p["bootstrap_port"].clone(),
            p["return_text_in_logprobs"].clone()
        ),
        (json!(8997), json!(true))
    );
}
