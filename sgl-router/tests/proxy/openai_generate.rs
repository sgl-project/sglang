// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! OpenAI chat and completions served through the engine's `/generate`; exact
//! parity with SGLang is checked by `rust/sglang-processor/tests/openai_parity.rs`.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use sgl_router::config::{AffinityConfig, CachePrefixProvider};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry;
use sgl_router::policies::PolicyRegistry;
use sgl_router::policies_reorg::factory::build_resolver;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::{AppContext, ChatRouting};
use sgl_router::state::kv_events::{
    compute_block_hashes, HashTree, KvEventIndex, KvWorkerId, RadixTreePrefixProvider,
};
use sgl_router::tokenizer::prompt::request_tokens_for;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::{EngineProfile, WireProtocol, WorkerRegistry};
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

use crate::common::cache_aware_fixture::{config, openai_router, radix_router_with, MODEL};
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

fn strict_router(
    router_defaults: serde_json::Map<String, Value>,
    workers: Vec<(
        &str,
        String,
        Option<sglang_processor::openai::OpenAiSettings>,
    )>,
) -> (Arc<AppContext>, Router) {
    use sgl_router::discovery::{ModelId, WorkerId, WorkerSpec};
    use sgl_router::policies::factory::build_registry;
    use sgl_router::proxy::Proxy;
    use sgl_router::server::app::build_router;
    use sgl_router::server::app_context::AppContext;
    use sgl_router::state::kv_events::BlockSizeOracle;
    use sgl_router::tokenizer::TokenizerRegistry;
    use sgl_router::workers::{EngineProfile, WireProtocol, WorkerRegistry};
    use std::sync::Arc;

    let mut cfg = config();
    cfg.server.strict_openai_lowering = true;
    cfg.model.default_chat_template_kwargs = router_defaults.into_iter().collect();
    let registry = WorkerRegistry::default();
    for (id, url, openai) in workers {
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
                    openai: openai.map(Arc::new),
                    ..WireProtocol::default().into()
                },
            )
            .unwrap();
    }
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
    (ctx, app)
}

#[tokio::test]
async fn strict_lowering_returns_service_unavailable_on_mixed_and_incompatible_scopes() {
    use sglang_processor::openai::OpenAiSettings;

    let (w1, w2) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let (_ctx, mixed) = strict_router(
        serde_json::Map::new(),
        vec![
            ("w1", w1.url.clone(), Some(OpenAiSettings::default())),
            ("w2", w2.url.clone(), None),
        ],
    );
    let chat_req = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    let comp_req = json!({"model": MODEL, "prompt": "hi"});
    for (uri, body) in [
        ("/v1/completions", comp_req.clone()),
        ("/v1/chat/completions", chat_req.clone()),
    ] {
        let (status, resp) = post(&mixed, uri, body).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{uri}");
        assert_eq!(
            serde_json::from_slice::<Value>(&resp).unwrap()["error"]["code"],
            "openai_lowering_failed"
        );
    }
    assert!(w1.captured.lock().unwrap().last_body.is_none());

    // Incompatible chat template fails strict chat 503 while `/v1/completions` still succeeds 200.
    let (ctx, incompatible) = strict_router(
        serde_json::Map::new(),
        vec![(
            "w1",
            w1.url.clone(),
            Some(OpenAiSettings {
                chat_template: Some("llama-2".into()),
                ..Default::default()
            }),
        )],
    );
    let (status, resp) = post(&incompatible, "/v1/chat/completions", chat_req).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        serde_json::from_slice::<Value>(&resp).unwrap()["error"]["code"],
        "openai_lowering_failed"
    );
    assert!(ctx
        .metrics
        .render()
        .contains("outcome=\"worker_chat_template_override\""));
    assert!(w1.captured.lock().unwrap().last_body.is_none());
    assert_eq!(complete(&incompatible, comp_req).await.0, StatusCode::OK);
    assert!(w1.captured_json().await["sampling_params"].is_object());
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

fn openai_retry_router(
    first: &MockWorker,
    second: &MockWorker,
    reorg: bool,
) -> (Router, Arc<AppContext>) {
    let mut cfg = config();
    cfg.proxy.initial_backoff_ms = 1;
    cfg.model.cache_aware.as_mut().unwrap().prefix_provider = CachePrefixProvider::RadixTree;
    cfg.model.affinity = Some(AffinityConfig {
        cache_affinity_min_matched_tokens: Some(0),
        cache_candidate_min_workers: 1,
        cache_candidate_ratio: 1.0,
        cache_candidate_max_workers: 1,
        ..Default::default()
    });
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let state = KvEventIndex::new();
    let oracle = state.block_size_oracle();
    oracle.try_set(1).unwrap();
    let worker_key = KvWorkerId::new(first.url.clone(), 0);
    let chat_body = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    for ids in [
        tokenizers.encode_prompt(MODEL, "hi").unwrap(),
        request_tokens_for(&tokenizers, &ModelId(MODEL.into()), &chat_body)
            .unwrap()
            .ids,
    ] {
        let hashes = compute_block_hashes(&ids, 1);
        assert!(!hashes.is_empty());
        state.tree().insert(&worker_key, None, &hashes);
    }

    let registry = WorkerRegistry::default();
    for worker in [first, second] {
        let spec = WorkerSpec {
            id: WorkerId(worker.url.clone()),
            url: worker.url.clone(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId(MODEL.into())],
            ..Default::default()
        };
        let profile = EngineProfile {
            openai: Some(Arc::default()),
            ..WireProtocol::default().into()
        };
        registry.add_with_cb(spec, None, profile).unwrap();
    }

    let policies = if reorg {
        PolicyRegistry::default()
    } else {
        build_registry(&cfg, state.tree(), Arc::clone(&oracle)).unwrap()
    };
    let mut ctx = AppContext::new(
        cfg.clone(),
        tokenizers,
        Arc::new(Proxy::new(Duration::from_secs(5)).unwrap()),
        Arc::new(registry),
        Arc::new(policies),
    );
    if reorg {
        let (resolver, _) = build_resolver(&cfg.model, &state, None).unwrap();
        ctx.chat_routing = ChatRouting::Reorg([(ModelId(MODEL.into()), resolver)].into());
    }
    ctx.radix_tree_prefix_provider = Some(RadixTreePrefixProvider::new(
        state.tree(),
        Arc::clone(&oracle),
    ));
    ctx.block_size_oracle = oracle;
    let ctx = Arc::new(ctx);
    (build_router(ctx.clone()), ctx)
}

fn hit(worker: &MockWorker) -> bool {
    worker.captured.lock().unwrap().last_body.is_some()
}

fn retries(ctx: &AppContext) -> u64 {
    let prefix = format!(r#"sgl_router_retries_total{{model_id="{MODEL}"}} "#);
    ctx.metrics
        .render()
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .map_or(0, |count| count.parse().unwrap())
}

fn assert_openai_ok(uri: &str, stream: bool, body: &[u8], expected_choices: &[&str], label: &str) {
    let is_chat = uri == "/v1/chat/completions";
    if !stream {
        let response: Value = serde_json::from_slice(body).unwrap();
        let object = if is_chat {
            "chat.completion"
        } else {
            "text_completion"
        };
        assert_eq!(response["object"], object, "{label}");
        let choices = response["choices"].as_array().unwrap();
        assert_eq!(choices.len(), expected_choices.len(), "{label}");
        for (choice, expected) in choices.iter().zip(expected_choices) {
            let text = if is_chat {
                choice["message"]["content"].as_str()
            } else {
                choice["text"].as_str()
            };
            assert_eq!(text, Some(*expected), "{label}");
        }
        return;
    }
    let object = if is_chat {
        "chat.completion.chunk"
    } else {
        "text_completion"
    };
    let events = parse_sse_data(body);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"), "{label}");
    let mut text = String::new();
    for event in &events[..events.len() - 1] {
        let chunk: Value = serde_json::from_str(event).unwrap();
        assert_eq!(chunk["object"], object, "{label}");
        let delta = if is_chat {
            chunk["choices"][0]["delta"]["content"].as_str()
        } else {
            chunk["choices"][0]["text"].as_str()
        };
        if let Some(delta) = delta {
            text.push_str(delta);
        }
    }
    assert_eq!(text, expected_choices[0], "{label}");
}

/// Pre-response 5xx/429 errors inside HTTP 200 lowered `/generate` attempts retry
/// with OpenAI conversion intact; upstream 4xx other than 429 and mid-stream errors do not.
#[tokio::test]
async fn pre_response_errors_from_lowered_generate_retry_with_openai_conversion() {
    enum WorkerReply {
        Stream(Vec<&'static str>),
        Json(StatusCode, Value),
    }
    enum Outcome {
        Retried(&'static [&'static str]),
        NoRetry(StatusCode),
        MidStreamError(u64),
    }

    let ok_stream = vec![
        "data: {\"text\":\"o\",\"meta_info\":{\"id\":\"r\",\"finish_reason\":null}}\n\n",
        "data: {\"text\":\"ok\",\"meta_info\":{\"id\":\"r\",\"finish_reason\":{\"type\":\"stop\"}}}\n\n",
        "data: [DONE]\n\n",
    ];
    let completions = "/v1/completions";
    let chat = "/v1/chat/completions";
    let completion_req = |stream| json!({"model": MODEL, "prompt": "hi", "stream": stream});
    let chat_req = |stream| {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        })
    };

    for reorg in [false, true] {
        let cases = [
            (
                "sse_early_500",
                completions,
                completion_req(true),
                WorkerReply::Stream(vec![
                    "data: {\"error\":{\"message\":\"boom\",\"code\":500,\"retryable\":true}}\n\n",
                    "data: [DONE]\n\n",
                ]),
                None,
                Outcome::Retried(&["ok"]),
            ),
            (
                "sse_early_503",
                chat,
                chat_req(true),
                WorkerReply::Stream(vec![
                    "data: {\"error\":{\"message\":\"busy\",\"code\":503}}\n\n",
                    "data: [DONE]\n\n",
                ]),
                None,
                Outcome::Retried(&["ok"]),
            ),
            (
                "unary_200_error_503",
                chat,
                chat_req(false),
                WorkerReply::Json(
                    StatusCode::OK,
                    json!({"error": {"message": "busy", "code": 503}}),
                ),
                None,
                Outcome::Retried(&["ok"]),
            ),
            (
                "unary_batch_item_503_retries",
                completions,
                json!({"model": MODEL, "prompt": "hi", "n": 2, "stream": false}),
                WorkerReply::Json(
                    StatusCode::OK,
                    json!([
                        {"text": "ok", "meta_info": {"id": "r"}},
                        {"error": {"message": "busy", "code": 503}, "index": 1}
                    ]),
                ),
                Some(json!([
                    {"text": "ok", "meta_info": {"id": "r", "finish_reason": {"type": "stop"}}},
                    {"text": "second", "meta_info": {"id": "r", "finish_reason": {"type": "stop"}}}
                ])),
                Outcome::Retried(&["ok", "second"]),
            ),
            (
                "unary_200_missing_text",
                completions,
                completion_req(false),
                WorkerReply::Json(StatusCode::OK, json!({})),
                None,
                Outcome::Retried(&["ok"]),
            ),
            (
                "unary_503_without_code",
                completions,
                completion_req(false),
                WorkerReply::Json(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"error": {"message": "the encoder returned no embeddings"}}),
                ),
                None,
                Outcome::Retried(&["ok"]),
            ),
            (
                "unary_200_error_400",
                completions,
                completion_req(false),
                WorkerReply::Json(
                    StatusCode::OK,
                    json!({"error": {"message": "bad prompt", "code": 400}}),
                ),
                None,
                Outcome::NoRetry(StatusCode::BAD_REQUEST),
            ),
            (
                "upstream_400_with_503_body_does_not_retry",
                completions,
                completion_req(false),
                WorkerReply::Json(
                    StatusCode::BAD_REQUEST,
                    json!({"error": {"message": "bad prompt", "code": 503}}),
                ),
                None,
                Outcome::NoRetry(StatusCode::SERVICE_UNAVAILABLE),
            ),
            (
                "sse_mid_stream_503",
                completions,
                completion_req(true),
                WorkerReply::Stream(vec![
                    "data: {\"text\":\"hi\",\"meta_info\":{\"id\":\"r\",\"finish_reason\":null}}\n\n",
                    "data: {\"error\":{\"message\":\"busy\",\"code\":503}}\n\n",
                    "data: [DONE]\n\n",
                ]),
                None,
                Outcome::MidStreamError(503),
            ),
        ];

        for (name, uri, req, reply, w2_json, expected) in cases {
            let label = format!("reorg={reorg}, case={name}");
            let stream = req["stream"].as_bool().unwrap_or(false);
            let w1 = match reply {
                WorkerReply::Stream(frames) => MockWorker::start(frames).await,
                WorkerReply::Json(status, body) => {
                    MockWorker::start_returning_error(status, body).await
                }
            };
            let w2 = match w2_json {
                Some(body) => MockWorker::start_returning_error(StatusCode::OK, body).await,
                None => MockWorker::start(ok_stream.clone()).await,
            };
            let (app, ctx) = openai_retry_router(&w1, &w2, reorg);
            let (status, body) = post(&app, uri, req).await;
            assert!(hit(&w1), "{label}: first worker was not selected");

            match expected {
                Outcome::Retried(expected_choices) => {
                    assert!(hit(&w2), "{label}: second worker was not tried");
                    assert_eq!(retries(&ctx), 1, "{label}");
                    assert_eq!(status, StatusCode::OK, "{label}");
                    assert_openai_ok(uri, stream, &body, expected_choices, &label);
                }
                Outcome::NoRetry(expected_status) => {
                    assert!(!hit(&w2), "{label}: request must not retry");
                    assert_eq!(retries(&ctx), 0, "{label}");
                    assert_eq!(status, expected_status, "{label}");
                }
                Outcome::MidStreamError(code) => {
                    assert!(!hit(&w2), "{label}: mid-stream error must not retry");
                    assert_eq!(retries(&ctx), 0, "{label}");
                    assert_eq!(status, StatusCode::OK, "{label}");
                    let events = parse_sse_data(&body);
                    assert_eq!(events.len(), 3, "{label}: {events:?}");
                    let first: Value = serde_json::from_str(&events[0]).unwrap();
                    let error: Value = serde_json::from_str(&events[1]).unwrap();
                    assert_eq!(first["choices"][0]["text"], "hi", "{label}");
                    assert_eq!(error["error"]["code"], code, "{label}");
                    assert_eq!(events[2], "[DONE]", "{label}");
                }
            }
        }
    }
}
