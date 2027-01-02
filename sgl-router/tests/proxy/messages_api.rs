// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/messages` end to end.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use sgl_router::config::{Cli, Config};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::{EngineProfile, WireProtocol, WorkerRegistry};
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

use crate::common::mock_worker::MockWorker;
use crate::common::streaming::collect_body;

const MODEL: &str = "tiny";

fn config() -> Config {
    <Cli as clap::Parser>::parse_from([
        "sgl-router",
        "--model-id",
        MODEL,
        "--tokenizer-path",
        "tests/fixtures/tiny_tokenizer.json",
        "--worker-urls",
        "http://placeholder:0",
    ])
    .into_config()
    .expect("flags must parse")
}

fn build_ctx(url: String) -> Arc<AppContext> {
    build_ctx_with(url, config())
}

fn build_ctx_with(url: String, cfg: Config) -> Arc<AppContext> {
    build_ctx_with_workers(cfg, [(url, WireProtocol::default().into())])
}

fn build_ctx_with_workers(
    cfg: Config,
    workers: impl IntoIterator<Item = (String, EngineProfile)>,
) -> Arc<AppContext> {
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    for (url, profile) in workers {
        let spec = WorkerSpec {
            id: WorkerId(url.clone()),
            url,
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId(MODEL.into())],
            ..Default::default()
        };
        registry.add_with_cb(spec, None, profile).unwrap();
    }
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies))
}

async fn post(ctx: Arc<AppContext>, path: &str, body: Value) -> (StatusCode, String, Vec<u8>) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .header("anthropic-version", "2023-06-01")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    let res = build_router(ctx).oneshot(req).await.unwrap();
    let status = res.status();
    let ct = res
        .headers()
        .get("content-type")
        .map(|v| v.to_str().unwrap().to_owned())
        .unwrap_or_default();
    (status, ct, collect_body(res.into_body()).await.to_vec())
}

fn captured(mock: &MockWorker) -> Option<Value> {
    let b = mock.captured.lock().unwrap().last_body.clone()?;
    Some(serde_json::from_slice(&b).unwrap())
}

fn assert_anthropic_error(body: &[u8], want_type: &str) {
    let v: Value = serde_json::from_slice(body).expect("error body is JSON");
    assert_eq!(v["type"], "error", "{v}");
    assert_eq!(v["error"]["type"], want_type, "{v}");
    assert!(!v["error"]["message"].as_str().unwrap().is_empty(), "{v}");
}

fn sse_events(body: &[u8]) -> Vec<(String, Value)> {
    std::str::from_utf8(body)
        .unwrap()
        .split("\n\n")
        .filter(|b| !b.is_empty())
        .map(|b| {
            let mut l = b.lines();
            let ev = l
                .next()
                .unwrap()
                .strip_prefix("event: ")
                .unwrap()
                .to_owned();
            let data =
                serde_json::from_str(l.next().unwrap().strip_prefix("data: ").unwrap()).unwrap();
            (ev, data)
        })
        .collect()
}

#[tokio::test]
async fn buffered_message() {
    let mock = MockWorker::start(vec![]).await;
    let (status, ct, body) = post(
        build_ctx(mock.url.clone()),
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 512, "system": [{"type": "text", "text": "be brief"}],
               "messages": [{"role": "user", "content": [{"type": "text", "text": "reply OK"}]}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(ct.starts_with("application/json"));
    let m: Value = serde_json::from_slice(&body).unwrap();
    assert!(m["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(m["type"], "message");
    assert_eq!(m["role"], "assistant");
    assert_eq!(m["model"], MODEL);
    assert_eq!(m["content"], json!([{"type": "text", "text": "ok"}]));
    assert_eq!(m["stop_reason"], "end_turn");
    assert!(m["usage"]["input_tokens"].is_u64());
    assert!(m["usage"]["output_tokens"].is_u64());

    let sent = captured(&mock).unwrap();
    assert_eq!(
        sent["messages"],
        json!([{"role": "system", "content": "be brief"}, {"role": "user", "content": "reply OK"}])
    );
    assert_eq!(sent["max_tokens"], 512);
    assert!(sent.get("system").is_none());
}

#[tokio::test]
async fn mistral_common_thinking_requires_support_from_every_worker() {
    let capable = EngineProfile {
        openai: Some(Arc::new(
            serde_json::from_value(json!({"supports_mistral_common_thinking": true})).unwrap(),
        )),
        ..WireProtocol::default().into()
    };
    for mixed in [false, true] {
        let first = MockWorker::start(vec![]).await;
        let second = MockWorker::start(vec![]).await;
        let ctx = build_ctx_with_workers(
            config(),
            [
                (first.url.clone(), capable.clone()),
                (
                    second.url.clone(),
                    if mixed {
                        WireProtocol::default().into()
                    } else {
                        capable.clone()
                    },
                ),
            ],
        );
        for (kind, kwargs, effort, expected) in [
            ("enabled", json!({}), None, Some("high")),
            (
                "adaptive",
                json!({"reasoning_effort":null}),
                None,
                Some("high"),
            ),
            ("disabled", json!({}), None, Some("none")),
            ("enabled", json!({"reasoning_effort":"none"}), None, None),
            ("disabled", json!({}), Some("high"), Some("high")),
        ] {
            let mut req = json!({"model": MODEL, "max_tokens": 2048, "thinking": {"type":kind},
                "chat_template_kwargs":kwargs,"messages":[{"role":"user","content":"hi"}]});
            if kind == "enabled" {
                req["thinking"]["budget_tokens"] = json!(1024);
            }
            if let Some(e) = effort {
                req["output_config"] = json!({"effort":e});
            }
            first.captured.lock().unwrap().last_body = None;
            second.captured.lock().unwrap().last_body = None;
            let (status, _, body) = post(ctx.clone(), "/v1/messages", req).await;
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
            let sent = captured(&first).or_else(|| captured(&second)).unwrap();
            assert_eq!(
                sent["reasoning_effort"].as_str(),
                if mixed { effort } else { expected }
            );
            assert_eq!(
                sent["chat_template_kwargs"]["reasoning_effort"],
                kwargs["reasoning_effort"]
            );
        }
    }
}

#[tokio::test]
async fn streaming_event_sequence() {
    let mock = MockWorker::start(vec![
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"O\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":1}}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"con",
        "tent\":\"K\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}\n\n",
        "data: [DONE]\n\n",
    ])
    .await;
    let (status, ct, body) = post(
        build_ctx(mock.url.clone()),
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 512, "stream": true,
               "messages": [{"role": "user", "content": "reply OK"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("text/event-stream"), "{ct}");
    let events = sse_events(&body);
    let text = String::from_utf8(body).unwrap();
    let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
    );
    for (ev, data) in &events {
        assert_eq!(data["type"], ev.as_str());
    }
    assert_eq!(events[0].1["message"]["usage"]["input_tokens"], 9);
    assert_eq!(events[5].1["delta"]["stop_reason"], "end_turn");
    assert_eq!(events[5].1["usage"]["output_tokens"], 2);
    assert!(!text.contains("[DONE]"));

    let sent = captured(&mock).unwrap();
    assert_eq!(
        sent["stream_options"],
        json!({"include_usage": true, "continuous_usage_stats": true})
    );
}

#[tokio::test]
async fn a_malformed_chunk_ends_the_stream_well_formed() {
    let mock = MockWorker::start(vec![
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"O\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":1}}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"con\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n",
    ])
    .await;
    let (status, _, body) = post(
        build_ctx(mock.url.clone()),
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 512, "stream": true,
               "messages": [{"role": "user", "content": "reply OK"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events = sse_events(&body);
    let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "error",
            "message_stop",
        ]
    );
    assert_eq!(events[4].1["error"]["type"], "api_error");
}

#[tokio::test]
async fn engine_error_is_rewrapped() {
    let mock = MockWorker::start_returning_error(
        StatusCode::BAD_REQUEST,
        json!({"object": "error", "message": "invalid json_schema", "type": "BadRequestError",
               "param": null, "code": 400}),
    )
    .await;
    let (status, _, body) = post(
        build_ctx(mock.url.clone()),
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": "x"}],
               "output_config": {"format": {"type": "json_schema", "schema": "nope"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_anthropic_error(&body, "invalid_request_error");
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["message"], "invalid json_schema");
}

#[tokio::test]
async fn router_side_rejections_use_the_anthropic_envelope() {
    let mock = MockWorker::start(vec![]).await;
    for req in [
        json!({"model": MODEL, "max_tokens": 16, "messages": []}),
        json!({"model": MODEL, "max_tokens": 16, "messages": [{"content": "x"}]}),
        json!({"model": MODEL, "messages": [{"role": "user", "content": "x"}]}),
    ] {
        let (status, _, body) =
            post(build_ctx(mock.url.clone()), "/v1/messages", req.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{req}");
        assert_anthropic_error(&body, "invalid_request_error");
    }
    assert!(
        captured(&mock).is_none(),
        "rejected requests must not reach the engine"
    );
}

#[tokio::test]
async fn count_tokens() {
    let mock = MockWorker::start(vec![]).await;
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::copy("tests/fixtures/tiny_tokenizer.json", &tokenizer).unwrap();
    // Known by its markers as Qwen3.8, which renders a system message only
    // first, as in SGLang; other templates demote a later one to a user turn.
    let template = "{# <function= <parameter= preserve_thinking Reasoning effort is set to #}\
        {% for m in messages %}<|im_start|>{{ m.role }}:{{ m.content }};{% endfor %}";
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({ "chat_template": template }).to_string(),
    )
    .unwrap();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(tokenizer.to_str().unwrap().into());
    let req = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello world"}]});

    // Any `model` name counts with the served model's tokenizer.
    let ctx = build_ctx_with(mock.url.clone(), cfg);
    for model in [MODEL, "no-such-model"] {
        let mut req = req.clone();
        req["model"] = json!(model);
        let (status, _, body) = post(ctx.clone(), "/v1/messages/count_tokens", req).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(v["input_tokens"].as_u64().unwrap() > 0, "{model}: {v}");
    }

    // The worker does not report rendering a later system message, so an
    // inline system turn's text goes in the user turn before it and the
    // template accepts it.
    let inline_system = json!({"model": MODEL, "messages": [
        {"role": "user", "content": "hello"},
        {"role": "system", "content": "env"},
        {"role": "user", "content": "world"},
    ]});
    let (status, _, body) = post(ctx.clone(), "/v1/messages/count_tokens", inline_system).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));

    // Without a chat template there is no exact count, and no raw-text guess.
    let (status, _, body) = post(
        build_ctx(mock.url.clone()),
        "/v1/messages/count_tokens",
        req,
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_anthropic_error(&body, "api_error");
    assert!(
        captured(&mock).is_none(),
        "count_tokens is answered by the router"
    );
}

/// An inline system turn reaches the engine as a system message only when
/// every worker reports a template that renders it there; otherwise its text
/// goes in the user turn before it.
#[tokio::test]
async fn inline_system_turns_follow_every_workers_template() {
    let req = json!({"model": MODEL, "max_tokens": 8, "messages": [
        {"role": "user", "content": "a"},
        {"role": "system", "content": "env"},
        {"role": "user", "content": "b"},
    ]});
    let in_place = req["messages"].clone();
    let attached = json!([
        {"role": "user", "content": "a\n\n<system>env</system>"},
        {"role": "user", "content": "b"},
    ]);
    for (reports, want) in [(&[true][..], in_place), (&[true, false], attached)] {
        let mut mocks = Vec::new();
        for _ in reports {
            mocks.push(MockWorker::start(vec![]).await);
        }
        let workers = mocks
            .iter()
            .zip(reports)
            .map(|(mock, &supports_inline_system)| {
                let profile = EngineProfile {
                    supports_inline_system,
                    ..WireProtocol::default().into()
                };
                (mock.url.clone(), profile)
            });
        let ctx = build_ctx_with_workers(config(), workers);
        let (status, _, body) = post(ctx, "/v1/messages", req.clone()).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let sent = mocks
            .iter()
            .find_map(captured)
            .expect("one worker served it");
        assert_eq!(sent["messages"], want, "{reports:?}");
    }
}

#[tokio::test]
async fn minimax_m31_count_tokens_matches_generation_effort() {
    let mock = MockWorker::start(vec![]).await;
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::copy("tests/fixtures/tiny_tokenizer.json", &tokenizer).unwrap();
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json"
    ))
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"chat_template": fixture["chat_template"]}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"minimax_m3_vl"}"#,
    )
    .unwrap();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(tokenizer.to_str().unwrap().into());
    cfg.model.aliases = vec!["s3://bucket/minimax".into()];
    let ctx = build_ctx_with_workers(
        cfg,
        [(mock.url.clone(), crate::common::chat_worker_profile())],
    );
    for model in [MODEL, "s3://bucket/minimax"] {
        let mut counts = Vec::new();
        for effort in ["low", "minimal"] {
            let request = json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello world"}],
                "output_config": {"effort": effort},
            });
            let (status, _, body) =
                post(ctx.clone(), "/v1/messages/count_tokens", request.clone()).await;
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
            let count = serde_json::from_slice::<Value>(&body).unwrap()["input_tokens"]
                .as_u64()
                .unwrap();
            counts.push(count);

            let mut request = request;
            request["max_tokens"] = 16.into();
            let (status, _, body) = post(ctx.clone(), "/v1/messages", request).await;
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
            let sent = captured(&mock).unwrap();
            assert_eq!(sent["model"], MODEL);
            assert_eq!(sent["reasoning_effort"], "low");
            assert_eq!(sent["input_ids"].as_array().unwrap().len() as u64, count);
        }
        assert_eq!(
            counts[0], counts[1],
            "minimal and low must count identically"
        );

        for kwargs in [
            json!({"reasoning_effort": "none"}),
            json!({"thinking_mode": "disabled"}),
        ] {
            let (status, _, body) = post(
                ctx.clone(),
                "/v1/messages/count_tokens",
                json!({"model": model, "messages": [{"role": "user", "content": "hi"}],
                       "chat_template_kwargs": kwargs}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_anthropic_error(&body, "invalid_request_error");
        }

        for kwargs in [
            None,
            Some(json!({"thinking_mode": "adaptive"})),
            Some(Value::Null),
        ] {
            for path in ["/v1/messages/count_tokens", "/v1/messages"] {
                mock.captured.lock().unwrap().last_body = None;
                let mut req = json!({
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking": {"type": "disabled"},
                });
                if path == "/v1/messages" {
                    req["max_tokens"] = 16.into();
                }
                if let Some(kwargs) = &kwargs {
                    req["chat_template_kwargs"] = kwargs.clone();
                }
                let (status, _, body) = post(ctx.clone(), path, req).await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "{model} {path} kwargs={kwargs:?}: {}",
                    String::from_utf8_lossy(&body)
                );
                assert_anthropic_error(&body, "invalid_request_error");
                assert!(
                    captured(&mock).is_none(),
                    "{model} {path} must not reach the worker"
                );
            }
        }
    }

    for kind in ["enabled", "adaptive"] {
        let mut req = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": kind},
        });
        let (status, _, body) = post(ctx.clone(), "/v1/messages/count_tokens", req.clone()).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        mock.captured.lock().unwrap().last_body = None;
        req["max_tokens"] = 16.into();
        let (status, _, body) = post(ctx.clone(), "/v1/messages", req).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let sent = captured(&mock).unwrap();
        assert!(sent.get("thinking").is_none(), "{kind}: {sent}");
        assert!(
            sent["chat_template_kwargs"].get("thinking_mode").is_none(),
            "{kind}: {sent}"
        );
    }
}

#[tokio::test]
async fn oversized_body_uses_the_anthropic_envelope() {
    let mock = MockWorker::start(vec![]).await;
    let big = "x".repeat(sgl_router::server::routes::chat::MAX_CHAT_BODY_BYTES);
    let (status, _, body) = post(
        build_ctx(mock.url.clone()),
        "/v1/messages",
        json!({"model": MODEL, "max_tokens": 16,
               "messages": [{"role": "user", "content": big}]}),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_anthropic_error(&body, "request_too_large");
}

#[tokio::test]
async fn count_tokens_accepts_tool_schema_regex_patterns() {
    let mock = MockWorker::start(vec![]).await;
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::copy("tests/fixtures/tiny_tokenizer.json", &tokenizer).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}{% if tools %}{% for t in tools %}{{ t.function.name }}{% endfor %}{% endif %}"}).to_string(),
    )
    .unwrap();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(tokenizer.to_str().unwrap().into());
    let ctx = build_ctx_with_workers(
        cfg,
        [(mock.url.clone(), crate::common::chat_worker_profile())],
    );
    let (status, _, body) = post(
        ctx.clone(),
        "/v1/messages/count_tokens",
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello world"}],
            "tools": [{
                "name": "lookup",
                "description": "Look up by id",
                "input_schema": {
                    "type": "object",
                    "properties": {"id": {"type": "string", "pattern": "^[a-z]+$"}},
                },
            }],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let count = serde_json::from_slice::<Value>(&body).unwrap()["input_tokens"]
        .as_u64()
        .unwrap();
    assert!(count > 0, "expected non-zero token count: {count}");

    // Invalid Draft 2020-12 tool schema must still be rejected.
    let (bad_status, _, _) = post(
        ctx,
        "/v1/messages/count_tokens",
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello world"}],
            "tools": [{
                "name": "lookup",
                "input_schema": {
                    "type": "object",
                    "properties": {"id": {"type": "bogus"}},
                },
            }],
        }),
    )
    .await;
    assert_ne!(bad_status, StatusCode::OK);

    // Multimodal VLM (GLM-5.3/5.4 image placeholder) with image + regex tool also succeeds.
    let vlm_dir = tempfile::tempdir().unwrap();
    let vlm_tok = vlm_dir.path().join("tokenizer.json");
    let vlm_fixture: Value = serde_json::from_str(include_str!(
        "../../../rust/sglang-processor/tests/fixtures/parity/glm-5.3-flash.json"
    ))
    .unwrap();
    let mut tok_json: Value =
        serde_json::from_str(include_str!("../fixtures/tiny_tokenizer.json")).unwrap();
    tok_json["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": 258,
            "content": "<|image|>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    std::fs::write(&vlm_tok, tok_json.to_string()).unwrap();
    std::fs::write(
        vlm_dir.path().join("config.json"),
        vlm_fixture["config"].to_string(),
    )
    .unwrap();
    let mut tok_cfg = vlm_fixture["special_tokens"].clone();
    tok_cfg["chat_template"] = vlm_fixture["chat_template"].clone();
    std::fs::write(
        vlm_dir.path().join("tokenizer_config.json"),
        tok_cfg.to_string(),
    )
    .unwrap();
    let mut vlm_cfg = config();
    vlm_cfg.model.tokenizer_path = Some(vlm_tok.to_str().unwrap().into());
    let vlm_ctx = build_ctx_with_workers(
        vlm_cfg,
        [(mock.url.clone(), crate::common::chat_worker_profile())],
    );
    assert!(vlm_ctx.preprocessor.tokenizers().renders_image_chat(MODEL));
    let (vlm_status, _, vlm_body) = post(
        vlm_ctx,
        "/v1/messages/count_tokens",
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                {"type": "text", "text": "hello world"},
            ]}],
            "tools": [{
                "name": "lookup",
                "input_schema": {
                    "type": "object",
                    "properties": {"id": {"type": "string", "pattern": "^[a-z]+$"}},
                },
            }],
        }),
    )
    .await;
    assert_eq!(
        vlm_status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&vlm_body)
    );
    let vlm_count = serde_json::from_slice::<Value>(&vlm_body).unwrap()["input_tokens"]
        .as_u64()
        .unwrap();
    assert!(vlm_count > 0, "expected non-zero VLM count: {vlm_count}");
}
