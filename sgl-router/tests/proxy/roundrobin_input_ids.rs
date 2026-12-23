// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `input_ids` forwarding is policy-independent: a load-only **round-robin**
//! policy on a chat-formatter model still forwards `input_ids` to the engine
//! (the engine-tokenization offload), even though it picks workers round-robin
//! and ignores the tokens for routing. Tokenization is gated on the model's
//! chat formatter at ingress, not on the policy.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig, TokenizerBackend,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::policies::{Policy, SelectionContext};
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::{EngineProfile, WireProtocol, Worker, WorkerRegistry};
use sglang_processor::openai::OpenAiSettings;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

use crate::common::mock_worker::MockWorker;

// deepseek-v4 id → the tokenizer registry auto-attaches the built-in V4 chat
// encoder, so the model has an engine-equivalent encode path.
const MODEL: &str = "deepseek-v4-tiny";

fn config() -> Config {
    Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            ..Default::default()
        },
        observability: ObservabilityConfig::default(),
        model: ModelConfig {
            aliases: Vec::new(),
            id: MODEL.into(),
            tokenizer_path: Some("tests/fixtures/tiny_tokenizer.json".into()),
            disable_input_ids_forwarding: false,
            disable_media_input_ids_forwarding: false,
            tokenizer: Default::default(),
            policy: PolicyKind::RoundRobin,
            decode_policy: Default::default(),
            dp_aware: false,
            dp_rank_policy: Default::default(),
            decode_dp_rank_policy: None,
            bucket_config: None,
            reorg_buckets: None,
            reorg_admission: Default::default(),
            circuit_breaker: None,
            cache_aware: None,
            sticky: None,
            affinity: None,
            fused: None,
            eligibility: None,
            sampling_overrides: Default::default(),
            default_chat_template_kwargs: Default::default(),
        },
        discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
            urls: vec!["http://placeholder:0".into()],
        }),
        proxy: ProxyConfig::default(),
        router_inflight_load: InflightLoadConfig::default(),
    }
}

fn build_ctx(url: String) -> Arc<AppContext> {
    build_ctx_with_config(url, config())
}

fn build_ctx_with_config(url: String, cfg: Config) -> Arc<AppContext> {
    build_ctx_with_profile(url, cfg, WireProtocol::default().into())
}

/// [`build_ctx_with_config`] whose worker introspected as `profile`.
fn build_ctx_with_profile(url: String, cfg: Config, profile: EngineProfile) -> Arc<AppContext> {
    // The handler tokenizes via the AppContext's registry (which carries the V4
    // encoder); the RoundRobin policy itself needs no tokenizer.
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    assert!(tokenizers.has_chat_formatter(MODEL));
    let registry = Arc::new(WorkerRegistry::default());
    let spec = WorkerSpec {
        id: WorkerId(url.clone()),
        url,
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId(MODEL.into())],
        ..Default::default()
    };
    let _ = registry.add_with_cb(spec, None, profile);
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies))
}

fn template_config(tokenizer_config: Value) -> (tempfile::TempDir, Config) {
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::copy("tests/fixtures/tiny_tokenizer.json", &tokenizer).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        tokenizer_config.to_string(),
    )
    .unwrap();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(tokenizer.to_str().unwrap().into());
    (dir, cfg)
}

fn without_forwarding(mut cfg: Config, policy: PolicyKind) -> Config {
    cfg.model.policy = policy;
    cfg.model.cache_aware = (policy == PolicyKind::CacheAware).then(Default::default);
    cfg.model.disable_input_ids_forwarding = true;
    cfg
}

fn without_minted_rid(mut body: Value) -> Value {
    let rid = body
        .as_object_mut()
        .expect("a forwarded chat body is an object")
        .remove("rid");
    assert!(
        rid.as_ref()
            .and_then(Value::as_str)
            .is_some_and(crate::common::is_engine_shaped_rid),
        "plain mode must mint an abort rid; got {rid:?}",
    );
    body
}

async fn assert_forwarded_unchanged(ctx: &Arc<AppContext>, mock: &MockWorker, request: &Value) {
    assert_eq!(send(Arc::clone(ctx), request.clone()).await, StatusCode::OK);
    assert_eq!(without_minted_rid(captured(mock)), *request);
    assert!(!ctx
        .metrics
        .render()
        .contains("sgl_router_ingress_tokenize_errors_total{"));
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

/// A round-robin (load-only) policy still forwards `input_ids` on a
/// chat-formatter model — the offload is decoupled from routing.
#[tokio::test]
async fn round_robin_plain_chat_forwards_input_ids() {
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx(mock.url.clone());
    let status = send(
        ctx,
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello there friend"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let body = captured(&mock);
    let ids = body.get("input_ids").and_then(|v| v.as_array());
    assert!(
        ids.is_some_and(|a| !a.is_empty()),
        "round-robin must forward input_ids on a chat-formatter model; got {body}"
    );
    assert!(
        body.get("messages").is_some(),
        "messages must be retained alongside input_ids; got {body}"
    );
}

#[tokio::test]
async fn forwarding_opt_out_preserves_messages_and_caller_ids() {
    for policy in [PolicyKind::RoundRobin, PolicyKind::CacheAware] {
        let mock = MockWorker::start(vec![]).await;
        let ctx = build_ctx_with_config(mock.url.clone(), without_forwarding(config(), policy));
        let mut request =
            json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
        assert_forwarded_unchanged(&ctx, &mock, &request).await;
        request["input_ids"] = json!([42, 43]);
        assert_forwarded_unchanged(&ctx, &mock, &request).await;
    }
}

#[tokio::test]
async fn forwarding_opt_out_keeps_ingress_tokens_for_routing() {
    #[derive(Debug)]
    struct ExpectTokens(Vec<u32>);
    impl Policy for ExpectTokens {
        fn needs_request_tokens(&self) -> bool {
            true
        }

        fn select(
            &self,
            workers: &[Arc<Worker>],
            ctx: &SelectionContext<'_>,
        ) -> Option<Arc<Worker>> {
            assert_eq!(ctx.request_tokens(), Some(self.0.as_slice()));
            workers.first().cloned()
        }
    }

    let mock = MockWorker::start(vec![]).await;
    let cfg = without_forwarding(config(), PolicyKind::RoundRobin);
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    let request = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    let expected = ctx
        .preprocessor
        .tokenizers()
        .encode_chat(MODEL, &request)
        .unwrap();
    ctx.policies
        .insert(ModelId(MODEL.into()), Arc::new(ExpectTokens(expected)));
    assert_forwarded_unchanged(&ctx, &mock, &request).await;
}

/// Array-only deployments must opt out until Dynamo exposes its conversion flag.
#[tokio::test]
async fn array_only_template_opt_out_preserves_engine_processing() {
    let (_dir, cfg) = template_config(json!({
        "chat_template": "{% for m in messages %}{% for part in m.content %}{{ part.text }}{% endfor %}{% endfor %}"
    }));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(
        mock.url.clone(),
        without_forwarding(cfg, PolicyKind::CacheAware),
    );
    let request = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    assert!(!ctx
        .preprocessor
        .tokenizers()
        .encode_chat(MODEL, &request)
        .unwrap()
        .is_empty());
    assert_forwarded_unchanged(&ctx, &mock, &request).await;
}

#[tokio::test]
async fn template_with_date_helper_forwards_input_ids() {
    // GPT-OSS uses strftime_now; a bare Jinja probe incorrectly blocks it.
    let (_dir, cfg) = template_config(json!({
        "chat_template": "{{ strftime_now('%Y-%m-%d') }}{% for m in messages %}{{ m.content }}{% endfor %}"
    }));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    let request = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    let expected = ctx
        .preprocessor
        .tokenizers()
        .encode_chat(MODEL, &request)
        .unwrap();
    assert_eq!(send(ctx, request.clone()).await, StatusCode::OK);
    let body = captured(&mock);
    assert_eq!(body["input_ids"], json!(expected));
    assert_eq!(body["messages"], request["messages"]);
}

#[tokio::test]
async fn disabled_forwarding_does_not_count_routing_render_failures_as_offload_errors() {
    let (_dir, cfg) =
        template_config(json!({"chat_template": "{{ raise_exception('cannot render') }}"}));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(
        mock.url.clone(),
        without_forwarding(cfg, PolicyKind::CacheAware),
    );
    let request = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    assert!(ctx
        .preprocessor
        .tokenizers()
        .encode_chat(MODEL, &request)
        .is_none());
    assert_forwarded_unchanged(&ctx, &mock, &request).await;
}

/// One forwarding outcome books per dispatched chat request.
#[tokio::test]
async fn input_ids_forwarding_metric_books_outcome_per_request() {
    let chat = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    let mut tools = chat.clone();
    tools["tools"] = json!([{"type": "function", "function": {"name": "f"}}]);
    let mut image = chat.clone();
    image["messages"][0]["content"] =
        json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]);
    let mut caller_ids = chat.clone();
    caller_ids["input_ids"] = json!([1, 2]);
    for (cfg, request, outcome) in [
        (config(), &chat, "forwarded"),
        (config(), &tools, "forwarded"),
        (config(), &caller_ids, "ineligible"),
        (config(), &image, "ineligible_multimodal"),
        (
            without_forwarding(config(), PolicyKind::RoundRobin),
            &chat,
            "disabled",
        ),
    ] {
        let mock = MockWorker::start(vec![]).await;
        let ctx = build_ctx_with_config(mock.url.clone(), cfg);
        assert_eq!(
            send(Arc::clone(&ctx), request.clone()).await,
            StatusCode::OK
        );
        let expected = format!(
            r#"sgl_router_input_ids_forwarding_total{{model_id="{MODEL}",outcome="{outcome}"}} 1"#
        );
        let rendered = ctx.metrics.render();
        assert!(
            rendered.contains(&expected),
            "missing {expected}; got:\n{rendered}"
        );
    }
}

/// A successful plain-chat forward on a chat-formatter model must NOT emit
/// `sgl_router_ingress_tokenize_errors_total` — that counter fires only when the
/// offload was expected but the encoder failed.
#[tokio::test]
async fn successful_forward_does_not_emit_ingress_tokenize_error() {
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx(mock.url.clone());

    let status = send(
        Arc::clone(&ctx),
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello there friend"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let status = send(
        Arc::clone(&ctx),
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let m = ctx.metrics.render();
    assert!(
        m.contains("# TYPE sgl_router_ingress_tokenize_errors_total counter"),
        "the error counter family must be exposed; got:\n{m}",
    );
    assert!(
        !m.contains("sgl_router_ingress_tokenize_errors_total{"),
        "healthy forwards must not emit the error counter; got:\n{m}",
    );
}

#[tokio::test]
async fn reasoning_history_preserves_messages_without_forwarding_ids() {
    let (_dir, cfg) = template_config(json!({
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
    }));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    let mut request = json!({"model": MODEL, "messages": [
        {"role":"user", "content":"hi"},
        {"role":"assistant", "content":"answer", "reasoning_content":"prior reasoning"},
        {"role":"user", "content":"next"}
    ]});
    assert!(!ctx
        .preprocessor
        .tokenizers()
        .encode_chat(MODEL, &request)
        .unwrap()
        .is_empty());
    assert_forwarded_unchanged(&ctx, &mock, &request).await;

    request["messages"][1]
        .as_object_mut()
        .unwrap()
        .remove("reasoning_content");
    assert_eq!(send(ctx, request).await, StatusCode::OK);
    assert!(captured(&mock).get("input_ids").is_some());
}

/// Strict-template rewrites are used for routing only; the engine gets the original turns.
#[tokio::test]
async fn role_rewrites_preserve_messages_without_forwarding_ids() {
    let template = concat!(
        "{%- set ns = namespace(prev='') -%}",
        "{%- for m in messages -%}",
        "{%- if m.role == 'system' and not loop.first -%}",
        "{{ raise_exception('System message must be first.') }}",
        "{%- endif -%}",
        "{%- if m.role == 'user' and ns.prev == 'user' -%}",
        "{{ raise_exception('Conversation roles must alternate.') }}",
        "{%- endif -%}",
        "{{ m.role }}:{{ m.content }};",
        "{%- set ns.prev = m.role -%}",
        "{%- endfor -%}"
    );
    let (_dir, cfg) = template_config(json!({
        "chat_template": template, "sp_model_kwargs": {"enable_sampling": false}
    }));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    for roles in [
        vec!["user", "user"],
        vec!["system", "system", "user"],
        vec!["user", "assistant", "system", "user"],
    ] {
        let messages: Vec<_> = roles
            .iter()
            .map(|role| json!({"role": role, "content": "text"}))
            .collect();
        let request = json!({"model": MODEL, "messages": messages});
        assert!(!ctx
            .preprocessor
            .tokenizers()
            .encode_chat(MODEL, &request)
            .unwrap()
            .is_empty());
        assert_forwarded_unchanged(&ctx, &mock, &request).await;
    }
    let request = json!({"model": MODEL, "messages": [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "next"}
    ]});
    assert_eq!(send(ctx, request).await, StatusCode::OK);
    assert!(captured(&mock).get("input_ids").is_some());
}

#[path = "../fixtures/kimi_k3.rs"]
mod kimi_fixture;

#[tokio::test]
async fn generate_kimi_ids_preserve_engine_chunk_boundaries() {
    for backend in [TokenizerBackend::Hf, TokenizerBackend::Fast] {
        generate_kimi_ids_preserve_engine_chunk_boundaries_on(backend).await;
    }
}

/// Raw `/generate` text takes Kimi's chunked encoding on either tiktoken engine.
async fn generate_kimi_ids_preserve_engine_chunk_boundaries_on(backend: TokenizerBackend) {
    let mock = MockWorker::start(vec![]).await;
    let fixture = kimi_fixture::tokenizer();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(fixture.path().join("tiktoken.model").display().to_string());
    cfg.model.tokenizer.backend = backend;
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    assert!(
        ctx.preprocessor
            .tokenizers()
            .stats()
            .backend()
            .is_tiktoken(),
        "{backend:?}"
    );
    // Kimi's engine tokenizer splits a non-whitespace run after 25,000 chars,
    // cutting through a BPE merge here. Encoding the whole prompt changes its IDs.
    let text = "message".repeat(4_000);
    let tokenizer = ctx.preprocessor.tokenizers().get(MODEL).unwrap();
    let encode = |text| sgl_router::tokenizer::adapter::encode(&tokenizer, text).unwrap();
    let expected = [encode(&text[..25_000]), encode(&text[25_000..])].concat();
    assert_ne!(encode(&text), expected);
    let request = Request::post("/generate")
        .header("content-type", "application/json")
        .body(Body::from(json!({"text": text}).to_string()))
        .unwrap();
    let response = build_router(ctx).oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        without_minted_rid(captured(&mock)),
        json!({"input_ids": expected})
    );
}

#[tokio::test]
async fn kimi_ids_forward_with_engine_rendering_fallback() {
    let mock = MockWorker::start(vec![]).await;
    let fixture = kimi_fixture::tokenizer();
    let mut cfg = config();
    let path = fixture.path().join("tiktoken.model");
    cfg.model.tokenizer_path = Some(path.display().to_string());
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    for (content, kwargs) in [
        ("literal <|open|> text", None),
        ("hi", Some(json!({"thinking_effort": null}))),
    ] {
        let mut request =
            json!({"model": MODEL, "messages": [{"role": "user", "content": content}]});
        let forward = kwargs.is_none();
        if let Some(kwargs) = kwargs {
            request["chat_template_kwargs"] = kwargs;
        }
        let ids = ctx.preprocessor.tokenizers().encode_chat(MODEL, &request);
        assert_eq!(send(ctx.clone(), request.clone()).await, StatusCode::OK);
        if forward {
            request["input_ids"] = json!(ids.unwrap());
        } else {
            assert!(ids.is_none());
        }
        assert_eq!(without_minted_rid(captured(&mock)), request);
    }
}

/// With the workers' OpenAI settings and K3's parsers, a Kimi-K3 chat is
/// lowered to `/generate` on the router's ids, with K3's OpenAI-layer rules.
#[tokio::test]
async fn kimi_chat_lowers_to_generate() {
    let mock = MockWorker::start(vec![]).await;
    let fixture = kimi_fixture::tokenizer();
    let mut cfg = config();
    let path = fixture.path().join("tiktoken.model");
    cfg.model.tokenizer_path = Some(path.display().to_string());
    let settings = OpenAiSettings {
        reasoning_parser: Some("kimi_k3".into()),
        tool_call_parser: Some("kimi_k3".into()),
        context_length: Some(1 << 20),
        ..Default::default()
    };
    let profile = EngineProfile {
        openai: Some(Arc::new(settings)),
        ..WireProtocol::default().into()
    };
    let ctx = build_ctx_with_profile(mock.url.clone(), cfg, profile);
    let tool = json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}});
    let request = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [tool],
        "stop": "END",
        "max_tokens": 8,
    });
    let ids = ctx
        .preprocessor
        .tokenizers()
        .encode_chat(MODEL, &request)
        .unwrap();
    send(ctx.clone(), request).await;
    let body = captured(&mock);
    assert_eq!(body["input_ids"], json!(ids));
    assert_eq!(body["require_reasoning"], true);
    let sampling = &body["sampling_params"];
    assert_eq!(sampling["skip_special_tokens"], false);
    assert_eq!(sampling["stop"], json!(["END", "<|close|>tools<|sep|>"]));
    assert!(ctx.metrics.render().contains(&format!(
        "sgl_router_input_ids_forwarding_total{{model_id=\"{MODEL}\",outcome=\"forwarded\"}} 1"
    )));
}

/// With the cookbook's `qwen3` and `qwen3_coder` parsers, a Qwen3.8 chat is
/// lowered to `/generate` on the router's ids. Its template reasons unless
/// `enable_thinking` is false, as SGLang resolves the template's toggle.
#[tokio::test]
async fn qwen38_chat_lowers_to_generate() {
    let mock = MockWorker::start(vec![]).await;
    // The markers that pick the Qwen3.8 formatter, around a minimal render.
    let template = "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n\
        {%- endfor %}<|im_start|>assistant\n\
        {%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n\
        {%- else %}<think>\n{%- endif %}\
        {#- <function= <parameter= preserve_thinking Reasoning effort is set to #}";
    let (_dir, cfg) = template_config(json!({"chat_template": template}));
    let settings = OpenAiSettings {
        reasoning_parser: Some("qwen3".into()),
        tool_call_parser: Some("qwen3_coder".into()),
        context_length: Some(1 << 18),
        ..Default::default()
    };
    let profile = EngineProfile {
        openai: Some(Arc::new(settings)),
        ..WireProtocol::default().into()
    };
    let ctx = build_ctx_with_profile(mock.url.clone(), cfg, profile);
    let tool = json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}});
    for (kwargs, thinking) in [
        (json!(null), true),
        (json!({"enable_thinking": false}), false),
    ] {
        let request = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [tool],
            "chat_template_kwargs": kwargs,
            "max_tokens": 8,
        });
        let ids = ctx
            .preprocessor
            .tokenizers()
            .encode_chat(MODEL, &request)
            .unwrap();
        send(ctx.clone(), request).await;
        let body = captured(&mock);
        assert!(
            body.get("messages").is_none(),
            "lowered to /generate: {body}"
        );
        assert_eq!(body["input_ids"], json!(ids));
        assert_eq!(body["require_reasoning"], thinking);
        assert_eq!(body["sampling_params"]["skip_special_tokens"], false);
        assert_eq!(body["sampling_params"]["stop"], Value::Null);
    }
}

fn minimax_image_config() -> (tempfile::TempDir, Config) {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(crate::common::minimax_m3::image_tokenizer(dir.path()));
    (dir, cfg)
}

fn image_chat() -> Value {
    json!({"model": MODEL, "messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "high"}}
        ]},
        {"role": "assistant", "content": "a cat"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "and this?"}
        ]}
    ]})
}

#[tokio::test]
async fn image_chat_forwards_input_ids_unless_switched_off() {
    let chat = image_chat();
    let (_fp_dir, fp_cfg) = minimax_image_config();
    let matching_fp = TokenizerRegistry::load_from_config(&fp_cfg)
        .unwrap()
        .chat_template_fingerprint(MODEL)
        .expect("minimax fixture should have chat template fingerprint");
    for (disable_ids, disable_image_ids, worker_supports, template_fp, outcome) in [
        (false, false, true, Some(matching_fp.as_str()), "forwarded"),
        (false, false, true, None, "ineligible_multimodal"),
        (
            false,
            false,
            true,
            Some("mismatched-template-fingerprint"),
            "ineligible_multimodal",
        ),
        (
            false,
            false,
            false,
            Some(matching_fp.as_str()),
            "ineligible_multimodal",
        ),
        (
            false,
            true,
            true,
            Some(matching_fp.as_str()),
            "ineligible_multimodal",
        ),
        (true, false, true, Some(matching_fp.as_str()), "disabled"),
    ] {
        let (_dir, mut cfg) = minimax_image_config();
        cfg.model.disable_input_ids_forwarding = disable_ids;
        cfg.model.disable_media_input_ids_forwarding = disable_image_ids;
        let mock = MockWorker::start(vec![]).await;
        let profile = EngineProfile {
            supports_image_input_ids: worker_supports,
            image_input_ids_template_fingerprint: template_fp.map(str::to_string),
            ..WireProtocol::default().into()
        };
        let ctx = build_ctx_with_profile(mock.url.clone(), cfg, profile);
        let image = ctx.preprocessor.tokenizers().media_token_ids()[0];
        let ids = ctx
            .preprocessor
            .tokenizers()
            .encode_chat(MODEL, &chat)
            .unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == image).count(), 2);
        assert_eq!(send(Arc::clone(&ctx), chat.clone()).await, StatusCode::OK);
        let body = without_minted_rid(captured(&mock));
        if outcome == "forwarded" {
            assert_eq!(body["input_ids"], json!(ids));
            let mut rest = body.clone();
            rest.as_object_mut().unwrap().remove("input_ids");
            assert_eq!(rest, chat);
        } else {
            assert_eq!(body, chat, "{outcome}");
        }
        let expected = format!(
            r#"sgl_router_input_ids_forwarding_total{{model_id="{MODEL}",outcome="{outcome}"}} 1"#
        );
        let rendered = ctx.metrics.render();
        assert!(
            rendered.contains(&expected),
            "missing {expected}; got:\n{rendered}"
        );
    }
}

async fn captured_eventually(mock: &MockWorker) -> Value {
    for _ in 0..400 {
        let body = mock.captured.lock().unwrap().last_body.clone();
        if let Some(body) = body {
            return serde_json::from_slice(&body).unwrap();
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("no request body captured");
}

#[tokio::test]
async fn pd_prefill_and_decode_get_the_same_image_chat_body() {
    for (prefill_supports, decode_supports, expect_ids) in [
        (true, true, true),
        (true, false, false),
        (false, true, false),
    ] {
        let prefill = MockWorker::start(vec![]).await;
        let decode = MockWorker::start(vec![]).await;
        let (_dir, cfg) = minimax_image_config();
        let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
        let registry = Arc::new(WorkerRegistry::default());
        for (id, url, mode, bootstrap_port, supports_image_input_ids) in [
            (
                "p1",
                &prefill.url,
                WorkerMode::Prefill,
                Some(8997),
                prefill_supports,
            ),
            ("d1", &decode.url, WorkerMode::Decode, None, decode_supports),
        ] {
            let spec = WorkerSpec {
                id: WorkerId(id.into()),
                url: url.clone(),
                mode,
                model_ids: vec![ModelId(MODEL.into())],
                bootstrap_port,
                ..Default::default()
            };
            let profile = EngineProfile {
                supports_image_input_ids,
                image_input_ids_template_fingerprint: tokenizers.chat_template_fingerprint(MODEL),
                ..WireProtocol::default().into()
            };
            registry.add_with_cb(spec, None, profile).unwrap();
        }
        let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
        let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
        let ctx = Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies));
        let chat = image_chat();
        let ids = ctx
            .preprocessor
            .tokenizers()
            .encode_chat(MODEL, &chat)
            .unwrap();
        assert_eq!(send(Arc::clone(&ctx), chat.clone()).await, StatusCode::OK);
        let prefill_body = captured_eventually(&prefill).await;
        let decode_body = captured_eventually(&decode).await;
        assert_eq!(prefill_body, decode_body);
        assert_eq!(prefill_body["messages"], chat["messages"]);
        if expect_ids {
            assert_eq!(prefill_body["input_ids"], json!(ids));
        } else {
            assert!(
                prefill_body.get("input_ids").is_none(),
                "must not inject image input_ids when P/D support is ({prefill_supports}, {decode_supports}): {prefill_body}"
            );
        }
    }
}
