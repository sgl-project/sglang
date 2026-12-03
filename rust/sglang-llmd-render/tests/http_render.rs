use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

use axum::Router;
use axum::body::{Body, Bytes, to_bytes};
use axum::http::{Request, Response, StatusCode, header};
use serde_json::{Value, json};
use sglang_llmd_render::{RenderConfig, RenderService, build_router};
use sglang_processor::resolve_tokenizer_file;
use tower::ServiceExt;

const MODEL: &str = "served-model";
const RENDER: &str = "/v1/chat/completions/render";
const TOKENIZER: &str =
    include_str!("../../sglang-processor/tests/fixtures/tiny-chat/tokenizer.json");
static JINJA: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../sglang-processor/tests/fixtures/parity/shared-jinja.json"
    ))
    .unwrap()
});
static LEGACY: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../sglang-processor/tests/fixtures/parity/legacy-bos.json"
    ))
    .unwrap()
});

fn case<'a>(fixture: &'a Value, name: &str) -> &'a Value {
    fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap()
}

fn request(case: &Value) -> Value {
    let mut body = case["request"].clone();
    body["model"] = json!(MODEL);
    body
}

fn basic() -> Value {
    request(case(&JINJA, "checkpoint_verbatim"))
}

struct Checkpoint(PathBuf);

impl Checkpoint {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = loop {
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("sglang-llmd-render-{}-{seq}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => break Self(path),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create temporary checkpoint: {e}"),
            }
        };
        dir.write("config.json", &JINJA["config"]);
        dir.write_tokenizer_config(json!({}));
        fs::write(dir.0.join("tokenizer.json"), TOKENIZER).unwrap();
        dir
    }

    fn write(&self, name: &str, contents: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(contents).unwrap()).unwrap();
    }

    fn write_tokenizer_config(&self, fields: Value) {
        let mut config = JINJA["special_tokens"].clone();
        config["chat_template"] = JINJA["chat_template"].clone();
        config
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        self.write("tokenizer_config.json", &config);
    }

    fn remove_auto_bos(&self) {
        let mut tokenizer: Value = serde_json::from_str(TOKENIZER).unwrap();
        tokenizer["post_processor"] = Value::Null;
        self.write("tokenizer.json", &tokenizer);
    }

    fn config(&self) -> RenderConfig {
        render_config(self.0.to_str().unwrap())
    }
}

fn render_config(model_dir: &str) -> RenderConfig {
    RenderConfig {
        model_dir: model_dir.into(),
        model_name: MODEL.into(),
        revision: None,
        chat_template: None,
        tool_call_parser: None,
        reasoning_parser: None,
        hf_chat_template_name: None,
        multimodal: false,
        default_chat_template_kwargs: Default::default(),
        max_body_bytes: 8192,
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn router(config: RenderConfig) -> Router {
    build_router(Arc::new(RenderService::new(config).unwrap()))
}

async fn send(app: &Router, req: Request<Body>) -> Response<Bytes> {
    let (parts, body) = app.clone().oneshot(req).await.unwrap().into_parts();
    Response::from_parts(parts, to_bytes(body, 64 * 1024).await.unwrap())
}

async fn post(app: &Router, body: impl Into<Body>) -> Response<Bytes> {
    send(
        app,
        Request::post(RENDER)
            .header(header::CONTENT_TYPE, "application/json")
            .body(body.into())
            .unwrap(),
    )
    .await
}

async fn assert_ids(app: &Router, body: Value, expected: &Value) {
    assert!(expected.is_array());
    let response = post(app, body.to_string()).await;
    assert_eq!(response.status(), StatusCode::OK, "{body}: {response:?}");
    assert!(
        response.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("application/json")
    );
    assert_eq!(
        serde_json::from_slice::<Value>(response.body()).unwrap(),
        json!({"token_ids": expected}),
        "{body}"
    );
}

async fn assert_status(app: &Router, body: Value, expected: StatusCode) {
    let response = post(app, body.to_string()).await;
    assert_eq!(response.status(), expected, "{body}: {response:?}");
}

async fn assert_healthy(app: &Router) {
    let response = send(app, Request::get("/health").body(Body::empty()).unwrap()).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.body(), "ok");
}

// Wrong-model routing and process health still work on a declined deployment.
async fn assert_static_decline(config: RenderConfig) -> Bytes {
    let app = router(config);
    assert_healthy(&app).await;
    assert_status(&app, json!({"model":"unknown"}), StatusCode::NOT_FOUND).await;
    let response = post(&app, basic().to_string()).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{response:?}");
    let invalid = post(&app, json!({"model":MODEL}).to_string()).await;
    assert_eq!(invalid.status(), response.status());
    assert_eq!(invalid.body(), response.body());
    response.into_body()
}

#[tokio::test]
async fn plain_chat_matches_python() {
    let checkpoint = Checkpoint::new();
    let app = router(checkpoint.config());
    for name in [
        "checkpoint_verbatim",
        "text_parts",
        "text_parts_continuation",
    ] {
        let case = case(&JINJA, name);
        assert_ids(&app, request(case), &case["token_ids"]).await;
    }
}

fn cached_config(fixture: &Value) -> Option<RenderConfig> {
    let model = fixture["model"].as_str().unwrap();
    let revision = fixture["revision"].as_str().unwrap();
    if resolve_tokenizer_file(model, Some(revision)).is_none() {
        assert!(
            std::env::var_os("SGLANG_TEST_REQUIRE_TOKENIZERS").is_none(),
            "required tokenizer missing for {model}@{revision}"
        );
        eprintln!("{model}@{revision} is not in the HF cache: skipping render check");
        return None;
    }
    let mut config = render_config(model);
    config.revision = Some(revision.into());
    Some(config)
}

#[tokio::test]
async fn cached_qwen_multimodal_text_ids_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../sglang-processor/tests/fixtures/parity/qwen3.5-9b.json"
    ))
    .unwrap();
    let Some(mut config) = cached_config(&fixture) else {
        return;
    };
    let with_default = case(&fixture, "request_over_default");
    config.default_chat_template_kwargs =
        serde_json::from_value(with_default["default_chat_template_kwargs"].clone()).unwrap();
    assert_ids(
        &router(config),
        request(with_default),
        &with_default["token_ids"],
    )
    .await;

    let app = router(cached_config(&fixture).unwrap());
    for name in ["plain", "explicit_no_thinking", "continued_parts"] {
        let case = case(&fixture, name);
        assert_ids(&app, request(case), &case["token_ids"]).await;
    }
}

#[tokio::test]
async fn cached_kimi_statically_declines() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../sglang-processor/tests/fixtures/parity/kimi-k3.json"
    ))
    .unwrap();
    if let Some(config) = cached_config(&fixture) {
        assert_eq!(
            assert_static_decline(config).await,
            "multimodal worker cannot reuse text-only prompt IDs"
        );
    }
}

#[tokio::test]
async fn epp_fields_and_permitted_options_preserve_prompt_ids() {
    let checkpoint = Checkpoint::new();
    let mut config = checkpoint.config();
    config.hf_chat_template_name = Some("  ".into());
    let app = router(config);
    for fields in [
        json!({"max_tokens":1, "max_completion_tokens":1, "min_tokens":0}),
        json!({"return_mm_kwargs":false, "mm_payload":"none"}),
        json!({"kv_transfer_params":{}}),
        json!({"kv_transfer_params":{"prompt_token_ids":null,"peer":"other"}}),
        json!({"n":1,"tools":[],"tool_choice":"none","response_format":{"type":"text"}}),
        json!({"echo":false,"return_prompt_text":"","tool_choice":"auto","chat_template_kwargs":{}}),
        json!({"echo":"","return_prompt_text":false}),
        json!({"n":null,"tools":null,"functions":null,"function_call":null,"tool_choice":null,
            "kv_transfer_params":null,"input_ids":null,"response_format":null,"chat_template_kwargs":null,
            "echo":null,"return_prompt_text":null,"audio":null,"prediction":null,"modalities":null,
            "web_search_options":null,"doc_split_options":null,"mm_processor_kwargs":null}),
    ] {
        let mut body = basic();
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        assert_ids(
            &app,
            body,
            &case(&JINJA, "checkpoint_verbatim")["token_ids"],
        )
        .await;
    }
}

#[tokio::test]
async fn deployment_kwargs_and_request_overrides_match_python() {
    let checkpoint = Checkpoint::new();
    let enabled = case(&JINJA, "request_over_default");
    let disabled = case(&JINJA, "explicit_over_request");
    checkpoint.write_tokenizer_config(json!({"chat_template":enabled["chat_template"]}));
    let mut config = checkpoint.config();
    config
        .default_chat_template_kwargs
        .insert("enable_thinking".into(), json!(true));
    let app = router(config);
    assert_ids(&app, basic(), &enabled["token_ids"]).await;
    assert_ids(&app, request(disabled), &disabled["token_ids"]).await;
}

#[tokio::test]
async fn health_model_json_and_body_limit() {
    let checkpoint = Checkpoint::new();
    let mut config = checkpoint.config();
    let body = basic().to_string();
    config.max_body_bytes = body.len();
    let app = router(config);
    assert_healthy(&app).await;
    for body in [
        json!({}),
        json!({"model":null}),
        json!({"model":"other"}),
        json!({"model":1}),
    ] {
        assert_status(&app, body, StatusCode::NOT_FOUND).await;
    }
    for bytes in [b"{".as_slice(), b"null", b"true", b"[]", b"42", &[0xff]] {
        assert_eq!(post(&app, bytes).await.status(), StatusCode::BAD_REQUEST);
    }
    assert_eq!(post(&app, body.clone()).await.status(), StatusCode::OK);
    assert_eq!(
        post(&app, body + " ").await.status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[tokio::test]
async fn configured_body_limit_above_two_mib() {
    let checkpoint = Checkpoint::new();
    let mut config = checkpoint.config();
    const MIB: usize = 1024 * 1024;
    config.max_body_bytes = 3 * MIB;
    let app = router(config);
    let mut body = basic().to_string() + &" ".repeat(2 * MIB);
    assert_eq!(post(&app, body.clone()).await.status(), StatusCode::OK);
    body.push_str(&" ".repeat(MIB));
    assert_eq!(
        post(&app, body).await.status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[test]
fn invalid_configuration_prevents_startup() {
    let checkpoint = Checkpoint::new();
    let mut cfg = checkpoint.config();
    cfg.model_name = " \t".into();
    assert!(RenderService::new(cfg).is_err());
    let mut cfg = checkpoint.config();
    cfg.max_body_bytes = 0;
    assert!(RenderService::new(cfg).is_err());
    let mut cfg = checkpoint.config();
    cfg.default_chat_template_kwargs
        .insert("chat_template".into(), Value::Null);
    assert!(RenderService::new(cfg).is_err());
}

#[tokio::test]
async fn unsupported_configuration_and_load_failures_decline() {
    let checkpoint = Checkpoint::new();
    let mut cfg = checkpoint.config();
    cfg.hf_chat_template_name = Some(" tool_use ".into());
    assert_static_decline(cfg).await;
    let mut cfg = checkpoint.config();
    cfg.tool_call_parser = Some(" aUtO ".into());
    assert_static_decline(cfg).await;
    let mut cfg = checkpoint.config();
    cfg.reasoning_parser = Some("\tAUTO".into());
    assert_static_decline(cfg).await;
    let mut cfg = checkpoint.config();
    cfg.chat_template = Some(checkpoint.0.join("missing.jinja").to_str().unwrap().into());
    assert_static_decline(cfg).await;
    fs::remove_file(checkpoint.0.join("tokenizer.json")).unwrap();
    assert_static_decline(checkpoint.config()).await;
}

#[tokio::test]
async fn worker_specific_encoders_and_lossy_tokenizers_decline() {
    let checkpoint = Checkpoint::new();
    checkpoint.remove_auto_bos();
    for arch in [
        "MossVLForConditionalGeneration",
        "UnlimitedOCRForCausalLM",
        "UnlimitedOCRV2ForCausalLM",
        "CustomErnie5_5ForCausalLM",
        "MixedERNIE5_5",
        "CustomINKLING2LoopForConditionalGeneration",
    ] {
        checkpoint.write("config.json", &json!({"architectures":["Other",arch]}));
        assert_static_decline(checkpoint.config()).await;
    }
    for model_type in ["ERNIE5_5_MOE", "custom_InKlInG_model"] {
        checkpoint.write("config.json", &json!({"model_type":model_type}));
        assert_static_decline(checkpoint.config()).await;
    }
    checkpoint.write("config.json", &JINJA["config"]);
    checkpoint.write_tokenizer_config(json!({"tokenizer_class":"CustomMISTRALCommonTokenizer"}));
    assert_static_decline(checkpoint.config()).await;
    checkpoint.write_tokenizer_config(json!({}));
    checkpoint.write("tekken.json", &json!({}));
    assert_static_decline(checkpoint.config()).await;
}

#[tokio::test]
async fn unreadable_or_malformed_checkpoint_metadata_declines() {
    for filename in ["config.json", "tokenizer_config.json"] {
        let checkpoint = Checkpoint::new();
        for invalid in [b"{".as_slice(), b"null", b"[]", &[0xff]] {
            fs::write(checkpoint.0.join(filename), invalid).unwrap();
            let reason = assert_static_decline(checkpoint.config()).await;
            if filename == "config.json" {
                assert_eq!(reason, "missing config.json");
            }
        }
        fs::remove_file(checkpoint.0.join(filename)).unwrap();
        fs::create_dir(checkpoint.0.join(filename)).unwrap();
        assert_static_decline(checkpoint.config()).await;
    }
}

#[tokio::test]
async fn only_model_config_is_required() {
    let checkpoint = Checkpoint::new();
    fs::write(
        checkpoint.0.join("chat_template.jinja"),
        JINJA["chat_template"].as_str().unwrap(),
    )
    .unwrap();
    fs::remove_file(checkpoint.0.join("tokenizer_config.json")).unwrap();
    assert_status(&router(checkpoint.config()), basic(), StatusCode::OK).await;
    fs::remove_file(checkpoint.0.join("config.json")).unwrap();
    assert_eq!(
        assert_static_decline(checkpoint.config()).await,
        "missing config.json"
    );
}

#[tokio::test]
async fn multimodal_worker_requires_reusable_text_ids() {
    let checkpoint = Checkpoint::new();
    let mut cfg = checkpoint.config();
    cfg.multimodal = true;
    assert_static_decline(cfg).await;
    for key in [
        "vision_config",
        "audio_config",
        "image_token_id",
        "video_token_id",
        "audio_token_id",
        "vision_tower",
        "mm_vision_tower",
        "text_config",
        "llm_config",
        "language_config",
        "thinker_config",
    ] {
        checkpoint.write("config.json", &json!({key:0}));
        assert_static_decline(checkpoint.config()).await;
    }
    checkpoint.write(
        "config.json",
        &json!({"auto_map":{"AutoProcessor":"custom.Processor"}}),
    );
    assert_static_decline(checkpoint.config()).await;
    checkpoint.write("config.json", &json!({"vision_n_layers":2}));
    assert_static_decline(checkpoint.config()).await;
    for layers in [json!(0), json!(-1), json!(1.5), json!("2")] {
        checkpoint.write("config.json", &json!({"vision_n_layers":layers}));
        assert_status(&router(checkpoint.config()), basic(), StatusCode::OK).await;
    }
    checkpoint.write(
        "config.json",
        &json!({"architectures":["Other","CustomForConditionalGeneration"]}),
    );
    assert_static_decline(checkpoint.config()).await;
    checkpoint.write("config.json", &json!({"vision_config":null}));
    for fields in [
        json!({"processor_class":"Custom"}),
        json!({"auto_map":{"AutoProcessor":null}}),
    ] {
        checkpoint.write_tokenizer_config(fields);
        assert_static_decline(checkpoint.config()).await;
    }
    checkpoint.write_tokenizer_config(json!({"processor_class":"","auto_map":{}}));
    let expected = &case(&JINJA, "checkpoint_verbatim")["token_ids"];
    assert_ids(&router(checkpoint.config()), basic(), expected).await;
    for name in ["processor_config.json", "preprocessor_config.json"] {
        checkpoint.write(name, &json!({}));
        assert_static_decline(checkpoint.config()).await;
        fs::remove_file(checkpoint.0.join(name)).unwrap();
    }
    checkpoint.write("config.json", &json!({"vision_config":{}}));
    checkpoint.remove_auto_bos();
    assert_ids(&router(checkpoint.config()), basic(), expected).await;
    for flag in ["add_bos_token", "add_eos_token"] {
        checkpoint.write_tokenizer_config(json!({flag:true}));
        assert_static_decline(checkpoint.config()).await;
    }
}

#[tokio::test]
async fn multimodal_template_conflicts_require_an_explicit_override() {
    let checkpoint = Checkpoint::new();
    checkpoint.remove_auto_bos();
    checkpoint.write("config.json", &json!({"vision_config":{}}));
    let template = JINJA["chat_template"].as_str().unwrap();
    let explicit = checkpoint.0.join("Override.jinja");
    let override_case = case(&JINJA, "explicit_over_request");
    fs::write(&explicit, override_case["chat_template"].as_str().unwrap()).unwrap();
    let check_conflict = async || {
        assert_static_decline(checkpoint.config()).await;
        let mut cfg = checkpoint.config();
        cfg.chat_template = Some(format!("  {}  ", explicit.display()));
        assert_ids(
            &router(cfg),
            request(override_case),
            &override_case["token_ids"],
        )
        .await;
    };
    checkpoint.write("processor_config.json", &json!({"chat_template":""}));
    check_conflict().await;
    checkpoint.write("processor_config.json", &json!({"chat_template":null}));
    checkpoint.write("chat_template.json", &json!({"chat_template":template}));
    check_conflict().await;
    fs::remove_file(checkpoint.0.join("chat_template.json")).unwrap();
    fs::write(checkpoint.0.join("chat_template.jinja"), template).unwrap();
    let additional = checkpoint.0.join("additional_chat_templates");
    fs::create_dir(&additional).unwrap();
    fs::write(additional.join("ignored.txt"), template).unwrap();
    assert_status(&router(checkpoint.config()), basic(), StatusCode::OK).await;
    fs::write(additional.join("extra.jinja"), template).unwrap();
    check_conflict().await;
    fs::remove_dir_all(&additional).unwrap();
    fs::write(&additional, "not a directory").unwrap();
    assert_static_decline(checkpoint.config()).await;
}

#[tokio::test]
async fn malformed_multimodal_processor_config_declines() {
    let checkpoint = Checkpoint::new();
    checkpoint.remove_auto_bos();
    checkpoint.write("config.json", &json!({"text_config":{}}));
    let path = checkpoint.0.join("processor_config.json");
    fs::write(&path, "{").unwrap();
    assert_static_decline(checkpoint.config()).await;
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    assert_static_decline(checkpoint.config()).await;
}

#[tokio::test]
async fn rejects_messages_outside_plain_text_contract() {
    let checkpoint = Checkpoint::new();
    let app = router(checkpoint.config());
    assert_status(&app, json!({"model":MODEL}), StatusCode::BAD_REQUEST).await;
    for messages in [
        json!(null),
        json!({}),
        json!([]),
        json!(["user"]),
        json!([{}]),
        json!([{"content":"red"}]),
        json!([{"role":"user"}]),
        json!([{"role":1,"content":"red"}]),
    ] {
        assert_status(
            &app,
            json!({"model":MODEL,"messages":messages}),
            StatusCode::BAD_REQUEST,
        )
        .await;
    }
    for role in ["developer", "tool", "SYSTEM", "function", "root"] {
        let mut body = basic();
        body["messages"][0]["role"] = json!(role);
        assert_status(&app, body, StatusCode::BAD_REQUEST).await;
    }
    for key in [
        "name",
        "tool_calls",
        "tool_call_id",
        "reasoning_content",
        "tools",
        "audio",
    ] {
        let mut body = basic();
        body["messages"][0][key] = Value::Null;
        assert_status(&app, body, StatusCode::BAD_REQUEST).await;
    }
    for content in [
        json!(null),
        json!(true),
        json!({}),
        json!([]),
        json!(["text"]),
        json!([{}]),
        json!([{"text":"red"}]),
        json!([{"type":"text"}]),
        json!([{"type":"text","text":42}]),
        json!([{"type":"text","text":"red","extra":null}]),
    ] {
        let mut body = basic();
        body["messages"][0]["content"] = content;
        assert_status(&app, body, StatusCode::BAD_REQUEST).await;
    }
    for media in [
        "image_url",
        "input_image",
        "audio_url",
        "input_audio",
        "video_url",
        "file",
    ] {
        let mut body = basic();
        body["messages"][0]["content"] =
            json!([{"type":"text","text":"red"},{"type":media,"text":"data"}]);
        assert_status(&app, body, StatusCode::BAD_REQUEST).await;
    }
}

#[tokio::test]
async fn rejects_unsupported_request_fields() {
    let checkpoint = Checkpoint::new();
    let app = router(checkpoint.config());
    for fields in [
        json!({"n":0}),
        json!({"n":2}),
        json!({"n":true}),
        json!({"n":1.0}),
        json!({"n":"1"}),
        json!({"tools":[{"type":"function","function":{"name":"ping"}}]}),
        json!({"tools":{}}),
        json!({"tool_choice":"required"}),
        json!({"tool_choice":{"type":"function"}}),
        json!({"functions":[]}),
        json!({"function_call":"none"}),
        json!({"input_ids":[]}),
        json!({"kv_transfer_params":{"prompt_token_ids":[]}}),
        json!({"kv_transfer_params":[]}),
        json!({"chat_template_kwargs":{"chat_template":null}}),
        json!({"chat_template_kwargs":[]}),
        json!({"_format_example":null}),
        json!({"response_format":{"type":"json_object"}}),
        json!({"response_format":{"type":"text","extra":null}}),
        json!({"response_format":"text"}),
        json!({"echo":true}),
        json!({"echo":0}),
        json!({"return_prompt_text":true}),
        json!({"return_prompt_text":{}}),
        json!({"doc_split_options":{}}),
        json!({"mm_processor_kwargs":{}}),
        json!({"modalities":[]}),
        json!({"audio":{}}),
        json!({"prediction":{}}),
        json!({"web_search_options":{}}),
    ] {
        let mut body = basic();
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        assert_status(&app, body, StatusCode::BAD_REQUEST).await;
    }
}

#[tokio::test]
async fn processor_controls_parser_specific_rendering() {
    let checkpoint = Checkpoint::new();
    let mut cfg = checkpoint.config();
    cfg.reasoning_parser = Some("  ".into());
    cfg.chat_template = Some("  ".into());
    assert_ids(
        &router(cfg),
        basic(),
        &case(&JINJA, "checkpoint_verbatim")["token_ids"],
    )
    .await;
    let continued = case(&JINJA, "text_parts_continuation");
    for parser in ["Response_Template", "BEAM"] {
        let mut cfg = checkpoint.config();
        cfg.reasoning_parser = Some(parser.into());
        let app = router(cfg);
        assert_ids(
            &app,
            basic(),
            &case(&JINJA, "checkpoint_verbatim")["token_ids"],
        )
        .await;
        assert_status(&app, request(continued), StatusCode::BAD_REQUEST).await;
    }
    let mut cfg = checkpoint.config();
    cfg.tool_call_parser = Some(" DEEPSEEKV32 ".into());
    assert_status(&router(cfg), basic(), StatusCode::BAD_REQUEST).await;

    for name in [
        "hunyuan_effort",
        "hunyuan_invalid_effort",
        "hunyuan_passthrough",
        "hunyuan_no_parser_valid",
    ] {
        let case = case(&JINJA, name);
        checkpoint.write_tokenizer_config(json!({"chat_template":case["chat_template"]}));
        let mut cfg = checkpoint.config();
        cfg.reasoning_parser = case["reasoning_parser"]
            .as_str()
            .map(|parser| format!(" {} ", parser.to_ascii_uppercase()));
        let app = router(cfg);
        if case.get("error").is_some() {
            assert_status(&app, request(case), StatusCode::BAD_REQUEST).await;
        } else {
            assert_ids(&app, request(case), &case["token_ids"]).await;
        }
    }
}

#[tokio::test]
async fn legacy_bos_and_reasoning_prefix_match_worker_behavior() {
    let checkpoint = Checkpoint::new();
    let config = || {
        let mut cfg = checkpoint.config();
        cfg.chat_template = Some(LEGACY["chat_template_name"].as_str().unwrap().into());
        cfg
    };
    let app = router(config());
    for name in ["legacy_bos", "legacy_continuation"] {
        let case = case(&LEGACY, name);
        assert_ids(&app, request(case), &case["token_ids"]).await;
    }
    let prefix = case(&LEGACY, "legacy_default_think");
    let mut cfg = config();
    cfg.reasoning_parser = Some(prefix["reasoning_parser"].as_str().unwrap().into());
    assert_status(&router(cfg), request(prefix), StatusCode::BAD_REQUEST).await;
    let internal = case(&LEGACY, "legacy_internal_thinking");
    for parser in ["qwen3", "glm45"] {
        let mut cfg = config();
        cfg.reasoning_parser = Some(parser.into());
        assert_ids(&router(cfg), request(internal), &internal["token_ids"]).await;
    }
}

#[tokio::test]
async fn refuses_empty_or_negative_token_ids() {
    let checkpoint = Checkpoint::new();
    checkpoint.write_tokenizer_config(json!({"chat_template":"{{ '' }}"}));
    let response = post(&router(checkpoint.config()), basic().to_string()).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{response:?}");
    assert_eq!(response.body(), "rendered prompt is empty");

    let mut tokenizer: Value = serde_json::from_str(TOKENIZER).unwrap();
    tokenizer["model"]["vocab"]["red"] = json!(u32::MAX);
    checkpoint.write("tokenizer.json", &tokenizer);
    checkpoint.write_tokenizer_config(json!({}));
    let response = post(&router(checkpoint.config()), basic().to_string()).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{response:?}");
    assert_eq!(
        response.body(),
        "rendered prompt contains a negative token ID"
    );
}
