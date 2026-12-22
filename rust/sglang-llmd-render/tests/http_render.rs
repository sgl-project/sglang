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

fn basic_case() -> &'static Value {
    case(&JINJA, "checkpoint_verbatim")
}

fn basic() -> Value {
    request(basic_case())
}

fn with_fields(mut base: Value, fields: &Value) -> Value {
    base.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    base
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
        self.write("tokenizer_config.json", &with_fields(config, &fields));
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

async fn assert_case(app: &Router, case: &Value) {
    assert_ids(app, request(case), &case["token_ids"]).await;
}

async fn assert_status(app: &Router, body: Value, expected: StatusCode) {
    let response = post(app, body.to_string()).await;
    assert_eq!(response.status(), expected, "{body}: {response:?}");
}

async fn assert_bad_request(app: &Router, body: Value, expected_reason: &str) {
    let response = post(app, body.to_string()).await;
    assert_eq!(
        response.status(),
        StatusCode::BAD_REQUEST,
        "{body}: {response:?}"
    );
    let text = String::from_utf8_lossy(response.body());
    assert!(
        text.contains(expected_reason),
        "{body}: expected {expected_reason:?} in {text:?}"
    );
}

async fn assert_healthy(app: &Router) {
    let response = send(app, Request::get("/health").body(Body::empty()).unwrap()).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.body(), "ok");
}

// Wrong-model routing and process health still work on a declined deployment.
async fn assert_static_decline(config: RenderConfig, expected_reason: &str) {
    let app = router(config);
    assert_healthy(&app).await;
    let unknown = post(&app, json!({"model":"unknown"}).to_string()).await;
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
    assert_eq!(unknown.body(), "unknown model");
    let response = post(&app, basic().to_string()).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{response:?}");
    let invalid = post(&app, json!({"model":MODEL}).to_string()).await;
    assert_eq!(invalid.status(), response.status());
    assert_eq!(invalid.body(), response.body());
    let text = String::from_utf8_lossy(response.body());
    assert!(
        text.contains(expected_reason),
        "expected {expected_reason:?} in {text:?}"
    );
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
        assert_case(&app, case(&JINJA, name)).await;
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
    assert_case(&router(config), with_default).await;

    let app = router(cached_config(&fixture).unwrap());
    for name in ["plain", "explicit_no_thinking", "continued_parts"] {
        assert_case(&app, case(&fixture, name)).await;
    }
}

#[tokio::test]
async fn cached_kimi_statically_declines() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../sglang-processor/tests/fixtures/parity/kimi-k3.json"
    ))
    .unwrap();
    if let Some(config) = cached_config(&fixture) {
        assert_static_decline(
            config,
            "multimodal worker cannot reuse text-only prompt IDs",
        )
        .await;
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
        json!({"kv_transfer_params":{"prompt_token_ids":null, "peer":"worker"}}),
        json!({"n":1,"tools":[],"tool_choice":"none","response_format":{"type":"text"}}),
        json!({"echo":false,"return_prompt_text":"","tool_choice":"auto","chat_template_kwargs":{}}),
        json!({"echo":"","return_prompt_text":false}),
        json!({"n":null,"tools":null,"functions":null,"function_call":null,"tool_choice":null,
            "kv_transfer_params":null,"input_ids":null,"response_format":null,"chat_template_kwargs":null,
            "echo":null,"return_prompt_text":null,"audio":null,"prediction":null,"modalities":null,
            "web_search_options":null,"doc_split_options":null,"mm_processor_kwargs":null}),
    ] {
        assert_ids(
            &app,
            with_fields(basic(), &fields),
            &basic_case()["token_ids"],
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
    assert_case(&app, disabled).await;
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
        let resp = post(&app, body.to_string()).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{body}");
        assert_eq!(resp.body(), "unknown model");
    }
    for (bytes, expected) in [
        (b"{".as_slice(), "EOF"),
        (b"null", "expected a JSON object"),
        (b"true", "expected a JSON object"),
        (b"[]", "expected a JSON object"),
        (b"42", "expected a JSON object"),
        (&[0xff], "expected"),
    ] {
        let resp = post(&app, bytes).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let text = String::from_utf8_lossy(resp.body());
        assert!(
            text.contains(expected),
            "{bytes:?}: expected {expected:?} in {text:?}"
        );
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
    assert_eq!(
        RenderService::new(cfg).err().unwrap().to_string(),
        "model-name must contain a non-whitespace character"
    );
    let mut cfg = checkpoint.config();
    cfg.max_body_bytes = 0;
    assert_eq!(
        RenderService::new(cfg).err().unwrap().to_string(),
        "max-body-bytes must be positive"
    );
    let mut cfg = checkpoint.config();
    cfg.default_chat_template_kwargs
        .insert("chat_template".into(), Value::Null);
    assert_eq!(
        RenderService::new(cfg).err().unwrap().to_string(),
        "default-chat-template-kwargs cannot set chat_template"
    );
}

#[tokio::test]
async fn unsupported_configuration_and_load_failures_decline() {
    let checkpoint = Checkpoint::new();
    let mut cfg = checkpoint.config();
    cfg.hf_chat_template_name = Some(" tool_use ".into());
    assert_static_decline(cfg, "named HF chat templates are unsupported").await;
    let mut cfg = checkpoint.config();
    cfg.tool_call_parser = Some(" aUtO ".into());
    assert_static_decline(cfg, "automatic tool-call-parser selection is unsupported").await;
    let mut cfg = checkpoint.config();
    cfg.reasoning_parser = Some("\tAUTO".into());
    assert_static_decline(cfg, "automatic reasoning-parser selection is unsupported").await;
    let mut cfg = checkpoint.config();
    cfg.tool_call_parser = Some("deepseek-v4".into());
    assert_static_decline(cfg, "unsupported tool-call-parser: deepseek-v4").await;
    let mut cfg = checkpoint.config();
    cfg.reasoning_parser = Some("unknown_parser".into());
    assert_static_decline(cfg, "unsupported reasoning-parser: unknown_parser").await;
    let mut cfg = checkpoint.config();
    cfg.reasoning_parser = Some(" QWEN4 ".into());
    assert_static_decline(cfg, "Qwen4 reasoning parser requires worker processing").await;
    let mut cfg = checkpoint.config();
    cfg.tool_call_parser = Some("qwen".into());
    assert_case(&router(cfg), basic_case()).await;
    let mut cfg = checkpoint.config();
    cfg.chat_template = Some(checkpoint.0.join("missing.jinja").to_str().unwrap().into());
    assert_static_decline(cfg, "missing.jinja").await;
    fs::remove_file(checkpoint.0.join("tokenizer.json")).unwrap();
    assert_static_decline(checkpoint.config(), "tokenizer").await;
}

#[tokio::test]
async fn worker_specific_encoders_and_lossy_tokenizers_decline() {
    let checkpoint = Checkpoint::new();
    checkpoint.remove_auto_bos();
    for (arch, reason) in [
        (
            "MossVLForConditionalGeneration",
            "Moss-VL and UnlimitedOCR checkpoints require worker processing",
        ),
        (
            "UnlimitedOCRForCausalLM",
            "Moss-VL and UnlimitedOCR checkpoints require worker processing",
        ),
        (
            "UnlimitedOCRV2ForCausalLM",
            "Moss-VL and UnlimitedOCR checkpoints require worker processing",
        ),
        (
            "ErgoForCausalLM",
            "Ergo chat encoding requires worker processing",
        ),
        (
            "CustomErgoForCausalLM",
            "Ergo chat encoding requires worker processing",
        ),
        (
            "CustomErnie5_5ForCausalLM",
            "Ernie5_5 chat encoding requires worker processing",
        ),
        (
            "MixedERNIE5_5",
            "Ernie5_5 chat encoding requires worker processing",
        ),
        (
            "CustomINKLING2LoopForConditionalGeneration",
            "Inkling chat encoding requires worker processing",
        ),
    ] {
        checkpoint.write("config.json", &json!({"architectures":["Other",arch]}));
        assert_static_decline(checkpoint.config(), reason).await;
    }
    for (config_json, reason) in [
        (
            json!({"model_type":"ERNIE5_5_MOE"}),
            "Ernie5_5 chat encoding requires worker processing",
        ),
        (
            json!({"model_type":"custom_InKlInG_model"}),
            "Inkling chat encoding requires worker processing",
        ),
        (
            json!({"model_type":"qwen4"}),
            "Qwen4 checkpoints require worker processing",
        ),
        (
            json!({"model_type":"qwen4_moe"}),
            "Qwen4 checkpoints require worker processing",
        ),
        (
            json!({"text_config":{"model_type":"qwen4"}}),
            "Qwen4 checkpoints require worker processing",
        ),
        (
            json!({"text_config":{"source_model_type":"qwen4_moe"}}),
            "Qwen4 checkpoints require worker processing",
        ),
    ] {
        checkpoint.write("config.json", &config_json);
        assert_static_decline(checkpoint.config(), reason).await;
    }
    // `qwen4_exp` (e.g. Qwen3.8-Flash-Next) is not in `template_detection._QWEN4_MODEL_TYPES`,
    // unless launched with `--reasoning-parser qwen4`.
    checkpoint.write("config.json", &json!({"model_type":"qwen4_exp"}));
    assert_case(&router(checkpoint.config()), basic_case()).await;
    let mut qwen4_cfg = checkpoint.config();
    qwen4_cfg.reasoning_parser = Some("qwen4".into());
    assert_static_decline(
        qwen4_cfg,
        "Qwen4 reasoning parser requires worker processing",
    )
    .await;
    for parser in ["gemma4", "GEMMA4", "minimax-m3", "MiniMax-M3"] {
        let mut cfg = checkpoint.config();
        cfg.reasoning_parser = Some(parser.into());
        assert_static_decline(
            cfg,
            "Gemma4 and MiniMax-M3 reasoning parsers require worker-rendered prompts",
        )
        .await;
    }

    // `nemotron_parse` and `MuseSparkForConditionalGeneration` override default templates on worker.
    let override_case = case(&JINJA, "explicit_over_request");
    let explicit = checkpoint.0.join("Explicit.jinja");
    fs::write(&explicit, override_case["chat_template"].as_str().unwrap()).unwrap();
    checkpoint.write(
        "config.json",
        &json!({"architectures":["RadioMBartPrefixForCausalLM"],"model_type":"nemotron_parse"}),
    );
    assert_static_decline(
        checkpoint.config(),
        "nemotron_parse uses a worker-only chat template",
    )
    .await;
    let mut nemotron_override = checkpoint.config();
    nemotron_override.chat_template = Some(explicit.to_str().unwrap().into());
    assert_case(&router(nemotron_override), override_case).await;

    let muse_checkpoint = Checkpoint::new();
    muse_checkpoint.remove_auto_bos();
    muse_checkpoint.write(
        "config.json",
        &json!({"architectures":["MuseSparkForConditionalGeneration"]}),
    );
    assert_static_decline(
        muse_checkpoint.config(),
        "MuseSpark default chat template requires worker processing",
    )
    .await;
    let muse_explicit = muse_checkpoint.0.join("Explicit.jinja");
    fs::write(
        &muse_explicit,
        override_case["chat_template"].as_str().unwrap(),
    )
    .unwrap();
    let mut muse_override = muse_checkpoint.config();
    muse_override.chat_template = Some(muse_explicit.to_str().unwrap().into());
    assert_case(&router(muse_override), override_case).await;

    checkpoint.write("config.json", &JINJA["config"]);
    for tokenizer_class in ["CustomMISTRALCommonTokenizer", "Qwen4TokenizerFast"] {
        checkpoint.write_tokenizer_config(json!({"tokenizer_class":tokenizer_class}));
        assert_static_decline(
            checkpoint.config(),
            "checkpoint uses a lossy prompt text round trip",
        )
        .await;
    }
    checkpoint.write_tokenizer_config(json!({}));
    checkpoint.write("tekken.json", &json!({}));
    assert_static_decline(
        checkpoint.config(),
        "checkpoint uses a lossy prompt text round trip",
    )
    .await;
}

#[tokio::test]
async fn unreadable_or_malformed_checkpoint_metadata_declines() {
    for filename in ["config.json", "tokenizer_config.json"] {
        let checkpoint = Checkpoint::new();
        for invalid in [b"{".as_slice(), b"null", b"[]", &[0xff]] {
            fs::write(checkpoint.0.join(filename), invalid).unwrap();
            assert_static_decline(checkpoint.config(), &format!("invalid {filename}")).await;
        }
        fs::remove_file(checkpoint.0.join(filename)).unwrap();
        fs::create_dir(checkpoint.0.join(filename)).unwrap();
        assert_static_decline(
            checkpoint.config(),
            &format!("{filename} is not a readable file"),
        )
        .await;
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
    assert_static_decline(checkpoint.config(), "missing config.json").await;
}

#[tokio::test]
async fn multimodal_worker_requires_reusable_text_ids() {
    let checkpoint = Checkpoint::new();
    let mm_reason = "multimodal worker cannot reuse text-only prompt IDs";
    let mut cfg = checkpoint.config();
    cfg.multimodal = true;
    assert_static_decline(cfg, mm_reason).await;
    for key in [
        "vision_config",
        "audio_config",
        "sound_config",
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
        assert_static_decline(checkpoint.config(), mm_reason).await;
    }
    checkpoint.write(
        "config.json",
        &json!({"auto_map":{"AutoProcessor":"custom.Processor"}}),
    );
    assert_static_decline(checkpoint.config(), mm_reason).await;
    checkpoint.write("config.json", &json!({"vision_n_layers":2}));
    assert_static_decline(checkpoint.config(), mm_reason).await;
    for layers in [json!(0), json!(-1), json!(1.5), json!("2")] {
        checkpoint.write("config.json", &json!({"vision_n_layers":layers}));
        assert_status(&router(checkpoint.config()), basic(), StatusCode::OK).await;
    }
    checkpoint.write(
        "config.json",
        &json!({"architectures":["Other","CustomForConditionalGeneration"]}),
    );
    assert_static_decline(checkpoint.config(), mm_reason).await;
    checkpoint.write("config.json", &json!({"vision_config":null}));
    for fields in [
        json!({"processor_class":"Custom"}),
        json!({"auto_map":{"AutoProcessor":null}}),
    ] {
        checkpoint.write_tokenizer_config(fields);
        assert_static_decline(checkpoint.config(), mm_reason).await;
    }
    checkpoint.write_tokenizer_config(json!({"processor_class":"","auto_map":{}}));
    assert_case(&router(checkpoint.config()), basic_case()).await;
    for name in ["processor_config.json", "preprocessor_config.json"] {
        checkpoint.write(name, &json!({}));
        assert_static_decline(checkpoint.config(), mm_reason).await;
        fs::remove_file(checkpoint.0.join(name)).unwrap();
    }
    checkpoint.write("config.json", &json!({"vision_config":{}}));
    checkpoint.remove_auto_bos();
    assert_case(&router(checkpoint.config()), basic_case()).await;
    for flag in ["add_bos_token", "add_eos_token"] {
        checkpoint.write_tokenizer_config(json!({flag:true}));
        assert_static_decline(checkpoint.config(), "multimodal worker adds special tokens").await;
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
    let check_conflict = async |reason: &str| {
        assert_static_decline(checkpoint.config(), reason).await;
        let mut cfg = checkpoint.config();
        cfg.chat_template = Some(format!("  {}  ", explicit.display()));
        assert_case(&router(cfg), override_case).await;
    };
    checkpoint.write("processor_config.json", &json!({"chat_template":""}));
    check_conflict("multimodal processor supplies a chat template").await;
    checkpoint.write("processor_config.json", &json!({"chat_template":null}));
    checkpoint.write("chat_template.json", &json!({"chat_template":template}));
    check_conflict("multimodal checkpoint has competing chat templates").await;
    // Also detect chat_template.json competing with root chat_template.jinja without embedded tokenizer template.
    let mut bare_tok_cfg = JINJA["special_tokens"].clone();
    bare_tok_cfg
        .as_object_mut()
        .unwrap()
        .remove("chat_template");
    checkpoint.write("tokenizer_config.json", &bare_tok_cfg);
    fs::write(checkpoint.0.join("chat_template.jinja"), template).unwrap();
    check_conflict("multimodal checkpoint has competing chat templates").await;
    fs::remove_file(checkpoint.0.join("chat_template.jinja")).unwrap();
    checkpoint.write_tokenizer_config(json!({}));
    fs::remove_file(checkpoint.0.join("chat_template.json")).unwrap();
    let additional = checkpoint.0.join("additional_chat_templates");
    fs::create_dir(&additional).unwrap();
    fs::write(additional.join("ignored.txt"), template).unwrap();
    assert_status(&router(checkpoint.config()), basic(), StatusCode::OK).await;
    // Catch additional_chat_templates even without a root chat_template.jinja
    // (e.g. when paired with chat_template.json and no embedded tokenizer template).
    checkpoint.write("tokenizer_config.json", &bare_tok_cfg);
    checkpoint.write("chat_template.json", &json!({"chat_template":template}));
    fs::write(additional.join("extra.jinja"), template).unwrap();
    check_conflict("multimodal checkpoint has additional chat templates").await;
    fs::remove_file(checkpoint.0.join("chat_template.json")).unwrap();
    checkpoint.write_tokenizer_config(json!({}));
    fs::write(checkpoint.0.join("chat_template.jinja"), template).unwrap();
    check_conflict("multimodal checkpoint has additional chat templates").await;
    fs::remove_dir_all(&additional).unwrap();
    fs::write(&additional, "not a directory").unwrap();
    assert_static_decline(
        checkpoint.config(),
        "cannot inspect additional_chat_templates",
    )
    .await;
}

#[tokio::test]
async fn malformed_multimodal_processor_config_declines() {
    let checkpoint = Checkpoint::new();
    checkpoint.remove_auto_bos();
    checkpoint.write("config.json", &json!({"text_config":{}}));
    let path = checkpoint.0.join("processor_config.json");
    fs::write(&path, "{").unwrap();
    assert_static_decline(checkpoint.config(), "invalid processor_config.json").await;
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    assert_static_decline(
        checkpoint.config(),
        "processor_config.json is not a readable file",
    )
    .await;
}

#[tokio::test]
async fn rejects_messages_outside_plain_text_contract() {
    let checkpoint = Checkpoint::new();
    let app = router(checkpoint.config());
    assert_bad_request(
        &app,
        json!({"model":MODEL}),
        "messages must be a nonempty array",
    )
    .await;
    for (messages, expected) in [
        (json!(null), "messages must be a nonempty array"),
        (json!({}), "messages must be a nonempty array"),
        (json!([]), "messages must be a nonempty array"),
        (json!(["user"]), "messages[0]: expected a message object"),
        (
            json!([{}]),
            "messages[0]: expected a system, user or assistant role",
        ),
        (
            json!([{"content":"red"}]),
            "messages[0]: expected a system, user or assistant role",
        ),
        (
            json!([{"role":"user"}]),
            "messages[0]: content must be a string or a nonempty list of text parts",
        ),
        (
            json!([{"role":1,"content":"red"}]),
            "messages[0]: expected a system, user or assistant role",
        ),
    ] {
        assert_bad_request(&app, json!({"model":MODEL,"messages":messages}), expected).await;
    }
    for role in ["developer", "tool", "SYSTEM", "function", "root"] {
        let mut body = basic();
        body["messages"][0]["role"] = json!(role);
        assert_bad_request(
            &app,
            body,
            "messages[0]: expected a system, user or assistant role",
        )
        .await;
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
        assert_bad_request(
            &app,
            body,
            "messages[0]: only role and content are supported",
        )
        .await;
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
        assert_bad_request(
            &app,
            body,
            "messages[0]: content must be a string or a nonempty list of text parts",
        )
        .await;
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
        assert_bad_request(
            &app,
            body,
            "messages[0]: content must be a string or a nonempty list of text parts",
        )
        .await;
    }
}

#[tokio::test]
async fn rejects_unsupported_request_fields() {
    let checkpoint = Checkpoint::new();
    let app = router(checkpoint.config());
    for (fields, expected) in [
        (json!({"n":0}), "only n=1 is supported"),
        (json!({"n":2}), "only n=1 is supported"),
        (json!({"n":true}), "only n=1 is supported"),
        (json!({"n":1.0}), "only n=1 is supported"),
        (json!({"n":"1"}), "only n=1 is supported"),
        (
            json!({"tools":[{"type":"function","function":{"name":"ping"}}]}),
            "tools must be empty",
        ),
        (json!({"tools":{}}), "tools must be empty"),
        (json!({"tool_choice":"required"}), "unsupported tool_choice"),
        (
            json!({"tool_choice":{"type":"function"}}),
            "unsupported tool_choice",
        ),
        (json!({"functions":[]}), "unsupported field: functions"),
        (
            json!({"function_call":"none"}),
            "unsupported field: function_call",
        ),
        (json!({"input_ids":[]}), "unsupported field: input_ids"),
        (
            json!({"kv_transfer_params":{"prompt_token_ids":[]}}),
            "kv_transfer_params already supplies prompt_token_ids",
        ),
        (
            json!({"kv_transfer_params":[]}),
            "kv_transfer_params must be an object",
        ),
        (
            json!({"chat_template_kwargs":{"chat_template":null}}),
            "chat_template_kwargs cannot set chat_template",
        ),
        (
            json!({"chat_template_kwargs":[]}),
            "chat_template_kwargs must be an object",
        ),
        (json!({"_format_example":null}), "reserved _format_ field"),
        (
            json!({"response_format":{"type":"json_object"}}),
            "only the text response_format is supported",
        ),
        (
            json!({"response_format":{"type":"text","extra":null}}),
            "only the text response_format is supported",
        ),
        (
            json!({"response_format":"text"}),
            "response_format must be an object",
        ),
        (
            json!({"echo":true}),
            "echo is unsupported for forwarded IDs",
        ),
        (json!({"echo":0}), "echo is unsupported for forwarded IDs"),
        (
            json!({"return_prompt_text":true}),
            "return_prompt_text is unsupported for forwarded IDs",
        ),
        (
            json!({"return_prompt_text":{}}),
            "return_prompt_text is unsupported for forwarded IDs",
        ),
        (
            json!({"doc_split_options":{}}),
            "unsupported field: doc_split_options",
        ),
        (
            json!({"mm_processor_kwargs":{}}),
            "unsupported field: mm_processor_kwargs",
        ),
        (json!({"modalities":[]}), "unsupported field: modalities"),
        (json!({"audio":{}}), "unsupported field: audio"),
        (json!({"prediction":{}}), "unsupported field: prediction"),
        (
            json!({"web_search_options":{}}),
            "unsupported field: web_search_options",
        ),
    ] {
        assert_bad_request(&app, with_fields(basic(), &fields), expected).await;
    }
}

#[tokio::test]
async fn processor_controls_parser_specific_rendering() {
    let checkpoint = Checkpoint::new();
    let mut cfg = checkpoint.config();
    cfg.reasoning_parser = Some("  ".into());
    cfg.chat_template = Some("  ".into());
    assert_case(&router(cfg), basic_case()).await;
    let continued = case(&JINJA, "text_parts_continuation");
    for parser in ["Response_Template", "BEAM"] {
        let mut cfg = checkpoint.config();
        cfg.reasoning_parser = Some(parser.into());
        let app = router(cfg);
        assert_case(&app, basic_case()).await;
        assert_bad_request(
            &app,
            request(continued),
            "response template's assistant continuation prefix",
        )
        .await;
    }
    let mut cfg = checkpoint.config();
    cfg.tool_call_parser = Some(" DEEPSEEKV32 ".into());
    assert_static_decline(
        cfg,
        "the parity renderer declines this formatter's requests",
    )
    .await;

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
        if let Some(expected_error) = case.get("error").and_then(Value::as_str) {
            let expected = expected_error
                .strip_prefix("ValueError: ")
                .unwrap_or(expected_error);
            assert_bad_request(&app, request(case), expected).await;
        } else {
            assert_case(&app, case).await;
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
        assert_case(&app, case(&LEGACY, name)).await;
    }
    let prefix = case(&LEGACY, "legacy_default_think");
    let mut cfg = config();
    cfg.reasoning_parser = Some(prefix["reasoning_parser"].as_str().unwrap().into());
    assert_bad_request(&router(cfg), request(prefix), "legacy reasoning prefix").await;
    let internal = case(&LEGACY, "legacy_internal_thinking");
    for parser in ["qwen3", "glm45"] {
        let mut cfg = config();
        cfg.reasoning_parser = Some(parser.into());
        assert_case(&router(cfg), internal).await;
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
