//! Checkpoint template discovery layouts, `--hf-chat-template-name`, and
//! `tool_call_parser` override parity against Python-generated prompts and token IDs
//! (`tests/fixtures/selection_parity.json`).
//! Fixtures come from `tests/scripts/generate_selection_parity.py`.

#![cfg(all(feature = "render", feature = "tokenizer"))]

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;
use sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest;
use sglang_processor::dynamo_tokenizers::EncodeSegment;
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, DynamoTokenizer, TemplateArgs, TemplateError,
    TextTokenizer, resolve_tokenizer_file, select_chat_formatter,
};

fn unique_temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "sglang-processor-selection-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn typed_request(request: &Value) -> CreateChatCompletionRequest {
    let mut body = request.clone();
    body["model"] = "test".into();
    serde_json::from_value(body).unwrap()
}

fn encode_rendered(
    formatter: &ChatFormatter,
    request: &Value,
    defaults: &HashMap<String, Value>,
    tokenizer: &DynamoTokenizer,
) -> Vec<i32> {
    let (prompt, continuation) = match formatter.render_request(request.clone(), defaults) {
        Ok(rendered) => rendered,
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("this formatter's requests") =>
        {
            formatter
                .render_template(
                    &typed_request(request),
                    &TemplateArgs::new(request, defaults),
                )
                .unwrap()
        }
        Err(error) => panic!("unexpected render_request error: {error}"),
    };
    let segments = prompt
        .encode_segments()
        .unwrap_or_else(|| vec![EncodeSegment::new(prompt.as_str(), true)]);
    tokenizer.encode_chat(&segments, &continuation).unwrap()
}

/// Verify `tool_call_parser` override against Python-generated token IDs
/// (`tests/fixtures/selection_parity.json`) for:
/// 1) an offline checkpoint supporting DeepSeek-V4 (default Jinja vs `deepseekv4` override),
/// 2) incompatible overrides on plain `tiny-chat` (`kimi_k3` / `deepseekv32` / `deepseekv4`),
/// 3) the real `moonshotai/Kimi-K3` checkpoint with a neutral `config.json` (when cached).
#[test]
fn tool_call_parser_override_matches_python_ids_and_fallbacks() {
    let selection: Value =
        serde_json::from_str(include_str!("fixtures/selection_parity.json")).unwrap();
    let ds_case = &selection["deepseek_v4_override"];
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-chat");
    let request = ds_case["request"].clone();
    let defaults = HashMap::new();

    // 1. Offline checkpoint with DeepSeek-V4 special tokens + HF Jinja template.
    let ds_dir = unique_temp_dir("parser-override-ds");
    for file in [
        "config.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ] {
        std::fs::copy(tiny.join(file), ds_dir.join(file)).unwrap();
    }
    let mut tok_json: Value =
        serde_json::from_str(&std::fs::read_to_string(tiny.join("tokenizer.json")).unwrap())
            .unwrap();
    let mut next_id = tok_json["model"]["vocab"]
        .as_object()
        .unwrap()
        .values()
        .filter_map(Value::as_u64)
        .max()
        .unwrap_or(0)
        + 1;
    for special in ds_case["special_tokens"].as_array().unwrap() {
        let special = special.as_str().unwrap();
        tok_json["model"]["vocab"][special] = next_id.into();
        tok_json["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": next_id,
                "content": special,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }));
        next_id += 1;
    }
    std::fs::write(ds_dir.join("tokenizer.json"), tok_json.to_string()).unwrap();

    let ds_source = ds_dir.to_str().unwrap();
    let ds_tokenizer = DynamoTokenizer::load(ds_source, None).unwrap();
    let ds_default = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: ds_source.into(),
        ..Default::default()
    })
    .0
    .unwrap();
    let ds_v4 = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: ds_source.into(),
        tool_call_parser: Some("deepseekv4".into()),
        ..Default::default()
    })
    .0
    .unwrap();
    let default_ids = encode_rendered(&ds_default, &request, &defaults, &ds_tokenizer);
    assert_expected_ids(&default_ids, &ds_case["default"], "deepseek_v4 default");
    let v4_ids: Vec<i32> = ds_v4
        .encode_request(request.clone(), &defaults)
        .unwrap()
        .unwrap()
        .into_iter()
        .map(|id| id as i32)
        .collect();
    assert_expected_ids(&v4_ids, &ds_case["deepseekv4"], "deepseek_v4 override");
    std::fs::remove_dir_all(&ds_dir).unwrap();

    // 2. Incompatible overrides on plain `tiny-chat` (HF Jinja without Kimi / DeepSeek tokens).
    let tiny_source = tiny.to_str().unwrap();
    let tiny_tokenizer = DynamoTokenizer::load(tiny_source, None).unwrap();
    let kimi_on_tiny = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: tiny_source.into(),
        tool_call_parser: Some("kimi_k3".into()),
        ..Default::default()
    })
    .0
    .unwrap();
    assert!(matches!(
        kimi_on_tiny.render_request(request.clone(), &defaults),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("this formatter's requests")
    ));
    let compat_ids = encode_rendered(&kimi_on_tiny, &request, &defaults, &tiny_tokenizer);
    assert_expected_ids(&compat_ids, &ds_case["default"], "kimi_k3 compat on tiny");

    let dsv32_on_tiny = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: tiny_source.into(),
        tool_call_parser: Some("deepseekv32".into()),
        ..Default::default()
    })
    .0
    .unwrap();
    assert!(matches!(
        dsv32_on_tiny.render_request(request.clone(), &defaults),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("this formatter's requests")
    ));
    let dsv32_prompt = dsv32_on_tiny
        .render_prompt(&typed_request(&request))
        .unwrap()
        .into_text();
    let dsv32_ids = encode_rendered(&dsv32_on_tiny, &request, &defaults, &tiny_tokenizer);
    assert_ne!(
        dsv32_ids, compat_ids,
        "deepseekv32 override must render native V3.2 prompt rather than tiny-chat Jinja: {dsv32_prompt:?}"
    );
    let (dsv4_on_tiny, dsv4_err) = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: tiny_source.into(),
        tool_call_parser: Some("deepseekv4".into()),
        ..Default::default()
    });
    assert!(dsv4_on_tiny.is_none());
    assert!(
        dsv4_err
            .as_deref()
            .is_some_and(|e| e.contains("not in the added vocabulary")),
        "expected missing DeepSeek special token error, got {dsv4_err:?}"
    );

    // 3. Real `moonshotai/Kimi-K3` checkpoint with neutral `config.json`.
    let kimi_case = &selection["kimi_k3_neutral_override"];
    let kimi_model = kimi_case["model"].as_str().unwrap();
    let kimi_rev = kimi_case["revision"].as_str();
    if let Some(tok_file) = resolve_tokenizer_file(kimi_model, kimi_rev) {
        let snap = Path::new(&tok_file).parent().unwrap();
        let neutral_dir = unique_temp_dir("kimi-neutral");
        for file in ["tokenizer_config.json", "tiktoken.model"] {
            std::fs::copy(snap.join(file), neutral_dir.join(file)).unwrap();
        }
        std::fs::write(
            neutral_dir.join("config.json"),
            kimi_case["neutral_config"].to_string(),
        )
        .unwrap();
        let neutral_src = neutral_dir.to_str().unwrap();
        let (no_fmt, no_fmt_err) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: neutral_src.into(),
            ..Default::default()
        });
        assert!(
            no_fmt.is_none(),
            "template-less neutral config without kimi_k3 parser must not invent a formatter"
        );
        assert!(
            no_fmt_err
                .as_deref()
                .is_some_and(|e| e.contains("this model has no usable chat template")),
            "expected missing template error, got {no_fmt_err:?}"
        );
        let kimi_fmt = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: neutral_src.into(),
            tool_call_parser: kimi_case["tool_call_parser"].as_str().map(str::to_owned),
            ..Default::default()
        })
        .0
        .unwrap();
        let kimi_tok = DynamoTokenizer::load(neutral_src, None).unwrap();
        let ids = encode_rendered(&kimi_fmt, &kimi_case["request"], &defaults, &kimi_tok);
        std::fs::remove_dir_all(&neutral_dir).unwrap();
        assert_expected_ids(&ids, kimi_case, "kimi_k3 neutral override");
    } else {
        assert!(
            std::env::var_os("SGLANG_TEST_REQUIRE_TOKENIZERS").is_none(),
            "required Kimi-K3 tokenizer missing from HF cache"
        );
    }
}

/// Verify checkpoint template discovery priority, `--hf-chat-template-name`, and
/// verbatim reading against Python-generated prompts and token IDs
/// (`tests/fixtures/selection_parity.json`).
#[test]
fn checkpoint_template_layouts_match_python_prompts_and_ids() {
    let selection: Value =
        serde_json::from_str(include_str!("fixtures/selection_parity.json")).unwrap();
    let layouts = &selection["checkpoint_layouts"];
    let embedded_template = layouts["embedded_template"].as_str().unwrap();
    let root_template = layouts["root_template"].as_str().unwrap();
    let additional_template = layouts["additional_template"].as_str().unwrap();
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-chat");
    let defaults = HashMap::new();

    for case in layouts["cases"].as_array().unwrap() {
        let layout = case["name"].as_str().unwrap();
        let dir = unique_temp_dir(&format!("layout-{layout}"));
        std::fs::copy(tiny.join("tokenizer.json"), dir.join("tokenizer.json")).unwrap();
        std::fs::copy(tiny.join("config.json"), dir.join("config.json")).unwrap();
        let mut tc: Value = serde_json::from_str(
            &std::fs::read_to_string(tiny.join("tokenizer_config.json")).unwrap(),
        )
        .unwrap();
        if case["has_embedded"] == true {
            tc["chat_template"] = embedded_template.into();
        } else {
            tc.as_object_mut().unwrap().remove("chat_template");
        }
        std::fs::write(dir.join("tokenizer_config.json"), tc.to_string()).unwrap();
        if case["has_root"] == true {
            std::fs::write(dir.join("chat_template.jinja"), root_template).unwrap();
        }
        if case["has_additional"] == true {
            let extra = dir.join("additional_chat_templates");
            std::fs::create_dir_all(&extra).unwrap();
            std::fs::write(extra.join("tool_use.jinja"), additional_template).unwrap();
        }
        let source = dir.to_str().unwrap();
        let tokenizer = DynamoTokenizer::load(source, None).unwrap();
        let formatter = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: source.into(),
            hf_chat_template_name: case["hf_chat_template_name"].as_str().map(str::to_owned),
            ..Default::default()
        })
        .0
        .unwrap();
        let (prompt, continuation) = formatter
            .render_template(
                &typed_request(&case["request"]),
                &TemplateArgs::new(&case["request"], &defaults),
            )
            .unwrap();
        assert_eq!(
            prompt.as_str(),
            case["prompt"].as_str().unwrap(),
            "{layout}"
        );
        let segments = prompt
            .encode_segments()
            .unwrap_or_else(|| vec![EncodeSegment::new(prompt.as_str(), true)]);
        let ids = tokenizer.encode_chat(&segments, &continuation).unwrap();
        assert_expected_ids(&ids, case, layout);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

fn assert_expected_ids(ids: &[i32], expected: &Value, label: &str) {
    let want: Vec<i32> = expected["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_i64().unwrap() as i32)
        .collect();
    assert_eq!(ids, want.as_slice(), "{label}");
    let u32_ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
    assert_eq!(
        ids.len() as u64,
        expected["token_count"].as_u64().unwrap(),
        "{label}"
    );
    assert_eq!(
        common::token_digest(&u32_ids),
        expected["token_sha256"].as_str().unwrap(),
        "{label}"
    );
}
