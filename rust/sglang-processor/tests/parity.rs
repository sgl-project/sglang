//! Every `tests/fixtures/parity/*.json` renders and tokenizes as SGLang's serving
//! path does. Fixtures come from `tests/scripts/generate_parity.py`; the
//! `processor-model-parity` skill covers adding a model.

#![cfg(all(feature = "render", feature = "tokenizer"))]

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;
use sglang_processor::dynamo_renderer::RenderedPrompt;
use sglang_processor::dynamo_tokenizers::EncodeSegment;
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, SglangTokenizer, TemplateArgs, extract_images,
    extract_videos, select_chat_formatter,
};
use sha2::{Digest, Sha256};

#[test]
fn fixtures_match_sglang() {
    // The generator pins these; SGLang's defaults apply, not this machine's.
    unsafe {
        std::env::remove_var("SGLANG_DEFAULT_THINKING");
        std::env::remove_var("SGLANG_DSV4_REASONING_EFFORT");
        std::env::remove_var("SGLANG_DSV41_REASONING_EFFORT");
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity");
    for entry in std::fs::read_dir(dir).unwrap() {
        let fixture: Value =
            serde_json::from_str(&std::fs::read_to_string(entry.unwrap().path()).unwrap()).unwrap();
        check(&fixture);
    }
}

fn check(fixture: &Value) {
    let model = fixture["model"].as_str().unwrap();
    let revision = fixture["revision"].as_str().unwrap();
    let default_formatter = formatter(model, fixture);
    let tokenizer = cached_tokenizer(model, revision);
    if let Some(tokenizer) = &tokenizer {
        assert_eq!(
            serde_json::json!(tokenizer.bos_token_id()),
            fixture["bos_token_id"],
            "{model}: bos_token_id"
        );
    }
    // Formatters that encode their own prompts (DeepSeek) need the checkpoint's tokenizer.
    let encoder = tokenizer.as_ref().and_then(|_| {
        select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: model.into(),
            revision: Some(revision.into()),
            ..Default::default()
        })
        .0
    });
    for case in fixture["cases"].as_array().unwrap() {
        let name = format!("{model} {}", case["name"]);
        let override_formatter = case.get("chat_template").map(|template| {
            let mut config = fixture.clone();
            config["chat_template"] = template.clone();
            formatter(model, &config)
        });
        let outcome = check_case(
            override_formatter.as_ref().unwrap_or(&default_formatter),
            tokenizer.as_ref(),
            encoder.as_ref(),
            case,
        );
        // `known_gap` marks a divergence the processor cannot fix itself, such as one
        // inside Dynamo; the test fails once it matches so the marker gets dropped.
        match (outcome, case["known_gap"].as_str()) {
            (Ok(()), None) => {}
            (Err(error), None) => panic!("{name}: {error}"),
            (Err(_), Some(gap)) => eprintln!("{name}: known gap: {gap}"),
            (Ok(()), Some(_)) => panic!("{name} now matches SGLang; drop its known_gap"),
        }
    }
}

fn check_case(
    formatter: &ChatFormatter,
    tokenizer: Option<&SglangTokenizer>,
    encoder: Option<&ChatFormatter>,
    case: &Value,
) -> Result<(), String> {
    let defaults: HashMap<String, Value> = (case["default_chat_template_kwargs"].as_object())
        .map(|defaults| defaults.clone().into_iter().collect())
        .unwrap_or_default();
    let request = &case["request"];
    // A plain Jinja template has no SGLang request path; the server's `render_chat`
    // renders it through the template.
    let rendered = if matches!(formatter, ChatFormatter::HuggingFace { .. }) {
        serde_json::from_value(request.clone())
            .map_err(|error| error.to_string())
            .and_then(|typed| {
                (formatter.render_template(&typed, &TemplateArgs::new(request, &defaults)))
                    .map_err(|error| error.to_string())
            })
    } else {
        (formatter.render_request(request.clone(), &defaults)).map_err(|error| error.to_string())
    };
    if !case["error"].is_null() {
        return match rendered {
            Ok(_) => Err("SGLang rejects this request".into()),
            Err(_) => Ok(()),
        };
    }
    let (prompt, prefix) = rendered?;
    let text = prompt.as_str().to_owned() + &prefix;
    if text != case["prompt"] {
        return Err(format!("prompt differs: {text}"));
    }
    // Multimodal fixtures also record each modality's URLs in the order the processor gets them.
    let messages = &request["messages"];
    for (key, urls) in [
        ("image_data", extract_images(messages)),
        ("video_data", extract_videos(messages)),
    ] {
        if let Some(expected) = case.get(key)
            && Value::from(urls?) != *expected
        {
            return Err(format!("{key} differs"));
        }
    }
    let Some(tokenizer) = tokenizer else {
        return Ok(());
    };
    let ids = match encoder
        .and_then(|encoder| encoder.encode_request(case["request"].clone(), &defaults))
    {
        Some(ids) => ids.map_err(|error| error.to_string())?,
        None => encode(tokenizer, &prompt, &prefix)?,
    };
    let digest = ids.iter().fold(Sha256::new(), |hash, id| {
        hash.chain_update(id.to_le_bytes())
    });
    if ids.len() as u64 != case["token_count"]
        || format!("{:x}", digest.finalize()) != case["token_sha256"]
    {
        return Err(format!("token ids differ ({} tokens)", ids.len()));
    }
    Ok(())
}

/// What `select_chat_formatter` picks for the fixture's `config.json` and Jinja template.
fn formatter(model: &str, fixture: &Value) -> ChatFormatter {
    let dir = std::env::temp_dir().join(format!(
        "sglang-processor-parity-{}-{}",
        std::process::id(),
        model.replace('/', "--")
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), fixture["config"].to_string()).unwrap();
    if let Some(template) = fixture["chat_template"].as_str() {
        std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
        // The special tokens the template context carries.
        let config = fixture
            .get("special_tokens")
            .cloned()
            .unwrap_or(Value::Object(Default::default()));
        std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
    }
    let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: dir.to_string_lossy().into_owned(),
        ..Default::default()
    });
    std::fs::remove_dir_all(&dir).unwrap();
    formatter.unwrap_or_else(|| panic!("{model}: {error:?}"))
}

/// The pinned tokenizer as hosts load it, when it is in the HF cache; otherwise
/// say token ids are skipped.
fn cached_tokenizer(model: &str, revision: &str) -> Option<SglangTokenizer> {
    SglangTokenizer::load(model, Some(revision))
        .map_err(|error| eprintln!("{model}@{revision}: {error}: token ids not checked"))
        .ok()
}

/// Segmented prompts (Kimi K3) allow special tokens only where the checkpoint's
/// encoder does; a text prompt is one segment.
fn encode(
    tokenizer: &SglangTokenizer,
    prompt: &RenderedPrompt,
    prefix: &str,
) -> Result<Vec<u32>, String> {
    let segments = prompt
        .encode_segments()
        .unwrap_or_else(|| vec![EncodeSegment::control(prompt.as_str())]);
    tokenizer
        .encode_chat(&segments, prefix)
        .map_err(|error| error.to_string())
}
