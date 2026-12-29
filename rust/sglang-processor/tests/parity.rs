//! Every `tests/fixtures/parity/*.json` renders and tokenizes as SGLang's serving
//! path does. Fixtures come from `tests/scripts/generate_parity.py`; the
//! `processor-model-parity` skill covers adding a model.

#![cfg(all(feature = "render", feature = "tokenizer"))]

mod common;

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;
use sglang_processor::dynamo_renderer::RenderedPrompt;
use sglang_processor::dynamo_tokenizers::EncodeSegment;
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, DynamoTokenizer, TemplateArgs, TemplateError,
    TextTokenizer, extract_images, extract_videos, resolve_tokenizer_file, select_chat_formatter,
};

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
    let revision = fixture["revision"].as_str();
    let local = fixture["tokenizer_fixture"].as_str().map(|source| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(source)
    });
    let source = local
        .as_ref()
        .and_then(|path| path.to_str())
        .unwrap_or(model);
    let default_formatter = local.as_ref().map_or_else(
        || formatter(model, fixture),
        |_| {
            select_chat_formatter(&formatter_options(fixture, source))
                .0
                .unwrap()
        },
    );
    let tokenizer = if resolve_tokenizer_file(source, revision).is_some() {
        Some(DynamoTokenizer::load(source, revision).unwrap())
    } else {
        let requires_cached_tokenizer = fixture["tokenizer_files"].is_array()
            || matches!(
                default_formatter,
                ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_)
            );
        assert!(
            local.is_none()
                && !(requires_cached_tokenizer
                    && std::env::var_os("SGLANG_TEST_REQUIRE_TOKENIZERS").is_some()),
            "required tokenizer missing for {source}@{revision:?}"
        );
        eprintln!("{model}@{revision:?} is not in the HF cache: token ids not checked");
        None
    };
    // Formatters that encode their own prompts (DeepSeek) need the checkpoint's tokenizer.
    let encoder = tokenizer
        .as_ref()
        .and_then(|_| select_chat_formatter(&formatter_options(fixture, source)).0);
    let fast_encoder = match encoder.as_ref() {
        Some(encoder @ (ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_))) => {
            let mut fast_encoder = encoder.clone();
            assert!(fast_encoder.enable_deepseek_fastokens().unwrap(), "{model}");
            Some(fast_encoder)
        }
        _ => None,
    };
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
            fixture["multimodal"] == true,
            fast_encoder.as_ref(),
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
    tokenizer: Option<&DynamoTokenizer>,
    encoder: Option<&ChatFormatter>,
    multimodal: bool,
    fast_encoder: Option<&ChatFormatter>,
    case: &Value,
) -> Result<(), String> {
    let defaults: HashMap<String, Value> = (case["default_chat_template_kwargs"].as_object())
        .map(|defaults| defaults.clone().into_iter().collect())
        .unwrap_or_default();
    let request = &case["request"];
    enum CaseError {
        Rejected(String),
        Declined(String),
    }

    impl CaseError {
        fn into_string(self) -> String {
            match self {
                Self::Rejected(msg) => msg,
                Self::Declined(msg) => format!("the parity renderer declines {msg}"),
            }
        }
    }

    let classify = |error: TemplateError| match error {
        TemplateError::NeedsRenderFallback { message } => CaseError::Declined(message),
        other => CaseError::Rejected(other.to_string()),
    };

    let typed_fallback = || {
        serde_json::from_value(request.clone())
            .map_err(|error| CaseError::Rejected(error.to_string()))
            .and_then(|typed| {
                (formatter.render_template(&typed, &TemplateArgs::new(request, &defaults)))
                    .map(|(prompt, prefix)| (prompt, prefix, None))
                    .map_err(classify)
            })
    };
    let rendered = if case["with_images"] == true {
        (formatter.render_request_with_media(request.clone(), &defaults))
            .map(|rendered| (rendered.prompt, rendered.prefix, Some(rendered.media)))
            .map_err(classify)
    } else {
        match formatter.render_request(request.clone(), &defaults) {
            Ok((prompt, prefix)) => Ok((prompt, prefix, None)),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("this formatter's requests") || multimodal =>
            {
                typed_fallback()
            }
            Err(error) => Err(classify(error)),
        }
    };
    if let Some(expected_error) = case["error"].as_str() {
        return match rendered {
            Ok(_) => Err(format!("SGLang rejects this request ({expected_error})")),
            Err(CaseError::Rejected(msg)) if !msg.is_empty() => Ok(()),
            Err(CaseError::Rejected(_)) => Err(format!(
                "expected non-empty rejection message for `{expected_error}`"
            )),
            Err(CaseError::Declined(reason))
                if (expected_error.contains("Model only supports text input")
                    && (reason.contains("media") || reason.contains("non-text")))
                    || reason.starts_with("Kimi K3") =>
            {
                Ok(())
            }
            Err(CaseError::Declined(reason)) => Err(format!(
                "expected rejection matching `{expected_error}`, got fallback decline `{reason}`"
            )),
        };
    }
    let (prompt, prefix, images) = rendered.map_err(CaseError::into_string)?;
    let text = prompt.as_str().to_owned() + &prefix;
    if text != case["prompt"] {
        return Err(format!("prompt differs: {text}"));
    }
    // Multimodal fixtures also record each modality's URLs in the order the processor gets them.
    let messages = &request["messages"];
    for (key, urls) in [
        (
            "image_data",
            images.map_or_else(
                || extract_images(messages),
                |media| {
                    Ok(media
                        .iter()
                        .filter(|item| item.kind == sglang_processor::MediaKind::Image)
                        .map(|item| item.source.clone())
                        .collect())
                },
            ),
        ),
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
        .filter(|_| case.get("chat_template").is_none())
        .and_then(|encoder| encoder.encode_request(case["request"].clone(), &defaults))
    {
        Some(ids) => ids.map_err(|error| error.to_string())?,
        None => encode(tokenizer, formatter, &prompt, &prefix)?,
    };
    if let Some(expected) = case["token_ids"].as_array() {
        let expected: Vec<u32> = expected
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect();
        if expected != ids {
            return Err(format!("token ids differ: {ids:?}, expected {expected:?}"));
        }
    }
    if ids.len() as u64 != case["token_count"] || common::token_digest(&ids) != case["token_sha256"]
    {
        return Err(format!("token ids differ ({} tokens)", ids.len()));
    }
    if let Some(fast_encoder) = fast_encoder {
        let fast_ids = fast_encoder
            .encode_request(request.clone(), &defaults)
            .ok_or("fastokens did not provide a DeepSeek encoder")?
            .map_err(|error| error.to_string())?;
        if fast_ids != ids {
            return Err(format!(
                "fastokens token ids differ ({} tokens)",
                fast_ids.len()
            ));
        }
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
    let (formatter, error) =
        select_chat_formatter(&formatter_options(fixture, dir.to_str().unwrap()));
    std::fs::remove_dir_all(&dir).unwrap();
    formatter.unwrap_or_else(|| panic!("{model}: {error:?}"))
}

fn formatter_options(fixture: &Value, source: &str) -> ChatFormatterOptions {
    ChatFormatterOptions {
        tokenizer_path: source.into(),
        revision: fixture["revision"].as_str().map(str::to_owned),
        tool_call_parser: fixture["tool_call_parser"].as_str().map(str::to_owned),
        reasoning_parser: fixture["reasoning_parser"].as_str().map(str::to_owned),
        chat_template: fixture["chat_template_name"].as_str().map(str::to_owned),
        ..Default::default()
    }
}

/// `serving_chat._render_and_encode_chat_template` encodes Jinja prompts without the
/// tokenizer's own special tokens and the continuation prefix on its own with them
/// minus a leading BOS; legacy conversation templates encode the whole prompt with
/// special tokens (`add_special_tokens=true`).
fn encode(
    tokenizer: &DynamoTokenizer,
    formatter: &ChatFormatter,
    prompt: &RenderedPrompt,
    prefix: &str,
) -> Result<Vec<u32>, String> {
    let segments = prompt
        .encode_segments()
        .unwrap_or_else(|| vec![EncodeSegment::new(prompt.as_str(), true)]);
    let ids = tokenizer
        .encode_chat_with_special_tokens(
            &segments,
            prefix,
            formatter.adds_special_tokens_on_encode(),
        )
        .map_err(|error| error.to_string())?;
    Ok(ids.into_iter().map(|id| id as u32).collect())
}
