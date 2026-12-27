//! Every `tests/fixtures/parity/*.json` renders and tokenizes as SGLang's serving
//! path does. Fixtures come from `tests/scripts/generate_parity.py`; the
//! `processor-model-parity` skill covers adding a model.

#![cfg(all(feature = "render", feature = "tokenizer"))]

mod common;

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;
use sglang_processor::dynamo_tokenizers::DecodeResult;
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, DynamoTokenizer, PreparedChat, TemplateError,
    extract_images, extract_videos, resolve_tokenizer_file, select_chat_formatter,
};

// Keep this binary single-test so clearing process env vars runs with no
// concurrent threads calling `std::env::var*`.
#[test]
fn fixtures_match_sglang() {
    // The generator pins these; SGLang's defaults apply, not this machine's.
    unsafe {
        std::env::remove_var("SGLANG_DEFAULT_THINKING");
        std::env::remove_var("SGLANG_DSV4_REASONING_EFFORT");
        std::env::remove_var("SGLANG_DSV41_REASONING_EFFORT");
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity");
    let mut failures = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let fixture: Value =
            serde_json::from_str(&std::fs::read_to_string(entry.unwrap().path()).unwrap()).unwrap();
        failures.extend(check(&fixture));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn check(fixture: &Value) -> Vec<String> {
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
        || formatter(model, fixture, None),
        |_| {
            select_chat_formatter(&formatter_options(fixture, source, None))
                .0
                .unwrap()
        },
    );
    let tokenizers = if resolve_tokenizer_file(source, revision).is_some() {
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
    // Native recipe encoders own the checkpoint tokenizer; the offline
    // formatter has enough data to compare their rendered text.
    let encoder = tokenizers
        .as_ref()
        .and_then(|_| select_chat_formatter(&formatter_options(fixture, source, None)).0);
    let fast_encoder = match encoder.as_ref() {
        Some(encoder @ (ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_))) => {
            let mut fast_encoder = encoder.clone();
            assert!(fast_encoder.enable_deepseek_fastokens().unwrap(), "{model}");
            Some(fast_encoder)
        }
        _ => None,
    };
    let mut failures = Vec::new();
    for case in fixture["cases"].as_array().unwrap() {
        let name = format!("{model} {}", case["name"]);
        let override_formatter =
            if case.get("chat_template").is_some() || case.get("model_type").is_some() {
                let mut config = fixture.clone();
                if let Some(template) = case.get("chat_template") {
                    config["chat_template"] = template.clone();
                }
                if let Some(model_type) = case.get("model_type") {
                    config["config"]["model_type"] = model_type.clone();
                }
                Some(formatter(model, &config, case["reasoning_parser"].as_str()))
            } else {
                case["reasoning_parser"].as_str().map(|parser| {
                    if local.is_some() {
                        select_chat_formatter(&formatter_options(fixture, source, Some(parser)))
                            .0
                            .unwrap()
                    } else {
                        formatter(model, fixture, Some(parser))
                    }
                })
            };
        let outcome = check_case(
            override_formatter.as_ref().unwrap_or(&default_formatter),
            tokenizers.as_ref(),
            encoder.as_ref(),
            fixture["multimodal"] == true,
            fast_encoder.as_ref(),
            case,
        );
        if let Err(error) = outcome {
            failures.push(format!("{name}: {error}"));
        }
    }
    failures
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
    let mut body = case["request"].clone();
    let tokenize = case["tokenize"].is_object();
    let format = case["tokenize"]["add_generation_prompt"]
        .as_bool()
        .map(|generation| (generation, case["tokenize"]["add_special_tokens"] == true));
    let encoder = encoder
        .filter(|_| case.get("chat_template").is_none())
        .filter(|_| {
            matches!(
                formatter,
                ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_)
            )
        })
        .unwrap_or(formatter);
    let mut rendered_images: Option<Vec<sglang_processor::MediaRef>> = None;
    let with_images = case["with_images"] == true;
    let prepared = if with_images {
        formatter
            .render_request_with_media(body.clone(), &defaults)
            .map(|rendered| {
                rendered_images = Some(rendered.media);
                PreparedChat::new(rendered.prompt, rendered.prefix)
            })
    } else if tokenize {
        ChatFormatter::normalize_tokenize_effort(&mut body).and_then(|()| {
            if let Some((generation, specials)) = format {
                encoder.prepare_chat_format(
                    &body,
                    &defaults,
                    generation,
                    specials,
                    Default::default(),
                )
            } else {
                sglang_processor::ValidatedTokenizeChat::new(
                    body.clone(),
                    &defaults,
                    Default::default(),
                )
                .and_then(|chat| chat.prepare(encoder, &defaults, multimodal))
            }
        })
    } else {
        let strict = encoder.prepare_chat(&body, &defaults);
        // Multimodal fixtures carry media content parts that the text-only
        // strict path declines; exercise the host's typed compat path on
        // those requests (as `sglang-server` does).
        if multimodal
            && case["known_gap"].is_null()
            && case["render_fallback"].is_null()
            && case["error"].is_null()
            && matches!(strict, Err(TemplateError::NeedsRenderFallback { .. }))
        {
            serde_json::from_value(body.clone())
                .map_err(|error| TemplateError::Renderer {
                    message: error.to_string(),
                })
                .and_then(|typed| encoder.prepare_chat_compat(&typed, &body, &defaults))
        } else {
            strict
        }
    };
    if let Some(gap) = case["known_gap"].as_str() {
        return match prepared {
            Err(TemplateError::NeedsRenderFallback { .. }) => Ok(()),
            Err(error) => Err(format!("expected an explicit fallback for {gap}: {error}")),
            Ok(_) => Err(format!("unexpectedly accepted a known gap: {gap}")),
        };
    }
    if let Some(expected) = case["render_fallback"].as_str() {
        return match prepared {
            Err(TemplateError::NeedsRenderFallback { message }) if message.contains(expected) => {
                Ok(())
            }
            Err(error) => Err(format!("expected decline for {expected}, got {error}")),
            Ok(_) => Err(format!("unexpected prepared prompt for {expected}")),
        };
    }
    if !case["error"].is_null() {
        let text_only_media_error = case["error"]
            .as_str()
            .is_some_and(|error| error.contains("only supports text input"))
            && sglang_processor::has_media_parts(&body["messages"]);
        return match prepared {
            Err(TemplateError::Renderer { message }) if !message.is_empty() => Ok(()),
            Err(TemplateError::Renderer { message }) => {
                Err(format!("empty renderer error: {message:?}"))
            }
            // The fixture generator serves checkpoints text-only (so media is
            // recorded as an error), while the parity renderer declines media
            // so multimodal hosts can route to their MM pipeline.
            Err(TemplateError::NeedsRenderFallback { message })
                if (text_only_media_error
                    && (message.contains("media") || message.contains("non-text")))
                    || message == "Kimi K3 tokenizer arguments in chat_template_kwargs" =>
            {
                Ok(())
            }
            Err(error) => Err(format!("wrong rejection: {error}")),
            Ok(_) => Err("SGLang rejects this request".into()),
        };
    }
    // Native recipe fixtures also check the text view offline, when the
    // checkpoint required by their encoder is unavailable.
    let recipe_without_assets = tokenizer.is_none()
        && matches!(
            encoder,
            ChatFormatter::DeepSeekV4(None) | ChatFormatter::DeepSeekV41(None)
        );
    if recipe_without_assets {
        let (prompt, prefix) = formatter
            .render_request(body, &defaults)
            .map_err(|e| e.to_string())?;
        if case["prompt_source"] == "decoded_ids" || case["encode_only"] == true {
            return Ok(());
        }
        let text = prompt.into_text() + &prefix;
        return (text == case["prompt"])
            .then_some(())
            .ok_or_else(|| format!("prompt differs: {text:?}, expected {}", case["prompt"]));
    }
    let prepared = prepared.map_err(|e| e.to_string())?;
    if case["prompt_source"] != "decoded_ids" && case["encode_only"] != true {
        let text = prepared.prompt.as_str().to_owned() + &prepared.continuation;
        if text != case["prompt"] {
            return Err(format!(
                "prompt differs: {text:?}, expected {}",
                case["prompt"]
            ));
        }
    }
    // Multimodal fixtures also record each modality's URLs in the order the processor gets them.
    let messages = &body["messages"];
    for (key, urls) in [
        (
            "image_data",
            rendered_images.map_or_else(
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
    let ids = prepared.encode(tokenizer).map_err(|e| e.to_string())?;
    if case["prompt_source"] == "decoded_ids" {
        let tokens: Vec<_> = ids.iter().map(|&id| id as u32).collect();
        let text = match tokenizer
            .tokenizer()
            .decode(&tokens, false)
            .map_err(|error| error.to_string())?
        {
            DecodeResult::Complete(text) | DecodeResult::Partial(text) => text,
        };
        if text != case["prompt"] {
            return Err("decoded view of recipe IDs differs".into());
        }
    }
    if let Some(expected) = case["token_ids"].as_array() {
        let expected: Vec<_> = expected
            .iter()
            .map(|id| id.as_i64().unwrap() as i32)
            .collect();
        if expected != ids {
            return Err(format!("token ids differ: {ids:?}, expected {expected:?}"));
        }
    }
    let u32_ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
    if ids.len() as u64 != case["token_count"]
        || common::token_digest(&u32_ids) != case["token_sha256"]
    {
        return Err(format!("token ids differ ({} tokens)", ids.len()));
    }
    if let Some(fast_encoder) = fast_encoder
        && !tokenize
        && !with_images
        && case.get("chat_template").is_none()
    {
        let fast_ids = fast_encoder
            .encode_request(body.clone(), &defaults)
            .ok_or("fastokens did not provide a DeepSeek encoder")?
            .map_err(|error| error.to_string())?;
        if fast_ids != u32_ids {
            return Err(format!(
                "fastokens token ids differ ({} tokens)",
                fast_ids.len()
            ));
        }
    }
    Ok(())
}

/// What `select_chat_formatter` picks for the fixture's `config.json` and Jinja template.
fn formatter(model: &str, fixture: &Value, reasoning_parser: Option<&str>) -> ChatFormatter {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "sglang-processor-parity-{}-{seq}-{}",
        std::process::id(),
        model.replace('/', "--")
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), fixture["config"].to_string()).unwrap();
    if let Some(template) = fixture
        .get("chat_template")
        .filter(|value| !value.is_null())
    {
        // The special tokens the template context carries.
        let mut config = fixture
            .get("special_tokens")
            .cloned()
            .unwrap_or(Value::Object(Default::default()));
        if let Some(template) = template.as_str() {
            std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
        } else {
            config["chat_template"] = template.clone();
        }
        std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
    }
    let (formatter, error) = select_chat_formatter(&formatter_options(
        fixture,
        dir.to_str().unwrap(),
        reasoning_parser,
    ));
    std::fs::remove_dir_all(&dir).unwrap();
    formatter.unwrap_or_else(|| panic!("{model}: {error:?}"))
}

fn formatter_options(
    fixture: &Value,
    source: &str,
    reasoning_parser: Option<&str>,
) -> ChatFormatterOptions {
    ChatFormatterOptions {
        tokenizer_path: source.into(),
        revision: fixture["revision"].as_str().map(str::to_owned),
        tool_call_parser: fixture["tool_call_parser"].as_str().map(str::to_owned),
        chat_template: fixture["chat_template_name"].as_str().map(str::to_owned),
        reasoning_parser: reasoning_parser
            .or_else(|| fixture["reasoning_parser"].as_str())
            .map(str::to_owned),
        ..Default::default()
    }
}
