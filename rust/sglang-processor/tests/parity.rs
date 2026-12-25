//! Every `tests/fixtures/parity/*.json` renders and tokenizes as SGLang's serving
//! path does. Fixtures come from `tests/scripts/generate_parity.py`; the
//! `processor-model-parity` skill covers adding a model.

#![cfg(all(feature = "render", feature = "tokenizer"))]

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;
use sglang_processor::dynamo_renderer::RenderedPrompt;
use sglang_processor::dynamo_tokenizers::Tokenizer;
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, TemplateArgs, extract_images, extract_videos,
    load_tokenizer, resolve_tokenizer_file, select_chat_formatter,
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
    let tokenizers = cached_tokenizers(model, revision);
    // Formatters that encode their own prompts (DeepSeek) need the checkpoint's tokenizer.
    let encoder = tokenizers.as_ref().and_then(|_| {
        select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: model.into(),
            revision: Some(revision.into()),
            ..Default::default()
        })
        .0
    });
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
            tokenizers.as_ref(),
            encoder.as_ref(),
            fast_encoder.as_ref(),
            &fixture["bos_token_id"],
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
    tokenizers: Option<&Tokenizers>,
    encoder: Option<&ChatFormatter>,
    fast_encoder: Option<&ChatFormatter>,
    bos: &Value,
    case: &Value,
) -> Result<(), String> {
    let defaults: HashMap<String, Value> = (case["default_chat_template_kwargs"].as_object())
        .map(|defaults| defaults.clone().into_iter().collect())
        .unwrap_or_default();
    let request = &case["request"];
    // A plain Jinja template has no SGLang request path; the server's `render_chat`
    // renders it through the template.
    let rendered = if case["with_images"] == true {
        (formatter.render_request_with_media(request.clone(), &defaults))
            .map(|rendered| (rendered.prompt, rendered.prefix, Some(rendered.media)))
            .map_err(|error| error.to_string())
    } else if matches!(formatter, ChatFormatter::HuggingFace { .. }) {
        serde_json::from_value(request.clone())
            .map_err(|error| error.to_string())
            .and_then(|typed| {
                (formatter.render_template(&typed, &TemplateArgs::new(request, &defaults)))
                    .map(|(prompt, prefix)| (prompt, prefix, None))
                    .map_err(|error| error.to_string())
            })
    } else {
        (formatter.render_request(request.clone(), &defaults))
            .map(|(prompt, prefix)| (prompt, prefix, None))
            .map_err(|error| error.to_string())
    };
    if !case["error"].is_null() {
        return match rendered {
            Ok(_) => Err("SGLang rejects this request".into()),
            Err(_) => Ok(()),
        };
    }
    let (prompt, prefix, images) = rendered?;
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
    let Some(tokenizers) = tokenizers else {
        return Ok(());
    };
    let ids = match encoder
        .and_then(|encoder| encoder.encode_request(case["request"].clone(), &defaults))
    {
        Some(ids) => ids.map_err(|error| error.to_string())?,
        None => encode(tokenizers, &prompt, &prefix, bos),
    };
    let digest = ids.iter().fold(Sha256::new(), |hash, id| {
        hash.chain_update(id.to_le_bytes())
    });
    if ids.len() as u64 != case["token_count"]
        || format!("{:x}", digest.finalize()) != case["token_sha256"]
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
    let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: dir.to_string_lossy().into_owned(),
        ..Default::default()
    });
    std::fs::remove_dir_all(&dir).unwrap();
    formatter.unwrap_or_else(|| panic!("{model}: {error:?}"))
}

/// The pinned tokenizer without and with the special tokens it adds.
struct Tokenizers {
    plain: Tokenizer,
    specials: Tokenizer,
}

/// The pinned tokenizer when it is in the HF cache; otherwise say token ids are skipped.
fn cached_tokenizers(model: &str, revision: &str) -> Option<Tokenizers> {
    let Some(file) = resolve_tokenizer_file(model, Some(revision)) else {
        eprintln!("{model}@{revision} is not in the HF cache: token ids not checked");
        return None;
    };
    let load = |specials| load_tokenizer(Some(&file), None, specials).unwrap();
    Some(Tokenizers {
        plain: load(false),
        specials: load(true),
    })
}

/// `serving_chat._render_and_encode_chat_template` encodes the prompt without the
/// tokenizer's own special tokens; `_append_assistant_prefix_to_prompt_ids` encodes
/// the continuation on its own, with them, minus a leading BOS. Segmented prompts
/// (Kimi K3) allow special tokens only where the checkpoint's encoder does.
fn encode(tokenizers: &Tokenizers, prompt: &RenderedPrompt, prefix: &str, bos: &Value) -> Vec<u32> {
    let mut out = match prompt.encode_segments() {
        Some(segments) => tokenizers
            .plain
            .encode_segments(&segments)
            .unwrap()
            .token_ids()
            .to_vec(),
        None => tokenizers
            .plain
            .encode(prompt.as_str())
            .unwrap()
            .token_ids()
            .to_vec(),
    };
    if !prefix.is_empty() {
        let suffix = tokenizers
            .specials
            .encode(prefix)
            .unwrap()
            .token_ids()
            .to_vec();
        let skip = usize::from(suffix.first().is_some_and(|&id| *bos == id));
        out.extend(&suffix[skip..]);
    }
    out
}
