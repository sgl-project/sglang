//! Transformers v5 BOS/EOS and normalizer restoration helpers, plus raw-prompt
//! affix resolution for hosts that encode without post-processing.

use std::path::Path;

use dynamo_tokenizers::{Tokenizer, TokenizerOptions, traits};

/// Tokenizer classes whose `add_bos_token` Python's `_fix_v5_add_bos_eos_token`
/// (`python/sglang/srt/hf_transformers/tokenizer.py`) restores, paired with each
/// class's HF `__init__` default `bos_token`.
const BOS_FLAG_DEFAULTS: [(&str, &str); 7] = [
    ("LlamaTokenizer", "<s>"),
    ("LlamaTokenizerFast", "<s>"),
    ("CodeLlamaTokenizer", "<s>"),
    ("CodeLlamaTokenizerFast", "<s>"),
    ("GemmaTokenizer", "<bos>"),
    ("GemmaTokenizerFast", "<bos>"),
    ("CohereTokenizerFast", "<BOS_TOKEN>"),
];

fn bos_flag_default(class: &str) -> Option<&'static str> {
    BOS_FLAG_DEFAULTS
        .iter()
        .find_map(|&(name, bos)| (name == class).then_some(bos))
}

/// How `DynamoTokenizer` handles `add_special_tokens = true`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SpecialTokenPolicy {
    /// Use `tokenizer.json`'s own post-processor.
    #[default]
    PostProcessor,
    /// Override `tokenizer.json`'s post-processor for v4 BOS-flag classes when
    /// `_fix_v5_add_bos_eos_token` calls `update_post_processor()`: encode
    /// without post-processing and prepend the configured BOS if `Some`.
    OverrideBos(Option<i32>),
}

/// `bos_token` from `tokenizer_config.json` (or the HF class default when
/// omitted), looked up as Python's `bos_token_id`; tiktoken has no vocab
/// lookup, so fall back to encoding the token as a special.
pub(super) fn configured_bos(tokenizer: &Tokenizer, config: &serde_json::Value) -> Option<i32> {
    let bos = match config.get("bos_token") {
        Some(value) => value
            .as_str()
            .or_else(|| value["content"].as_str())
            .filter(|text| !text.is_empty())?,
        None => config["tokenizer_class"]
            .as_str()
            .and_then(bos_flag_default)?,
    };
    match tokenizer.token_to_id(bos) {
        Ok(id) => id.and_then(|id| i32::try_from(id).ok()),
        Err(_) => {
            let ids = tokenizer
                .encode_segments(&[dynamo_tokenizers::EncodeSegment::new(bos, true)])
                .ok()?;
            match ids.token_ids() {
                &[id] => i32::try_from(id).ok(),
                _ => None,
            }
        }
    }
}

/// Resolve the special-token policy from `tokenizer_config.json` matching
/// Python's `_fix_v5_add_bos_eos_token` on fast tokenizers (`add_eos_token`
/// stays false; `add_bos_token` defaults to true when missing or null).
///
/// In transformers v5, `CodeLlamaTokenizer` initializes `add_bos_token=True`,
/// so explicit `false` triggers `update_post_processor()` and strips
/// `tokenizer.json`'s BOS/EOS. The other v4 BOS-flag classes initialize
/// `_add_bos_token=False`, so explicit `false` leaves `changed=False` and
/// preserves `tokenizer.json`'s post-processor.
pub(super) fn special_token_policy(
    config: &serde_json::Value,
    bos: Option<i32>,
) -> SpecialTokenPolicy {
    let Some(class) = config["tokenizer_class"].as_str() else {
        return SpecialTokenPolicy::PostProcessor;
    };
    if bos_flag_default(class).is_none() {
        return SpecialTokenPolicy::PostProcessor;
    }
    let add_bos = config["add_bos_token"].as_bool().unwrap_or(true);
    if !add_bos {
        return if matches!(class, "CodeLlamaTokenizer" | "CodeLlamaTokenizerFast") {
            SpecialTokenPolicy::OverrideBos(None)
        } else {
            SpecialTokenPolicy::PostProcessor
        };
    }
    match bos {
        Some(id) => SpecialTokenPolicy::OverrideBos(Some(id)),
        None if matches!(config.get("bos_token"), Some(serde_json::Value::Null)) => {
            SpecialTokenPolicy::OverrideBos(None)
        }
        None => SpecialTokenPolicy::PostProcessor,
    }
}

/// Whether SGLang keeps `tokenizer.json`'s normalizer: transformers v5 rebuilds
/// these classes with their own normalizer, and `_fix_v5_tokenizer_components`
/// only restores `tokenizer.json`'s normalizer when the pre-tokenizer type also
/// mismatches.
fn engine_keeps_normalizer(class: &str, normalizer: &serde_json::Value) -> bool {
    let steps = match &normalizer["normalizers"] {
        serde_json::Value::Array(steps) => steps.as_slice(),
        _ if normalizer.is_null() => &[],
        _ => std::slice::from_ref(normalizer),
    };
    let gemma =
        serde_json::json!({"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"});
    match class.trim_end_matches("Fast") {
        "LlamaTokenizer" => steps.is_empty(),
        "XLMRobertaTokenizer" => steps.iter().all(|step| step["type"] == "Precompiled"),
        "GemmaTokenizer" => *steps == [gemma],
        // Rewritten for infilling; unverified.
        "CodeLlamaTokenizer" => false,
        _ => true,
    }
}

/// Special tokens SGLang's `tokenizer(text)` puts around a prompt when a host
/// encodes without post-processing.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PromptAffixes {
    pub prefix: Vec<u32>,
    pub suffix: Vec<u32>,
    /// EOS that SGLang appends to an EmbeddingGemma prompt not already ending in it.
    pub eos: Option<u32>,
}

impl PromptAffixes {
    /// Apply these affixes to raw token `ids` as the engine tokenizes the same text.
    pub fn apply(&self, ids: &[u32]) -> Vec<u32> {
        let mut ids = [self.prefix.as_slice(), ids, &self.suffix].concat();
        if let Some(eos) = self.eos.filter(|&eos| ids.last() != Some(&eos)) {
            ids.push(eos);
        }
        ids
    }
}

/// Resolve BOS per `add_bos_token` (default true) for v4 BOS-flag classes when
/// `_fix_v5_add_bos_eos_token` rebuilds their post-processor, otherwise the
/// `tokenizer.json` post-processor's affixes, plus EmbeddingGemma's EOS.
/// Tiktoken files add none. `load_model_config` runs only after `tokenizer.json`
/// passes the normalizer check and loads, so rejected models skip fetching
/// `config.json`. Returns `Err` when the engine's tokenization cannot be
/// reproduced locally.
pub fn prompt_affixes(
    tokenizer_path: &Path,
    tokenizer_config: &serde_json::Value,
    load_model_config: impl FnOnce() -> Result<Option<serde_json::Value>, String>,
) -> Result<PromptAffixes, String> {
    let path = tokenizer_path.to_str().ok_or_else(|| {
        format!(
            "tokenizer path is not valid UTF-8: {}",
            tokenizer_path.display()
        )
    })?;
    if !path.ends_with(".json") {
        return Ok(PromptAffixes::default());
    }
    let raw = std::fs::read_to_string(tokenizer_path)
        .map_err(|e| format!("read {}: {e}", tokenizer_path.display()))?;
    let file: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parse {}: {e}", tokenizer_path.display()))?;
    let class = tokenizer_config["tokenizer_class"]
        .as_str()
        .unwrap_or_default();
    if !engine_keeps_normalizer(class, &file["normalizer"]) {
        return Err(format!("transformers replaces the {class} normalizer"));
    }
    let plain = dynamo_tokenizers::create_tokenizer_from_file(path)
        .map_err(|e| format!("load tokenizer ({path}): {e}"))?;
    let ids = |t: &dyn traits::Tokenizer, text: &str| -> Result<Vec<u32>, String> {
        t.encode(text)
            .map(dynamo_tokenizers::Encoding::into_token_ids)
            .map_err(|e| e.to_string())
    };
    let special = |key: &str| -> Result<Option<u32>, String> {
        let Some(token) = tokenizer_config[key]
            .as_str()
            .or(tokenizer_config[key]["content"].as_str())
        else {
            return Ok(None);
        };
        match ids(plain.as_ref(), token)?.as_slice() {
            [id] => Ok(Some(*id)),
            _ => Err(format!("{key} {token:?} is not a single token")),
        }
    };
    // SGLang's `is_embedding_gemma`, whose `_tokenize_texts` ends each prompt with EOS.
    let model_config = load_model_config()?;
    let embedding_gemma = model_config.is_some_and(|model| {
        model["model_type"] == "gemma3_text" && model["use_bidirectional_attention"] == true
    });
    let eos = if embedding_gemma {
        Some(special("eos_token")?.ok_or("EmbeddingGemma declares no eos_token")?)
    } else {
        None
    };
    if bos_flag_default(class).is_some()
        && tokenizer_config["add_bos_token"].as_bool().unwrap_or(true)
    {
        let bos = special("bos_token")?.ok_or("add_bos_token is set without a bos_token")?;
        return Ok(PromptAffixes {
            prefix: vec![bos],
            suffix: Vec::new(),
            eos,
        });
    }
    let with_specials = dynamo_tokenizers::create_tokenizer_from_file_with_options(
        path,
        TokenizerOptions {
            add_special_tokens: true,
        },
    )
    .map_err(|e| format!("load tokenizer ({path}): {e}"))?;
    let full = ids(with_specials.as_ref(), "a")?;
    let bare = ids(plain.as_ref(), "a")?;
    if bare.is_empty() {
        return Err("the tokenizer drops the probe text".into());
    }
    let start = full
        .windows(bare.len())
        .position(|window| window == bare)
        .ok_or("the post-processor rewrites the prompt")?;
    Ok(PromptAffixes {
        prefix: full[..start].to_vec(),
        suffix: full[start + bare.len()..].to_vec(),
        eos,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::tokenizer::test_support::{TestDir, byte_level_tokenizer_json};

    fn affixes_with_model(
        normalizer: Value,
        post_processor: Value,
        config: Value,
        load_model: impl FnOnce() -> Result<Option<Value>, String>,
    ) -> Result<PromptAffixes, String> {
        let mut data = byte_level_tokenizer_json();
        data["normalizer"] = normalizer;
        data["post_processor"] = post_processor;
        let dir = TestDir::new("affixes");
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, data.to_string()).unwrap();
        prompt_affixes(&path, &config, load_model)
    }

    fn affixes(
        normalizer: Value,
        post_processor: Value,
        config: Value,
        model: Value,
    ) -> Result<PromptAffixes, String> {
        affixes_with_model(normalizer, post_processor, config, || Ok(Some(model)))
    }

    #[test]
    fn matches_the_engines_special_tokens() {
        let template = json!({"type": "TemplateProcessing",
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "single": [
            {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}}],
            "special_tokens": {"<|endoftext|>": {"id": "<|endoftext|>", "ids": [256], "tokens": ["<|endoftext|>"]}}});
        let llama = json!({"tokenizer_class": "LlamaTokenizerFast", "bos_token": "<|endoftext|>"});
        let mut no_bos = llama.clone();
        no_bos["add_bos_token"] = false.into();
        let embedding_gemma =
            json!({"model_type": "gemma3_text", "use_bidirectional_attention": true});
        let eos = json!({"eos_token": {"content": "<|endoftext|>"}});
        assert!(
            affixes(Value::Null, Value::Null, json!({}), embedding_gemma.clone())
                .unwrap_err()
                .contains("EmbeddingGemma declares no eos_token")
        );
        for (post_processor, config, model, prefix, eos) in [
            (Value::Null, json!({}), json!({}), vec![], None),
            (template.clone(), json!({}), json!({}), vec![256], None),
            // SGLang restores `add_bos_token=True` when omitted, overriding null post-processor.
            (Value::Null, llama, json!({}), vec![256], None),
            // LlamaTokenizerFast with explicit `add_bos_token=false` leaves `tokenizer.json`'s
            // post-processor unchanged in transformers v5.
            (template, no_bos.clone(), json!({}), vec![256], None),
            (Value::Null, no_bos, json!({}), vec![], None),
            (Value::Null, eos, embedding_gemma, vec![], Some(256)),
        ] {
            let result = affixes(Value::Null, post_processor, config, model).unwrap();
            assert_eq!(
                result,
                PromptAffixes {
                    prefix,
                    suffix: vec![],
                    eos,
                }
            );
        }
        let unknown_bos = json!({"tokenizer_class": "LlamaTokenizerFast"});
        assert!(
            affixes(Value::Null, Value::Null, unknown_bos, json!({}))
                .unwrap_err()
                .contains("add_bos_token is set without a bos_token")
        );
    }

    #[test]
    fn refuses_normalizers_the_engine_replaces() {
        let legacy = json!({"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "\u{2581}"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}]});
        let collapse = json!({"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "});
        for (class, normalizer, kept) in [
            ("LlamaTokenizerFast", legacy.clone(), false),
            ("PreTrainedTokenizerFast", legacy, true),
            ("XLMRobertaTokenizer", collapse, false),
            (
                "GemmaTokenizer",
                json!({"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}),
                true,
            ),
            ("CodeLlamaTokenizerFast", Value::Null, false),
        ] {
            let config = json!({"tokenizer_class": class, "add_bos_token": false});
            let result = affixes_with_model(normalizer, Value::Null, config, || {
                assert!(
                    kept,
                    "{class}: model config loaded despite rejected normalizer"
                );
                Ok(Some(json!({})))
            });
            if kept {
                assert!(result.is_ok(), "{class}: {result:?}");
            } else {
                assert!(result.unwrap_err().contains("normalizer"), "{class}");
            }
        }
    }

    #[test]
    fn embedding_gemma_eos_ends_the_prompt_once() {
        let affixes = PromptAffixes {
            eos: Some(1),
            ..Default::default()
        };
        assert_eq!(
            (affixes.apply(&[7]), affixes.apply(&[7, 1])),
            (vec![7, 1], vec![7, 1])
        );
    }
}
