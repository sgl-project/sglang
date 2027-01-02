//! Transformers v5 BOS/EOS and normalizer restoration helpers, plus raw-prompt
//! affix resolution for hosts that encode without post-processing.

use std::path::Path;

use dynamo_tokenizers::{HuggingFaceTokenizer, TekkenTokenizer, TokenizerOptions, traits};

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

fn config_token_str<'a>(config: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    let value = config.get(key)?;
    value
        .as_str()
        .or_else(|| value["content"].as_str())
        .filter(|text| !text.is_empty())
}

fn configured_bos_str(config: &serde_json::Value) -> Option<&str> {
    match config.get("bos_token") {
        Some(_) => config_token_str(config, "bos_token"),
        None => config["tokenizer_class"]
            .as_str()
            .and_then(bos_flag_default),
    }
}

fn resolve_token_id(tokenizer: &dyn traits::Tokenizer, token: &str) -> Result<Option<u32>, String> {
    match tokenizer.token_to_id(token) {
        Ok(id) => Ok(id),
        Err(_) => {
            let ids = tokenizer
                .encode_segments(&[dynamo_tokenizers::EncodeSegment::new(token, true)])
                .or_else(|_| tokenizer.encode(token))
                .map_err(|e| e.to_string())?;
            Ok(match ids.token_ids() {
                &[id] => Some(id),
                _ => None,
            })
        }
    }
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
fn configured_bos(tokenizer: &dyn traits::Tokenizer, config: &serde_json::Value) -> Option<i32> {
    let bos = configured_bos_str(config)?;
    resolve_token_id(tokenizer, bos)
        .ok()
        .flatten()
        .and_then(|id| i32::try_from(id).ok())
}

/// Resolve both `bos_token_id` and the special-token policy from an optional
/// `tokenizer_config.json`.
pub(super) fn resolve_bos_and_policy(
    tokenizer: &dyn traits::Tokenizer,
    config: Option<&serde_json::Value>,
) -> (Option<i32>, SpecialTokenPolicy) {
    let Some(config) = config else {
        return (None, SpecialTokenPolicy::PostProcessor);
    };
    let bos = configured_bos(tokenizer, config);
    let policy = special_token_policy(config, bos);
    (bos, policy)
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
fn special_token_policy(config: &serde_json::Value, bos: Option<i32>) -> SpecialTokenPolicy {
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

fn is_gemma_space_replace(step: &serde_json::Value) -> bool {
    let Some(obj) = step.as_object() else {
        return false;
    };
    obj.len() == 3
        && obj.get("type").and_then(serde_json::Value::as_str) == Some("Replace")
        && obj.get("content").and_then(serde_json::Value::as_str) == Some("\u{2581}")
        && obj
            .get("pattern")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|pat| {
                pat.len() == 1 && pat.get("String").and_then(serde_json::Value::as_str) == Some(" ")
            })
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
    match class.trim_end_matches("Fast") {
        "LlamaTokenizer" => steps.is_empty(),
        "XLMRobertaTokenizer" => steps.iter().all(|step| step["type"] == "Precompiled"),
        "GemmaTokenizer" => matches!(steps, [step] if is_gemma_space_replace(step)),
        // Rewritten for infilling; unverified.
        "CodeLlamaTokenizer" => false,
        _ => true,
    }
}

enum JsonTokenizer {
    Hf(HuggingFaceTokenizer),
    Tekken(TekkenTokenizer),
}

impl JsonTokenizer {
    fn from_file(path: &Path, path_str: &str) -> Result<Self, String> {
        if TekkenTokenizer::is_tekken_file(path) {
            TekkenTokenizer::from_file(path_str)
                .map(Self::Tekken)
                .map_err(|e| format!("load tokenizer ({path_str}): {e}"))
        } else {
            HuggingFaceTokenizer::from_file(path)
                .map(Self::Hf)
                .map_err(|e| format!("load tokenizer ({path_str}): {e}"))
        }
    }

    fn as_trait(&self) -> &dyn traits::Tokenizer {
        match self {
            Self::Hf(tok) => tok,
            Self::Tekken(tok) => tok,
        }
    }

    fn with_options(self, options: TokenizerOptions) -> Self {
        use traits::Tokenizer as _;
        match self {
            Self::Hf(tok) => Self::Hf(tok.with_options(options)),
            Self::Tekken(tok) => Self::Tekken(tok.with_options(options)),
        }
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
    fn trailing_eos(&self, ids: &[u32]) -> Option<u32> {
        let last = self
            .suffix
            .last()
            .or_else(|| ids.last())
            .or_else(|| self.prefix.last());
        self.eos.filter(|&eos| last != Some(&eos))
    }

    /// Apply these affixes to raw token `ids` as the engine tokenizes the same text.
    pub fn apply(&self, ids: &[u32]) -> Vec<u32> {
        let eos = self.trailing_eos(ids);
        let mut out = Vec::with_capacity(
            self.prefix.len() + ids.len() + self.suffix.len() + usize::from(eos.is_some()),
        );
        out.extend_from_slice(&self.prefix);
        out.extend_from_slice(ids);
        out.extend_from_slice(&self.suffix);
        if let Some(eos) = eos {
            out.push(eos);
        }
        out
    }

    /// Apply these affixes to an owned token vector, avoiding allocation when no
    /// prefix needs to be prepended.
    pub fn apply_owned(&self, mut ids: Vec<u32>) -> Vec<u32> {
        if self.prefix.is_empty() {
            let eos = self.trailing_eos(&ids);
            let extra = self.suffix.len() + usize::from(eos.is_some());
            if extra > 0 {
                ids.reserve_exact(extra);
                ids.extend_from_slice(&self.suffix);
                if let Some(eos) = eos {
                    ids.push(eos);
                }
            }
            return ids;
        }
        self.apply(&ids)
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
    #[derive(serde::Deserialize)]
    struct NormalizerOnly {
        #[serde(default)]
        normalizer: serde_json::Value,
    }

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
    let file: NormalizerOnly = serde_json::from_str(&raw)
        .map_err(|e| format!("parse {}: {e}", tokenizer_path.display()))?;
    let class = tokenizer_config["tokenizer_class"]
        .as_str()
        .unwrap_or_default();
    if !engine_keeps_normalizer(class, &file.normalizer) {
        return Err(format!("transformers replaces the {class} normalizer"));
    }
    let plain = JsonTokenizer::from_file(tokenizer_path, path)?;
    // SGLang's `is_embedding_gemma`, whose `_tokenize_texts` ends each prompt with EOS.
    let model_config = load_model_config()?;
    let embedding_gemma = model_config.is_some_and(|model| {
        model["model_type"] == "gemma3_text" && model["use_bidirectional_attention"] == true
    });
    let eos = if embedding_gemma {
        let token = config_token_str(tokenizer_config, "eos_token")
            .ok_or("EmbeddingGemma declares no eos_token")?;
        let id = resolve_token_id(plain.as_trait(), token)?
            .ok_or_else(|| format!("eos_token {token:?} is not a single token"))?;
        Some(id)
    } else {
        None
    };

    let add_bos = tokenizer_config["add_bos_token"].as_bool().unwrap_or(true);
    let bos_str = (bos_flag_default(class).is_some() && add_bos)
        .then(|| configured_bos_str(tokenizer_config))
        .flatten();
    let bos_id = bos_str
        .map(|token| resolve_token_id(plain.as_trait(), token))
        .transpose()?
        .flatten()
        .and_then(|id| i32::try_from(id).ok());
    match special_token_policy(tokenizer_config, bos_id) {
        SpecialTokenPolicy::OverrideBos(bos) => {
            return Ok(PromptAffixes {
                prefix: bos.map(|id| id as u32).into_iter().collect(),
                suffix: Vec::new(),
                eos,
            });
        }
        SpecialTokenPolicy::PostProcessor => {
            if bos_flag_default(class).is_some() && add_bos {
                return Err(match bos_str {
                    Some(token) => format!("bos_token {token:?} is not a single token"),
                    None => "add_bos_token is set without a bos_token".into(),
                });
            }
        }
    }

    let bare = plain
        .as_trait()
        .encode("a")
        .map(dynamo_tokenizers::Encoding::into_token_ids)
        .map_err(|e| e.to_string())?;
    if bare.is_empty() {
        return Err("the tokenizer drops the probe text".into());
    }
    let with_specials = plain.with_options(TokenizerOptions {
        add_special_tokens: true,
    });
    let full = with_specials
        .as_trait()
        .encode("a")
        .map(dynamo_tokenizers::Encoding::into_token_ids)
        .map_err(|e| e.to_string())?;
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
        let null_bos = json!({"tokenizer_class": "LlamaTokenizerFast", "bos_token": null});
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
            // Explicit `bos_token: null` on a v4 BOS-flag class strips the post-processor.
            (template.clone(), null_bos, json!({}), vec![], None),
            // LlamaTokenizerFast with explicit `add_bos_token=false` leaves `tokenizer.json`'s
            // post-processor unchanged in transformers v5.
            (template.clone(), no_bos.clone(), json!({}), vec![256], None),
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
        // Omitted `bos_token` resolves the HF class default ("<s>") when present, and
        // fails closed when absent from the vocabulary.
        let mut with_default_bos = byte_level_tokenizer_json();
        with_default_bos["normalizer"] = Value::Null;
        with_default_bos["post_processor"] = Value::Null;
        with_default_bos["model"]["vocab"]["<s>"] = json!(257);
        with_default_bos["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id": 257, "special": true, "content": "<s>",
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}));
        let dir = TestDir::new("affixes-default-bos");
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, with_default_bos.to_string()).unwrap();
        let omitted_bos = json!({"tokenizer_class": "LlamaTokenizerFast"});
        assert_eq!(
            prompt_affixes(&path, &omitted_bos, || Ok(Some(json!({})))).unwrap(),
            PromptAffixes {
                prefix: vec![257],
                suffix: vec![],
                eos: None,
            }
        );
        assert!(
            affixes(Value::Null, Value::Null, omitted_bos, json!({}))
                .unwrap_err()
                .contains("bos_token \"<s>\" is not a single token")
        );
        let empty_bos = json!({"tokenizer_class": "LlamaTokenizerFast", "bos_token": ""});
        assert!(
            affixes(Value::Null, Value::Null, empty_bos, json!({}))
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
            (
                "GemmaTokenizer",
                json!({"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}", "extra": 1}),
                false,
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
        // `apply_owned` preserves the existing buffer when nothing needs to be inserted.
        let already_terminated = vec![7, 1];
        let ptr = already_terminated.as_ptr();
        let out = affixes.apply_owned(already_terminated);
        assert_eq!(out, vec![7, 1]);
        assert_eq!(out.as_ptr(), ptr);
        assert_eq!(affixes.apply_owned(vec![7]), vec![7, 1]);
        let with_prefix = PromptAffixes {
            prefix: vec![2],
            suffix: vec![3],
            eos: Some(1),
        };
        assert_eq!(with_prefix.apply(&[7]), vec![2, 7, 3, 1]);
        assert_eq!(with_prefix.apply_owned(vec![7]), vec![2, 7, 3, 1]);
    }
}
