//! Tokenizer loading, encoding, and decoding over Dynamo tokenizers.

mod affixes;
mod fast;

use std::{path::Path, sync::Arc};

use dynamo_tokenizers::{DecodeResult, TekkenTokenizer, Tokenizer, TokenizerOptions};

use crate::ProcessorError as Error;
use crate::model_files::resolve_tokenizer_file;

pub use affixes::{PromptAffixes, prompt_affixes};
#[cfg(feature = "render")]
pub(crate) use fast::bpe_covers_input;
pub use fast::{EncodeBackend, load_encoder};

use affixes::SpecialTokenPolicy;

/// Pluggable text→token-ids backend. `Send + Sync` so one instance is shared
/// (read-only) across all pinned workers.
pub trait TextTokenizer: Send + Sync {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i32>, Error>;

    /// Python's `tokenizer.bos_token_id`.
    fn bos_token_id(&self) -> Option<i32> {
        None
    }

    /// Python's chat encode: the template without specials, then the continuation
    /// minus one leading BOS (`_append_assistant_prefix_to_prompt_ids`).
    fn encode_chat(
        &self,
        prompt: &[dynamo_tokenizers::EncodeSegment<'_>],
        continuation: &str,
    ) -> Result<Vec<i32>, Error> {
        self.encode_chat_with_special_tokens(prompt, continuation, false)
    }

    /// Like [`Self::encode_chat`], selecting whether the main prompt encodes with
    /// tokenizer special tokens (`true` for legacy conversation templates).
    fn encode_chat_with_special_tokens(
        &self,
        prompt: &[dynamo_tokenizers::EncodeSegment<'_>],
        continuation: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<i32>, Error> {
        let mut ids = self.encode_segments(prompt, add_special_tokens)?;
        append_continuation(self, &mut ids, continuation)?;
        Ok(ids)
    }

    /// Encode pre-split segments into one token sequence; when `add_special_tokens`
    /// is true, special tokens apply once to the whole sequence, not per segment.
    fn encode_segments(
        &self,
        segments: &[dynamo_tokenizers::EncodeSegment<'_>],
        add_special_tokens: bool,
    ) -> Result<Vec<i32>, Error> {
        let text = segments
            .iter()
            .map(|segment| segment.text)
            .collect::<String>();
        self.encode(&text, add_special_tokens)
    }
}

fn append_without_leading_bos(
    tokenizer: &(impl TextTokenizer + ?Sized),
    ids: &mut Vec<i32>,
    suffix: &[i32],
) {
    ids.extend_from_slice(
        tokenizer
            .bos_token_id()
            .and_then(|bos| suffix.strip_prefix(&[bos]))
            .unwrap_or(suffix),
    );
}

fn append_continuation(
    tokenizer: &(impl TextTokenizer + ?Sized),
    ids: &mut Vec<i32>,
    continuation: &str,
) -> Result<(), Error> {
    if !continuation.is_empty() {
        let suffix = tokenizer.encode(continuation, true)?;
        append_without_leading_bos(tokenizer, ids, &suffix);
    }
    Ok(())
}

#[cfg(feature = "render")]
impl crate::PreparedChat {
    pub fn encode(&self, tokenizer: &dyn TextTokenizer) -> Result<Vec<i32>, Error> {
        if let Some(ids) = &self.ids {
            return Ok(ids.iter().map(|&id| id as i32).collect());
        }
        let segments = self.prompt.encode_segments().unwrap_or_else(|| {
            vec![dynamo_tokenizers::EncodeSegment::new(
                self.prompt.as_str(),
                true,
            )]
        });
        if self.chunking == crate::render::PromptChunking::KimiK3 {
            let mut ids =
                tokenizer.encode_segments(&crate::render::kimi_k3_chunks(&segments), false)?;
            if !self.continuation.is_empty() {
                let prefix = [dynamo_tokenizers::EncodeSegment::control(
                    &self.continuation,
                )];
                let suffix =
                    tokenizer.encode_segments(&crate::render::kimi_k3_chunks(&prefix), true)?;
                append_without_leading_bos(tokenizer, &mut ids, &suffix);
            }
            return Ok(ids);
        }
        tokenizer.encode_chat_with_special_tokens(
            &segments,
            &self.continuation,
            self.add_special_tokens,
        )
    }
}

/// `--tokenizer-backend`: the library that encodes text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TokenizerBackend {
    #[default]
    HuggingFace,
    /// The `fastokens` crate; decoding stays on Hugging Face's `tokenizers`.
    Fastokens,
}

impl std::str::FromStr for TokenizerBackend {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        match name {
            "huggingface" => Ok(Self::HuggingFace),
            "fastokens" => Ok(Self::Fastokens),
            _ => Err(format!("unknown tokenizer backend '{name}'")),
        }
    }
}

/// The default Dynamo handles also provide decoding and fallback for fastokens.
pub struct DynamoTokenizer {
    without_specials: Tokenizer,
    with_specials: Tokenizer,
    fast: Option<Box<fastokens::Tokenizer>>,
    bos: Option<i32>,
    special_tokens: SpecialTokenPolicy,
}

/// Load the default tokenizer from a file, model directory, or HF Hub repo id
/// (resolved from the local cache).
pub fn load_tokenizer(
    tokenizer_path: Option<&str>,
    revision: Option<&str>,
    add_special_tokens: bool,
) -> Result<Tokenizer, String> {
    let path =
        tokenizer_path.ok_or_else(|| "no tokenizer configured: set tokenizer_path".to_string())?;
    load_resolved_tokenizer(&tokenizer_file(path, revision)?, add_special_tokens)
}

/// Decode token ids to a complete UTF-8 string for non-streaming callers.
///
/// Both `DecodeResult::Complete(s)` and `DecodeResult::Partial(s)` (trailing
/// U+FFFD from an incomplete multibyte sequence) return `s` verbatim.
/// Streaming callers must consume `DecodeResult` directly instead.
pub fn decode_complete(
    tokenizer: &Tokenizer,
    ids: &[u32],
    skip_special_tokens: bool,
) -> Result<String, Error> {
    let res = tokenizer
        .decode(ids, skip_special_tokens)
        .map_err(|e| Error::Tokenize(e.to_string()))?;
    Ok(match res {
        DecodeResult::Complete(s) => s,
        DecodeResult::Partial(s) => {
            tracing::debug!(
                n_tokens = ids.len(),
                trailing_bytes = s.len(),
                "decode_complete: tokenizer returned Partial for non-streaming call"
            );
            s
        }
    })
}

fn tokenizer_file(path: &str, revision: Option<&str>) -> Result<String, String> {
    resolve_tokenizer_file(path, revision).ok_or_else(|| {
        format!(
            "no supported tokenizer file found for '{path}' (expected tokenizer.json, tiktoken.model, or *.tiktoken)"
        )
    })
}

fn load_resolved_tokenizer(file: &str, add_special_tokens: bool) -> Result<Tokenizer, String> {
    let tokenizer =
        Tokenizer::from_file_with_options(file, TokenizerOptions { add_special_tokens })
            .map_err(|e| format!("tokenizer load failed ({file}): {e}"))?;
    tracing::info!(%file, "loaded tokenizer");
    Ok(tokenizer)
}

impl DynamoTokenizer {
    /// Over loaded handles, with no configured BOS for
    /// [`TextTokenizer::encode_chat`] to drop; [`Self::load`] reads it.
    pub fn new(
        without_specials: dynamo_tokenizers::Tokenizer,
        with_specials: dynamo_tokenizers::Tokenizer,
    ) -> Self {
        Self {
            without_specials,
            with_specials,
            fast: None,
            bos: None,
            special_tokens: SpecialTokenPolicy::PostProcessor,
        }
    }

    /// Load the tokenizer at `path` (see [`load_tokenizer`]) in both
    /// special-token modes, with the BOS its `tokenizer_config.json` names.
    pub fn load(path: &str, revision: Option<&str>) -> Result<Self, String> {
        Self::load_with_backend(path, revision, TokenizerBackend::HuggingFace)
    }

    /// Load the chosen encoder and keep the checkpoint's default tokenizer for
    /// decoding and for inputs the fast backend cannot encode.
    pub fn load_with_backend(
        path: &str,
        revision: Option<&str>,
        backend: TokenizerBackend,
    ) -> Result<Self, String> {
        let file = tokenizer_file(path, revision)?;
        let file_path = Path::new(&file);
        let config = crate::resolve_model_file(path, revision, "tokenizer_config.json")
            .and_then(|file| std::fs::read_to_string(file).ok())
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
        if backend == TokenizerBackend::Fastokens
            && file.ends_with(".json")
            && !TekkenTokenizer::is_tekken_file(file_path)
        {
            return Self::load_fastokens(file_path, config.as_ref());
        }
        if backend == TokenizerBackend::Fastokens {
            tracing::warn!(%file, "using the checkpoint's native tokenizer backend with --tokenizer-backend fastokens");
        }
        let without_specials = load_resolved_tokenizer(&file, false)?;
        let (bos, special_tokens) =
            affixes::resolve_bos_and_policy(without_specials.as_ref(), config.as_ref());
        // Ergo reports `num_special_tokens_added() == 0` when loaded without specials,
        // so it still needs a distinct `add_special_tokens = true` handle under PostProcessor.
        let is_ergo = file_path
            .file_name()
            .is_some_and(|name| name == "tokenizer.model")
            && dynamo_tokenizers::ErgoTokenizer::declared_in(
                file_path.parent().unwrap_or_else(|| Path::new(".")),
            )
            .unwrap_or(false);
        let need_with_specials = matches!(special_tokens, SpecialTokenPolicy::PostProcessor)
            && (is_ergo || without_specials.num_special_tokens_added().unwrap_or(1) != 0);
        let with_specials = if need_with_specials {
            load_resolved_tokenizer(&file, true)?
        } else {
            without_specials.clone()
        };
        Ok(Self {
            without_specials,
            with_specials,
            fast: None,
            bos,
            special_tokens,
        })
    }

    fn load_fastokens(file: &Path, config: Option<&serde_json::Value>) -> Result<Self, String> {
        let loaded = fast::load_hf_and_fastokens(
            file,
            Some(|plain_hf: &dynamo_tokenizers::HuggingFaceTokenizer| {
                let (_, policy) = affixes::resolve_bos_and_policy(plain_hf, config);
                matches!(policy, SpecialTokenPolicy::PostProcessor)
            }),
            false,
        )?;
        let without_specials: Tokenizer = Arc::new(loaded.plain_hf).into();
        let with_specials = loaded
            .with_specials
            .map_or_else(|| without_specials.clone(), |hf| Arc::new(hf).into());
        let (bos, special_tokens) =
            affixes::resolve_bos_and_policy(without_specials.as_ref(), config);
        Ok(Self {
            without_specials,
            with_specials,
            fast: loaded.fast.map(Box::new),
            bos,
            special_tokens,
        })
    }

    /// Resolve `(hf_handle, use_fast_post_processor, prepend_bos)` for an encode call.
    fn encode_mode(&self, add_special_tokens: bool) -> (&Tokenizer, bool, Option<i32>) {
        if !add_special_tokens {
            return (&self.without_specials, false, None);
        }
        match self.special_tokens {
            SpecialTokenPolicy::PostProcessor => (&self.with_specials, true, None),
            SpecialTokenPolicy::OverrideBos(bos) => (&self.without_specials, false, bos),
        }
    }

    /// The handle that adds the tokenizer's specials, which decoding shares.
    pub fn tokenizer(&self) -> &dynamo_tokenizers::Tokenizer {
        &self.with_specials
    }
}

/// Vocab ids are non-negative and fit in i32.
fn u32_to_i32_with_bos(bos: Option<i32>, ids: Vec<u32>) -> Vec<i32> {
    match bos {
        // Reuses the Vec<u32> buffer in place via std's InPlaceIterable specialization.
        None => ids.into_iter().map(|id| id as i32).collect(),
        Some(bos) => {
            let mut out = Vec::with_capacity(ids.len() + 1);
            out.push(bos);
            out.extend(ids.into_iter().map(|id| id as i32));
            out
        }
    }
}

impl TextTokenizer for DynamoTokenizer {
    fn bos_token_id(&self) -> Option<i32> {
        self.bos
    }

    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i32>, Error> {
        let (handle, use_post_processor, bos) = self.encode_mode(add_special_tokens);
        if let Some(fast) = &self.fast
            && let Ok(ids) = fast.encode_with_special_tokens(text, use_post_processor)
        {
            return Ok(u32_to_i32_with_bos(bos, ids));
        }
        // An input rejected by the fast encoder may still work on Hugging Face.
        let encoding = handle
            .encode(text)
            .map_err(|e| Error::Tokenize(e.to_string()))?;
        Ok(u32_to_i32_with_bos(bos, encoding.into_token_ids()))
    }

    fn encode_segments(
        &self,
        segments: &[dynamo_tokenizers::EncodeSegment<'_>],
        add_special_tokens: bool,
    ) -> Result<Vec<i32>, Error> {
        if let [segment] = segments
            && segment.allow_special
        {
            return self.encode(segment.text, add_special_tokens);
        }
        // Segments that all allow special tokens encode one by one, which keeps their
        // boundaries on backends without segmented encoding, such as Hugging Face's.
        if segments.iter().all(|segment| segment.allow_special) {
            let mut ids = Vec::new();
            for (index, segment) in segments.iter().enumerate() {
                let segment_ids = self.encode(segment.text, add_special_tokens && index == 0)?;
                if ids.is_empty() {
                    ids = segment_ids;
                } else {
                    ids.extend(segment_ids);
                }
            }
            return Ok(ids);
        }
        // The checkpoint tokenizer enforces Dynamo's control-token checks for
        // ordinary segments, including IDs produced by base-vocabulary merges.
        let (handle, _, bos) = self.encode_mode(add_special_tokens);
        let encoding = handle
            .encode_segments(segments)
            .map_err(|error| Error::Tokenize(error.to_string()))?;
        Ok(u32_to_i32_with_bos(bos, encoding.into_token_ids()))
    }
}

#[cfg(test)]
pub(super) mod test_support {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEST_DIR: AtomicU64 = AtomicU64::new(0);

    pub(super) struct TestDir(PathBuf);

    impl TestDir {
        pub(super) fn new(label: &str) -> Self {
            let seq = NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sglang-processor-tok-{label}-{}-{seq}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        pub(super) fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).ok();
        }
    }

    /// No-merge GPT-2 byte-level BPE where byte `b` maps to token id `b`, plus
    /// `<|endoftext|>` at id 256.
    pub(super) fn byte_level_tokenizer_json() -> serde_json::Value {
        let mut vocab = serde_json::Map::new();
        let mut next_extra = 256u32;
        for byte in 0u8..=255 {
            let ch = if matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                char::from(byte)
            } else {
                let ch = char::from_u32(next_extra).unwrap();
                next_extra += 1;
                ch
            };
            vocab.insert(ch.to_string(), usize::from(byte).into());
        }
        vocab.insert("<|endoftext|>".into(), 256.into());
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{"id": 256, "special": true, "content": "<|endoftext|>",
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": true}],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true},
            "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false},
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": "", "end_of_word_suffix": "",
                "fuse_unk": false, "vocab": vocab, "merges": []},
        })
    }
}

#[cfg(test)]
mod tests {
    use dynamo_tokenizers::EncodeSegment;

    use super::test_support::{TestDir, byte_level_tokenizer_json};
    use super::*;

    /// A WordLevel tokenizer over `<s>`=0, `Hi`=2, `It`=3, whose post-processor adds
    /// `<s>` only when `adds_bos`, loaded next to `config` as `tokenizer_config.json`.
    fn load_fixture(name: &str, adds_bos: bool, config: &str) -> DynamoTokenizer {
        let dir = std::env::temp_dir().join(format!("processor-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bos = serde_json::json!({"SpecialToken": {"id": "<s>", "type_id": 0}});
        let sequence = serde_json::json!({"Sequence": {"id": "A", "type_id": 0}});
        let single = if adds_bos {
            vec![bos, sequence.clone()]
        } else {
            vec![sequence.clone()]
        };
        let tokenizer = serde_json::json!({
            "added_tokens": [{"id": 0, "content": "<s>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}],
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {"type": "TemplateProcessing", "single": single,
                "pair": [sequence, {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}}},
            "model": {"type": "WordLevel", "unk_token": "[UNK]",
                "vocab": {"<s>": 0, "[UNK]": 1, "Hi": 2, "It": 3}},
        });
        let file = dir.join("tokenizer.json");
        std::fs::write(&file, tokenizer.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), config).unwrap();
        let tokenizer = DynamoTokenizer::load(file.to_str().unwrap(), None).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        tokenizer
    }

    /// With a configured, auto-added `<s>`, the template encodes without it and the
    /// continuation loses one leading BOS, as on Python.
    #[test]
    fn chat_encode_drops_one_configured_bos() {
        let tokenizer = load_fixture("chat", true, r#"{"bos_token": "<s>"}"#);
        assert_eq!(tokenizer.bos_token_id(), Some(0));

        let prompt = [EncodeSegment::new("Hi", true)];
        assert_eq!(tokenizer.encode_chat(&prompt, "It").unwrap(), vec![2, 3]);
        // Only one BOS is dropped, as Python's: the auto-added one here.
        assert_eq!(
            tokenizer.encode_chat(&prompt, "<s><s>It").unwrap(),
            vec![2, 0, 0, 3]
        );
    }

    /// A BPE `tokenizer.json` whose post-processor adds `<s>` when `bos` is set.
    fn write_bpe_tokenizer_in(dir: &Path, bos: bool, unk: Option<&str>) {
        let words = ["a", "b", "c", "\u{2581}", "ab", "\u{2581}ab", "bc", "<s>"];
        let vocab: serde_json::Map<String, serde_json::Value> = words
            .iter()
            .enumerate()
            .map(|(id, word)| (word.to_string(), id.into()))
            .collect();
        let post_processor = if bos {
            serde_json::json!({"type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}],
                "pair": [{"Sequence": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {"<s>": {"id": "<s>", "ids": [7], "tokens": ["<s>"]}}})
        } else {
            serde_json::Value::Null
        };
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{"id": 7, "content": "<s>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
                "behavior": "MergedWithPrevious", "invert": false},
            "post_processor": post_processor,
            "decoder": null,
            "model": {"type": "BPE", "dropout": null, "unk_token": unk,
                "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                "vocab": vocab,
                "merges": [["a", "b"], ["\u{2581}", "ab"], ["b", "c"]]},
        });
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    }

    fn write_bpe_tokenizer(name: &str, bos: bool, unk: Option<&str>) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("processor-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write_bpe_tokenizer_in(&dir, bos, unk);
        dir
    }

    /// Exercise the fast encoder with and without a BOS post-processor.
    #[test]
    fn fastokens_ids_match_huggingface_in_both_special_token_modes() {
        for bos in [false, true] {
            let dir = write_bpe_tokenizer(if bos { "fast-bos" } else { "fast" }, bos, Some("c"));
            let path = dir.to_str().unwrap();
            let reference = DynamoTokenizer::load(path, None).unwrap();
            let fast = DynamoTokenizer::load_with_backend(path, None, TokenizerBackend::Fastokens)
                .unwrap();
            std::fs::remove_dir_all(&dir).ok();
            assert!(fast.fast.is_some(), "fixture must use the fast encoder");
            for text in ["ab abc", "<s>ab  ab<s> bc a"] {
                for add_special_tokens in [false, true] {
                    assert_eq!(
                        fast.encode(text, add_special_tokens).unwrap(),
                        reference.encode(text, add_special_tokens).unwrap(),
                        "bos={bos} text={text:?} add_special_tokens={add_special_tokens}"
                    );
                }
            }
            assert_eq!(fast.encode("ab abc", false).unwrap(), vec![4, 5, 2]);
            assert_eq!(
                fast.encode("ab", true).unwrap(),
                if bos { vec![7, 4] } else { vec![4] }
            );
            let segments = [
                EncodeSegment::new("<s>ab", true),
                EncodeSegment::new(" bc", true),
            ];
            assert_eq!(
                fast.encode_segments(&segments, true).unwrap(),
                reference.encode_segments(&segments, true).unwrap()
            );
        }
    }

    #[test]
    fn fastokens_matches_huggingface_added_token_matching() {
        let dir = write_bpe_tokenizer("fast-matching", true, Some("c"));
        let file = dir.join("tokenizer.json");
        let mut spec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        spec["normalizer"] = serde_json::json!({
            "type": "Replace", "pattern": {"String": "z"}, "content": "m"
        });
        let added = spec["added_tokens"].as_array_mut().unwrap();
        added.extend([
            serde_json::json!({"id": 12, "content": "<x>", "single_word": true, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}),
            serde_json::json!({"id": 13, "content": "<z>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": true, "special": true}),
        ]);
        spec["model"]["vocab"].as_object_mut().unwrap().extend([
            ("<".into(), 8.into()),
            ("x".into(), 9.into()),
            (">".into(), 10.into()),
            ("m".into(), 11.into()),
        ]);
        std::fs::write(&file, spec.to_string()).unwrap();

        for text in ["a<x>b", "<x>", "a<z>b", "a<m>b"] {
            assert_fastokens_parity(&dir, text);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fastokens_uses_the_huggingface_added_token_set() {
        let dir = write_bpe_tokenizer("fast-config", true, Some("c"));
        let config = dir.join("tokenizer_config.json");
        // A non-special config-only token is ignored by the default Rust loader.
        std::fs::write(
            &config,
            r#"{"added_tokens_decoder": {
            "8": {"content": "abc", "special": false, "normalized": false}
        }}"#,
        )
        .unwrap();
        assert_fastokens_parity(&dir, "abc");

        // The same entry is loaded when marked special, using the effective HF ID.
        std::fs::write(
            &config,
            r#"{"added_tokens_decoder": {
            "7": {"content": "abc", "special": true, "normalized": false}
        }}"#,
        )
        .unwrap();
        assert_fastokens_parity(&dir, "abc");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fastokens_matches_huggingface_on_out_of_vocab_input() {
        let dir = write_bpe_tokenizer("fast-oov", true, None);
        // HF drops the unknown character and merges the remaining symbols.
        // Without byte coverage or an UNK id, fastokens can differ here.
        let tokenizer = DynamoTokenizer::load_with_backend(
            dir.to_str().unwrap(),
            None,
            TokenizerBackend::Fastokens,
        )
        .unwrap();
        assert!(tokenizer.fast.is_none());
        assert_eq!(tokenizer.encode("aqb", false).unwrap(), [4]);
        assert_eq!(tokenizer.encode("aqb", true).unwrap(), [7, 4]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fastokens_handles_byte_level_bpe_with_empty_affixes() {
        let dir = write_bpe_tokenizer("fast-byte-level-empty-affix", false, None);
        let mut spec = byte_level_tokenizer_json();
        spec["pre_tokenizer"]["use_regex"] = true.into();
        spec["post_processor"] = serde_json::Value::Null;
        spec["added_tokens"] = serde_json::json!([]);
        std::fs::write(dir.join("tokenizer.json"), spec.to_string()).unwrap();

        assert_fastokens_parity(&dir, "ab q \u{1F680}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fastokens_handles_complete_byte_fallback_without_an_unk_id() {
        let dir = write_bpe_tokenizer("fast-byte-coverage", false, None);
        let file = dir.join("tokenizer.json");
        let mut spec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        spec["model"]["byte_fallback"] = true.into();
        let vocab = spec["model"]["vocab"].as_object_mut().unwrap();
        let first_byte_id = vocab.len();
        for byte in 0..=255 {
            vocab.insert(format!("<0x{byte:02X}>"), (first_byte_id + byte).into());
        }
        std::fs::write(file, spec.to_string()).unwrap();

        assert_fastokens_parity(&dir, "ab q 🚀");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fastokens_preserves_the_checkpoint_tokenizers_segment_validation() {
        let dir = write_bpe_tokenizer("fast-segments", false, Some("c"));
        let file = dir.join("tokenizer.json");
        let mut spec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        spec["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": 4, "content": "ab", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": false
            }));
        std::fs::write(file, spec.to_string()).unwrap();

        let tokenizer = DynamoTokenizer::load_with_backend(
            dir.to_str().unwrap(),
            None,
            TokenizerBackend::Fastokens,
        )
        .unwrap();
        assert!(tokenizer.fast.is_some());
        let segments = [EncodeSegment::control("<s>"), EncodeSegment::ordinary("ab")];
        let error = tokenizer.encode_segments(&segments, false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("ordinary segment encoded to control-token id 4")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn assert_fastokens_parity(dir: &std::path::Path, text: &str) {
        let path = dir.to_str().unwrap();
        let reference = DynamoTokenizer::load(path, None).unwrap();
        let fast =
            DynamoTokenizer::load_with_backend(path, None, TokenizerBackend::Fastokens).unwrap();
        let encoder = fast
            .fast
            .as_ref()
            .expect("fixture must use the fast encoder");
        for add_special_tokens in [false, true] {
            let expected = reference.encode(text, add_special_tokens).unwrap();
            let ids = encoder
                .encode_with_special_tokens(text, add_special_tokens)
                .unwrap();
            assert!(
                ids.into_iter().map(|id| id as i32).eq(expected),
                "text={text:?} add_special_tokens={add_special_tokens}"
            );
        }
    }

    #[test]
    fn fastokens_keeps_the_native_tiktoken_backend() {
        let dir = write_bpe_tokenizer("fast-tiktoken", false, None);
        std::fs::write(dir.join("tiktoken.model"), "YQ== 0\nYg== 1\n").unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type": "kimi_k2"}"#).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"tokenizer_class": "TikTokenTokenizer"}"#,
        )
        .unwrap();

        let tokenizer = DynamoTokenizer::load_with_backend(
            dir.to_str().unwrap(),
            None,
            TokenizerBackend::Fastokens,
        )
        .unwrap();
        assert!(tokenizer.fast.is_none());
        assert_eq!(tokenizer.encode("ab", true).unwrap(), [0, 1]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fastokens_preserves_restored_bos_with_or_without_a_post_processor() {
        for adds_bos in [false, true] {
            let dir = write_bpe_tokenizer("fast-restored-bos", adds_bos, Some("c"));
            std::fs::write(
                dir.join("tokenizer_config.json"),
                r#"{"bos_token":"<s>","tokenizer_class":"GemmaTokenizer"}"#,
            )
            .unwrap();
            let tokenizer = DynamoTokenizer::load_with_backend(
                dir.to_str().unwrap(),
                None,
                TokenizerBackend::Fastokens,
            )
            .unwrap();
            std::fs::remove_dir_all(dir).unwrap();
            assert!(tokenizer.fast.is_some(), "fixture must use fastokens");
            assert_eq!(tokenizer.encode("ab", false).unwrap(), [4]);
            assert_eq!(tokenizer.encode("ab", true).unwrap(), [7, 4]);
            assert_eq!(tokenizer.encode("<s>ab", true).unwrap(), [7, 7, 4]);
            assert_eq!(
                tokenizer
                    .encode_segments(&[EncodeSegment::ordinary("ab")], true)
                    .unwrap(),
                [7, 4],
            );
        }
    }

    /// Gemma's `tokenizer.json` adds no BOS, but Python restores `add_bos_token` for
    /// its class, so an encode with specials starts with exactly one BOS, as on
    /// Python. An unlisted class or a non-CodeLlama class with explicit `false`
    /// keeps `tokenizer.json`'s post-processor.
    #[test]
    fn restored_add_bos_token_prepends_one_bos() {
        let gemma = r#"{"bos_token": "<s>", "tokenizer_class": "GemmaTokenizer"}"#;
        let tokenizer = load_fixture("gemma", false, gemma);
        assert_eq!(tokenizer.encode("Hi It", true).unwrap(), vec![0, 2, 3]);
        assert_eq!(tokenizer.encode("Hi It", false).unwrap(), vec![2, 3]);
        // BOS once, before the first segment only.
        let segments = [
            EncodeSegment::new("Hi", true),
            EncodeSegment::new("It", true),
        ];
        assert_eq!(
            tokenizer.encode_segments(&segments, true).unwrap(),
            vec![0, 2, 3]
        );
        let prompt = [EncodeSegment::new("Hi", true)];
        assert_eq!(tokenizer.encode_chat(&prompt, "It").unwrap(), vec![2, 3]);
        // Python replaces the post-processor, so one that already adds BOS gives one.
        let tokenizer = load_fixture("gemma-bos", true, gemma);
        assert_eq!(tokenizer.encode("Hi", true).unwrap(), vec![0, 2]);
        assert_eq!(tokenizer.encode("<s>Hi", true).unwrap(), vec![0, 0, 2]);

        for (name, config) in [
            (
                "explicit-false",
                r#"{"bos_token": "<s>", "tokenizer_class": "GemmaTokenizer", "add_bos_token": false}"#,
            ),
            (
                "unlisted",
                r#"{"bos_token": "<s>", "tokenizer_class": "PreTrainedTokenizerFast"}"#,
            ),
        ] {
            let tokenizer = load_fixture(name, false, config);
            assert_eq!(
                tokenizer.encode("Hi It", true).unwrap(),
                vec![2, 3],
                "{name}"
            );
        }
    }

    fn write_bpe_bos_eos_tokenizer(name: &str) -> TestDir {
        let dir = TestDir::new(name);
        write_bpe_tokenizer_in(dir.path(), true, Some("c"));
        let file = dir.path().join("tokenizer.json");
        let mut spec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        spec["added_tokens"].as_array_mut().unwrap().extend([
            serde_json::json!({
                "id": 8, "content": "</s>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }),
            serde_json::json!({
                "id": 9, "content": "<bos>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }),
        ]);
        spec["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .extend([("</s>".into(), 8.into()), ("<bos>".into(), 9.into())]);
        spec["post_processor"] = serde_json::json!({
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [7], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [8], "tokens": ["</s>"]},
            },
        });
        std::fs::write(&file, spec.to_string()).unwrap();
        dir
    }

    /// Matches Python `_fix_v5_add_bos_eos_token` across `HuggingFace` and `Fastokens`:
    /// `CodeLlamaTokenizer*` with `add_bos_token: false` and BOS-flag classes with
    /// explicit `bos_token: null` suppress `tokenizer.json`'s BOS/EOS; omitted
    /// `bos_token` resolves the HF class default when present (else preserves the
    /// post-processor); other `add_bos_token: false` and unlisted classes preserve
    /// `tokenizer.json`'s post-processor.
    #[test]
    fn explicit_add_bos_false_suppresses_post_processor_specials() {
        let dir = write_bpe_bos_eos_tokenizer("explicit-add-bos-false");
        let path = dir.path().to_str().unwrap();
        let cfg_path = dir.path().join("tokenizer_config.json");
        let prompt = [EncodeSegment::new("ab", true)];
        let pair = [prompt[0], EncodeSegment::new("bc", true)];
        std::fs::write(
            &cfg_path,
            r#"{"bos_token":"<s>","tokenizer_class":"CodeLlamaTokenizerFast","add_bos_token":false}"#,
        )
        .unwrap();
        for backend in [TokenizerBackend::HuggingFace, TokenizerBackend::Fastokens] {
            let tok = DynamoTokenizer::load_with_backend(path, None, backend).unwrap();
            assert_eq!(tok.fast.is_some(), backend == TokenizerBackend::Fastokens);
            assert!(
                Arc::ptr_eq(&tok.without_specials, &tok.with_specials),
                "OverrideBos must reuse without_specials instead of loading a second handle"
            );
            assert_eq!(tok.bos_token_id(), Some(7));
            assert_eq!(tok.encode("ab", true).unwrap(), [4]);
            assert_eq!(tok.encode("ab", false).unwrap(), [4]);
            assert_eq!(
                tok.encode_segments(&[EncodeSegment::ordinary("ab")], true)
                    .unwrap(),
                [4]
            );
            assert_eq!(tok.encode_segments(&pair, true).unwrap(), [4, 6]);
            assert_eq!(
                tok.encode_chat_with_special_tokens(&prompt, "<s>bc", true)
                    .unwrap(),
                [4, 6]
            );
        }
        let cases: &[(&str, Option<i32>, &[i32])] = &[
            (
                r#"{"bos_token":"<s>","tokenizer_class":"LlamaTokenizerFast","add_bos_token":false}"#,
                Some(7),
                &[7, 4, 8],
            ),
            (
                r#"{"bos_token":"<s>","tokenizer_class":"GemmaTokenizer","add_bos_token":false,"add_eos_token":true}"#,
                Some(7),
                &[7, 4, 8],
            ),
            (
                r#"{"bos_token":null,"tokenizer_class":"LlamaTokenizerFast"}"#,
                None,
                &[4],
            ),
            (
                r#"{"tokenizer_class":"LlamaTokenizerFast"}"#,
                Some(7),
                &[7, 4],
            ),
            (r#"{"tokenizer_class":"GemmaTokenizer"}"#, Some(9), &[9, 4]),
            (
                r#"{"tokenizer_class":"CohereTokenizerFast"}"#,
                None,
                &[7, 4, 8],
            ),
            (
                r#"{"bos_token":"<s>","tokenizer_class":"PreTrainedTokenizerFast","add_bos_token":false}"#,
                Some(7),
                &[7, 4, 8],
            ),
        ];
        for &(config, expected_bos, expected) in cases {
            std::fs::write(&cfg_path, config).unwrap();
            for backend in [TokenizerBackend::HuggingFace, TokenizerBackend::Fastokens] {
                let tok = DynamoTokenizer::load_with_backend(path, None, backend).unwrap();
                assert_eq!(tok.fast.is_some(), backend == TokenizerBackend::Fastokens);
                let expects_override =
                    matches!(tok.special_tokens, SpecialTokenPolicy::OverrideBos(_));
                assert_eq!(
                    Arc::ptr_eq(&tok.without_specials, &tok.with_specials),
                    expects_override,
                    "{backend:?} {config}"
                );
                assert_eq!(tok.bos_token_id(), expected_bos, "{backend:?} {config}");
                assert_eq!(
                    tok.encode("ab", true).unwrap(),
                    expected,
                    "{backend:?} {config}"
                );
            }
        }
    }

    /// `load_encoder` enforces BPE coverage fallback, merges sibling config
    /// special tokens, and rejects ordinary segments that merge into added IDs.
    #[test]
    fn load_encoder_guards_fastokens_oov_and_config_specials() {
        let oov = TestDir::new("encoder-oov");
        write_bpe_tokenizer_in(oov.path(), false, None);
        let oov_file = oov.path().join("tokenizer.json");
        let (enc, backend) =
            load_encoder(oov_file.to_str().unwrap(), TokenizerBackend::Fastokens).unwrap();
        assert_eq!(backend, EncodeBackend::FastFallbackHf);
        assert_eq!(enc.encode("aqb").unwrap().token_ids(), [4]);

        let cfg = TestDir::new("encoder-cfg");
        write_bpe_tokenizer_in(cfg.path(), false, Some("c"));
        let cfg_file = cfg.path().join("tokenizer.json");
        let mut spec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_file).unwrap()).unwrap();
        spec["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": 4, "content": "ab", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": false
            }));
        std::fs::write(&cfg_file, spec.to_string()).unwrap();
        std::fs::write(
            cfg.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{"99":{"content":"abc","special":true,"normalized":false}}}"#,
        )
        .unwrap();
        let (hf, hf_backend) =
            load_encoder(cfg_file.to_str().unwrap(), TokenizerBackend::HuggingFace).unwrap();
        let (fast, fast_backend) =
            load_encoder(cfg_file.to_str().unwrap(), TokenizerBackend::Fastokens).unwrap();
        assert_eq!(hf_backend, EncodeBackend::Hf);
        assert_eq!(fast_backend, EncodeBackend::Fast);
        assert_eq!(hf.encode("abc").unwrap().token_ids(), [8]);
        assert_eq!(fast.encode("abc").unwrap().token_ids(), [8]);
        assert_eq!(fast.num_special_tokens_added().unwrap(), 0);
        let err = fast
            .encode_segments(&[EncodeSegment::ordinary("ab")])
            .unwrap_err();
        assert!(err.to_string().contains("control-token id 4"), "{err}");
    }

    /// Legacy chat encoding (`add_special_tokens = true`) through
    /// `encode_chat_with_special_tokens` prepends the restored BOS exactly once on
    /// the prompt and still strips the leading BOS from any continuation suffix.
    #[test]
    fn encode_chat_with_special_tokens_prepends_restored_bos() {
        let gemma = r#"{"bos_token": "<s>", "tokenizer_class": "GemmaTokenizer"}"#;
        let prompt = [EncodeSegment::new("Hi", true)];
        let segments = [
            EncodeSegment::new("Hi", true),
            EncodeSegment::new("It", true),
        ];

        for (name, adds_bos) in [("gemma-chat-no-pp", false), ("gemma-chat-with-pp", true)] {
            let tokenizer = load_fixture(name, adds_bos, gemma);
            assert_eq!(
                tokenizer
                    .encode_chat_with_special_tokens(&prompt, "", true)
                    .unwrap(),
                vec![0, 2],
                "{name} prompt with specials"
            );
            assert_eq!(
                tokenizer
                    .encode_chat_with_special_tokens(&prompt, "", false)
                    .unwrap(),
                vec![2],
                "{name} prompt without specials"
            );
            assert_eq!(
                tokenizer
                    .encode_chat_with_special_tokens(&prompt, "It", true)
                    .unwrap(),
                vec![0, 2, 3],
                "{name} prompt + continuation with specials"
            );
            assert_eq!(
                tokenizer
                    .encode_chat_with_special_tokens(&segments, "", true)
                    .unwrap(),
                vec![0, 2, 3],
                "{name} multi-segment prompt gets one BOS"
            );
        }

        let no_bos =
            r#"{"bos_token": "<s>", "tokenizer_class": "GemmaTokenizer", "add_bos_token": false}"#;
        let tokenizer = load_fixture("gemma-chat-explicit-false", false, no_bos);
        assert_eq!(
            tokenizer
                .encode_chat_with_special_tokens(&prompt, "", true)
                .unwrap(),
            vec![2]
        );
    }

    /// `decode_complete` preserves complete UTF-8 round-trips and returns the
    /// lossy string (trailing U+FFFD) verbatim when decoding stops mid-codepoint.
    #[test]
    fn decode_complete_returns_string_on_partial_utf8() {
        let dir = TestDir::new("decode-complete");
        let file = dir.path().join("tokenizer.json");
        std::fs::write(&file, byte_level_tokenizer_json().to_string()).unwrap();
        let tok = load_tokenizer(file.to_str(), None, false).unwrap();
        let ascii = tok.encode("hello world").unwrap().into_token_ids();
        assert_eq!(decode_complete(&tok, &ascii, true).unwrap(), "hello world");
        let full = tok.encode("😀").unwrap().into_token_ids();
        assert_eq!(full, vec![240, 159, 152, 128]);
        assert_eq!(
            decode_complete(&tok, &full[..3], false).unwrap(),
            "\u{FFFD}"
        );
    }
}
