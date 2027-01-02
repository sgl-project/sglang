//! Guarded fastokens / tiktoken / Hugging Face encoder construction shared
//! across `DynamoTokenizer` and hosts wrapping `dynamo_tokenizers::traits::Tokenizer`.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use dynamo_tokenizers::traits::{self, DecodeResult, PrefixSplitRules, Tokenizer as _};
use dynamo_tokenizers::{
    EncodeSegment, Encoding, FastTikTokenTokenizer, HuggingFaceTokenizer, TekkenTokenizer,
    TokenIdType, TokenizerOptions, create_tokenizer_from_file,
};

use super::TokenizerBackend;

/// Encode backend actually in use, which can differ from the requested backend
/// when fastokens declines an incompatible tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EncodeBackend {
    /// Hugging Face `tokenizers` over a `tokenizer.json` file.
    #[default]
    Hf,
    /// `fastokens` over a `tokenizer.json` file.
    Fast,
    /// `fastokens` was requested but could not safely encode the tokenizer.
    FastFallbackHf,
    /// A tiktoken `.model` / `.tiktoken` file encoded with `tiktoken-rs`.
    Tiktoken,
    /// A tiktoken file encoded with `fastokens`, falling back to `tiktoken-rs`
    /// on inputs containing U+017F where `fastokens` diverges from tiktoken.
    FastTiktoken,
}

impl EncodeBackend {
    /// Whether the tokenizer was loaded from a tiktoken file, whichever engine encodes it.
    pub fn is_tiktoken(self) -> bool {
        matches!(self, Self::Tiktoken | Self::FastTiktoken)
    }

    /// Lowercase metric and log label for this backend.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hf => "hf",
            Self::Fast => "fast",
            Self::FastFallbackHf => "fast_fallback_hf",
            Self::Tiktoken => "tiktoken",
            Self::FastTiktoken => "fast_tiktoken",
        }
    }
}

/// GPT-2 / Hugging Face `ByteLevel::alphabet()` (256 Unicode scalar values).
fn byte_level_alphabet() -> impl Iterator<Item = char> {
    (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .map(char::from)
        .chain((256u32..324).filter_map(char::from_u32))
}

/// Without an UNK id or complete byte coverage, fastokens can return
/// different merges around characters the BPE vocabulary does not cover.
pub(crate) fn bpe_covers_input(spec: &serde_json::Value) -> bool {
    let model = &spec["model"];
    if model["type"] != "BPE" || model["unk_token"].is_string() {
        return true;
    }
    let vocab = &model["vocab"];
    if model["byte_fallback"] == true
        && (0..=255).all(|byte| vocab.get(format!("<0x{byte:02X}>")).is_some())
    {
        return true;
    }

    let mut pre_tokenizer = &spec["pre_tokenizer"];
    while pre_tokenizer["type"] == "Sequence" {
        let Some(last) = pre_tokenizer["pretokenizers"]
            .as_array()
            .and_then(|steps| steps.last())
        else {
            return false;
        };
        pre_tokenizer = last;
    }
    pre_tokenizer["type"] == "ByteLevel"
        // Qwen2.5/Qwen3 and MiniMax checkpoints spell "no affix" as "".
        && model["continuing_subword_prefix"].as_str().is_none_or(str::is_empty)
        && model["end_of_word_suffix"].as_str().is_none_or(str::is_empty)
        && byte_level_alphabet().all(|ch| vocab.get(ch.to_string()).is_some())
}

pub(super) struct LoadedHfAndFast {
    pub(super) plain_hf: HuggingFaceTokenizer,
    pub(super) with_specials: Option<HuggingFaceTokenizer>,
    pub(super) fast: Option<fastokens::Tokenizer>,
    pub(super) added_ids: HashSet<u32>,
}

/// Load a Hugging Face `tokenizer.json` together with a guarded `fastokens`
/// encoder built from the same merged special-token spec and synced added IDs.
pub(super) fn load_hf_and_fastokens(
    file: &Path,
    need_with_specials: Option<impl FnOnce(&HuggingFaceTokenizer) -> bool>,
    need_added_ids: bool,
) -> Result<LoadedHfAndFast, String> {
    let data = std::fs::read(file).map_err(|e| format!("read {}: {e}", file.display()))?;
    let mut spec: serde_json::Value =
        serde_json::from_slice(&data).map_err(|e| format!("parse {}: {e}", file.display()))?;
    if let Some(model_dir) = file.parent() {
        dynamo_tokenizers::hf::merge_special_tokens_from_config(&mut spec, model_dir);
    }

    let try_fast = bpe_covers_input(&spec);
    if !try_fast {
        tracing::warn!(
            path = %file.display(),
            "fastokens needs an UNK token or full byte coverage for BPE; using Hugging Face"
        );
        if need_with_specials.is_none() {
            let plain_hf = HuggingFaceTokenizer::from_json(spec)
                .map_err(|e| format!("tokenizer load failed ({}): {e}", file.display()))?;
            return Ok(LoadedHfAndFast {
                plain_hf,
                with_specials: None,
                fast: None,
                added_ids: HashSet::new(),
            });
        }
    }

    // Build the HF decoder/fallback and fastokens encoder from the same merged
    // JSON spec so both backends share the exact added tokens and matching flags.
    let plain_hf = HuggingFaceTokenizer::from_json(spec.clone())
        .map_err(|e| format!("tokenizer load failed ({}): {e}", file.display()))?;
    let build_with_specials = need_with_specials.is_some_and(|check| {
        plain_hf.num_special_tokens_added().unwrap_or(0) != 0 && check(&plain_hf)
    });

    if !try_fast {
        let with_specials = if build_with_specials {
            Some(
                HuggingFaceTokenizer::from_json(spec)
                    .map_err(|e| format!("tokenizer load failed ({}): {e}", file.display()))?
                    .with_options(TokenizerOptions {
                        add_special_tokens: true,
                    }),
            )
        } else {
            None
        };
        return Ok(LoadedHfAndFast {
            plain_hf,
            with_specials,
            fast: None,
            added_ids: HashSet::new(),
        });
    }

    let with_specials = if build_with_specials {
        Some(
            HuggingFaceTokenizer::from_json(spec.clone())
                .map_err(|e| format!("tokenizer load failed ({}): {e}", file.display()))?
                .with_options(TokenizerOptions {
                    add_special_tokens: true,
                }),
        )
    } else {
        None
    };

    // Sync each added token's ID with the effective ID assigned by HF 1.x
    // (HF ignores declared IDs for out-of-vocab added tokens and assigns
    // sequential IDs in order, whereas fastokens uses the JSON "id" field).
    let mut added_ids = HashSet::new();
    if let Some(added) = spec
        .get_mut("added_tokens")
        .and_then(serde_json::Value::as_array_mut)
    {
        if need_added_ids {
            added_ids.reserve(added.len());
        }
        for entry in added.iter_mut() {
            if let Some(content) = entry.get("content").and_then(serde_json::Value::as_str)
                && let Ok(Some(id)) = plain_hf.token_to_id(content)
            {
                entry["id"] = serde_json::Value::from(id);
                if need_added_ids {
                    added_ids.insert(id);
                }
            }
        }
    }

    let fast = match fastokens::Tokenizer::from_json(spec) {
        Ok(mut fast) => {
            fast.set_truncation(None);
            fast.set_padding(None);
            tracing::info!(path = %file.display(), "loaded fastokens encoder");
            Some(fast)
        }
        Err(error) => {
            tracing::warn!(
                path = %file.display(),
                %error,
                "fastokens could not load tokenizer; using Hugging Face"
            );
            None
        }
    };
    Ok(LoadedHfAndFast {
        plain_hf,
        with_specials,
        fast,
        added_ids,
    })
}

/// Fastokens encoder paired with the Hugging Face tokenizer built from the same
/// merged JSON spec, providing HF fallback, decoding, and control-token guards.
struct GuardedFastTokenizer {
    fast: fastokens::Tokenizer,
    hf: HuggingFaceTokenizer,
    added_ids: HashSet<u32>,
}

impl traits::Encoder for GuardedFastTokenizer {
    fn encode(&self, input: &str) -> dynamo_tokenizers::Result<Encoding> {
        if let Ok(ids) = self.fast.encode(input) {
            return Ok(Encoding::Sp(ids));
        }
        self.hf.encode(input)
    }

    fn encode_segments(
        &self,
        segments: &[EncodeSegment<'_>],
    ) -> dynamo_tokenizers::Result<Encoding> {
        let mut ids = Vec::new();
        for segment in segments {
            let start = ids.len();
            let Ok(segment_ids) =
                self.fast
                    .encode_segments_unpadded::<Vec<u32>>(&[fastokens::EncodeSegment {
                        text: segment.text,
                        allow_special: segment.allow_special,
                    }])
            else {
                return self.hf.encode_segments(segments);
            };
            if ids.is_empty() {
                ids = segment_ids;
            } else {
                ids.extend(segment_ids);
            }
            if !segment.allow_special
                && let Some(id) = ids[start..]
                    .iter()
                    .copied()
                    .find(|id| self.added_ids.contains(id))
            {
                return Err(dynamo_tokenizers::Error::msg(format!(
                    "ordinary segment encoded to control-token id {id}; \
                     this tokenizer cannot keep request text out of the control vocabulary"
                )));
            }
        }
        Ok(Encoding::Sp(ids))
    }
}

impl traits::Decoder for GuardedFastTokenizer {
    fn has_unstable_suffix(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> bool {
        self.hf.has_unstable_suffix(token_ids, skip_special_tokens)
    }

    fn decode(
        &self,
        token_ids: &[TokenIdType],
        skip_special_tokens: bool,
    ) -> dynamo_tokenizers::Result<DecodeResult> {
        self.hf.decode(token_ids, skip_special_tokens)
    }
}

impl traits::Tokenizer for GuardedFastTokenizer {
    fn validate_prefix_cache(&self) -> dynamo_tokenizers::Result<()> {
        self.hf.validate_prefix_cache()
    }

    fn prefix_split_rules(&self) -> PrefixSplitRules {
        self.hf.prefix_split_rules()
    }

    fn validate_segment_prefix_cache(&self) -> dynamo_tokenizers::Result<()> {
        self.hf.validate_segment_prefix_cache()
    }

    fn ordinary_segment_chunking(&self) -> Option<dynamo_tokenizers::OrdinaryChunking> {
        self.hf.ordinary_segment_chunking()
    }

    fn vocab_size(&self) -> Option<usize> {
        self.hf.vocab_size()
    }

    fn token_to_id(&self, token: &str) -> dynamo_tokenizers::Result<Option<TokenIdType>> {
        self.hf.token_to_id(token)
    }

    fn special_token_ids(&self) -> dynamo_tokenizers::Result<Vec<TokenIdType>> {
        self.hf.special_token_ids()
    }

    fn num_special_tokens_added(&self) -> dynamo_tokenizers::Result<usize> {
        Ok(0)
    }
}

/// fastokens over a tiktoken model, with tiktoken-rs for the one input fastokens
/// encodes differently from the engine: U+017F (long s) right after an apostrophe,
/// which tiktoken's `(?i:'s)` case-folds into the contraction and fastokens' scanner
/// does not. Every other input encodes on fastokens.
struct GuardedFastTiktoken {
    fast: FastTikTokenTokenizer,
    reference: Arc<dyn traits::Tokenizer>,
}

fn has_long_s(text: &str) -> bool {
    text.contains('\u{017F}')
}

impl traits::Encoder for GuardedFastTiktoken {
    fn encode(&self, input: &str) -> dynamo_tokenizers::Result<Encoding> {
        if has_long_s(input) {
            self.reference.encode(input)
        } else {
            self.fast.encode(input)
        }
    }

    fn encode_segments(
        &self,
        segments: &[EncodeSegment<'_>],
    ) -> dynamo_tokenizers::Result<Encoding> {
        if segments.iter().any(|segment| has_long_s(segment.text)) {
            self.reference.encode_segments(segments)
        } else {
            self.fast.encode_segments(segments)
        }
    }
}

impl traits::Decoder for GuardedFastTiktoken {
    fn has_unstable_suffix(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> bool {
        self.fast
            .has_unstable_suffix(token_ids, skip_special_tokens)
    }

    fn decode(
        &self,
        token_ids: &[TokenIdType],
        skip_special_tokens: bool,
    ) -> dynamo_tokenizers::Result<DecodeResult> {
        self.fast.decode(token_ids, skip_special_tokens)
    }
}

impl traits::Tokenizer for GuardedFastTiktoken {
    fn validate_prefix_cache(&self) -> dynamo_tokenizers::Result<()> {
        self.fast.validate_prefix_cache()
    }

    fn vocab_size(&self) -> Option<usize> {
        self.fast.vocab_size()
    }

    fn token_to_id(&self, token: &str) -> dynamo_tokenizers::Result<Option<TokenIdType>> {
        self.fast.token_to_id(token)
    }

    fn special_token_ids(&self) -> dynamo_tokenizers::Result<Vec<TokenIdType>> {
        self.fast.special_token_ids()
    }

    fn num_special_tokens_added(&self) -> dynamo_tokenizers::Result<usize> {
        self.fast.num_special_tokens_added()
    }
}

/// Build the raw (no-post-processor) encoder for `path` and `backend`, guarding
/// fastokens with special-token config merging, BPE byte/UNK coverage checks,
/// and tiktoken U+017F fallback.
pub fn load_encoder(
    path: &str,
    backend: TokenizerBackend,
) -> Result<(Arc<dyn traits::Tokenizer>, EncodeBackend), String> {
    let file_path = Path::new(path);
    if !path.ends_with(".json") {
        let reference = create_tokenizer_from_file(path)
            .map_err(|e| format!("tokenizer load failed ({path}): {e}"))?;
        if backend != TokenizerBackend::Fastokens {
            return Ok((reference, EncodeBackend::Tiktoken));
        }
        return match FastTikTokenTokenizer::from_file_auto(path) {
            Ok(fast) => Ok((
                Arc::new(GuardedFastTiktoken { fast, reference }),
                EncodeBackend::FastTiktoken,
            )),
            Err(e) => {
                tracing::warn!(
                    path,
                    error = %format!("{e:#}"),
                    "fastokens cannot load this tiktoken model; encoding on tiktoken"
                );
                Ok((reference, EncodeBackend::Tiktoken))
            }
        };
    }
    if backend == TokenizerBackend::Fastokens {
        if TekkenTokenizer::is_tekken_file(file_path) {
            tracing::warn!(path, "fastokens cannot load this tokenizer; encoding on hf");
            let hf = create_tokenizer_from_file(path)
                .map_err(|e| format!("tokenizer load failed ({path}): {e}"))?;
            return Ok((hf, EncodeBackend::FastFallbackHf));
        }
        let loaded = load_hf_and_fastokens(file_path, None::<fn(&_) -> bool>, true)?;
        return match loaded.fast {
            Some(fast) => Ok((
                Arc::new(GuardedFastTokenizer {
                    fast,
                    hf: loaded.plain_hf,
                    added_ids: loaded.added_ids,
                }),
                EncodeBackend::Fast,
            )),
            None => Ok((Arc::new(loaded.plain_hf), EncodeBackend::FastFallbackHf)),
        };
    }
    let hf = create_tokenizer_from_file(path)
        .map_err(|e| format!("tokenizer load failed ({path}): {e}"))?;
    Ok((hf, EncodeBackend::Hf))
}
