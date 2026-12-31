// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

pub mod adapter;
pub mod chat_formatter;
pub mod prompt;
pub mod stats;

use anyhow::Result;
use chat_formatter::ChatFormatter;
use dashmap::DashMap;
use dynamo_tokenizers::{EncodeSegment, Tokenizer};
use sglang_processor::openai::{ChatModel, OpenAiTokenizer, TokenPieces};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Which chats may carry router-rendered `input_ids`, by how well the model's
/// renderer is verified against SGLang.
pub use sglang_processor::ChatForwardingScope as ForwardingScope;

/// Whether a chat request can forward rendered `input_ids` to the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputIdsForwarding {
    Forwarded,
    Disabled,
    Ineligible,
    IneligibleMultimodal,
    TokenizeFailed,
}

/// Result of rendering and tokenizing a chat request for routing/forwarding.
pub(crate) enum ChatTokenOutcome {
    Encoded(prompt::RequestTokens),
    /// The renderer intentionally declined (`TemplateError::NeedsRenderFallback`)
    /// so the worker's Python path owns this request; not an operational error.
    Fallback,
    Failed,
}

impl ChatTokenOutcome {
    fn into_tokens(self) -> Option<prompt::RequestTokens> {
        match self {
            Self::Encoded(tokens) => Some(tokens),
            Self::Fallback | Self::Failed => None,
        }
    }
}

/// A model's chat formatter plus its fallback-logging state.
struct ChatFormatterEntry {
    formatter: ChatFormatter,
    fallback_warned: AtomicBool,
}

impl ChatFormatterEntry {
    fn new(formatter: ChatFormatter) -> Self {
        Self {
            formatter,
            fallback_warned: AtomicBool::new(false),
        }
    }

    /// Log a per-request render/tokenize failure where routing tokens are omitted.
    /// "Enabled but failing every request" must be distinguishable from "healthy"
    /// at the default (info) log level -- otherwise cache-aware overlap silently
    /// degrades to 0 with no signal -- so the first failure for a model logs at
    /// warn; subsequent ones at debug to avoid a per-request log flood.
    fn log_fallback(&self, model_id: &str, cause: &str) {
        if !self.fallback_warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(model = %model_id, %cause,
                "chat-formatter failed; omitting routing tokens and forwarding messages unchanged \
                 (cache-aware overlap degrades for this model; further failures log at debug)");
        } else {
            tracing::debug!(model = %model_id, %cause,
                "chat-formatter failed; omitting routing tokens and forwarding messages unchanged");
        }
    }
}

#[derive(Default)]
pub struct TokenizerRegistry {
    inner: DashMap<String, Arc<Tokenizer>>,
    /// Per-model chat formatter, present only when the model's prompt format is
    /// known. Without a formatter a chat has no exact routing tokens.
    formatters: DashMap<String, Arc<ChatFormatterEntry>>,
    /// Resolved encode backend and L1 cache counters of the served model's tokenizer.
    stats: Arc<stats::TokenizerStats>,
    /// Special tokens the engine adds around a raw prompt; `None` if unknown.
    prompt_affixes: Option<adapter::PromptAffixes>,
    /// What SGLang's OpenAI layer asks of the tokenizer; needs `tokenizer.json`.
    openai: Option<Arc<dyn OpenAiTokenizer>>,
    /// The model config SGLang's OpenAI chat layer reads.
    chat_model: ChatModel,
    /// Ids of the placeholder tokens a rendered chat carries for its images.
    media_token_ids: Vec<u32>,
}

/// Image placeholder tokens the chat renderers emit, by their spelling in
/// `tokenizer.json`'s added tokens (DeepSeek-V4 and GLM-V families).
pub(crate) const MEDIA_TOKENS: &[&str] = &["<｜deepseek_image｜>", "<|image|>"];

/// Ids that follow each image placeholder in a chat's routing ids (see
/// [`tag_images`]): [`MEDIA_TAG_MARK`], then two from the image's identity.
pub const MEDIA_TAG_LEN: usize = 3;

/// The id that opens an image's identity tag. No tokenizer vocabulary reaches
/// it, so it marks ids that `tag_images` produced: a placeholder a caller's
/// `input_ids` or a `/generate` prompt spells out is not followed by it, and
/// media affinity leaves such prompts alone (see
/// [`crate::state::kv_events::HashTree::first_media_position`]).
pub const MEDIA_TAG_MARK: u32 = u32::MAX;

/// Routing-only ids for a chat with images: after each placeholder in `ids`,
/// [`MEDIA_TAG_LEN`] ids derived from the image's source (`images`, in
/// placeholder order), so chats whose text is the same but whose images differ
/// hash differently from their first image on, as they do in the engine, whose
/// cache keys carry each image's own hash. Nothing before the first image
/// changes, so the prefix KV events can confirm is hashed as the engine hashes
/// it. These ids never reach an engine nor a token count: a chat with media is
/// ineligible for `input_ids` forwarding, and counts use the untagged ids.
pub(crate) fn tag_images(ids: Vec<u32>, placeholders: &[u32], images: &[String]) -> Vec<u32> {
    if placeholders.is_empty() || images.is_empty() {
        return ids;
    }
    let mut tagged = Vec::with_capacity(ids.len() + images.len() * MEDIA_TAG_LEN);
    let mut images = images.iter();
    for id in ids {
        tagged.push(id);
        if placeholders.contains(&id) {
            if let Some(source) = images.next() {
                tagged.extend(media_tag(source));
            }
        }
    }
    tagged
}

/// An image's identity tag: [`MEDIA_TAG_MARK`], then the leading bytes of its
/// source's SHA-256, as a URL or data URL is the identity the engine's own
/// image hash follows.
fn media_tag(source: &str) -> [u32; MEDIA_TAG_LEN] {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(source.as_bytes());
    let mut tag = [MEDIA_TAG_MARK; MEDIA_TAG_LEN];
    for (i, word) in tag[1..].iter_mut().enumerate() {
        *word = u32::from_be_bytes(digest[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
    }
    tag
}

/// Ids of [`MEDIA_TOKENS`] declared by a `tokenizer.json`.
fn media_token_ids(tokenizer_json: &serde_json::Value) -> Vec<u32> {
    tokenizer_json["added_tokens"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|token| {
            token["content"]
                .as_str()
                .is_some_and(|content| MEDIA_TOKENS.contains(&content))
        })
        .filter_map(|token| token["id"].as_u64().and_then(|id| u32::try_from(id).ok()))
        .collect()
}

/// `get_context_length` over the model's text config.
fn context_length(config: &serde_json::Value) -> u64 {
    let config = config.get("text_config").unwrap_or(config);
    let scaling = &config["rope_scaling"];
    let factor = match scaling.as_object() {
        Some(s)
            if !s.contains_key("original_max_position_embeddings")
                && s.get("rope_type").and_then(|t| t.as_str()) != Some("llama3") =>
        {
            s.get("factor").and_then(|f| f.as_f64()).unwrap_or(1.0)
        }
        _ => 1.0,
    };
    [
        "max_sequence_length",
        "seq_length",
        "max_seq_len",
        "model_max_length",
        "max_position_embeddings",
    ]
    .iter()
    .find_map(|key| config[*key].as_f64())
    .map_or(2048, |len| (factor * len) as u64)
}

/// The served model's tokenizer as SGLang's OpenAI layer uses it.
struct OpenAiTokens {
    tokenizer: Arc<Tokenizer>,
    pieces: TokenPieces,
}

impl OpenAiTokenizer for OpenAiTokens {
    fn decode(&self, ids: &[u32]) -> Option<String> {
        adapter::decode_complete(&self.tokenizer, ids, true).ok()
    }

    fn byte_level_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.pieces.byte_level_bytes(id)
    }
}

impl std::fmt::Debug for TokenizerRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenizerRegistry")
            .field("models", &self.ids())
            .finish()
    }
}

impl TokenizerRegistry {
    pub fn load_from_config(cfg: &crate::config::Config) -> Result<Self> {
        let mut me = TokenizerRegistry::default();
        let m = &cfg.model;
        let Some(tokenizer_path) = &m.tokenizer_path else {
            tracing::info!(model = %m.id, "tokenizer disabled; workers tokenize requests");
            return Ok(me);
        };
        let (t, stats) = adapter::load_with(tokenizer_path, m.tokenizer)?;
        tracing::info!(model = %m.id, backend = stats.backend().as_str(),
            l1 = stats.l1_state().as_str(), l1_cache_mb = m.tokenizer.l1_cache_mb,
            "tokenizer loaded");
        let files = adapter::ModelFiles::open(tokenizer_path);
        if let Ok(Some(json)) = files.json("tokenizer.json") {
            me.media_token_ids = media_token_ids(&json);
            me.openai = Some(Arc::new(OpenAiTokens {
                tokenizer: Arc::clone(&t),
                pieces: TokenPieces::from_tokenizer_json(&json),
            }));
        }
        let config_json = match files.json("config.json") {
            Ok(config) => config,
            Err(e) => {
                tracing::warn!(model = %m.id, error = %format!("{e:#}"),
                    "failed to read config.json; chat model metadata unavailable");
                None
            }
        };
        me.chat_model = ChatModel {
            model_type: config_json
                .as_ref()
                .and_then(|config| config["model_type"].as_str())
                .map(str::to_owned),
            context_length: config_json.as_ref().map(context_length),
            generation_config: files
                .json("generation_config.json")
                .ok()
                .flatten()
                .and_then(|config| config.as_object().cloned())
                .unwrap_or_default(),
            // Read from the chat formatter below.
            ..ChatModel::default()
        };
        me.inner.insert(m.id.clone(), t);
        me.stats = stats;
        me.prompt_affixes = adapter::prompt_affixes(tokenizer_path, &files)
            .map_err(|e| {
                tracing::warn!(model = %m.id, error = %format!("{e:#}"),
                    "cannot reproduce the engine's tokens; /generate, /v1/embeddings and \
                     /v1/classify forward text")
            })
            .ok();
        match ChatFormatter::load_from(&m.id, &files) {
            Ok(Some(formatter)) => {
                let mut formatter = formatter
                    .with_defaults(&m.default_chat_template_kwargs)
                    .with_prompt_affixes(me.prompt_affixes.as_ref());
                // The processor encodes DeepSeek prompts with HF `tokenizers`. The
                // router's tokenizer beats it only with the L1 cache (a new turn
                // re-encodes only its new segments) or fastokens; HF without L1
                // would swap one HF encode for another.
                let router_encoder_helps = me.stats.l1_state() == stats::L1State::Active
                    || me.stats.backend() == stats::EncodeBackend::Fast;
                if let Some(tokenizer) = me.get(&m.id).filter(|_| router_encoder_helps) {
                    formatter = formatter.with_router_tokenizer(&tokenizer);
                }
                // Thinking policy, Kimi-K3's encoding spec, and DeepSeek's output parser.
                let model = ChatModel::for_formatter(formatter.processor());
                me.chat_model.always_thinks = model.always_thinks;
                me.chat_model.reasoning_toggle = model.reasoning_toggle;
                me.chat_model.chat_encoding_spec = model.chat_encoding_spec;
                me.chat_model.deepseek = model.deepseek;
                me.formatters
                    .insert(m.id.clone(), Arc::new(ChatFormatterEntry::new(formatter)));
                tracing::info!(model = %m.id, "sglang-processor chat rendering enabled");
            }
            Ok(None) => tracing::info!(model = %m.id,
                "no supported chat formatter; chat traffic routes without local prompt tokens"),
            Err(e) => tracing::warn!(model = %m.id, error = %format!("{e:#}"),
                "failed to load chat formatter; chat traffic routes without local prompt tokens"),
        }
        if m.disable_input_ids_forwarding {
            tracing::info!(model = %m.id,
                "router-generated input_ids forwarding disabled; workers tokenize messages; \
                 routing tokenization remains available");
        } else {
            match me.forwarding_scope(&m.id) {
                ForwardingScope::AllText => tracing::info!(model = %m.id,
                    "router-generated input_ids forwarding enabled for all text chats; requires the \
                     workers' model files, --default-chat-template-kwargs, SGLANG_DEFAULT_THINKING, \
                     and SGLANG_DSV4_REASONING_EFFORT or SGLANG_DSV41_REASONING_EFFORT"),
                ForwardingScope::Guarded => tracing::warn!(model = %m.id,
                    "UNVERIFIED input_ids forwarding: router rendering is verified against SGLang only \
                     for DeepSeek-V4, V4.1, GLM-5.3, Kimi-K3, MiniMax-M3, Qwen3.8 and StepFun, so this \
                     model forwards only guarded shapes (plain text chat). Requires the workers' \
                     model files and --default-chat-template-kwargs. Pass \
                     --disable-input-ids-forwarding unless you have verified parity for this model"),
                ForwardingScope::Never => {}
            }
        }
        Ok(me)
    }

    pub fn openai(&self) -> Option<Arc<dyn OpenAiTokenizer>> {
        self.openai.clone()
    }

    pub fn chat_model(&self) -> &ChatModel {
        &self.chat_model
    }

    /// Ids of the image placeholder tokens a rendered chat can carry (empty when
    /// the tokenizer declares none).
    pub fn media_token_ids(&self) -> &[u32] {
        &self.media_token_ids
    }

    pub fn stats(&self) -> &stats::TokenizerStats {
        &self.stats
    }

    pub fn get(&self, model_id: &str) -> Option<Arc<Tokenizer>> {
        self.inner.get(model_id).map(|r| Arc::clone(&*r))
    }

    /// Encode a raw prompt as the engine's `tokenizer(text)` does, special tokens included.
    pub fn encode_prompt(&self, model_id: &str, text: &str) -> Option<Vec<u32>> {
        if !self.can_encode_prompt(model_id) {
            return None;
        }
        crate::off_worker::run(|| self.encode_prompt_now(model_id, text))
    }

    /// Whether [`Self::encode_prompt`] can tokenize for `model_id`; callers check
    /// it before handing a batch off the worker for nothing.
    pub fn can_encode_prompt(&self, model_id: &str) -> bool {
        self.prompt_affixes.is_some() && self.inner.contains_key(model_id)
    }

    fn encode_prompt_now(&self, model_id: &str, text: &str) -> Option<Vec<u32>> {
        let affixes = self.prompt_affixes.as_ref()?;
        let tokenizer = self.get(model_id)?;
        // The supported tiktoken models use Kimi's chunked encoding, also used for chat.
        let ids = if self.stats.backend().is_tiktoken() {
            tokenizer
                .encode_segments(&sglang_processor::kimi_k3_chunks(&[
                    EncodeSegment::control(text),
                ]))
                .map(|encoding| encoding.into_token_ids())
        } else {
            adapter::encode(&tokenizer, text)
        }
        .ok()?;
        (!ids.is_empty()).then(|| affixes.apply(&ids))
    }

    /// Whether this model has a chat formatter (and thus the chat-aware
    /// tokenization path is available for it).
    pub fn has_chat_formatter(&self, model_id: &str) -> bool {
        self.formatters.contains_key(model_id)
    }

    pub fn renders_image_chat(&self, model_id: &str) -> bool {
        let Some(entry) = self.formatters.get(model_id) else {
            return false;
        };
        let Some(tokenizer) = self.get(model_id) else {
            return false;
        };
        entry.formatter.renders_image_chat(&tokenizer)
    }

    /// Whether `model_id` is MiniMax-M3.1 (see [`ChatFormatter::is_minimax_m31`]).
    pub fn is_minimax_m31(&self, model_id: &str) -> bool {
        self.formatters
            .get(model_id)
            .is_some_and(|e| e.formatter.is_minimax_m31())
    }

    pub fn forwarding_scope(&self, model_id: &str) -> ForwardingScope {
        self.formatters
            .get(model_id)
            .map_or(ForwardingScope::Never, |entry| {
                entry.formatter.forwarding_scope()
            })
    }

    pub(crate) fn compatible(
        &self,
        model_id: &str,
        settings: &sglang_processor::openai::OpenAiSettings,
    ) -> bool {
        self.formatters
            .get(model_id)
            .is_some_and(|entry| entry.formatter.compatible(settings))
    }

    /// Render with the shared chat formatter and tokenize; return `None` when unavailable or unsuccessful.
    pub fn encode_chat(&self, model_id: &str, request: &serde_json::Value) -> Option<Vec<u32>> {
        self.chat_tokens(model_id, request, false, false)
            .map(|tokens| tokens.ids)
    }

    /// [`Self::encode_chat`] for routing: a chat with images carries its images'
    /// identity after their placeholders (see [`tag_images`]).
    pub fn encode_chat_for_routing(
        &self,
        model_id: &str,
        request: &serde_json::Value,
    ) -> Option<Vec<u32>> {
        self.chat_tokens(model_id, request, true, false)
            .map(|tokens| tokens.ids)
    }

    /// Local-only token count (`/v1/messages/count_tokens`) where no worker
    /// fallback exists: admit unverified tool-schema regexes (`pattern` /
    /// `patternProperties`) instead of declining to HTTP 500.
    pub(crate) fn encode_chat_for_count_tokens(
        &self,
        model_id: &str,
        request: &serde_json::Value,
        mistral_common: bool,
    ) -> Option<Vec<u32>> {
        self.chat_tokens_outcome_with(
            model_id,
            request,
            false,
            mistral_common,
            sglang_processor::ChatPrepareOptions {
                allow_unverified_schema_regex: true,
            },
        )
        .into_tokens()
        .map(|tokens| tokens.ids)
    }

    fn chat_tokens(
        &self,
        model_id: &str,
        request: &serde_json::Value,
        routing: bool,
        mistral_common: bool,
    ) -> Option<prompt::RequestTokens> {
        self.chat_tokens_outcome(model_id, request, routing, mistral_common)
            .into_tokens()
    }

    pub(crate) fn chat_tokens_outcome(
        &self,
        model_id: &str,
        request: &serde_json::Value,
        routing: bool,
        mistral_common: bool,
    ) -> ChatTokenOutcome {
        self.chat_tokens_outcome_with(
            model_id,
            request,
            routing,
            mistral_common,
            sglang_processor::ChatPrepareOptions::default(),
        )
    }

    fn chat_tokens_outcome_with(
        &self,
        model_id: &str,
        request: &serde_json::Value,
        routing: bool,
        mistral_common: bool,
        options: sglang_processor::ChatPrepareOptions,
    ) -> ChatTokenOutcome {
        crate::off_worker::run(|| {
            // Clone the Arc and drop the DashMap guard before the CPU-bound
            // render+encode (mirrors `get`), so no shard read-lock is held across it.
            let Some(entry) = self.formatters.get(model_id).map(|r| Arc::clone(&*r)) else {
                return ChatTokenOutcome::Failed;
            };
            let Some(tokenizer) = self.get(model_id) else {
                return ChatTokenOutcome::Failed;
            };
            match entry.formatter.encode_for_worker_counted(
                &tokenizer,
                request,
                routing,
                mistral_common,
                options,
            ) {
                Ok((ids, untagged_len)) if !ids.is_empty() => {
                    ChatTokenOutcome::Encoded(prompt::RequestTokens {
                        ids,
                        untagged_len,
                        rendered_from_chat: true,
                    })
                }
                Ok(_) => {
                    entry.log_fallback(model_id, "rendered prompt tokenized to zero tokens");
                    ChatTokenOutcome::Failed
                }
                Err(e)
                    if e.chain().any(|cause| {
                        matches!(
                            cause.downcast_ref::<sglang_processor::TemplateError>(),
                            Some(sglang_processor::TemplateError::NeedsRenderFallback { .. })
                        )
                    }) =>
                {
                    tracing::debug!(
                        model = %model_id,
                        cause = %format!("{e:#}"),
                        "chat-formatter declined to engine fallback; forwarding messages unchanged"
                    );
                    ChatTokenOutcome::Fallback
                }
                Err(e) => {
                    entry.log_fallback(model_id, &format!("render or tokenize failed: {e:#}"));
                    ChatTokenOutcome::Failed
                }
            }
        })
    }

    pub fn ids(&self) -> Vec<String> {
        self.inner.iter().map(|kv| kv.key().clone()).collect()
    }

    /// Attach a chat formatter to an already-loaded model. Lets policy tests in
    /// other modules exercise the chat-aware routing path without a co-located
    /// fixture.
    #[cfg(test)]
    pub(crate) fn attach_chat_formatter_for_test(&self, model_id: &str, formatter: ChatFormatter) {
        self.formatters.insert(
            model_id.to_string(),
            Arc::new(ChatFormatterEntry::new(formatter)),
        );
    }

    /// Convenience: attach a Jinja chat formatter built from an inline
    /// `tokenizer_config.json` value.
    #[cfg(test)]
    pub(crate) fn attach_chat_template_for_test(
        &self,
        model_id: &str,
        tokenizer_config: &serde_json::Value,
    ) {
        let formatter = ChatFormatter::from_tokenizer_config(tokenizer_config.clone(), None)
            .expect("valid test chat template")
            .expect("test tokenizer_config has a chat_template");
        self.attach_chat_formatter_for_test(model_id, formatter);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::config::PolicyKind;

    fn cfg() -> crate::config::Config {
        crate::config::Config {
            server: crate::config::ServerConfig {
                host: "0".into(),
                port: 0,
                ..Default::default()
            },
            observability: Default::default(),
            model: crate::config::ModelConfig {
                aliases: Vec::new(),
                id: "tiny".into(),
                tokenizer_path: Some("tests/fixtures/tiny_tokenizer.json".into()),
                disable_input_ids_forwarding: false,
                tokenizer: Default::default(),
                policy: PolicyKind::RoundRobin,
                decode_policy: Default::default(),
                dp_aware: false,
                dp_rank_policy: Default::default(),
                decode_dp_rank_policy: None,
                bucket_config: None,
                reorg_buckets: None,
                reorg_admission: Default::default(),
                circuit_breaker: None,
                cache_aware: None,
                sticky: None,
                affinity: None,
                fused: None,
                eligibility: None,
                sampling_overrides: Default::default(),
                default_chat_template_kwargs: Default::default(),
            },
            discovery: crate::config::DiscoveryBackend::StaticUrls(
                crate::config::StaticUrlsDiscoveryConfig {
                    urls: vec!["http://placeholder:0".into()],
                },
            ),
            proxy: crate::config::ProxyConfig::default(),
            router_inflight_load: crate::config::InflightLoadConfig::default(),
        }
    }

    #[test]
    fn loads_from_config() {
        let r = TokenizerRegistry::load_from_config(&cfg()).unwrap();
        assert!(r.get("tiny").is_some());
        assert!(r.get("missing").is_none());
    }

    #[test]
    fn shared_arc_per_model() {
        let r = TokenizerRegistry::load_from_config(&cfg()).unwrap();
        let a = r.get("tiny").unwrap();
        let b = r.get("tiny").unwrap();
        assert!(
            Arc::ptr_eq(&a, &b),
            "registry should return shared Arc, not clones"
        );
    }

    #[test]
    fn decode_complete_preserves_round_trip() {
        let r = TokenizerRegistry::load_from_config(&cfg()).unwrap();
        let t = r.get("tiny").unwrap();
        let ids = adapter::encode(&t, "hello world").unwrap();
        assert!(!ids.is_empty());
        let text = adapter::decode_complete(&t, &ids, true).unwrap();
        // tiny BPE fixture is byte-level and lossless for ASCII.
        assert_eq!(text, "hello world");
    }

    /// Forces `decode_complete` through its `DecodeResult::Partial` branch.
    ///
    /// The fixture is a no-merge byte-level BPE. The 4-byte UTF-8 emoji
    /// `😀` (`\xF0\x9F\x98\x80`) encodes to its raw byte token ids:
    /// `[240, 159, 152, 128]`. Decoding only a prefix yields leading bytes
    /// that the HF adapter passes through `String::from_utf8_lossy`,
    /// producing a trailing U+FFFD. dynamo's `DecodeResult::from_decoded`
    /// then classifies that as `Partial`.
    ///
    /// Pinning the literal token ids keeps the test deterministic: if the
    /// fixture shape or upstream byte-level handling ever shifts, this fails
    /// loudly rather than silently dropping back into `Complete` and losing
    /// coverage.
    #[test]
    fn decode_complete_returns_string_on_partial_utf8() {
        let r = TokenizerRegistry::load_from_config(&cfg()).unwrap();
        let t = r.get("tiny").unwrap();

        // Sanity-check that the fixture still tokenises `😀` the way we
        // expect; if upstream changes this we want a loud failure here.
        let full = adapter::encode(&t, "😀").unwrap();
        assert_eq!(
            full,
            vec![240, 159, 152, 128],
            "fixture tokenisation drift: '😀' no longer encodes to [240, 159, 152, 128]"
        );

        // Feed only the first three bytes of a 4-byte UTF-8 codepoint,
        // which is incomplete.
        let s = adapter::decode_complete(&t, &full[..3], false).unwrap();

        // We pin the exact output: the lossy decoder folds the 3 leading
        // bytes into a single U+FFFD. Anything else (empty string, Err, or
        // the original bytes) would be a regression.
        assert_eq!(s, "\u{FFFD}");
    }

    /// Concurrent encode against one shared `Arc<Tokenizer>`. Pins that the
    /// registry's `Arc<Tokenizer>` is `Send + Sync` and that
    /// `dynamo_tokenizers::Tokenizer::encode` can be called concurrently
    /// without interior mutability hazards. A regression that wraps
    /// `Tokenizer` in `RefCell` / `!Sync` data would fail to compile;
    /// a regression that introduces non-thread-safe internal caches
    /// would surface as one of the tasks returning wrong ids (caught by
    /// the per-task assertion against the sequentially-computed
    /// reference).
    ///
    /// Uses a multi-thread runtime + `JoinSet` so the 10 tasks really do
    /// run in parallel on distinct worker threads — a single-thread
    /// runtime wouldn't exercise the `Sync` contract.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tokenizer_supports_concurrent_encode() {
        use tokio::task::JoinSet;

        let r = TokenizerRegistry::load_from_config(&cfg()).unwrap();
        let t = r.get("tiny").unwrap();

        // Build the reference sequentially — what each task should return.
        let inputs: Vec<String> = (0..10).map(|i| format!("hello {i}")).collect();
        let expected: Vec<Vec<u32>> = inputs
            .iter()
            .map(|s| adapter::encode(&t, s).unwrap())
            .collect();

        let mut set = JoinSet::new();
        for (i, text) in inputs.into_iter().enumerate() {
            let shared = Arc::clone(&t);
            set.spawn(async move {
                let ids = adapter::encode(&shared, &text).expect("concurrent encode must not fail");
                (i, ids)
            });
        }

        let mut got: Vec<Option<Vec<u32>>> = vec![None; expected.len()];
        while let Some(joined) = set.join_next().await {
            let (i, ids) = joined.expect("task panicked");
            got[i] = Some(ids);
        }

        for (i, ids) in got.into_iter().enumerate() {
            let ids = ids.unwrap_or_else(|| panic!("task {i} did not record a result"));
            assert_eq!(
                ids, expected[i],
                "concurrent encode produced wrong tokens for task {i}; \
                 sign of a non-thread-safe internal cache regression"
            );
        }
    }

    #[test]
    fn missing_file_errors() {
        let mut c = cfg();
        c.model.tokenizer_path = Some("/nonexistent.json".into());
        let err = TokenizerRegistry::load_from_config(&c).unwrap_err();
        assert!(err.to_string().to_lowercase().contains("tokenizer"));
    }

    #[test]
    fn disabled_tokenizer_loads_an_empty_registry() {
        let mut c = cfg();
        c.model.tokenizer_path = None;
        let registry = TokenizerRegistry::load_from_config(&c).unwrap();
        assert!(registry.get("tiny").is_none());
        assert_eq!(registry.forwarding_scope("tiny"), ForwardingScope::Never);
    }

    #[test]
    fn request_tokens_for_chat_omits_tokens_without_formatter() {
        use crate::discovery::ModelId;

        let dir = tempfile::tempdir().unwrap();
        let tok = dir.path().join("tokenizer.json");
        std::fs::write(
            &tok,
            include_str!("../../tests/fixtures/tiny_tokenizer.json"),
        )
        .unwrap();
        let mut c = cfg();
        c.model.id = "plain".into();
        c.model.tokenizer_path = Some(tok.to_str().unwrap().into());
        let registry = TokenizerRegistry::load_from_config(&c).unwrap();
        assert!(!registry.has_chat_formatter("plain"));
        let model = ModelId("plain".into());
        let chat = serde_json::json!({"messages": [{"role": "user", "content": "hello"}]});
        // Without a formatter, chat requests return `None` (never raw-text fallback),
        // while non-chat prompts still tokenize normally.
        assert!(prompt::request_tokens_for(&registry, &model, &chat).is_none());
        let completion =
            prompt::request_tokens_for(&registry, &model, &serde_json::json!({"prompt": "hello"}))
                .expect("non-chat prompt still tokenizes without chat formatter");
        assert!(!completion.ids.is_empty());
        assert!(!completion.rendered_from_chat);
    }

    #[test]
    fn model_files_json_reads_sibling() {
        let dir = tempfile::tempdir().unwrap();
        let tok = dir.path().join("tokenizer.json");
        std::fs::write(&tok, "{}").unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"chat_template":"X","bos_token":"<s>"}"#,
        )
        .unwrap();
        let cfg = adapter::ModelFiles::open(tok.to_str().unwrap())
            .json("tokenizer_config.json")
            .unwrap()
            .expect("sibling tokenizer_config.json is loaded");
        assert_eq!(cfg["chat_template"], "X");
    }

    fn tiny_deepseek_tokenizer(extra: &[(u32, &str)]) -> Vec<u8> {
        let mut json: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/tiny_tokenizer.json")).unwrap();
        let added = json["added_tokens"].as_array_mut().unwrap();
        for &(id, content) in extra {
            added.push(serde_json::json!({
                "id": id, "content": content, "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
            }));
        }
        for (offset, content) in [
            "<｜begin▁of▁sentence｜>",
            "<｜System｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
        ]
        .into_iter()
        .enumerate()
        {
            added.push(serde_json::json!({
                "id": 260 + offset as u32, "content": content, "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
            }));
        }
        serde_json::to_vec(&json).unwrap()
    }

    /// Families the engine encodes in code skip a shipped template.
    #[test]
    fn chat_formatter_load_preserves_native_precedence() {
        let dir = tempfile::tempdir().unwrap();
        let tok = dir.path().join("tokenizer.json");
        // DeepSeek-V4 validates its required special tokens in the checkpoint tokenizer.
        std::fs::write(&tok, tiny_deepseek_tokenizer(&[])).unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), "T").unwrap();
        let resolve = |model_type: &str| {
            let cfg = serde_json::json!({ "model_type": model_type }).to_string();
            std::fs::write(dir.path().join("config.json"), cfg).unwrap();
            ChatFormatter::load("m", tok.to_str().unwrap()).unwrap()
        };
        let request = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
        for model_type in ["llama", "deepseek_v32"] {
            assert_eq!(resolve(model_type).unwrap().render(&request).unwrap(), "T");
        }
        assert!(resolve("inkling_mm_model").is_none());
        assert!(resolve("kimi_k3")
            .unwrap()
            .render(&request)
            .unwrap()
            .contains("<|open|>message"));
        assert_eq!(resolve("deepseek_v41").unwrap().render(&serde_json::json!({"messages":[{"role":"system","content":"S"},{"role":"user","content":"hi"}]})).unwrap(),
            "<｜begin▁of▁sentence｜><｜System｜>S<｜User｜>hi<｜Assistant｜></think>");
        assert_eq!(
            resolve("deepseek_v4").unwrap().render(&request).unwrap(),
            "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>"
        );
    }

    /// SGLang's text-only path refuses images, but routing still needs a DeepSeek
    /// chat's tokens: an image chat renders with its placeholder instead of
    /// omitting local routing tokens.
    #[test]
    fn deepseek_image_chat_encodes_for_routing() {
        let dir = tempfile::tempdir().unwrap();
        let tok = dir.path().join("tokenizer.json");
        // The tiny tokenizer, declaring DeepSeek's image placeholder and recipe tokens.
        const PLACEHOLDER: u32 = 257;
        std::fs::write(
            &tok,
            tiny_deepseek_tokenizer(&[(PLACEHOLDER, MEDIA_TOKENS[0])]),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"deepseek_v41"}"#,
        )
        .unwrap();
        let formatter = ChatFormatter::load("m", tok.to_str().unwrap())
            .unwrap()
            .expect("DeepSeek-V4.1 formatter");
        let (tokenizer, _) = adapter::load_with(
            tok.to_str().unwrap(),
            crate::config::TokenizerConfig::default(),
        )
        .unwrap();
        let image_chat = serde_json::json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
        ]}]});
        let ids = formatter
            .encode_for_routing(&tokenizer, &image_chat)
            .expect("image chat renders for routing");
        assert!(!ids.is_empty());
        for detail in ["original", "default"] {
            let converted = crate::protocol::responses::to_chat(
                serde_json::json!({"model": "m", "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": "https://example.com/a.png", "detail": detail}
                ]}]}),
                false,
            ).unwrap();
            assert_eq!(
                formatter
                    .encode_for_routing(&tokenizer, &converted.chat)
                    .unwrap(),
                ids
            );
            assert_eq!(
                converted.chat["messages"][0]["content"][1]["image_url"]["detail"],
                detail
            );
        }
        // Deterministic, so every turn and every router hashes it the same way.
        assert_eq!(
            formatter
                .encode_for_routing(&tokenizer, &image_chat)
                .unwrap(),
            ids
        );
        // The placeholder is followed by the image's identity tag, so the same
        // text with another image differs from the placeholder on, and only there.
        let other_chat = serde_json::json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}}
        ]}]});
        let other = formatter
            .encode_for_routing(&tokenizer, &other_chat)
            .unwrap();
        let at = ids
            .iter()
            .position(|&id| id == PLACEHOLDER)
            .expect("one placeholder");
        assert_eq!(ids.iter().filter(|&&id| id == PLACEHOLDER).count(), 1);
        assert_eq!(other.len(), ids.len());
        assert_eq!(other[..=at], ids[..=at]);
        let tag = at + 1..at + 1 + MEDIA_TAG_LEN;
        assert_eq!(ids[tag.start], MEDIA_TAG_MARK, "the tag is marked");
        assert_ne!(other[tag.clone()], ids[tag.clone()]);
        assert_eq!(other[tag.end..], ids[tag.end..]);
        // Token counts see the prompt as the engine renders it: no tag.
        let counted = formatter.encode(&tokenizer, &image_chat).unwrap();
        assert_eq!(counted.len() + MEDIA_TAG_LEN, ids.len());
        assert!(!counted.contains(&MEDIA_TAG_MARK));
        assert_eq!(counted[..=at], ids[..=at]);
        assert_eq!(counted[at + 1..], ids[tag.end..]);
        assert_eq!(counted, formatter.encode(&tokenizer, &other_chat).unwrap());
        // Video is still refused (and falls back as before).
        let video_chat = serde_json::json!({"messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}
        ]}]});
        assert!(formatter.encode(&tokenizer, &video_chat).is_err());
    }

    #[test]
    fn glm_vlm_image_chat_encodes_for_routing() {
        let dir = tempfile::tempdir().unwrap();
        let tok = dir.path().join("tokenizer.json");
        const PLACEHOLDER: u32 = 257;
        let mut json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string("tests/fixtures/tiny_tokenizer.json").unwrap(),
        )
        .unwrap();
        json["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": PLACEHOLDER, "content": "<|image|>", "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
            }));
        std::fs::write(&tok, serde_json::to_vec(&json).unwrap()).unwrap();
        let template = "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>\
            {% for m in messages %}<|{{ m.role }}|>\
            {% if m.content is string %}{{ m.content }}{% else %}\
            {% for item in m.content %}\
            {% if item.type == 'text' %}{{ item.text }}\
            {% elif item.type in ['image', 'image_url'] %}<|image|>{% endif %}\
            {% endfor %}{% endif %}{% endfor %}";
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_vec(&serde_json::json!({"chat_template": template})).unwrap(),
        )
        .unwrap();
        let formatter = ChatFormatter::load("m", tok.to_str().unwrap())
            .unwrap()
            .expect("GLM VLM formatter");
        let (tokenizer, _) = adapter::load_with(
            tok.to_str().unwrap(),
            crate::config::TokenizerConfig::default(),
        )
        .unwrap();
        let image_chat = serde_json::json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            {"type": "text", "text": "look"}
        ]}]});
        let ids = formatter
            .encode_for_routing(&tokenizer, &image_chat)
            .expect("GLM VLM image chat renders for routing");
        let other_chat = serde_json::json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}},
            {"type": "text", "text": "look"}
        ]}]});
        let other = formatter
            .encode_for_routing(&tokenizer, &other_chat)
            .unwrap();
        let at = ids
            .iter()
            .position(|&id| id == PLACEHOLDER)
            .expect("one <|image|> placeholder");
        assert_eq!(ids.iter().filter(|&&id| id == PLACEHOLDER).count(), 1);
        assert_eq!(other.len(), ids.len());
        assert_eq!(other[..=at], ids[..=at]);
        let tag = at + 1..at + 1 + MEDIA_TAG_LEN;
        assert_eq!(ids[tag.start], MEDIA_TAG_MARK);
        assert_ne!(other[tag.clone()], ids[tag.clone()]);
        assert_eq!(other[tag.end..], ids[tag.end..]);
        let counted = formatter.encode(&tokenizer, &image_chat).unwrap();
        assert_eq!(counted.len() + MEDIA_TAG_LEN, ids.len());
        assert!(!counted.contains(&MEDIA_TAG_MARK));
        assert_eq!(counted, formatter.encode(&tokenizer, &other_chat).unwrap());
        let video_chat = serde_json::json!({"messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}
        ]}]});
        assert!(formatter
            .encode_for_routing(&tokenizer, &video_chat)
            .is_err());

        let m3_dir = tempfile::tempdir().unwrap();
        let m3_tok = m3_dir.path().join("tokenizer.json");
        std::fs::copy("tests/fixtures/tiny_tokenizer.json", &m3_tok).unwrap();
        std::fs::write(
            m3_dir.path().join("config.json"),
            r#"{"model_type":"minimax_m3_vl"}"#,
        )
        .unwrap();
        let m3_template = "<mm:think>{% for m in messages %}<|{{ m.role }}|>\
            {% if m.content is string %}{{ m.content }}{% else %}\
            {% for item in m.content %}\
            {% if item.type == 'text' %}{{ item.text }}\
            {% elif item.type == 'image' %}]<]image[>[{% endif %}\
            {% endfor %}{% endif %}{% endfor %}";
        std::fs::write(
            m3_dir.path().join("tokenizer_config.json"),
            serde_json::to_vec(&serde_json::json!({"chat_template": m3_template})).unwrap(),
        )
        .unwrap();
        let m3 = ChatFormatter::load("m3", m3_tok.to_str().unwrap())
            .unwrap()
            .expect("MiniMax-M3 formatter");
        assert!(!m3.renders_image_chat(&tokenizer));
        assert!(m3.encode(&tokenizer, &image_chat).is_err());
        assert!(m3.encode_for_routing(&tokenizer, &image_chat).is_err());
        assert!(m3.encode_for_routing(&tokenizer, &other_chat).is_err());
    }

    #[test]
    fn tag_images_follows_each_placeholder_with_its_image() {
        let ids = vec![1, 9, 2, 9, 3];
        let images = ["a".to_string(), "b".to_string()];
        let tagged = tag_images(ids.clone(), &[9], &images);
        assert_eq!(tagged.len(), ids.len() + 2 * MEDIA_TAG_LEN);
        assert_eq!(&tagged[..2], &[1, 9]);
        assert_eq!(tagged[2..2 + MEDIA_TAG_LEN], media_tag("a"));
        assert_eq!(&tagged[2 + MEDIA_TAG_LEN..4 + MEDIA_TAG_LEN], &[2, 9]);
        assert_eq!(
            tagged[4 + MEDIA_TAG_LEN..4 + 2 * MEDIA_TAG_LEN],
            media_tag("b")
        );
        assert_eq!(tagged.last(), Some(&3));
        assert_ne!(media_tag("a"), media_tag("b"));
        // Every tag opens with the marker and differs by its image.
        assert_eq!(media_tag("a")[0], MEDIA_TAG_MARK);
        assert_eq!(media_tag("b")[0], MEDIA_TAG_MARK);
        assert_ne!(media_tag("a")[1..], media_tag("b")[1..]);
        // A placeholder past the images, or no known placeholder, tags nothing.
        assert_eq!(
            tag_images(vec![9, 9], &[9], &images[..1]).len(),
            2 + MEDIA_TAG_LEN
        );
        assert_eq!(tag_images(ids.clone(), &[], &images), ids);
    }

    #[test]
    fn media_token_ids_come_from_added_tokens() {
        let json = serde_json::json!({"added_tokens": [
            {"id": 7, "content": "<｜begin▁of▁sentence｜>"},
            {"id": 128_815, "content": "<｜deepseek_image｜>"}
        ]});
        assert_eq!(media_token_ids(&json), [128_815]);
        assert!(media_token_ids(&serde_json::json!({})).is_empty());
    }

    #[test]
    fn invalid_chat_template_keeps_tokenizer_available() {
        let dir = tempfile::tempdir().unwrap();
        let tok = dir.path().join("tokenizer.json");
        std::fs::copy("tests/fixtures/tiny_tokenizer.json", &tok).unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"deepseek_v32"}"#,
        )
        .unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), "{% invalid %}").unwrap();
        let mut cfg = cfg();
        cfg.model.tokenizer_path = Some(tok.to_str().unwrap().to_owned());

        let reg = TokenizerRegistry::load_from_config(&cfg).unwrap();
        let tokenizer = reg.get(&cfg.model.id).unwrap();
        assert!(!adapter::encode(&tokenizer, "hello").unwrap().is_empty());
        assert!(!reg.has_chat_formatter(&cfg.model.id));
    }

    #[test]
    fn model_files_json_absent_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let tok = dir.path().join("tokenizer.json");
        std::fs::write(&tok, "{}").unwrap();
        assert!(adapter::ModelFiles::open(tok.to_str().unwrap())
            .json("tokenizer_config.json")
            .unwrap()
            .is_none());
    }

    /// `encode_chat` renders the template then tokenizes the result — and that
    /// token sequence differs from tokenizing the raw message content (the very
    /// reason raw-content hashing missed the engine's chat-templated blocks).
    #[test]
    fn encode_chat_renders_then_tokenizes() {
        let reg = TokenizerRegistry::default();
        reg.inner.insert(
            "tiny".into(),
            adapter::load("tests/fixtures/tiny_tokenizer.json").unwrap(),
        );
        let cfg = serde_json::json!({
            "chat_template": "{{ bos_token }}{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}",
            "bos_token": "<s>",
        });
        reg.attach_chat_template_for_test("tiny", &cfg);
        assert!(reg.has_chat_formatter("tiny"));

        let request = serde_json::json!({"messages": [{"role":"user","content":"hi"}]});
        let chat_ids = reg.encode_chat("tiny", &request).expect("encode_chat");
        assert!(!chat_ids.is_empty());

        let tok = reg.get("tiny").unwrap();
        let raw_ids = adapter::encode(&tok, "hi").unwrap();
        assert_ne!(
            chat_ids, raw_ids,
            "chat-templated tokens must differ from raw-content tokens"
        );

        // encode_chat is exactly tokenize(render(request)).
        let rendered = reg
            .formatters
            .get("tiny")
            .unwrap()
            .formatter
            .render(&request)
            .unwrap();
        assert_eq!(chat_ids, adapter::encode(&tok, &rendered).unwrap());
    }

    #[test]
    fn routing_tokenization_receives_tools_and_template_kwargs() {
        let reg = TokenizerRegistry::default();
        let tok = adapter::load("tests/fixtures/tiny_tokenizer.json").unwrap();
        reg.inner.insert("tiny".into(), Arc::clone(&tok));
        reg.attach_chat_template_for_test(
            "tiny",
            &serde_json::json!({
                "chat_template": "{{ tools[0].function.name }} {{ greeting }}"
            }),
        );
        let request = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "hello"}}],
            "chat_template_kwargs": {"greeting": "world"}
        });
        let tokens =
            prompt::request_tokens_for(&reg, &crate::discovery::ModelId("tiny".into()), &request)
                .expect("request tokenizes");
        assert_eq!(tokens.ids, adapter::encode(&tok, "hello world").unwrap());
    }

    #[test]
    fn encode_chat_none_without_template() {
        let reg = TokenizerRegistry::default();
        reg.inner.insert(
            "tiny".into(),
            adapter::load("tests/fixtures/tiny_tokenizer.json").unwrap(),
        );
        assert!(!reg.has_chat_formatter("tiny"));
        let request = serde_json::json!({"messages": [{"role":"user","content":"hi"}]});
        assert!(reg.encode_chat("tiny", &request).is_none());
    }

    /// A template that fails to render (here, one that calls `raise_exception`)
    /// makes `encode_chat` return `None`, so chat routing falls back to uncached
    /// routing without local prompt tokens rather than failing the request.
    #[test]
    fn encode_chat_none_on_render_failure() {
        let reg = TokenizerRegistry::default();
        reg.inner.insert(
            "tiny".into(),
            adapter::load("tests/fixtures/tiny_tokenizer.json").unwrap(),
        );
        reg.attach_chat_template_for_test(
            "tiny",
            &serde_json::json!({
                "chat_template": "{{ raise_exception('nope') }}",
                "bos_token": "<s>",
            }),
        );
        assert!(reg.has_chat_formatter("tiny"));
        let request = serde_json::json!({"messages": [{"role":"user","content":"hi"}]});
        assert!(
            reg.encode_chat("tiny", &request).is_none(),
            "a failing render must yield None so routing skips local prompt tokens"
        );
    }

    /// A slow chat render keeps the runtime serving: with ONE worker, an
    /// `encode_chat` from a spawned task must not keep another task's timer
    /// from firing, whatever task calls it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn slow_chat_encode_leaves_the_runtime_serving() {
        use crate::off_worker::test_support::{
            slow_chat_body, slow_template_dir, time_beside_a_timer,
        };
        use std::time::Duration;

        let dir = slow_template_dir();
        let mut config = cfg();
        config.model.tokenizer_path =
            Some(dir.path().join("tokenizer.json").to_str().unwrap().into());
        let registry = Arc::new(TokenizerRegistry::load_from_config(&config).unwrap());
        let body = slow_chat_body(
            |b| assert!(registry.encode_chat("tiny", b).is_some()),
            Duration::from_millis(400),
        );
        let (took, ticked_after) = time_beside_a_timer(move || async move {
            assert!(
                registry.encode_chat("tiny", &body).is_some(),
                "rendered nothing"
            );
        })
        .await;
        assert!(
            ticked_after < took / 2,
            "timer task waited {ticked_after:?} while the encode took {took:?}"
        );
    }

    /// A DeepSeek-V4.1 checkpoint's tokenizer files, with its real merges cut
    /// to a trained prefix (see `tests/scripts/generate_deepseek_v41_mini.py`).
    const DEEPSEEK_V41_MINI: &str = "tests/fixtures/deepseek_v41_mini/tokenizer.json";

    /// The router's tokenizer takes DeepSeek encodes over from the processor's HF
    /// one only where it is faster: with the L1 cache, or on fastokens. Every
    /// setting yields the same ids.
    #[test]
    fn deepseek_encodes_on_the_router_tokenizer_with_l1_or_fast() {
        use crate::config::TokenizerBackend::{Fast, Hf};
        let request = serde_json::json!({"messages": [
            {"role": "user", "content": "<｜User｜> 你好，世界 123456 'ſ 🚀"},
        ]});
        let mut ids = Vec::new();
        for (backend, l1_cache_mb, routed) in [
            (Hf, 0, false),
            (Hf, 64, true),
            (Fast, 0, true),
            (Fast, 64, true),
        ] {
            let mut cfg = cfg();
            cfg.model.tokenizer_path = Some(DEEPSEEK_V41_MINI.into());
            cfg.model.tokenizer.backend = backend;
            cfg.model.tokenizer.l1_cache_mb = l1_cache_mb;
            let registry = TokenizerRegistry::load_from_config(&cfg).unwrap();
            let entry = registry
                .formatters
                .get("tiny")
                .expect("a DeepSeek formatter");
            assert_eq!(
                entry.formatter.encodes_with_router_tokenizer(),
                routed,
                "{backend:?} l1={l1_cache_mb}"
            );
            ids.push(registry.encode_chat("tiny", &request).expect("prompt ids"));
        }
        assert!(ids.windows(2).all(|w| w[0] == w[1]), "{ids:?}");
    }

    /// A DeepSeek-V4.1 checkpoint loaded with the L1 cache encodes its chats
    /// through the router's tokenizer, so a follow-up turn reuses the earlier
    /// turns' segments instead of re-encoding the conversation.
    #[test]
    fn deepseek_chats_encode_through_the_l1_cache() {
        let mut cfg = cfg();
        cfg.model.tokenizer_path = Some(DEEPSEEK_V41_MINI.into());
        cfg.model.tokenizer.l1_cache_mb = 64;
        let registry = TokenizerRegistry::load_from_config(&cfg).unwrap();
        let long = "a message long enough for the segment cache ".repeat(8);
        let mut messages = vec![serde_json::json!({"role": "user", "content": long})];
        let first = serde_json::json!({"messages": messages.clone()});
        registry.encode_chat_for_routing("tiny", &first).unwrap();
        let (cached, _) = registry.stats().l1_tokens();
        messages.push(serde_json::json!({"role": "assistant", "content": long}));
        messages.push(serde_json::json!({"role": "user", "content": "and then?"}));
        let next = serde_json::json!({"messages": messages});
        registry.encode_chat_for_routing("tiny", &next).unwrap();
        assert!(
            registry.stats().l1_tokens().0 > cached,
            "the second turn must reuse the first turn's segments"
        );
    }

    #[test]
    fn deepseek_display_name_fallback_without_config_json() {
        let dir = tempfile::tempdir().unwrap();
        let tok_path = dir.path().join("tokenizer.json");
        std::fs::copy(DEEPSEEK_V41_MINI, &tok_path).unwrap();
        let tok_str = tok_path.to_str().unwrap();

        let formatter = ChatFormatter::load("DeepSeek-V4.1-Flash", tok_str)
            .unwrap()
            .expect("DeepSeek-V4.1 display name should detect formatter without config.json");
        assert_eq!(formatter.forwarding_scope(), ForwardingScope::AllText);
        assert!(formatter.processor().owns_tokenizer());
        assert!(ChatFormatter::load("Qwen3-0.6B", tok_str)
            .unwrap()
            .is_none());
    }
}
