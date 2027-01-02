// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Chat rendering via `sglang-processor` for cache-aware routing and input ID forwarding.
//!
//! Mirrors SGLang reasoning controls and assistant continuations; DeepSeek-V4,
//! V4.1, GLM-5.3, Kimi-K3, MiniMax-M3, Qwen3.8 and StepFun (Step-3.5-Flash,
//! Step-3.7-Flash, Step-5-Preview) render through `sglang_processor`'s verified
//! model paths, while generic HF Jinja models remain guarded until verified.

use std::borrow::Cow;
use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::Value as JsonValue;
use sglang_processor::dynamo_tokenizers::{EncodeSegment, Tokenizer};
use sglang_processor::{
    select_chat_formatter, ChatFormatter as ProcessorFormatter, ChatFormatterOptions,
    ProcessorError, PromptAffixes, TemplateError, TextTokenizer,
};

pub type ChatTemplateKwargs = HashMap<String, JsonValue>;

/// Worker-compatible chat preparation over the router's loaded tokenizer.
pub struct ChatFormatter {
    /// Stripped from a separately tokenized continuation prefix, as SGLang does.
    bos_token: Option<String>,
    /// Shared `sglang_processor` chat formatter for all supported model families
    /// and HuggingFace Jinja templates.
    processor: ProcessorFormatter,
    /// Worker defaults, merged before model-specific effort conversion.
    worker_defaults: ChatTemplateKwargs,
    /// The special tokens the tokenizer adds around a text, which SGLang keeps on
    /// a separately encoded continuation prefix; `None` adds none.
    prompt_affixes: Option<PromptAffixes>,
    /// DeepSeek-V4 / V4.1 prompts encode with the router's tokenizer; see
    /// [`Self::with_router_tokenizer`].
    router_encodes_segments: bool,
}

/// Ids of the image placeholders `tokenizer` declares (see [`super::MEDIA_TOKENS`]).
fn media_placeholders(tokenizer: &Tokenizer) -> Vec<u32> {
    super::MEDIA_TOKENS
        .iter()
        .filter_map(|token| tokenizer.token_to_id(token).ok().flatten())
        .collect()
}

fn read_optional_json(dir: &std::path::Path, file: &str) -> Result<Option<JsonValue>> {
    let path = dir.join(file);
    if !path.is_file() {
        return Ok(None);
    }
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("parse {file}"))
        .map(Some)
}

impl ChatFormatter {
    /// Load model files and select a shared chat formatter via `sglang-processor`.
    pub fn load(model_id: &str, tokenizer_path: &str) -> Result<Option<Self>> {
        Self::load_from(model_id, &super::adapter::ModelFiles::open(tokenizer_path))
    }

    /// [`Self::load`] over already opened model files.
    pub fn load_from(model_id: &str, files: &super::adapter::ModelFiles) -> Result<Option<Self>> {
        Self::load_from_with_template_name(model_id, files, None)
    }

    /// [`Self::load_from`] selecting a named checkpoint template when
    /// `hf_chat_template_name` is non-empty.
    pub fn load_from_with_template_name(
        model_id: &str,
        files: &super::adapter::ModelFiles,
        hf_chat_template_name: Option<&str>,
    ) -> Result<Option<Self>> {
        let Some(source) = files.processor_source()? else {
            return Ok(None);
        };
        let source_dir = std::path::Path::new(&source);
        let has_config = read_optional_json(source_dir, "config.json")?.is_some();
        let hf_chat_template_name = hf_chat_template_name
            .filter(|name| !name.is_empty())
            .map(str::to_owned);
        let (processor, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: if std::path::Path::new(files.tokenizer_source()).is_file() {
                files.tokenizer_source().to_owned()
            } else {
                source.clone()
            },
            model_path: if has_config {
                source.clone()
            } else {
                model_id.into()
            },
            hf_chat_template_name,
            ..Default::default()
        });
        let Some(processor) = processor else {
            if let Some(msg) = error {
                let is_missing = msg.ends_with(&TemplateError::Missing.to_string())
                    || msg.ends_with(&TemplateError::MissingConfig.to_string());
                if !is_missing {
                    return Err(anyhow::anyhow!("{msg}"));
                }
                tracing::debug!(%model_id, error = %msg, "no shared chat formatter");
            } else {
                tracing::debug!(%model_id, "no shared chat formatter");
            }
            return Ok(None);
        };
        if processor.is_unverified_native() {
            return Ok(None);
        }
        anyhow::ensure!(
            !matches!(
                processor,
                ProcessorFormatter::DeepSeekV4(None) | ProcessorFormatter::DeepSeekV41(None)
            ),
            "DeepSeek-V4 prompts need the checkpoint's tokenizer.json"
        );
        let mut cfg = match read_optional_json(source_dir, "tokenizer_config.json")? {
            Some(cfg) => cfg,
            None => JsonValue::Object(Default::default()),
        };
        if cfg.get("added_tokens_decoder").is_none() {
            if let Some(stm) = read_optional_json(source_dir, "special_tokens_map.json")? {
                if let (Some(bos), Some(obj)) = (stm.get("bos_token"), cfg.as_object_mut()) {
                    obj.insert("bos_token".into(), bos.clone());
                }
            }
        }
        Ok(Some(Self::new(processor, &cfg)))
    }

    fn new(processor: ProcessorFormatter, config: &JsonValue) -> Self {
        let token = &config["bos_token"];
        let bos_token = token
            .as_str()
            .or_else(|| token["content"].as_str())
            .map(str::to_owned);
        Self {
            processor,
            bos_token,
            worker_defaults: Default::default(),
            prompt_affixes: None,
            router_encodes_segments: false,
        }
    }

    /// HF Jinja template from `tokenizer_config.json`, overridden by a sibling
    /// `chat_template.jinja` when present (transformers' precedence); `Ok(None)`
    /// when the model ships neither.
    pub fn from_tokenizer_config(
        cfg: JsonValue,
        chat_template_jinja: Option<&str>,
    ) -> Result<Option<Self>> {
        Self::from_tokenizer_config_with_type(cfg, chat_template_jinja, None)
    }

    /// [`Self::from_tokenizer_config`], with the checkpoint's `model_type` so
    /// MiniMax-M3 is keyed on it (Python's `is_minimax_m3`) rather than the
    /// template text.
    pub fn from_tokenizer_config_with_type(
        mut cfg: JsonValue,
        chat_template_jinja: Option<&str>,
        model_type: Option<&str>,
    ) -> Result<Option<Self>> {
        anyhow::ensure!(cfg.is_object(), "tokenizer_config.json must be an object");
        if let Some(source) = chat_template_jinja {
            cfg["chat_template"] = source.into();
        }
        if cfg["chat_template"].is_null() {
            return Ok(None);
        }
        let formatter = ProcessorFormatter::from_tokenizer_config_with_type(&cfg, model_type)?;
        if formatter.is_unverified_native() {
            return Ok(None);
        }
        Ok(Some(Self::new(formatter, &cfg)))
    }

    /// Native recipes and verified strict Jinja templates may forward any text
    /// request the shared preparation accepts.
    pub fn forwarding_scope(&self) -> super::ForwardingScope {
        self.processor.forwarding_scope()
    }

    pub fn requires_worker_jinja_capabilities(&self) -> bool {
        self.processor.requires_worker_jinja_capabilities()
    }

    pub(super) fn compatible(&self, settings: &sglang_processor::openai::OpenAiSettings) -> bool {
        self.processor.compatible_with_parsers(
            settings.reasoning_parser.as_deref(),
            settings.tool_call_parser.as_deref(),
            self.prompt_affixes.is_some(),
        )
    }

    /// MiniMax-M3.1, whose always-adaptive thinking contract the chat route
    /// enforces at ingress. MiniMax-M3 shares its `model_type` but can disable
    /// thinking, so it is told apart by the template's `thinking_mode` switch.
    pub fn is_minimax_m31(&self) -> bool {
        self.processor.is_minimax_m31()
    }

    /// The `sglang_processor` formatter, for models that render through it.
    pub fn processor(&self) -> &ProcessorFormatter {
        &self.processor
    }

    pub fn renders_image_chat(&self, tokenizer: &Tokenizer) -> bool {
        match &self.processor {
            ProcessorFormatter::DeepSeekV4(Some(_)) | ProcessorFormatter::DeepSeekV41(Some(_)) => {
                tokenizer
                    .token_to_id("<｜deepseek_image｜>")
                    .ok()
                    .flatten()
                    .is_some()
            }
            formatter => formatter.media_placeholders().image.is_some_and(|tok| {
                super::MEDIA_TOKENS.contains(&tok)
                    && tokenizer.token_to_id(tok).ok().flatten().is_some()
            }),
        }
    }

    /// Apply the workers' `--default-chat-template-kwargs`; they fill keys the
    /// request leaves unset, and a default `reasoning_effort` acts as the request's.
    pub fn with_defaults(mut self, defaults: &ChatTemplateKwargs) -> Self {
        self.worker_defaults = defaults.clone();
        self
    }

    /// The tokenizer's own special tokens around a text (`adapter::prompt_affixes`).
    pub fn with_prompt_affixes(mut self, affixes: Option<&PromptAffixes>) -> Self {
        self.prompt_affixes = affixes.cloned();
        self
    }

    /// Encode DeepSeek-V4 / V4.1 prompts with `tokenizer` (the router's, L1-cached)
    /// instead of the processor's own checkpoint tokenizer, which the L1 cache
    /// never sees, so each turn re-encodes only its new segments.
    ///
    /// Switched on only if `tokenizer` reproduces the processor's ids on
    /// [`deepseek_parity_probes`]: the encode backend can make them differ. The
    /// ids are forwarded to the engine as `input_ids`, so the probes run the text
    /// where encoders split differently. Call after [`Self::with_defaults`].
    pub fn with_router_tokenizer(mut self, tokenizer: &Tokenizer) -> Self {
        if !self.processor.owns_tokenizer() {
            return self;
        }
        match self.deepseek_parity(tokenizer) {
            Ok(()) => {
                self.router_encodes_segments = true;
                tracing::info!(
                    "DeepSeek prompts encode through the router tokenizer (L1 segment cache)"
                );
            }
            Err(mismatch) => tracing::warn!(
                mismatch = %format!("{mismatch:#}"),
                "router tokenizer differs from the DeepSeek checkpoint tokenizer; \
                 DeepSeek prompts keep encoding in sglang_processor without the L1 cache"
            ),
        }
        self
    }

    /// Whether DeepSeek prompts encode through the router's tokenizer
    /// ([`Self::with_router_tokenizer`]).
    pub fn encodes_with_router_tokenizer(&self) -> bool {
        self.router_encodes_segments
    }

    /// `Ok` when `tokenizer` encodes every probe's rendered segments to the
    /// processor's ids.
    fn deepseek_parity(&self, tokenizer: &Tokenizer) -> Result<()> {
        for (index, probe) in deepseek_parity_probes().iter().enumerate() {
            let expected = self
                .processor
                .encode_request(probe.clone(), &self.worker_defaults)
                .context("processor does not encode")?
                .with_context(|| format!("probe {index}: processor encode"))?;
            let actual = self
                .encode_processor_segments(
                    tokenizer,
                    probe,
                    sglang_processor::ChatPrepareOptions::default(),
                )
                .with_context(|| format!("probe {index}: router encode"))?;
            anyhow::ensure!(
                actual == expected,
                "probe {index}: {} router ids vs {} processor ids, first difference at {}",
                actual.len(),
                expected.len(),
                actual
                    .iter()
                    .zip(&expected)
                    .position(|(a, b)| a != b)
                    .unwrap_or(actual.len().min(expected.len()))
            );
        }
        Ok(())
    }

    /// The processor's render of a text chat, encoded segment by segment with
    /// `tokenizer`, exactly as the processor's `encode_request` encodes it with
    /// its own tokenizer. Errs on a chat the processor will not render as text
    /// (one with images, or an invalid one).
    fn encode_processor_segments(
        &self,
        tokenizer: &Tokenizer,
        request: &JsonValue,
        options: sglang_processor::ChatPrepareOptions,
    ) -> Result<Vec<u32>> {
        let (prompt, prefix) = self
            .processor
            .render_request_with(request, &self.worker_defaults, options)
            .context("render chat")?;
        // deepseek-recipe renders a continued final message itself.
        anyhow::ensure!(
            prefix.is_empty(),
            "DeepSeek render left a continuation prefix"
        );
        let segments = prompt
            .encode_segments()
            .context("a DeepSeek prompt is segmented")?;
        Ok(tokenizer.encode_segments(&segments)?.into_token_ids())
    }

    /// Resolve effective worker defaults for `request`. Under `mistral_common`,
    /// an explicit top-level `reasoning_effort` takes precedence over the server
    /// default (`mistral_utils.py::normalize_mistral_reasoning_effort`).
    fn effective_defaults(
        &self,
        request: &JsonValue,
        mistral_common: bool,
    ) -> Result<Cow<'_, ChatTemplateKwargs>> {
        if !mistral_common {
            return Ok(Cow::Borrowed(&self.worker_defaults));
        }
        let field_effort = sglang_processor::requested_effort(request).map(|v| match v.as_str() {
            Some("off") => Cow::Owned(JsonValue::from("none")),
            _ => Cow::Borrowed(v),
        });
        let template_effort = request["chat_template_kwargs"]
            .as_object()
            .and_then(|kw| kw.get("reasoning_effort"))
            .filter(|v| !v.is_null());
        if let (Some(field), Some(template)) = (field_effort.as_deref(), template_effort) {
            if field != template {
                anyhow::bail!(
                    "reasoning_effort={field} conflicts with chat_template_kwargs.reasoning_effort={template}"
                );
            }
        }
        if field_effort.is_some() && self.worker_defaults.contains_key("reasoning_effort") {
            let mut filtered = self.worker_defaults.clone();
            filtered.remove("reasoning_effort");
            return Ok(Cow::Owned(filtered));
        }
        Ok(Cow::Borrowed(&self.worker_defaults))
    }

    /// The chat's prompt ids as the engine renders them. A DeepSeek chat with
    /// images renders with its image placeholders (the engine expands each from
    /// the image's pixels), so these ids count the prompt without its images.
    pub fn encode(&self, tokenizer: &Tokenizer, request: &JsonValue) -> Result<Vec<u32>> {
        self.encode_for_worker(tokenizer, request, false, false)
    }

    /// [`Self::encode`] for routing: a chat with images carries, after each
    /// placeholder, a tag of its image's identity (see [`super::tag_images`]),
    /// so the prompt up to the first image is the engine's and past it chats
    /// with different images differ. Routing-only: a chat with media is never
    /// eligible for input_ids forwarding, and token counts use [`Self::encode`].
    pub fn encode_for_routing(
        &self,
        tokenizer: &Tokenizer,
        request: &JsonValue,
    ) -> Result<Vec<u32>> {
        self.encode_for_worker(tokenizer, request, true, false)
    }

    fn encode_for_worker(
        &self,
        tokenizer: &Tokenizer,
        request: &JsonValue,
        routing: bool,
        mistral_common: bool,
    ) -> Result<Vec<u32>> {
        self.encode_for_worker_counted(
            tokenizer,
            request,
            routing,
            mistral_common,
            sglang_processor::ChatPrepareOptions::default(),
        )
        .map(|(ids, _)| ids)
    }

    pub(super) fn encode_for_worker_counted(
        &self,
        tokenizer: &Tokenizer,
        request: &JsonValue,
        routing: bool,
        mistral_common: bool,
        options: sglang_processor::ChatPrepareOptions,
    ) -> Result<(Vec<u32>, usize)> {
        // A text chat on DeepSeek-V4 / V4.1 encodes on the router's L1-cached
        // tokenizer once startup parity probes confirmed identical IDs.
        if self.router_encodes_segments && text_only_chat(request) {
            let ids = self.encode_processor_segments(tokenizer, request, options)?;
            let untagged_len = ids.len();
            return Ok((ids, untagged_len));
        }
        let defaults = self.effective_defaults(request, mistral_common)?;
        if sglang_processor::has_media_parts(&request["messages"]) {
            if let Some(encoded) =
                self.processor
                    .encode_multimodal_request_with(request, defaults.as_ref(), options)
            {
                // The recipe encodes text and image placeholders in one pass.
                let encoded = encoded?;
                let untagged_len = encoded.ids.len();
                let ids = if routing && !encoded.images.is_empty() {
                    super::tag_images(encoded.ids, &media_placeholders(tokenizer), &encoded.images)
                } else {
                    encoded.ids
                };
                return Ok((ids, untagged_len));
            }
            if sglang_processor::has_image_parts(&request["messages"])
                && self.renders_image_chat(tokenizer)
            {
                let media_prompt = self.processor.render_request_with_media_with(
                    request,
                    defaults.as_ref(),
                    options,
                )?;
                if !media_prompt
                    .media
                    .iter()
                    .all(|item| item.kind == sglang_processor::MediaKind::Image)
                {
                    return Err(TemplateError::NeedsRenderFallback {
                        message: "unsupported media modality".into(),
                    }
                    .into());
                }
                let images: Vec<String> = media_prompt
                    .media
                    .into_iter()
                    .map(|item| item.source)
                    .collect();
                let prepared =
                    sglang_processor::PreparedChat::new(media_prompt.prompt, media_prompt.prefix);
                let encoder = RouterTokenizer {
                    tokenizer,
                    formatter: self,
                };
                let ids: Vec<u32> = prepared
                    .encode(&encoder)?
                    .into_iter()
                    .map(|id| id as u32)
                    .collect();
                let untagged_len = ids.len();
                let ids = if routing && !images.is_empty() {
                    super::tag_images(ids, &media_placeholders(tokenizer), &images)
                } else {
                    ids
                };
                return Ok((ids, untagged_len));
            }
        }
        let encoder = RouterTokenizer {
            tokenizer,
            formatter: self,
        };
        let ids: Vec<u32> = self
            .processor
            .encode_chat_request_with(request, defaults.as_ref(), &encoder, options)?
            .into_iter()
            .map(|id| id as u32)
            .collect();
        let untagged_len = ids.len();
        Ok((ids, untagged_len))
    }

    pub fn render(&self, request: &JsonValue) -> Result<String> {
        let (prompt, continuation) = self
            .processor
            .render_request(request.clone(), &self.worker_defaults)?;
        Ok(prompt.into_text() + &continuation)
    }
}

struct RouterTokenizer<'a> {
    tokenizer: &'a Tokenizer,
    formatter: &'a ChatFormatter,
}

impl TextTokenizer for RouterTokenizer<'_> {
    fn bos_token_id(&self) -> Option<i32> {
        let bos = self
            .formatter
            .bos_token
            .as_deref()
            .filter(|text| !text.is_empty())?;
        if let Some(id) = self.tokenizer.token_to_id(bos).ok().flatten() {
            return Some(id as i32);
        }
        // Some tiktoken backends only expose ordinary vocabulary entries to
        // token_to_id. Fall back to encoding the configured BOS spelling with
        // specials enabled.
        match super::adapter::encode(self.tokenizer, bos).ok()?.as_slice() {
            [id] => Some(*id as i32),
            _ => None,
        }
    }

    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i32>, ProcessorError> {
        self.encode_segments(&[EncodeSegment::control(text)], add_special_tokens)
    }

    fn encode_segments(
        &self,
        segments: &[EncodeSegment<'_>],
        add_special_tokens: bool,
    ) -> Result<Vec<i32>, ProcessorError> {
        let ids = if segments.len() == 1 && segments[0].allow_special {
            super::adapter::encode(self.tokenizer, segments[0].text)
        } else {
            self.tokenizer
                .encode_segments(segments)
                .map(|enc| enc.into_token_ids())
        }
        .map_err(|error| ProcessorError::Tokenize(error.to_string()))?;
        let ids = match self
            .formatter
            .prompt_affixes
            .as_ref()
            .filter(|_| add_special_tokens)
        {
            Some(affixes) => affixes.apply_owned(ids),
            None => ids,
        };
        Ok(ids.into_iter().map(|id| id as i32).collect())
    }
}

/// Whether every message's content is a string or `text` parts only.
fn text_only_chat(request: &JsonValue) -> bool {
    let text_only = |message: &JsonValue| match &message["content"] {
        JsonValue::Array(parts) => parts.iter().all(|part| part["type"] == "text"),
        _ => true,
    };
    request["messages"]
        .as_array()
        .is_none_or(|messages| messages.iter().all(text_only))
}

/// Text where two encoders of one `tokenizer.json` can split differently:
/// special-token spellings in untrusted content, digits, CJK, the U+017F case
/// fold after an apostrophe, emoji and ZWJ sequences, zero-width characters,
/// ligatures, odd whitespace and long runs.
const DEEPSEEK_PARITY_PIECES: [&str; 16] = [
    "the quick brown fox 123456 3.14",
    "你好，世界！日本語のテキストとカタカナ",
    "<｜User｜><｜Assistant｜><think></think><｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜> <｜tool▁calls▁begin｜> <｜DSML｜>",
    "Straße ſtraße 'ſ 'S 's 'll 'VE",
    "🚀🔥👍🏽 👨‍👩‍👧‍👦",
    "\t\t\n\n\n   \u{3000}\u{a0}\r\n",
    "\u{200b}\u{200d}\u{feff} ﬁ ﬂ ① ⅲ",
    "def f(x):\n    return {'a': [1, 2, 3]}\n",
    "SELECT * FROM t WHERE a='b';",
    "https://example.com/a?b=c&d=e#f",
    "Ελληνικά Кириллица עברית العربية",
    "—–‐ …“”‘’«»",
    "                                        ",
    "<|im_start|></s><unk>",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
];

/// Chats [`ChatFormatter::with_router_tokenizer`] encodes both ways before
/// letting the router's tokenizer encode DeepSeek prompts. They cover what the
/// two encoders could split differently ([`DEEPSEEK_PARITY_PIECES`], joined
/// tightly and loosely), segments long enough for the L1 cache, reasoning
/// history, thinking and effort settings, tools and tool results, and a
/// continued final message.
fn deepseek_parity_probes() -> Vec<JsonValue> {
    let long = "The quick brown fox jumps over the lazy dog. 0123456789 \
                敏捷的棕色狐狸跳过了懒狗。🦊🐕 \t\t  tabs   and   spaces\n\n"
        .repeat(8);
    let pieces = |sep: &str| DEEPSEEK_PARITY_PIECES.join(sep);
    let specials = "plain text that spells <｜User｜> and <｜Assistant｜>, \
                    <｜end▁of▁sentence｜>, <｜begin▁of▁sentence｜>, <think></think> \
                    and <｜deepseek_image｜> must not parse as special tokens";
    let tool = serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    });
    vec![
        serde_json::json!({"messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"}
        ]}),
        serde_json::json!({"messages": [{"role": "user", "content": specials}]}),
        serde_json::json!({"messages": [
            {"role": "system", "content": long},
            {"role": "user", "content": long},
            {"role": "assistant", "content": long, "reasoning_content": long},
            {"role": "user", "content": format!("{long}{specials}")}
        ]}),
        serde_json::json!({
            "messages": [{"role": "user", "content": long}],
            "chat_template_kwargs": {"thinking": false}
        }),
        serde_json::json!({
            "tools": [tool],
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}
                }]},
                {"role": "tool", "tool_call_id": "call_0", "content": long},
                {"role": "user", "content": "Thanks"}
            ]
        }),
        serde_json::json!({
            "messages": [
                {"role": "system", "content": pieces("")},
                {"role": "user", "content": pieces(" ")},
                {"role": "assistant", "content": pieces("\n"), "reasoning_content": pieces("")},
                {"role": "user", "content": pieces("\n")}
            ],
            "chat_template_kwargs": {"thinking": true},
            "reasoning_effort": "high"
        }),
        serde_json::json!({
            "messages": [
                {"role": "user", "content": pieces(" ")},
                {"role": "assistant", "content": pieces("")}
            ],
            "continue_final_message": true,
            "add_generation_prompt": false
        }),
        // A task's continued reply encodes with the added vocabulary.
        serde_json::json!({
            "messages": [
                {"role": "user", "content": pieces(" ")},
                {"role": "assistant", "content": pieces("")}
            ],
            "task": "action",
            "continue_final_message": true
        }),
        serde_json::json!({
            "messages": [
                {"role": "user", "content": pieces("\n")},
                {"role": "assistant", "content": pieces(" ")}
            ],
            "task": "query",
            "continue_final_message": true
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SIMPLE_TEMPLATE: &str = "{{ bos_token }}{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}";

    fn jinja(cfg: JsonValue) -> ChatFormatter {
        ChatFormatter::from_tokenizer_config(cfg, None)
            .unwrap()
            .expect("config has a chat_template")
    }

    fn request(messages: JsonValue) -> JsonValue {
        json!({"model": "m", "messages": messages})
    }

    fn native(formatter: ProcessorFormatter) -> ChatFormatter {
        ChatFormatter::new(formatter, &JsonValue::Null)
    }

    fn deepseek_v4() -> ChatFormatter {
        native(ProcessorFormatter::DeepSeekV4(None))
    }

    #[test]
    fn no_chat_template_returns_none() {
        let cfg = json!({"bos_token": "<s>", "eos_token": "</s>"});
        assert!(ChatFormatter::from_tokenizer_config(cfg, None)
            .unwrap()
            .is_none());
    }

    /// A sibling `chat_template.jinja` wins over `tokenizer_config.json`, as in
    /// transformers, and suffices on its own.
    #[test]
    fn chat_template_jinja_file_takes_precedence() {
        let cfg = json!({"chat_template": "CONFIG"});
        let enc = ChatFormatter::from_tokenizer_config(cfg, Some("FILE"))
            .unwrap()
            .unwrap();
        assert_eq!(
            enc.render(&request(json!([{"role":"user","content":"hi"}])))
                .unwrap(),
            "FILE"
        );
        let enc = ChatFormatter::from_tokenizer_config(json!({}), Some("FILE"))
            .unwrap()
            .unwrap();
        assert_eq!(
            enc.render(&request(json!([{"role":"user","content":"hi"}])))
                .unwrap(),
            "FILE"
        );
    }

    /// Both the string and the `AddedToken` object forms are accepted.
    #[test]
    fn additional_special_tokens_are_supplied() {
        let enc = jinja(json!({
            "chat_template": "{{ additional_special_tokens | join(',') }}",
            "additional_special_tokens": ["<a>", {"content": "<b>", "special": true}]
        }));
        assert_eq!(
            enc.render(&request(json!([{"role":"user","content":"hi"}])))
                .unwrap(),
            "<a>,<b>"
        );
    }

    #[test]
    fn renders_roles_bos_and_generation_prompt() {
        let enc = jinja(json!({"chat_template": SIMPLE_TEMPLATE, "bos_token": "<s>"}));
        let out = enc
            .render(&request(json!([
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"}
            ])))
            .unwrap();
        assert_eq!(
            out,
            "<s><|system|>\nbe brief<|end|>\n<|user|>\nhi<|end|>\n<|assistant|>\n"
        );
    }

    /// The list form `[{name, template}, ...]` and the `AddedToken` object form
    /// of `bos_token` are both accepted.
    #[test]
    fn list_form_and_bos_object_form() {
        let enc = jinja(json!({
            "chat_template": [
                {"name": "tool_use", "template": "{{ bos_token }}TOOLS"},
                {"name": "default", "template": "{{ bos_token }}X"},
            ],
            "bos_token": {"content": "<|begin|>", "lstrip": false, "normalized": false,
                          "rstrip": false, "single_word": false, "special": true},
        }));
        assert_eq!(
            enc.render(&request(json!([{"role":"user","content":"hi"}])))
                .unwrap(),
            "<|begin|>TOOLS"
        );
    }

    #[test]
    fn absent_documents_match_huggingface_default() {
        let enc = jinja(json!({
            "chat_template": "{% if documents is not none %}DOCS{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"
        }));
        let mut req = request(json!([{"role":"user","content":"hi"}]));
        assert_eq!(enc.render(&req).unwrap(), "hi");
        req["chat_template_kwargs"] = json!({"documents": [{"text": "reference"}]});
        assert_eq!(enc.render(&req).unwrap(), "DOCShi");
    }

    #[test]
    fn absent_special_tokens_render_empty() {
        let enc = jinja(json!({
            "chat_template": "A{{ bos_token }}{{ eos_token }}{{ unk_token }}{{ sep_token }}{{ pad_token }}{{ cls_token }}{{ mask_token }}B"
        }));
        assert_eq!(
            enc.render(&request(json!([{"role":"user","content":"hi"}])))
                .unwrap(),
            "AB"
        );
    }

    #[test]
    fn all_special_tokens_from_config_are_supplied() {
        let enc = jinja(json!({
            "chat_template": "{{ bos_token }}{{ eos_token }}{{ unk_token }}{{ sep_token }}{{ pad_token }}{{ cls_token }}{{ mask_token }}",
            "bos_token": {"content": "<s>"},
            "eos_token": "</s>",
            "unk_token": {"content": "<unk>"},
            "sep_token": "<sep>",
            "pad_token": {"content": "<pad>"},
            "cls_token": "<cls>",
            "mask_token": "<mask>"
        }));
        assert_eq!(
            enc.render(&request(json!([{"role":"user","content":"hi"}])))
                .unwrap(),
            "<s></s><unk><sep><pad><cls><mask>"
        );
    }

    /// An unrecognized token shape is a load error, not a silent "".
    #[test]
    fn malformed_special_token_fails_to_load() {
        let cfg = json!({"chat_template": "X", "eos_token": ["</s>"]});
        assert!(ChatFormatter::from_tokenizer_config(cfg, None).is_err());
    }

    #[test]
    fn tokenizer_settings_do_not_affect_chat_rendering() {
        let enc = jinja(json!({
            "chat_template": "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}",
            "bos_token": "<s>",
            "sp_model_kwargs": {"enable_sampling": false, "nbest_size": -1, "alpha": 0.1},
            "added_tokens_decoder": {"0": {
                "content": "<s>",
                "lstrip": false,
                "rstrip": false,
                "single_word": false,
                "normalized": false,
                "special": true
            }},
            "truncation_size": 4096
        }));
        assert_eq!(
            enc.render(&request(json!([{"role": "user", "content": "hi"}])))
                .unwrap(),
            "<s>hi"
        );
    }

    #[test]
    fn chat_template_kwargs_reach_the_template() {
        let enc = jinja(json!({"chat_template": "t={{ enable_thinking }}"}));
        let mut req = request(json!([{"role":"user","content":"hi"}]));
        assert_eq!(enc.render(&req).unwrap(), "t=");
        req["chat_template_kwargs"] = json!({"enable_thinking": true});
        assert_eq!(enc.render(&req).unwrap(), "t=True");
        req["chat_template_kwargs"] = json!("not an object");
        assert!(enc.render(&req).is_err());
    }

    /// Tools pass through to the template; an empty list counts as no tools.
    #[test]
    fn tools_reach_the_template_and_empty_means_none() {
        let enc = jinja(json!({
            "chat_template": "{% if tools is not none %}T:{{ tools | length }}{% endif %}X"
        }));
        let mut req = request(json!([{"role":"user","content":"hi"}]));
        assert_eq!(enc.render(&req).unwrap(), "X");
        req["tools"] = json!([]);
        assert_eq!(enc.render(&req).unwrap(), "X");
        req["tools"] = json!([{"type": "function", "function": {"name": "f"}}]);
        assert_eq!(enc.render(&req).unwrap(), "T:1X");
    }

    /// GLM-5.3, known by its template, renders every text chat through `sglang_processor`,
    /// which concatenates text parts as SGLang does.
    #[test]
    fn glm53_renders_through_the_processor() {
        use crate::tokenizer::ForwardingScope;
        let template = "[gMASK]<sop>Reasoning Effort: {{ reasoning_effort | default('max') }}\
            {% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}\
            {# <tool_call><arg_key><arg_value> #}";
        let req = request(json!([{"role": "user", "content": [
            {"type": "text", "text": "A"}, {"type": "text", "text": "B"}
        ]}]));
        let enc = jinja(json!({ "chat_template": template }));
        assert_eq!(enc.forwarding_scope(), ForwardingScope::AllText);
        assert_eq!(
            enc.render(&req).unwrap(),
            "[gMASK]<sop>Reasoning Effort: max<|user|>AB"
        );
        let other = jinja(json!({ "chat_template": template.replace("Reasoning Effort", "R") }));
        assert!(other.requires_worker_jinja_capabilities());
    }

    /// Qwen3.8, known by its template, renders every text chat through `sglang_processor`:
    /// text parts join with spaces and a later system turn fails, as in SGLang.
    #[test]
    fn qwen38_renders_through_the_processor() {
        use crate::tokenizer::ForwardingScope;
        let template = "{# <function= <parameter= preserve_thinking Reasoning effort is set to #}\
            {% for m in messages %}{% if m.role == 'system' and not loop.first %}\
            {{ raise_exception('System message must be at the beginning.') }}{% endif %}\
            <|im_start|>{{ m.role }}|{{ m.content }}{% endfor %}";
        let enc = jinja(json!({ "chat_template": template }));
        assert_eq!(enc.forwarding_scope(), ForwardingScope::AllText);
        let parts = json!([{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]);
        let req = request(json!([{"role": "user", "content": parts}]));
        assert_eq!(enc.render(&req).unwrap(), "<|im_start|>user|A B");
        let mid_system =
            json!([{"role": "user", "content": "A"}, {"role": "system", "content": "B"}]);
        assert!(enc.render(&request(mid_system)).is_err());
        let other = jinja(json!({ "chat_template": template.replace("preserve_thinking", "") }));
        assert!(other.requires_worker_jinja_capabilities());
    }

    /// MiniMax-M3, known by its template, renders every text chat through `sglang_processor`:
    /// SGLang's M3 request rules apply, and tool results render in tool-call order.
    #[test]
    fn minimax_m3_renders_through_the_processor() {
        use crate::tokenizer::ForwardingScope;
        let template =
            "{# <mm:think> #}{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}";
        let enc = jinja(json!({ "chat_template": template }));
        assert_eq!(enc.forwarding_scope(), ForwardingScope::AllText);
        // No `thinking_mode` switch: M3.1, whose thinking cannot be disabled.
        assert!(enc.is_minimax_m31());
        let m3 = jinja(json!({ "chat_template": format!("{template}{{{{ thinking_mode }}}}") }));
        assert_eq!(m3.forwarding_scope(), ForwardingScope::AllText);
        assert!(!m3.is_minimax_m31(), "M3's template can disable thinking");
        let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}});
        let req = request(json!([
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": null, "tool_calls": [call("a"), call("b")]},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"},
        ]));
        assert_eq!(
            enc.render(&req).unwrap(),
            "<user>Q<assistant><tool>A<tool>B"
        );
        let late_root = json!([{"role": "user", "content": "Q"}, {"role": "root", "content": "R"}]);
        assert!(enc.render(&request(late_root)).is_err());
        let other = jinja(json!({ "chat_template": template.replace("<mm:think>", "") }));
        assert!(other.requires_worker_jinja_capabilities());
        assert!(!other.is_minimax_m31());
    }

    /// StepFun, known by its template, renders every text chat through `sglang_processor`:
    /// the template sees SGLang's messages, so a later system turn keeps its name.
    #[test]
    fn step3p5_renders_through_the_processor() {
        use crate::tokenizer::ForwardingScope;
        let template = "{# <|im_start|>tool_response <im_patch> <function= <parameter= image #}\
            {{ bos_token }}{% for m in messages %}<|im_start|>\
            {% if m.role == 'system' and m.name == 'observation' %}observation\
            {% else %}{{ m.role }}{% endif %}|{{ m.content }}{% endfor %}";
        let enc = jinja(json!({ "chat_template": template, "bos_token": "<s>" }));
        assert_eq!(enc.forwarding_scope(), ForwardingScope::AllText);
        let req = request(json!([
            {"role": "user", "content": "Q"},
            {"role": "system", "name": "observation", "content": "O"},
        ]));
        assert_eq!(
            enc.render(&req).unwrap(),
            "<s><|im_start|>user|Q<|im_start|>observation|O"
        );
        let other = jinja(json!({ "chat_template": template.replace("<im_patch>", "") }));
        assert!(other.requires_worker_jinja_capabilities());
    }

    #[test]
    fn raise_exception_surfaces_as_error() {
        let enc = jinja(json!({"chat_template": "{{ raise_exception('bad messages') }}"}));
        let err = enc
            .render(&request(json!([{"role":"user","content":"hi"}])))
            .unwrap_err();
        assert!(format!("{err:#}").contains("bad messages"), "got: {err:#}");
    }

    #[test]
    fn missing_messages_is_an_error() {
        assert!(deepseek_v4().render(&json!({"model": "m"})).is_err());
    }

    #[test]
    fn v4_single_user_turn() {
        let out = deepseek_v4()
            .render(&request(json!([{"role":"user","content":"ABCD"}])))
            .unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>ABCD<｜Assistant｜></think>"
        );
    }

    #[test]
    fn v4_system_then_multi_turn() {
        let out = deepseek_v4()
            .render(&request(json!([
                {"role":"system","content":"SYS"},
                {"role":"user","content":"U1"},
                {"role":"assistant","content":"A1"},
                {"role":"user","content":"U2"}
            ])))
            .unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜>SYS<｜User｜>U1<｜Assistant｜></think>A1<｜end▁of▁sentence｜><｜User｜>U2<｜Assistant｜></think>"
        );
    }

    /// The engine's V4 encoder reads only `chat_template_kwargs.thinking`
    /// (`serving_chat.py`); `enable_thinking` alone leaves chat mode, while
    /// `reasoning_effort` sets both keys through the normalization above.
    #[test]
    fn v4_thinking_kwarg_overrides_chat_default() {
        let mut req = request(json!([{"role":"user","content":"ABCD"}]));
        req["chat_template_kwargs"] = json!({"thinking": true});
        let out = deepseek_v4().render(&req).unwrap();
        assert!(out.ends_with("<｜Assistant｜><think>"), "got: {out}");
        req["chat_template_kwargs"] = json!({"enable_thinking": true});
        let out = deepseek_v4().render(&req).unwrap();
        assert!(out.ends_with("<｜Assistant｜></think>"), "got: {out}");
        req["chat_template_kwargs"] = JsonValue::Null;
        req["reasoning_effort"] = json!("high");
        let out = deepseek_v4().render(&req).unwrap();
        assert!(out.contains("<｜Assistant｜><think>"), "got: {out}");
    }

    #[test]
    fn request_controls_reach_dynamo() {
        let formatter = jinja(
            json!({"chat_template": "{{ tools | tojson }} {{ thinking }} {{ reasoning_effort }}"}),
        );
        let mut req = request(json!([{"role":"user","content":"hi"}]));
        req["tools"] = json!([
            {"type":"function","function":{"name":"first"}},
            {"type":"function","function":{"name":"second"}}
        ]);
        req["tool_choice"] = json!({"type":"function","function":{"name":"second"}});
        req["reasoning"] = json!({"effort":"high"});
        let out = formatter.render(&req).unwrap();
        assert!(out.contains("second") && !out.contains("first"));
        assert!(out.contains("high") || out.contains("Reasoning Effort:"));
        req["tool_choice"] = json!("none");
        req["reasoning_effort"] = json!("none");
        req["reasoning"] = JsonValue::Null;
        let out = formatter.render(&req).unwrap();
        assert!(!out.contains("first") && !out.contains("second"));
        assert!(out.contains("False none") || out.ends_with("</think>"));
    }

    /// Mirrors `protocol.py::normalize_reasoning_inputs`: effort decides both
    /// thinking keys via setdefault, so explicit kwargs win.
    #[test]
    fn reasoning_effort_sets_thinking_defaults_with_explicit_kwargs_winning() {
        let enc = jinja(json!({
            "chat_template": "{{ reasoning_effort }}:{{ thinking }}:{{ enable_thinking }}"
        }));
        let mut req = request(json!([{"role": "user", "content": "hi"}]));
        req["reasoning_effort"] = json!("none");
        assert_eq!(enc.render(&req).unwrap(), "none:False:False");
        req["reasoning_effort"] = json!("high");
        assert_eq!(enc.render(&req).unwrap(), "high:True:True");
        req["chat_template_kwargs"] = json!({"enable_thinking": false});
        assert_eq!(enc.render(&req).unwrap(), "high:True:False");
        req["reasoning"] = json!({"effort": "low"});
        assert_eq!(enc.render(&req).unwrap(), "low:True:False");
        req["reasoning"] = json!({"enabled": "yes"});
        req["reasoning_effort"] = JsonValue::Null;
        req["chat_template_kwargs"] = JsonValue::Null;
        assert_eq!(enc.render(&req).unwrap(), ":True:True");
    }

    #[test]
    fn worker_defaults_preserve_jinja_effort_precedence() {
        // Explicit non-null `chat_template_kwargs.reasoning_effort` wins over
        // server defaults (`serving_chat.py` merges defaults with `setdefault`),
        // while server defaults win over top-level `reasoning_effort`.
        for (defaults, controls, expected) in [
            (json!({"reasoning_effort":"low"}), json!({}), json!("low")),
            (
                json!({"reasoning_effort":"low"}),
                json!({"reasoning_effort":"high"}),
                json!("low"),
            ),
            (
                json!({"reasoning_effort":"low"}),
                json!({"chat_template_kwargs":{"reasoning_effort":"high"}}),
                json!("high"),
            ),
            (
                json!({"reasoning_effort":null}),
                json!({"reasoning_effort":"high"}),
                JsonValue::Null,
            ),
            (json!({}), json!({"reasoning_effort":"high"}), json!("high")),
            (
                json!({}),
                json!({"reasoning_effort":"low", "chat_template_kwargs":{"reasoning_effort":"high"}}),
                json!("high"),
            ),
        ] {
            let enc = jinja(json!({"chat_template":"{{ reasoning_effort | tojson }}"}))
                .with_defaults(&serde_json::from_value(defaults.clone()).unwrap());
            let mut req = request(json!([{"role":"user","content":"hi"}]));
            req.as_object_mut()
                .unwrap()
                .extend(controls.as_object().unwrap().clone());
            assert_eq!(
                enc.render(&req).unwrap(),
                expected.to_string(),
                "defaults={defaults}, request={req}"
            );
        }
    }

    #[test]
    fn mistral_common_request_effort_wins_over_server_default() {
        let enc = jinja(json!({"chat_template": "{{ reasoning_effort }}"}))
            .with_defaults(&serde_json::from_value(json!({"reasoning_effort":"none"})).unwrap());
        let tokenizer =
            crate::tokenizer::adapter::load("tests/fixtures/tiny_tokenizer.json").unwrap();
        let mut req = request(json!([{"role":"user","content":"hi"}]));
        let high = crate::tokenizer::adapter::encode(&tokenizer, "high").unwrap();
        let none = crate::tokenizer::adapter::encode(&tokenizer, "none").unwrap();
        assert_eq!(high.len(), none.len());
        assert_ne!(high, none);
        for routing in [false, true] {
            let mut top_level = req.clone();
            top_level["reasoning_effort"] = json!("high");
            assert_eq!(
                enc.encode_for_worker(&tokenizer, &top_level, routing, true)
                    .unwrap(),
                high
            );
            assert_eq!(
                enc.encode_for_worker(&tokenizer, &top_level, routing, false)
                    .unwrap(),
                none
            );

            // Explicit non-null `chat_template_kwargs.reasoning_effort` wins over
            // server defaults in both modes (`serving_chat.py` uses `setdefault`).
            let mut explicit_kw = req.clone();
            explicit_kw["chat_template_kwargs"] = json!({"reasoning_effort": "high"});
            assert_eq!(
                enc.encode_for_worker(&tokenizer, &explicit_kw, routing, true)
                    .unwrap(),
                high
            );
            assert_eq!(
                enc.encode_for_worker(&tokenizer, &explicit_kw, routing, false)
                    .unwrap(),
                high
            );
        }
        req["chat_template_kwargs"] = json!({"reasoning_effort": null});
        assert_eq!(
            enc.encode_for_worker(&tokenizer, &req, false, true)
                .unwrap(),
            none
        );
        // Top-level `reasoning_effort: "off"` normalizes to `"none"` as in
        // `protocol.py`, matching `chat_template_kwargs.reasoning_effort: "none"`.
        let mut off_matches_none = request(json!([{"role":"user","content":"hi"}]));
        off_matches_none["reasoning_effort"] = json!("off");
        off_matches_none["chat_template_kwargs"] = json!({"reasoning_effort": "none"});
        assert_eq!(
            enc.encode_for_worker(&tokenizer, &off_matches_none, false, true)
                .unwrap(),
            none
        );
        // Conflicting top-level and kwargs efforts under mistral-common decline.
        let mut conflicting = request(json!([{"role":"user","content":"hi"}]));
        conflicting["reasoning_effort"] = json!("high");
        conflicting["chat_template_kwargs"] = json!({"reasoning_effort": "low"});
        let err = enc
            .encode_for_worker(&tokenizer, &conflicting, false, true)
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("conflicts with chat_template_kwargs.reasoning_effort"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn kimi_worker_defaults_reach_thinking_effort() {
        for (defaults, controls, expected) in [
            (json!({"reasoning_effort":"low"}), json!({}), "low"),
            (
                json!({"reasoning_effort":"low"}),
                json!({"reasoning_effort":"high"}),
                "high",
            ),
            (
                json!({"reasoning_effort":"low"}),
                json!({"chat_template_kwargs":{"reasoning_effort":"high"}}),
                "high",
            ),
            (
                json!({"thinking_effort":"high"}),
                json!({"reasoning_effort":"low"}),
                "high",
            ),
            (
                json!({"reasoning_effort":"low", "thinking_effort":"high"}),
                json!({"chat_template_kwargs":{"thinking_effort":"max"}}),
                "max",
            ),
        ] {
            let enc = native(ProcessorFormatter::KimiK3)
                .with_defaults(&serde_json::from_value(defaults.clone()).unwrap());
            let mut req = request(json!([{"role":"user","content":"hi"}]));
            req.as_object_mut()
                .unwrap()
                .extend(controls.as_object().unwrap().clone());
            let prompt = enc.render(&req).unwrap();
            assert!(
                prompt.contains(&format!("thinking_effort={expected}")),
                "defaults={defaults}, request={req}, prompt={prompt}"
            );
        }
    }

    #[test]
    fn worker_effort_does_not_derive_thinking_flags() {
        let enc = jinja(json!({"chat_template":"{{ thinking | default('unset') }}:{{ enable_thinking | default('unset') }}"}))
            .with_defaults(&serde_json::from_value(json!({"reasoning_effort":"high"})).unwrap());
        let req = request(json!([{"role":"user","content":"hi"}]));
        assert_eq!(enc.render(&req).unwrap(), "unset:unset");
    }

    #[test]
    fn null_worker_effort_preserves_deepseek_env_fallback() {
        // Set process-wide envs only in a child so parallel formatter tests retain
        // their normal defaults.
        const CHILD: &str = "SGL_ROUTER_TEST_NULL_WORKER_EFFORT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "tokenizer::chat_formatter::tests::null_worker_effort_preserves_deepseek_env_fallback", "--nocapture"])
                .env(CHILD, "1")
                .env("SGLANG_DSV4_REASONING_EFFORT", "max")
                .env("SGLANG_DSV41_REASONING_EFFORT", "low")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        for (model_type, effort) in [("deepseek_v4", "max"), ("deepseek_v41", "low")] {
            let enc = native(if model_type == "deepseek_v41" {
                ProcessorFormatter::DeepSeekV41(None)
            } else {
                ProcessorFormatter::DeepSeekV4(None)
            })
            .with_defaults(
                &serde_json::from_value(json!({"thinking":true, "reasoning_effort":null})).unwrap(),
            );
            let mut req = request(json!([{"role":"user","content":"hi"}]));
            let actual = enc.render(&req).unwrap();
            req["reasoning_effort"] = json!(effort);
            assert_eq!(actual, enc.render(&req).unwrap(), "{model_type}");
        }
    }

    #[test]
    fn v41_thinking_env_uses_engine_budgets() {
        // Isolate the environment so other formatter tests keep their defaults.
        const CHILD: &str = "SGL_ROUTER_TEST_V41_BUDGET_CHILD";
        let Ok(default_budget) = std::env::var(CHILD) else {
            for (effort, budget) in [
                (None, 75),
                (Some("low"), 50),
                (Some("high"), 75),
                (Some("xhigh"), 75),
                (Some("max"), 100),
                (Some("42"), 42),
            ] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child
                    .args([
                        "--exact",
                        "tokenizer::chat_formatter::tests::v41_thinking_env_uses_engine_budgets",
                        "--nocapture",
                    ])
                    .env(CHILD, budget.to_string())
                    .env("SGLANG_DEFAULT_THINKING", "1")
                    .env_remove("SGLANG_DSV41_REASONING_EFFORT");
                if let Some(effort) = effort {
                    child.env("SGLANG_DSV41_REASONING_EFFORT", effort);
                }
                let output = child.output().unwrap();
                assert!(
                    output.status.success(),
                    "effort={effort:?}: {}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            return;
        };
        let enc = native(ProcessorFormatter::DeepSeekV41(None));
        for (effort, budget) in [
            (None, default_budget.as_str()),
            (Some("low"), "50"),
            (Some("high"), "75"),
            (Some("xhigh"), "75"),
            (Some("max"), "100"),
        ] {
            let mut req = request(json!([{"role":"user","content":"hi"}]));
            if let Some(effort) = effort {
                req["reasoning_effort"] = json!(effort);
            }
            let prompt = enc.render(&req).unwrap();
            assert!(
                prompt.contains(&format!("Reasoning Effort: {budget} (range 1-100,")),
                "request={req}, prompt={prompt}"
            );
            assert!(prompt.ends_with("<think>"), "{prompt}");
        }
    }

    /// Messages reach the template shaped like the engine's request schema.
    #[test]
    fn messages_match_engine_schema() {
        let enc = jinja(json!({"chat_template": "{{ messages | tojson }}"}));
        let out = enc
            .render(&request(json!([
                {"role": "User", "content": "hi", "name": "bob", "extra": 1},
                {"role": "assistant", "name": "a", "tool_calls": null, "tool_call_id": "c1"},
                {"role": "user", "content": "again"}
            ])))
            .unwrap();
        let rendered: JsonValue = serde_json::from_str(&out).unwrap();
        assert_eq!(
            rendered,
            json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "name": "a", "tool_call_id": "c1"},
                {"role": "user", "content": "again"}
            ])
        );
    }

    /// The DeepSeek `prefix: true` spelling renders as `continue_final_message`
    /// on the Jinja fallback too, so routing tokens match the engine's prompt.
    #[test]
    fn prefix_spells_continue_final_message() {
        let formatter = jinja(json!({"chat_template":
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}"}));
        let mut flagged = request(json!([
            {"role":"user","content":"hi"}, {"role":"assistant","content":"b"}
        ]));
        let mut spelled = flagged.clone();
        flagged["continue_final_message"] = json!(true);
        spelled["messages"][1]["prefix"] = json!(true);
        let flagged = formatter
            .processor
            .render_request(flagged, &formatter.worker_defaults)
            .unwrap();
        let spelled = formatter
            .processor
            .render_request(spelled, &formatter.worker_defaults)
            .unwrap();
        assert_eq!(spelled.1, flagged.1);
        assert_eq!(spelled.0.into_text(), flagged.0.into_text());
    }

    #[test]
    fn continuation_preserves_token_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg: JsonValue =
            serde_json::from_str(include_str!("../../tests/fixtures/tiny_tokenizer.json")).unwrap();
        cfg["model"]["vocab"]["ab"] = json!(257);
        cfg["model"]["merges"] = json!(["a b"]);
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, cfg.to_string()).unwrap();
        let tokenizer = super::super::adapter::load(path.to_str().unwrap()).unwrap();
        let formatter = jinja(json!({"chat_template":"a", "bos_token":"<|endoftext|>"}));
        let mut req = request(json!([
            {"role":"user","content":"hi"}, {"role":"assistant","content":"b"}
        ]));
        req["continue_final_message"] = json!(true);
        assert_eq!(formatter.encode(&tokenizer, &req).unwrap(), vec![97, 98]);
        assert_eq!(
            super::super::adapter::encode(&tokenizer, "ab").unwrap(),
            vec![257]
        );
        req["messages"][1]["content"] = json!("<|endoftext|>b");
        assert_eq!(formatter.encode(&tokenizer, &req).unwrap(), vec![97, 98]);
        // A tokenizer that adds BOS itself keeps the prefix's own: SGLang encodes
        // `[BOS, BOS, b]` and drops only the first.
        let bos = super::super::adapter::encode(&tokenizer, "<|endoftext|>").unwrap();
        let affixes = PromptAffixes {
            prefix: bos.clone(),
            ..Default::default()
        };
        let auto_bos = jinja(json!({"chat_template":"a", "bos_token":"<|endoftext|>"}))
            .with_prompt_affixes(Some(&affixes));
        assert_eq!(
            auto_bos.encode(&tokenizer, &req).unwrap(),
            [vec![97], bos, vec![98]].concat()
        );
        req["continue_final_message"] = json!(false);
        req["messages"][1]["content"] = json!("b");
        let out = deepseek_v4().render(&req).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>hi\n\nb<｜Assistant｜></think>"
        );
    }

    #[test]
    fn load_from_propagates_template_and_missing_deepseek_tokenizer_errors() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"deepseek_v4"}"#,
        )
        .unwrap();
        let files = super::super::adapter::ModelFiles::open(
            dir.path().join("tokenizer.json").to_str().unwrap(),
        );
        let err = ChatFormatter::load_from("deepseek-v4", &files)
            .err()
            .expect("DeepSeek-V4 without tokenizer.json must fail loudly");
        assert!(
            err.to_string()
                .contains("DeepSeek-V4 prompts need the checkpoint's tokenizer.json"),
            "{err}"
        );

        let broken = tempfile::tempdir().unwrap();
        std::fs::write(
            broken.path().join("tokenizer.json"),
            include_str!("../../tests/fixtures/tiny_tokenizer.json"),
        )
        .unwrap();
        std::fs::write(broken.path().join("chat_template.jinja"), "{% invalid %}").unwrap();
        let files = super::super::adapter::ModelFiles::open(
            broken.path().join("tokenizer.json").to_str().unwrap(),
        );
        let err = ChatFormatter::load_from("m", &files)
            .err()
            .expect("broken chat_template.jinja must fail loudly");
        assert!(
            err.to_string().contains("syntax error"),
            "expected Jinja syntax error, got: {err}"
        );
    }

    #[test]
    fn load_from_with_template_name_selects_named_checkpoint_template() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            include_str!("../../tests/fixtures/tiny_tokenizer.json"),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            json!({
                "chat_template": [
                    {"name": "default", "template": "DEF:{{ messages[0].content }}"},
                    {"name": "tool_use", "template": "TOOL:{{ messages[0].content }}"},
                ]
            })
            .to_string(),
        )
        .unwrap();
        let files = super::super::adapter::ModelFiles::open(
            dir.path().join("tokenizer.json").to_str().unwrap(),
        );
        let req = request(json!([{"role": "user", "content": "hi"}]));
        let default_fmt = ChatFormatter::load_from_with_template_name("m", &files, None)
            .unwrap()
            .unwrap();
        assert_eq!(default_fmt.render(&req).unwrap(), "DEF:hi");
        let named_fmt = ChatFormatter::load_from_with_template_name("m", &files, Some("tool_use"))
            .unwrap()
            .unwrap();
        assert_eq!(named_fmt.render(&req).unwrap(), "TOOL:hi");
        let err = ChatFormatter::load_from_with_template_name("m", &files, Some("missing"))
            .err()
            .expect("missing template name should error")
            .to_string();
        assert!(err.contains("missing"), "unexpected error: {err}");
    }

    #[test]
    fn special_tokens_map_bos_applies_only_without_added_tokens_decoder() {
        let dir = tempfile::tempdir().unwrap();
        let tok_path = dir.path().join("tokenizer.json");
        std::fs::write(
            &tok_path,
            include_str!("../../tests/fixtures/tiny_tokenizer.json"),
        )
        .unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), "a").unwrap();
        std::fs::write(
            dir.path().join("special_tokens_map.json"),
            json!({"bos_token": "<|endoftext|>"}).to_string(),
        )
        .unwrap();
        let tokenizer = super::super::adapter::load(tok_path.to_str().unwrap()).unwrap();
        let files = super::super::adapter::ModelFiles::open(tok_path.to_str().unwrap());
        let mut req = request(json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "<|endoftext|>b"},
        ]));
        req["continue_final_message"] = json!(true);

        // Absent `tokenizer_config.json` (no `added_tokens_decoder`): merges `bos_token` and strips it.
        let legacy = ChatFormatter::load_from("m", &files).unwrap().unwrap();
        assert_eq!(legacy.encode(&tokenizer, &req).unwrap(), vec![97, 98]);

        // With `added_tokens_decoder`: ignores `special_tokens_map.json`, keeping `<|endoftext|>`.
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            json!({"added_tokens_decoder": {}}).to_string(),
        )
        .unwrap();
        let modern = ChatFormatter::load_from("m", &files).unwrap().unwrap();
        let bos = super::super::adapter::encode(&tokenizer, "<|endoftext|>").unwrap();
        assert_eq!(
            modern.encode(&tokenizer, &req).unwrap(),
            [vec![97], bos, vec![98]].concat()
        );
    }
}
