// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Chat rendering via dynamo-render for cache-aware routing and input ID forwarding.
//!
//! Mirrors SGLang reasoning controls and assistant continuations; DeepSeek-V4,
//! V4.1, GLM-5.3, Kimi-K3, MiniMax-M3, Qwen3.8 and StepFun (Step-3.5-Flash,
//! Step-3.7-Flash, Step-5-Preview) render through `sglang_processor`.
//! Forwarding remains guarded until parity has been verified for each request
//! shape.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use dynamo_renderer::{
    deepseek_formatter_for, kimi_k3_formatter_for, may_be_fix_tool_schema, ChatTemplate,
    ContextMixins, OAIChatLikeRequest, OAIPromptFormatter, PromptFormatter, RenderedPrompt,
};
use dynamo_tokenizers::{EncodeSegment, Tokenizer};
use minijinja::Value;
use serde_json::Value as JsonValue;
use sglang_processor::ChatFormatter as ProcessorFormatter;

pub type ChatTemplateKwargs = HashMap<String, JsonValue>;

// HF special_tokens_map names. dynamo-render supplies bos/eos/unk; the rest
// are passed as template context defaults.
const SPECIAL_TOKEN_KEYS: [&str; 7] = [
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
];

/// Renders and tokenizes chat requests through dynamo-render.
pub struct ChatFormatter {
    formatter: Arc<dyn OAIPromptFormatter>,
    /// Template context defaults; request `chat_template_kwargs` override them.
    defaults: ChatTemplateKwargs,
    /// Stripped from a separately tokenized continuation prefix, as SGLang does.
    bos_token: Option<String>,
    /// DeepSeek-V4, V4.1, GLM-5.3, Kimi-K3, MiniMax-M3, Qwen3.8 and StepFun render
    /// through `sglang_processor`.
    processor: Option<ProcessorFormatter>,
    /// MiniMax-M3.1: an M3 template with no `thinking_mode` switch, so thinking
    /// is always adaptive (M3's template can turn it off).
    minimax_m31: bool,
    /// Worker defaults, merged before model-specific effort conversion.
    worker_defaults: ChatTemplateKwargs,
    /// The special tokens the tokenizer adds around a text, which SGLang keeps on
    /// a separately encoded continuation prefix; `None` adds none.
    prompt_affixes: Option<super::adapter::PromptAffixes>,
    /// DeepSeek-V4 / V4.1 prompts encode with the router's tokenizer; see
    /// [`Self::with_router_tokenizer`].
    router_encodes_segments: bool,
    image_token: Option<u32>,
    /// Lowercase hex SHA-256 of the effective Jinja chat template string, used
    /// to verify router/engine template parity before forwarding image `input_ids`.
    template_fingerprint: Option<String>,
}

/// Ids of the image placeholders `tokenizer` declares (see [`super::MEDIA_TOKENS`]).
fn media_placeholders(tokenizer: &Tokenizer) -> Vec<u32> {
    super::MEDIA_TOKENS
        .iter()
        .filter_map(|token| tokenizer.token_to_id(token).ok().flatten())
        .collect()
}

impl ChatFormatter {
    /// Load model files and select a template or native formatter from dynamo-render.
    pub fn load(model_id: &str, tokenizer_path: &str) -> Result<Option<Self>> {
        Self::load_from(model_id, &super::adapter::ModelFiles::open(tokenizer_path))
    }

    /// [`Self::load`] over already opened model files.
    pub fn load_from(model_id: &str, files: &super::adapter::ModelFiles) -> Result<Option<Self>> {
        let config = files.json("config.json")?.unwrap_or_default();
        let mut model_type = config["model_type"].as_str().map(str::to_owned);
        // SGLang also recognizes V4.1 checkpoints that retain a V4 model_type.
        if config["architectures"][0]
            .as_str()
            .is_some_and(|a| a.contains("DeepseekV41"))
        {
            model_type = Some("deepseek_v41".into());
        }
        if let Some(kimi) = Self::kimi_native(model_type.as_deref(), model_id) {
            return Ok(Some(kimi));
        }
        match model_type.as_deref() {
            // These require tokenization paths not yet supported by this adapter.
            Some("inkling_mm_model") => return Ok(None),
            Some(t) if t.starts_with("deepseek_v4") => {
                let mut formatter = Self::deepseek_native(model_type.as_deref(), model_id);
                if let Some(formatter) = &mut formatter {
                    formatter.attach_deepseek_tokenizer(files)?;
                }
                return Ok(formatter);
            }
            _ => {}
        }
        let cfg = files
            .json("tokenizer_config.json")?
            .unwrap_or_else(|| serde_json::json!({}));
        let jinja = files.text("chat_template.jinja")?;
        let mut formatter =
            Self::from_tokenizer_config_with_type(cfg, jinja.as_deref(), model_type.as_deref())?
                .or_else(|| Self::deepseek_native(model_type.as_deref(), model_id));
        if let Some(formatter) = &mut formatter {
            formatter.attach_deepseek_tokenizer(files)?;
        }
        Ok(formatter)
    }

    /// DeepSeek-V4 and V4.1 encode their own prompt ids, as SGLang's recipe
    /// path does, with the checkpoint's `tokenizer.json`.
    fn attach_deepseek_tokenizer(&mut self, files: &super::adapter::ModelFiles) -> Result<()> {
        let v41 = match self.processor {
            Some(ProcessorFormatter::DeepSeekV4(_)) => false,
            Some(ProcessorFormatter::DeepSeekV41(_)) => true,
            _ => return Ok(()),
        };
        let tokenizer = files
            .tokenizer_text()?
            .context("DeepSeek-V4 prompts need the checkpoint's tokenizer.json")?;
        self.processor = Some(
            ProcessorFormatter::deepseek_v4(v41, Some(&tokenizer)).map_err(anyhow::Error::msg)?,
        );
        Ok(())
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
        let config = cfg
            .as_object_mut()
            .context("tokenizer_config.json must be an object")?;
        // Tokenizer-only settings have types the renderer's config does not support.
        config.retain(|key, _| {
            key == "chat_template"
                || SPECIAL_TOKEN_KEYS.contains(&key.as_str())
                || key == "additional_special_tokens"
        });
        if let Some(template) = chat_template_jinja {
            cfg["chat_template"] = template.into();
        }
        // HuggingFace supplies None when no retrieval documents are present.
        let mut defaults = HashMap::from([("documents".into(), JsonValue::Null)]);
        for key in SPECIAL_TOKEN_KEYS {
            // Convert HF AddedToken objects to strings for dynamo-render.
            if let Some(content) = added_token_content(&cfg[key]) {
                cfg[key] = content.into();
            }
            if matches!(key, "bos_token" | "eos_token" | "unk_token") {
                // Missing tokens render as `None` in dynamo-render; HF uses "".
                // These config values take precedence over kwargs.
                if cfg[key].is_null() {
                    cfg[key] = "".into();
                }
            } else {
                // Never reach the template except through kwargs.
                defaults.insert(key.to_owned(), cfg[key].as_str().unwrap_or_default().into());
            }
        }
        if let Some(extra) = cfg["additional_special_tokens"].as_array() {
            let extra: Vec<JsonValue> = extra
                .iter()
                .map(|t| added_token_content(t).map_or_else(|| t.clone(), Into::into))
                .collect();
            cfg["additional_special_tokens"] = extra.clone().into();
            defaults.insert("additional_special_tokens".into(), extra.into());
        }
        // HF's `[{name, template}]` list form -> dynamo-render's `[{name: template}]`.
        for entry in cfg["chat_template"].as_array_mut().into_iter().flatten() {
            if let (Some(name), Some(template)) =
                (entry["name"].as_str(), entry["template"].as_str())
            {
                *entry = serde_json::json!({ name: template });
            }
        }
        // GLM-5.3, MiniMax-M3, Qwen3.8 and StepFun render through `sglang_processor`.
        // M3 is keyed on the checkpoint's `model_type` (Python's `is_minimax_m3`),
        // the others on their template.
        let processor = ProcessorFormatter::from_tokenizer_config_with_type(&cfg, model_type)
            .ok()
            .filter(|formatter| {
                matches!(
                    formatter,
                    ProcessorFormatter::Glm53 { .. }
                        | ProcessorFormatter::MiniMaxM3 { .. }
                        | ProcessorFormatter::Qwen38 { .. }
                        | ProcessorFormatter::Step3p5 { .. }
                )
            });
        let minimax_m31 = matches!(processor, Some(ProcessorFormatter::MiniMaxM3 { .. }))
            && !cfg["chat_template"].to_string().contains("thinking_mode");
        let template_fingerprint =
            cfg["chat_template"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(|s| {
                    use sha2::{Digest, Sha256};
                    let digest = Sha256::digest(s.as_bytes());
                    digest
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect::<String>()
                });
        let template: ChatTemplate =
            serde_json::from_value(cfg).context("parse tokenizer_config.json")?;
        if template.chat_template.is_none() {
            return Ok(None);
        }
        let bos_token = template.bos_tok();
        let PromptFormatter::OAI(formatter) =
            PromptFormatter::from_parts(template, ContextMixins::default(), true)
                .context("compile chat template")?;
        Ok(Some(Self {
            formatter,
            defaults,
            bos_token,
            processor,
            minimax_m31,
            worker_defaults: ChatTemplateKwargs::new(),
            prompt_affixes: None,
            router_encodes_segments: false,
            image_token: None,
            template_fingerprint,
        }))
    }

    /// Kimi-K3's native XTML formatter, rendered by `sglang_processor` and
    /// tokenized with the checkpoint's chunked encoding.
    pub fn kimi_native(model_type: Option<&str>, model_id: &str) -> Option<Self> {
        let model_type = model_type.map(str::to_lowercase);
        let PromptFormatter::OAI(formatter) =
            kimi_k3_formatter_for(&model_type, &model_name(model_id), false)?;
        Some(Self {
            formatter,
            defaults: HashMap::new(),
            bos_token: Some("[BOS]".into()),
            processor: Some(ProcessorFormatter::KimiK3),
            minimax_m31: false,
            worker_defaults: ChatTemplateKwargs::new(),
            prompt_affixes: None,
            router_encodes_segments: false,
            image_token: None,
            template_fingerprint: None,
        })
    }

    /// Native DeepSeek encoders; V4.1 uses its own wire format.
    pub fn deepseek_native(model_type: Option<&str>, model_id: &str) -> Option<Self> {
        let name = model_name(model_id);
        let model_type = model_type.map(str::to_lowercase);
        if model_type.as_deref().is_some_and(|t| {
            t.starts_with("deepseek_v4") && !matches!(t, "deepseek_v4" | "deepseek_v41")
        }) {
            return None;
        }
        let PromptFormatter::OAI(formatter) = deepseek_formatter_for(&model_type, &name)?;
        // Same rule dynamo-render applies for the name fallback: `deepseek` + one
        // separator + a `v4` segment.
        let version = name.strip_prefix("deepseek").unwrap_or("");
        let version = version.strip_prefix(['-', '_', '.']).unwrap_or(version);
        let is_deepseek_v4 = model_type
            .as_deref()
            .map_or(version.split(['-', '_', '.']).next() == Some("v4"), |t| {
                t == "deepseek_v4"
            });
        let is_deepseek_v41 = model_type
            .as_deref()
            .map_or(name.contains("v4.1") || name.contains("v41"), |t| {
                t == "deepseek_v41"
            });
        // Engine defaults: `SGLANG_DEFAULT_THINKING` and no reasoning-effort
        // preamble; dynamo-render defaults to thinking at high effort.
        let thinking = std::env::var("SGLANG_DEFAULT_THINKING")
            .is_ok_and(|v| ["true", "1", "yes", "y"].contains(&v.to_lowercase().as_str()));
        let defaults = HashMap::from([
            ("thinking".into(), thinking.into()),
            ("reasoning_effort".into(), "low".into()),
        ]);
        Some(Self {
            formatter,
            defaults,
            bos_token: Some("<｜begin▁of▁sentence｜>".into()),
            processor: if is_deepseek_v41 {
                Some(ProcessorFormatter::DeepSeekV41(None))
            } else {
                is_deepseek_v4.then_some(ProcessorFormatter::DeepSeekV4(None))
            },
            minimax_m31: false,
            worker_defaults: ChatTemplateKwargs::new(),
            prompt_affixes: None,
            router_encodes_segments: false,
            image_token: None,
            template_fingerprint: None,
        })
    }

    /// Lowercase hex SHA-256 of the effective Jinja chat template string.
    pub fn template_fingerprint(&self) -> Option<&str> {
        self.template_fingerprint.as_deref()
    }

    /// Whether the template always reasons, which SGLang's OpenAI layer reads.
    pub fn always_thinks(&self) -> bool {
        self.processor
            .as_ref()
            .is_some_and(ProcessorFormatter::always_thinks)
    }

    /// The template's reasoning toggle kwarg and default, which SGLang's OpenAI layer reads.
    pub fn reasoning_toggle(&self) -> Option<(&'static str, bool)> {
        self.processor
            .as_ref()
            .and_then(ProcessorFormatter::reasoning_toggle)
    }

    /// DeepSeek-V4, V4.1, GLM-5.3, Kimi-K3, MiniMax-M3, Qwen3.8 and StepFun are
    /// fixture-verified against SGLang for every text chat.
    pub fn forwarding_scope(&self) -> super::ForwardingScope {
        match self.processor {
            Some(_) => super::ForwardingScope::AllText,
            None => super::ForwardingScope::Guarded,
        }
    }

    /// Kimi-K3 encodes in the checkpoint's chunks, and its OpenAI layer applies K3's rules
    /// (`chat_encoding_spec`).
    pub fn is_kimi_k3(&self) -> bool {
        matches!(self.processor, Some(ProcessorFormatter::KimiK3))
    }

    /// MiniMax-M3.1, whose always-adaptive thinking contract the chat route
    /// enforces at ingress. MiniMax-M3 shares its `model_type` but can disable
    /// thinking, so it is told apart by the template's `thinking_mode` switch.
    pub fn is_minimax_m31(&self) -> bool {
        self.minimax_m31
    }

    /// The `sglang_processor` formatter, for models that render through it.
    pub fn processor(&self) -> Option<&ProcessorFormatter> {
        self.processor.as_ref()
    }

    /// Apply the workers' `--default-chat-template-kwargs`; they fill keys the
    /// request leaves unset, and a default `reasoning_effort` acts as the request's.
    pub fn with_defaults(mut self, defaults: &ChatTemplateKwargs) -> Self {
        self.worker_defaults = defaults.clone();
        self
    }

    pub fn with_image_token(mut self, tokenizer: &Tokenizer) -> Self {
        self.image_token = self
            .processor
            .as_ref()
            .and_then(|formatter| formatter.media_placeholders().image)
            .and_then(|token| tokenizer.token_to_id(token).ok().flatten());
        self
    }

    pub fn image_token(&self) -> Option<u32> {
        self.image_token
    }

    /// The tokenizer's own special tokens around a text (`adapter::prompt_affixes`).
    pub fn with_prompt_affixes(mut self, affixes: Option<&super::adapter::PromptAffixes>) -> Self {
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
        if !self.processor_encodes_deepseek() {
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

    /// Whether the processor encodes DeepSeek-V4 / V4.1 prompts itself, i.e. has
    /// the checkpoint's `tokenizer.json`.
    fn processor_encodes_deepseek(&self) -> bool {
        matches!(
            self.processor,
            Some(
                ProcessorFormatter::DeepSeekV4(Some(_)) | ProcessorFormatter::DeepSeekV41(Some(_))
            )
        )
    }

    /// `Ok` when `tokenizer` encodes every probe's rendered segments to the
    /// processor's ids.
    fn deepseek_parity(&self, tokenizer: &Tokenizer) -> Result<()> {
        let formatter = self.processor.as_ref().context("no processor")?;
        for (index, probe) in deepseek_parity_probes().iter().enumerate() {
            let expected = formatter
                .encode_request(probe.clone(), &self.worker_defaults)
                .context("processor does not encode")?
                .with_context(|| format!("probe {index}: processor encode"))?;
            let actual = self
                .encode_processor_segments(formatter, tokenizer, probe)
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
        formatter: &ProcessorFormatter,
        tokenizer: &Tokenizer,
        request: &JsonValue,
    ) -> Result<Vec<u32>> {
        let (prompt, prefix) = formatter
            .render_request(request.clone(), &self.worker_defaults)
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
    /// Request kwargs plus the thinking/effort defaults SGLang derives from
    /// `reasoning` / `reasoning_effort` (`protocol.py::normalize_reasoning_inputs`).
    fn template_kwargs(
        &self,
        request: &JsonValue,
        mistral_common: bool,
    ) -> Result<ChatTemplateKwargs> {
        let mut kwargs: ChatTemplateKwargs = match request.get("chat_template_kwargs") {
            None | Some(JsonValue::Null) => ChatTemplateKwargs::new(),
            Some(v) => serde_json::from_value(v.clone()).context("chat_template_kwargs")?,
        };
        // `reasoning.effort` overrides top-level `reasoning_effort`; `enabled`
        // alone turns thinking on; any effort decides thinking by `!= "none"`.
        // Explicit kwargs keep their values (the engine uses setdefault).
        let reasoning = &request["reasoning"];
        let mut thinking = None;
        if reasoning.is_object() {
            let enabled = match reasoning
                .get("enabled")
                .filter(|v| !v.is_null())
                .or_else(|| reasoning.get("enable"))
            {
                Some(JsonValue::Bool(enabled)) => *enabled,
                Some(JsonValue::String(s)) => {
                    ["1", "true", "yes", "y", "on"].contains(&s.trim().to_lowercase().as_str())
                }
                _ => false,
            };
            if enabled {
                thinking = Some(true);
            }
        }
        let effort = [
            reasoning.get("effort"),
            reasoning.get("reasoning_effort"),
            request.get("reasoning_effort"),
        ]
        .into_iter()
        .flatten()
        .find(|v| !v.is_null())
        .cloned();
        if let Some(effort) = &effort {
            thinking = Some(effort != "none");
        }
        if let Some(thinking) = thinking {
            kwargs.entry("thinking".into()).or_insert(thinking.into());
            kwargs
                .entry("enable_thinking".into())
                .or_insert(thinking.into());
        }
        // serving_chat first pops the request kwarg into request.reasoning_effort,
        // then merges worker defaults. Jinja receives those merged kwargs over
        // the effective effort.
        kwargs.remove("reasoning_effort");
        for (key, value) in &self.worker_defaults {
            kwargs.entry(key.clone()).or_insert_with(|| value.clone());
        }
        if let Some(effort) = request_effort(request) {
            if mistral_common {
                // mistral-common resolves request effort before server defaults.
                kwargs.insert("reasoning_effort".into(), effort);
            } else {
                kwargs.entry("reasoning_effort".into()).or_insert(effort);
            }
        }
        for (key, value) in &self.defaults {
            kwargs.entry(key.clone()).or_insert_with(|| value.clone());
        }
        Ok(kwargs)
    }

    /// Rendered prompt plus the assistant continuation prefix SGLang tokenizes
    /// separately (`_handle_last_assistant_message`).
    fn render_parts(
        &self,
        request: &JsonValue,
        mistral_common: bool,
    ) -> Result<(RenderedPrompt, String)> {
        if let Some(formatter) = &self.processor {
            return formatter
                .render_request(request.clone(), &self.worker_defaults)
                .context("render chat");
        }
        let kwargs = self.template_kwargs(request, mistral_common)?;
        let continuing = sglang_processor::continues_final_message(request)
            .map_err(anyhow::Error::msg)
            .context("continue_final_message")?;
        let mut messages: Vec<JsonValue> = request["messages"]
            .as_array()
            .context("messages must be an array")?
            .iter()
            .map(engine_message)
            .collect();
        let mut prefix = String::new();
        if let Some(last) = messages.last_mut().filter(|m| m["role"] == "assistant") {
            if let Some(content) = last["content"].as_str() {
                if continuing {
                    prefix = content.to_owned();
                    messages.pop();
                } else {
                    *last = serde_json::json!({"role": "user", "content": content});
                }
            }
        }
        let prompt = self
            .formatter
            .render_prompt(&ChatRequest {
                request,
                messages,
                kwargs,
            })
            .context("render chat template")?;
        Ok((prompt, prefix))
    }

    /// The chat's prompt ids as the engine renders them. A DeepSeek, GLM-5.3,
    /// MiniMax-M3 or Qwen3.8 chat with images renders with its image placeholders
    /// (the engine expands each from the image's pixels), so these ids count the
    /// prompt without its images.
    pub fn encode(&self, tokenizer: &Tokenizer, request: &JsonValue) -> Result<Vec<u32>> {
        self.encode_for_worker(tokenizer, request, false, false)
    }

    /// [`Self::encode`] for routing: a chat with images carries, after each
    /// placeholder, a tag of its image's identity (see [`super::tag_images`]),
    /// so the prompt up to the first image is the engine's and past it chats
    /// with different images differ. Routing-only: a chat with images forwards
    /// the untagged ids of [`Self::encode_image_chat`] or none, and token counts
    /// use [`Self::encode`].
    pub fn encode_for_routing(
        &self,
        tokenizer: &Tokenizer,
        request: &JsonValue,
    ) -> Result<Vec<u32>> {
        self.encode_for_worker(tokenizer, request, true, false)
    }

    pub(super) fn encode_for_worker(
        &self,
        tokenizer: &Tokenizer,
        request: &JsonValue,
        routing: bool,
        mistral_common: bool,
    ) -> Result<Vec<u32>> {
        let (ids, images) = self.encode_rendered(tokenizer, request, mistral_common)?;
        if !routing || images.is_empty() {
            return Ok(ids);
        }
        Ok(self.tag_images(tokenizer, ids, &images))
    }

    pub fn encode_image_chat(
        &self,
        tokenizer: &Tokenizer,
        request: &JsonValue,
        mistral_common: bool,
    ) -> Result<(Vec<u32>, Option<Vec<u32>>)> {
        let (ids, images) = self.encode_rendered(tokenizer, request, mistral_common)?;
        let placeholders = self
            .image_token
            .map(|token| ids.iter().filter(|&&id| id == token).count());
        let forwarded = (!images.is_empty()
            && placeholders == Some(images.len())
            && images.len() == image_url_parts(request))
        .then(|| ids.clone());
        Ok((self.tag_images(tokenizer, ids, &images), forwarded))
    }

    fn tag_images(&self, tokenizer: &Tokenizer, ids: Vec<u32>, images: &[String]) -> Vec<u32> {
        let mut placeholders = media_placeholders(tokenizer);
        if let Some(token) = self
            .image_token
            .filter(|token| !placeholders.contains(token))
        {
            placeholders.push(token);
        }
        super::tag_images(ids, &placeholders, images)
    }

    /// The chat's ids, with the sources of the images its placeholders stand for.
    fn encode_rendered(
        &self,
        tokenizer: &Tokenizer,
        request: &JsonValue,
        mistral_common: bool,
    ) -> Result<(Vec<u32>, Vec<String>)> {
        if let Some(formatter) = self.processor.as_ref() {
            // A text chat renders once and encodes on the router's tokenizer, errors
            // included. Any other content part (an image, a `file` the recipe reads
            // as an image, a video) takes the multimodal path below, which keeps
            // placeholders or reports the error.
            if self.router_encodes_segments && text_only_chat(request) {
                let ids = self.encode_processor_segments(formatter, tokenizer, request)?;
                return Ok((ids, Vec::new()));
            }
            // DeepSeek renders once, images included: a text chat's ids are the text
            // path's exactly, and a chat with images (which that path refuses) keeps
            // its image placeholders. Video still fails here.
            let encoded =
                match formatter.encode_multimodal_request(request.clone(), &self.worker_defaults) {
                    Some(Ok(encoded)) => Some(Ok((encoded.ids, encoded.images))),
                    Some(Err(err)) => Some(Err(err)),
                    None => formatter
                        .encode_request(request.clone(), &self.worker_defaults)
                        .map(|ids| ids.map(|ids| (ids, Vec::new()))),
                };
            if let Some(encoded) = encoded {
                return encoded.context("render chat");
            }
            if !text_only_chat(request) {
                if let Ok(rendered) =
                    formatter.render_request_with_media(request.clone(), &self.worker_defaults)
                {
                    let sources: Vec<String> = rendered
                        .media
                        .iter()
                        .filter(|item| item.kind == sglang_processor::MediaKind::Image)
                        .map(|item| item.source.clone())
                        .collect();
                    if !sources.is_empty() && sources.len() == rendered.media.len() {
                        return Ok((
                            self.encode_prompt(tokenizer, &rendered.prompt, &rendered.prefix)?,
                            sources,
                        ));
                    }
                }
            }
        }
        let (prompt, prefix) = self.render_parts(request, mistral_common)?;
        Ok((self.encode_prompt(tokenizer, &prompt, &prefix)?, Vec::new()))
    }

    fn encode_prompt(
        &self,
        tokenizer: &Tokenizer,
        prompt: &RenderedPrompt,
        prefix: &str,
    ) -> Result<Vec<u32>> {
        let mut ids = match prompt.encode_segments() {
            Some(segments) if self.is_kimi_k3() => super::kimi::encode(tokenizer, &segments)?,
            Some(segments) => tokenizer.encode_segments(&segments)?.into_token_ids(),
            None => super::adapter::encode(tokenizer, prompt.as_str())?,
        };
        if !prefix.is_empty() {
            // `_append_assistant_prefix_to_prompt_ids`: SGLang encodes the assistant
            // prefix separately, special tokens included, and removes its leading BOS.
            let text = if self.is_kimi_k3() {
                super::kimi::encode(tokenizer, &[EncodeSegment::control(prefix)])?
            } else {
                super::adapter::encode(tokenizer, prefix)?
            };
            let mut suffix = match &self.prompt_affixes {
                Some(affixes) => [affixes.prefix.as_slice(), &text, &affixes.suffix].concat(),
                None => text,
            };
            if let Some(bos) = self.bos_token.as_deref().filter(|s| !s.is_empty()) {
                let bos = super::adapter::encode(tokenizer, bos)?;
                if bos.len() == 1 && suffix.first() == bos.first() {
                    suffix.remove(0);
                }
            }
            ids.extend(suffix);
        }
        Ok(ids)
    }

    /// Use `encode` for token ids to preserve continuation boundaries.
    pub fn render(&self, request: &JsonValue) -> Result<String> {
        let (prompt, prefix) = self.render_parts(request, false)?;
        Ok(prompt.into_text() + &prefix)
    }
}

fn image_url_parts(request: &JsonValue) -> usize {
    request["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .filter(|part| part["type"] == "image_url")
        .count()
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
/// Message fields the engine's request schema keeps for non-user roles.
const GENERIC_MESSAGE_KEYS: [&str; 7] = [
    "role",
    "content",
    "tool_call_id",
    "name",
    "reasoning_content",
    "tool_calls",
    "tools",
];

/// Normalize a message as SGLang's pydantic dump does before rendering: roles
/// lowercased, unknown and null fields dropped, `user` reduced to role and
/// content, null content blanked.
fn engine_message(message: &JsonValue) -> JsonValue {
    let role = message["role"].as_str().unwrap_or_default().to_lowercase();
    let mut out = serde_json::Map::new();
    if role != "user" {
        for key in GENERIC_MESSAGE_KEYS {
            if let Some(v) = message.get(key).filter(|v| !v.is_null()) {
                out.insert(key.into(), v.clone());
            }
        }
    }
    let content = match &message["content"] {
        JsonValue::Null => "".into(),
        content => content.clone(),
    };
    out.insert("role".into(), role.into());
    out.insert("content".into(), content);
    out.into()
}

/// Lowercased last path segment of a model id, dynamo-render's name fallback.
fn model_name(model_id: &str) -> String {
    model_id
        .rsplit('/')
        .next()
        .unwrap_or(model_id)
        .to_lowercase()
}

/// `content` of an HF `AddedToken` object (`{"content": "<s>", "lstrip": ...}`).
fn added_token_content(token: &JsonValue) -> Option<String> {
    token
        .as_object()?
        .get("content")?
        .as_str()
        .map(str::to_owned)
}

struct ChatRequest<'a> {
    request: &'a JsonValue,
    /// Normalized copy of `request["messages"]`.
    messages: Vec<JsonValue>,
    kwargs: ChatTemplateKwargs,
}

impl OAIChatLikeRequest for ChatRequest<'_> {
    fn model(&self) -> String {
        self.request["model"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }
    fn messages(&self) -> Value {
        Value::from_serialize(&self.messages)
    }
    fn tools(&self) -> Option<Value> {
        let tools = self.request.get("tools")?;
        // HF and the engine treat an empty list as "no tools"; dynamo-render's schema
        // fixer would hand the template `[]`, which tools-branching templates
        // render as a tool preamble.
        if tools.as_array().is_none_or(|t| t.is_empty()) {
            return None;
        }
        let mut tools = tools.clone();
        // SGLang renders only the named tool for a function `tool_choice`.
        if let Some(name) = self.request["tool_choice"]["function"]["name"].as_str() {
            tools
                .as_array_mut()?
                .retain(|tool| tool["function"]["name"] == name);
        }
        may_be_fix_tool_schema(tools)
    }
    fn tool_choice(&self) -> Option<Value> {
        self.request.get("tool_choice").map(Value::from_serialize)
    }
    fn reasoning_effort(&self) -> Option<Value> {
        self.kwargs
            .get("reasoning_effort")
            .map(Value::from_serialize)
    }
    fn should_add_generation_prompt(&self) -> bool {
        true
    }
    fn chat_template_args(&self) -> Option<&ChatTemplateKwargs> {
        Some(&self.kwargs)
    }
}

/// `serving_chat._convert_to_internal_request`: `chat_template_kwargs.reasoning_effort`
/// replaces the validated request effort verbatim (thinking was already derived
/// from the request fields); request-level values are coerced as pydantic does.
fn request_effort(request: &JsonValue) -> Option<JsonValue> {
    if let Some(effort) = request["chat_template_kwargs"]
        .get("reasoning_effort")
        .filter(|v| !v.is_null())
    {
        return Some(effort.clone());
    }
    let effort = [
        request["reasoning"].get("effort"),
        request["reasoning"].get("reasoning_effort"),
        request.get("reasoning_effort"),
    ]
    .into_iter()
    .flatten()
    .find(|v| !v.is_null())?;
    Some(match effort {
        JsonValue::String(s) => s
            .parse::<f64>()
            .map_or_else(|_| effort.clone(), JsonValue::from),
        JsonValue::Number(n) => n.as_f64().map_or_else(|| effort.clone(), JsonValue::from),
        _ => effort.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::minimax_m3;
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

    fn deepseek_v4() -> ChatFormatter {
        ChatFormatter::deepseek_native(Some("deepseek_v4"), "any").unwrap()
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
        assert_eq!(enc.render(&request(json!([]))).unwrap(), "FILE");
        let enc = ChatFormatter::from_tokenizer_config(json!({}), Some("FILE"))
            .unwrap()
            .unwrap();
        assert_eq!(enc.render(&request(json!([]))).unwrap(), "FILE");
    }

    /// Both the string and the `AddedToken` object forms are accepted.
    #[test]
    fn additional_special_tokens_are_supplied() {
        let enc = jinja(json!({
            "chat_template": "{{ additional_special_tokens | join(',') }}",
            "additional_special_tokens": ["<a>", {"content": "<b>", "special": true}]
        }));
        assert_eq!(enc.render(&request(json!([]))).unwrap(), "<a>,<b>");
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
                {"name": "tool_use", "template": "TOOLS"},
                {"name": "default", "template": "{{ bos_token }}X"},
            ],
            "bos_token": {"content": "<|begin|>", "lstrip": false, "normalized": false,
                          "rstrip": false, "single_word": false, "special": true},
        }));
        assert_eq!(enc.render(&request(json!([]))).unwrap(), "<|begin|>X");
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
        assert_eq!(enc.render(&request(json!([]))).unwrap(), "AB");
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
            enc.render(&request(json!([]))).unwrap(),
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
            "added_tokens_decoder": {"0": {"content": "<s>"}},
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
        let mut req = request(json!([]));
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
        let mut req = request(json!([]));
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
        assert_eq!(other.forwarding_scope(), ForwardingScope::Guarded);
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
        assert_eq!(other.forwarding_scope(), ForwardingScope::Guarded);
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
        assert_eq!(other.forwarding_scope(), ForwardingScope::Guarded);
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
        assert_eq!(other.forwarding_scope(), ForwardingScope::Guarded);
    }

    #[test]
    fn raise_exception_surfaces_as_error() {
        let enc = jinja(json!({"chat_template": "{{ raise_exception('bad messages') }}"}));
        let err = enc.render(&request(json!([]))).unwrap_err();
        assert!(format!("{err:#}").contains("bad messages"), "got: {err:#}");
    }

    #[test]
    fn missing_messages_is_an_error() {
        assert!(deepseek_v4().render(&json!({"model": "m"})).is_err());
    }

    #[test]
    fn deepseek_native_detection() {
        assert!(ChatFormatter::deepseek_native(None, "deepseek-ai/DeepSeek-V4-Flash").is_some());
        assert!(ChatFormatter::deepseek_native(None, "deepseek-v4-tiny").is_some());
        assert!(ChatFormatter::deepseek_native(Some("deepseek_v4"), "alias").is_some());
        assert!(ChatFormatter::deepseek_native(Some("deepseek_v41"), "alias").is_some());
        assert!(ChatFormatter::deepseek_native(None, "deepseek-ai/DeepSeek-V4.1-Flash").is_some());
        assert!(ChatFormatter::deepseek_native(Some("deepseek_v32"), "DeepSeek-V3.2").is_some());
        assert!(ChatFormatter::deepseek_native(Some("inkling_mm_model"), "inkling").is_none());
        assert!(ChatFormatter::deepseek_native(Some("llama"), "deepseek-v4").is_none());
        assert!(ChatFormatter::deepseek_native(None, "deepseek-ai/DeepSeek-V3.2-Exp").is_none());
        assert!(ChatFormatter::deepseek_native(None, "Qwen/Qwen3-0.6B").is_none());
    }

    /// Byte-exact against the engine's `/tokenize` in its default chat mode:
    /// `[{user:"ABCD"}]` -> `[0, 128803, 51453, 128804, 128822]`.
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
        // The engine pops request kwargs.reasoning_effort before merging defaults,
        // then overlays merged kwargs on the effective request effort for Jinja.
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
                json!("low"),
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
            for controls in [
                json!({"reasoning_effort":"high"}),
                json!({"chat_template_kwargs":{"reasoning_effort":"high"}}),
            ] {
                let mut req = req.clone();
                req.as_object_mut()
                    .unwrap()
                    .extend(controls.as_object().unwrap().clone());
                assert_eq!(
                    enc.encode_for_worker(&tokenizer, &req, routing, true)
                        .unwrap(),
                    high
                );
                assert_eq!(
                    enc.encode_for_worker(&tokenizer, &req, routing, false)
                        .unwrap(),
                    none
                );
            }
        }
        req["chat_template_kwargs"] = json!({"reasoning_effort":null});
        assert_eq!(
            enc.encode_for_worker(&tokenizer, &req, false, true)
                .unwrap(),
            none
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
            let enc = ChatFormatter::kimi_native(Some("kimi_k3"), "kimi-k3")
                .unwrap()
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
            let enc = ChatFormatter::deepseek_native(Some(model_type), model_type)
                .unwrap()
                .with_defaults(
                    &serde_json::from_value(json!({"thinking":true, "reasoning_effort":null}))
                        .unwrap(),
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
        let enc = ChatFormatter::deepseek_native(Some("deepseek_v41"), "alias").unwrap();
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

    fn image_tokenizer(dir: &std::path::Path, tokens: &[&str]) -> Arc<Tokenizer> {
        let mut cfg: JsonValue =
            serde_json::from_str(include_str!("../../tests/fixtures/tiny_tokenizer.json")).unwrap();
        for (id, content) in (257..).zip(tokens) {
            cfg["added_tokens"].as_array_mut().unwrap().push(json!({
                "id": id, "content": content, "special": true, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false
            }));
        }
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, cfg.to_string()).unwrap();
        super::super::adapter::load(path.to_str().unwrap()).unwrap()
    }

    fn image_part(url: &str) -> JsonValue {
        json!({"type": "image_url", "image_url": {"url": url}})
    }

    fn minimax_image_formatter(dir: &std::path::Path) -> (ChatFormatter, Arc<Tokenizer>) {
        let tokenizer = image_tokenizer(dir, &minimax_m3::IMAGE_TOKENS);
        let formatter = ChatFormatter::from_tokenizer_config_with_type(
            json!({ "chat_template": minimax_m3::IMAGE_TEMPLATE }),
            None,
            Some("minimax_m3_vl"),
        )
        .unwrap()
        .unwrap()
        .with_image_token(&tokenizer);
        (formatter, tokenizer)
    }

    #[test]
    fn minimax_image_chats_forward_their_rendered_ids() {
        let dir = tempfile::tempdir().unwrap();
        let (formatter, tokenizer) = minimax_image_formatter(dir.path());
        let urls = ["https://example.com/a.png", "data:image/png;base64,AAAA"];
        let chat = request(json!([
            {"role": "user", "content": [image_part(urls[0]), {"type": "text", "text": "x"}]},
            {"role": "user", "content": [{"type": "text", "text": "z"}, image_part(urls[1])]}
        ]));
        let image = formatter.image_token().unwrap();
        let want = super::super::adapter::encode(&tokenizer, "]<]image[>[x|z]<]image[>[|").unwrap();
        assert_eq!(want.iter().filter(|&&id| id == image).count(), 2);
        assert_eq!(formatter.encode(&tokenizer, &chat).unwrap(), want);
        let (routing, forwarded) = formatter
            .encode_image_chat(&tokenizer, &chat, false)
            .unwrap();
        assert_eq!(forwarded.as_ref(), Some(&want));
        let images: Vec<String> = urls.iter().map(|url| url.to_string()).collect();
        assert_eq!(
            routing,
            super::super::tag_images(want.clone(), &[image], &images)
        );
        assert_eq!(
            routing,
            formatter.encode_for_routing(&tokenizer, &chat).unwrap()
        );
    }

    #[test]
    fn image_ids_need_the_minimax_placeholder_token() {
        let dir = tempfile::tempdir().unwrap();
        let (formatter, _) = minimax_image_formatter(dir.path());
        let empty = tempfile::tempdir().unwrap();
        let without_token = image_tokenizer(empty.path(), &[]);
        assert_eq!(
            formatter.with_image_token(&without_token).image_token(),
            None
        );
        let other = jinja(json!({ "chat_template": minimax_m3::IMAGE_TEMPLATE }));
        let (_, tokenizer) = minimax_image_formatter(dir.path());
        assert_eq!(other.with_image_token(&tokenizer).image_token(), None);
    }

    #[test]
    fn minimax_image_chats_forward_only_what_renders_exactly() {
        let dir = tempfile::tempdir().unwrap();
        let (formatter, tokenizer) = minimax_image_formatter(dir.path());
        for unrendered in [
            json!([image_part("https://example.com/a.png"), {"type": "video_url", "video_url": {"url": "v"}}]),
            json!([{"type": "input_image", "image_url": "https://example.com/a.png"}]),
            json!([image_part("https://example.com/a.png"), {"type": "text", "text": "]<]image[>["}]),
        ] {
            let chat = request(json!([{"role": "user", "content": unrendered}]));
            assert!(
                !matches!(
                    formatter.encode_image_chat(&tokenizer, &chat, false),
                    Ok((_, Some(_)))
                ),
                "{chat}"
            );
        }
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
        let flagged = formatter.render_parts(&flagged, false).unwrap();
        let spelled = formatter.render_parts(&spelled, false).unwrap();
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
        let affixes = super::super::adapter::PromptAffixes {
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
}
