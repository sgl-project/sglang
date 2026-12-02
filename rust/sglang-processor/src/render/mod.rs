//! Chat prompt rendering over `dynamo-renderer`, plus the formatters SGLang adds.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use dynamo_protocols::types::ChatCompletionRequestMessage;
use dynamo_renderer::kimi_k3::KimiK3Formatter;
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter, PromptFormatter, RenderedPrompt};
use serde_json::Value;
use thiserror::Error;

mod content_format;
mod legacy;
mod loader;
mod media;
mod models;
mod selection;
mod template;
mod thinking;

use self::legacy::LegacyFormatter;
use self::loader::DeveloperErrors;
pub use self::loader::load_chat_formatter;
pub use self::media::{extract_images, extract_videos, has_image_parts};
pub(crate) use self::models::deepseek_v4_thinking;
#[cfg(feature = "tokenizer")]
pub use self::models::kimi_k3_chunks;
pub use self::models::{DeepSeekTokenizer, continues_final_message};
use self::models::{
    ModelReasoningHooks, QWEN38_DEVELOPER_ERROR, deep_sort, encode_tools_to_typescript, is_glm53,
    is_minimax_m3, is_qwen38, is_step3p5, preserve_messages, render_deepseek_v4, render_glm53,
    render_kimi_k3, render_minimax_m3, render_qwen38, render_step3p5, takes_content_parts,
};
#[cfg(feature = "openai")]
pub(crate) use self::models::{
    deepseek_v4_continued_message, deepseek_v4_parse_start, deepseek_v4_special_tokens,
    deepseek_v4_task, pydantic_bool,
};
pub use self::selection::{ChatFormatterOptions, select_chat_formatter};
use self::template::ChatInput;
pub use self::template::{JinjaTemplate, TemplateArgs};
use self::thinking::ThinkingPolicy;
pub use self::thinking::ThinkingTemplates;
pub use crate::reasoning::{requested_effort, requested_thinking};

/// A prompt encoded by its formatter, with the images its placeholders refer to.
#[derive(Debug)]
pub struct EncodedPrompt {
    pub text: String,
    pub ids: Vec<u32>,
    pub images: Vec<String>,
}

/// Legacy stop strings: a single separator-style stop or a list of stops.
#[derive(Debug, Clone, PartialEq)]
pub enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

/// Forwarding eligibility scope for a loaded [`ChatFormatter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatForwardingScope {
    /// Never forward router-rendered `input_ids`.
    Never,
    /// Forward only ordinary text chats admitted by the guarded Jinja checks.
    Guarded,
    /// Verified model renderer: forward every text chat the shared preparation accepts.
    AllText,
}

/// Options controlling shared chat request preparation and validation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChatPrepareOptions {
    /// Standalone hosts without a Python engine fallback can allow tool
    /// schemas whose `pattern` or `patternProperties` use Python-only regex
    /// constructs after structural Draft 2020-12 and definite syntax validation
    /// pass across all tools.
    pub allow_unverified_schema_regex: bool,
}

/// Chunking strategy applied when encoding a [`PreparedChat`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PromptChunking {
    #[default]
    None,
    KimiK3,
}

/// A chat prompt formatter: either the model's HuggingFace Jinja template or a
/// legacy SGLang conversation template.
#[derive(Clone)]
pub enum ChatFormatter {
    HuggingFace {
        formatter: PromptFormatter,
        thinking: ThinkingTemplates,
        /// The template's own errors for a developer turn, which Dynamo would
        /// render as a system turn instead.
        developer_errors: DeveloperErrors,
        jinja: Option<JinjaTemplate>,
        /// Preserved template content format when strict Jinja rendering is
        /// disabled (e.g. non-Kimi `kimi_k3` parser downgrade).
        compat_content_parts: Option<bool>,
        /// Preserved `flattens_tool_content()` hook when strict Jinja rendering
        /// is disabled so models like GigaChat4 keep tool text part lists.
        compat_flatten_tool_content: bool,
    },
    KimiK25 {
        formatter: PromptFormatter,
        thinking: ThinkingTemplates,
        response_template_parser: bool,
    },
    /// DeepSeek-V4 through deepseek-recipe, with the checkpoint tokenizer when known.
    DeepSeekV4(Option<Arc<DeepSeekTokenizer>>),
    /// DeepSeek-V4.1 through deepseek-recipe, with the checkpoint tokenizer when known.
    DeepSeekV41(Option<Arc<DeepSeekTokenizer>>),
    /// GLM-5.3's Jinja template, which `render_request` renders as SGLang does.
    Glm53(PromptFormatter, bool, Option<bool>),
    /// Dynamo's K3 formatter: [`Self::render_prompt`] keeps Dynamo's request
    /// semantics, while [`Self::render_request`] follows SGLang's.
    KimiK3,
    /// Kimi-K3.1 (`model_type == "kimi_k31"`), which adds `"medium"` effort.
    KimiK31,
    /// MiniMax-M3's and M3.1's Jinja template, which `render_request` renders as SGLang does.
    MiniMaxM3 {
        formatter: PromptFormatter,
        /// MiniMax-M3.1 (template has no `thinking_mode` switch).
        minimax_m31: bool,
        /// Python's content format; unknown formats decline parts-list requests.
        content_parts: Option<bool>,
        /// Private context key, chosen not to collide with template variables.
        message_context: String,
        response_template_parser: bool,
    },
    /// Qwen3.8's Jinja template, which `render_request` renders as SGLang does.
    Qwen38 {
        formatter: PromptFormatter,
        thinking: ThinkingTemplates,
        /// SGLang hands the template content parts lists rather than strings.
        content_parts: bool,
        response_template_parser: bool,
    },
    /// StepFun's Jinja template (Step-3.5-Flash, Step-3.7-Flash, Step-5-Preview),
    /// which `render_request` renders as SGLang does.
    Step3p5 {
        formatter: PromptFormatter,
        thinking: ThinkingTemplates,
        /// Python's content format; unknown formats decline parts-list requests.
        content_parts: Option<bool>,
        /// Private context key, chosen not to collide with template variables.
        message_context: String,
        response_template_parser: bool,
    },
    Legacy(Box<LegacyFormatter>),
}

/// A prepared chat prompt for hosts that tokenize on a separate worker.
#[derive(Debug, Clone)]
pub struct PreparedChat {
    pub prompt: RenderedPrompt,
    pub continuation: String,
    pub ids: Option<Vec<u32>>,
    #[cfg_attr(not(feature = "tokenizer"), allow(dead_code))]
    pub(crate) chunking: PromptChunking,
    #[cfg_attr(not(feature = "tokenizer"), allow(dead_code))]
    pub(crate) add_special_tokens: bool,
    #[cfg_attr(not(feature = "tokenizer"), allow(dead_code))]
    pub(crate) truncate_prompt_to: Option<i64>,
}

impl PreparedChat {
    pub fn new(prompt: RenderedPrompt, continuation: String) -> Self {
        Self {
            prompt,
            continuation,
            ids: None,
            chunking: PromptChunking::None,
            add_special_tokens: false,
            truncate_prompt_to: None,
        }
    }

    pub fn into_text(self) -> String {
        self.prompt.into_text() + &self.continuation
    }

    /// Apply the prepared prompt's token limit before appending the continuation.
    pub fn truncate_prompt_ids<T>(&self, ids: &mut Vec<T>) {
        if let Some(length) = self.truncate_prompt_to {
            let limit = usize::try_from(length.unsigned_abs()).unwrap_or(usize::MAX);
            ids.truncate(if length < 0 {
                ids.len().saturating_sub(limit)
            } else {
                limit
            });
        }
    }
}

/// Raw chat history validated before the host reads its generation options.
pub struct ValidatedChat(Value);

impl ValidatedChat {
    pub fn with_tools(
        body: Value,
        options: ChatPrepareOptions,
    ) -> Result<(Self, Vec<Value>), TemplateError> {
        let tools = ChatFormatter::validate_chat_input(&body, options)?;
        Ok((Self(body), tools))
    }

    pub fn body(&self) -> &Value {
        &self.0
    }

    pub fn prepare(
        &self,
        formatter: &ChatFormatter,
        defaults: &HashMap<String, Value>,
    ) -> Result<PreparedChat, TemplateError> {
        formatter.prepare_chat_input(self.0.clone(), defaults, ChatInput::Chat, false)
    }
}

/// An ordinary chat-tokenize request with validated, normalized tool schemas.
pub struct ValidatedTokenizeChat(Value);

impl ValidatedTokenizeChat {
    pub fn new(mut body: Value, options: ChatPrepareOptions) -> Result<Self, TemplateError> {
        ChatFormatter::validate_chat_fields(&body)?;
        models::validate_tokenize_tools(&mut body, options.allow_unverified_schema_regex)
            .map_err(TemplateError::from)?;
        Ok(Self(body))
    }

    pub fn body(&self) -> &Value {
        &self.0
    }

    pub fn prepare(
        &self,
        formatter: &ChatFormatter,
        defaults: &HashMap<String, Value>,
        is_multimodal: bool,
    ) -> Result<PreparedChat, TemplateError> {
        formatter.prepare_chat_input(
            self.0.clone(),
            defaults,
            ChatInput::ValidatedTokenize,
            is_multimodal,
        )
    }

    pub fn prepare_compat(
        &self,
        formatter: &ChatFormatter,
        typed: &dynamo_protocols::types::CreateChatCompletionRequest,
        defaults: &HashMap<String, Value>,
        is_multimodal: bool,
    ) -> Result<PreparedChat, TemplateError> {
        formatter.prepare_typed(
            typed,
            &self.0,
            defaults,
            ChatInput::ValidatedTokenize,
            is_multimodal,
        )
    }
}

impl ChatFormatter {
    /// Render the request's messages to a single prompt string.
    #[cfg(test)]
    pub(super) fn render(&self, request: &dyn OAIChatLikeRequest) -> Result<String, TemplateError> {
        self.render_prompt(request).map(RenderedPrompt::into_text)
    }

    /// Render the request while preserving tokenizer trust boundaries required
    /// by native formatters such as Kimi K3.
    pub fn render_prompt(
        &self,
        request: &dyn OAIChatLikeRequest,
    ) -> Result<RenderedPrompt, TemplateError> {
        match self {
            ChatFormatter::HuggingFace {
                formatter,
                developer_errors,
                ..
            } => match developer_errors.for_request(request) {
                Some(message) => Err(TemplateError::Renderer {
                    message: message.to_owned(),
                }),
                None => render_oai(formatter, request),
            },
            // Requests `render_request` declines, media ones among them, land here.
            ChatFormatter::Qwen38 { .. } if has_developer_turn(request) => {
                Err(TemplateError::Renderer {
                    message: QWEN38_DEVELOPER_ERROR.to_owned(),
                })
            }
            ChatFormatter::Glm53(formatter, _, _)
            | ChatFormatter::MiniMaxM3 { formatter, .. }
            | ChatFormatter::Qwen38 { formatter, .. }
            | ChatFormatter::Step3p5 { formatter, .. } => render_oai(formatter, request),
            ChatFormatter::KimiK25 { formatter, .. } => {
                let mut args = request.chat_template_args().cloned().unwrap_or_default();
                if let Some(tools) = request.tools() {
                    let mut tools =
                        serde_json::to_value(tools).map_err(|error| TemplateError::Renderer {
                            message: format!("failed to serialize Kimi K2.5 tools: {error}"),
                        })?;
                    deep_sort(&mut tools);
                    if let Some(tool_array) = tools.as_array()
                        && let Some(typescript) = encode_tools_to_typescript(tool_array)
                    {
                        args.insert("tools_ts_str".into(), Value::String(typescript));
                    }
                    args.insert("tools".into(), tools);
                }
                render_oai(
                    formatter,
                    &TemplateArgsRequest {
                        request,
                        args,
                        messages: None,
                        tools: None,
                    },
                )
            }
            ChatFormatter::KimiK3 | ChatFormatter::KimiK31 => KimiK3Formatter::new(true)
                .render_prompt(request)
                .map_err(|error| TemplateError::Renderer {
                    message: error.to_string(),
                }),
            ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_) => {
                // Typed messages serialize straight to JSON, skipping minijinja.
                let messages = match request.typed_messages() {
                    Some(messages) => serde_json::to_value(messages),
                    None => serde_json::to_value(request.messages()),
                }
                .map_err(|error| TemplateError::Renderer {
                    message: format!("failed to serialize messages: {error}"),
                })?;
                let mut body = serde_json::json!({
                    "tools": request.tools(),
                    "reasoning_effort": request.reasoning_effort(),
                    "chat_template_kwargs": request.chat_template_args(),
                    "continue_final_message": !request.should_add_generation_prompt(),
                });
                body["messages"] = messages;
                self.render_request(body, &HashMap::new())
                    .map(|(prompt, _)| prompt)
            }
            ChatFormatter::Legacy(formatter) => formatter.render(request).map(RenderedPrompt::text),
        }
    }

    /// Render an SGLang chat request body under the server's default
    /// `chat_template_kwargs`, returning the prompt and the
    /// `continue_final_message` prefix SGLang tokenizes separately.
    /// The body must be one SGLang's `ChatCompletionRequest` accepts; it is not
    /// re-validated. Ordinary Jinja and legacy templates are handled here, as
    /// well as the model-specific renderers. A decline leaves compatibility
    /// rendering to the caller.
    pub fn render_request(
        &self,
        request: Value,
        default_kwargs: &HashMap<String, Value>,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        let prepared = self.render_chat_request(request, default_kwargs, ChatInput::Chat, false)?;
        if prepared.truncate_prompt_to.is_some() {
            return Err(TemplateError::NeedsRenderFallback {
                message: "token-level truncation requires encoding the prompt".into(),
            });
        }
        Ok((prepared.prompt, prepared.continuation))
    }

    fn render_chat_request(
        &self,
        request: Value,
        default_kwargs: &HashMap<String, Value>,
        input: ChatInput,
        is_multimodal: bool,
    ) -> Result<PreparedChat, TemplateError> {
        reject_input_ids_for_render(&request)?;
        let text = |(prompt, prefix)| (RenderedPrompt::text(prompt), prefix);
        let rendered = match self {
            // recipe renders a continued final message itself, so no prefix follows.
            ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_) => {
                let v41 = matches!(self, ChatFormatter::DeepSeekV41(_));
                // SGLang rejects images on a text-only server; multimodal /v1/tokenize declines.
                match render_deepseek_v4(v41, input, request, default_kwargs) {
                    Ok((prompt, images)) => {
                        if !images.is_empty() {
                            if is_multimodal && !matches!(input, ChatInput::Chat) {
                                Err(RenderError::Declined(
                                    "multimodal DeepSeek tokenization".into(),
                                ))
                            } else {
                                Err(RenderError::Failed(
                                    "image input is not supported for this model".into(),
                                ))
                            }
                        } else {
                            Ok((prompt, String::new()))
                        }
                    }
                    Err(message) => Err(RenderError::Failed(message)),
                }
            }
            ChatFormatter::Glm53(formatter, _, _) => {
                render_glm53(formatter, request, default_kwargs, input).map(text)
            }
            ChatFormatter::KimiK3 | ChatFormatter::KimiK31 => {
                let is_k31 = matches!(self, ChatFormatter::KimiK31);
                return render_kimi_k3(is_k31, request, default_kwargs, input)
                    .map_err(TemplateError::from);
            }
            ChatFormatter::MiniMaxM3 {
                formatter,
                content_parts,
                message_context,
                ..
            } => render_minimax_m3(
                formatter,
                *content_parts,
                message_context,
                request,
                default_kwargs,
                input,
            )
            .map(text),
            ChatFormatter::Qwen38 {
                formatter,
                content_parts,
                ..
            } => render_qwen38(formatter, *content_parts, request, default_kwargs, input).map(text),
            ChatFormatter::Step3p5 {
                formatter,
                content_parts,
                message_context,
                ..
            } => render_step3p5(
                formatter,
                *content_parts,
                message_context,
                request,
                default_kwargs,
                input,
            )
            .map(text),
            ChatFormatter::HuggingFace {
                formatter,
                jinja: Some(jinja),
                ..
            } => jinja
                .render(formatter, request, default_kwargs, input)
                .map_err(RenderError::from),
            ChatFormatter::Legacy(_) => {
                return self
                    .render_legacy_request(request, default_kwargs, input)
                    .map(|(prompt, continuation)| PreparedChat::new(prompt, continuation));
            }
            _ => Err(RenderError::Declined("this formatter's requests".into())),
        }
        .map_err(TemplateError::from)?;
        validate_parser_continuation(
            self.has_response_template_parser() && !rendered.1.is_empty(),
        )?;
        Ok(PreparedChat::new(rendered.0, rendered.1))
    }

    /// Prepare a request for a host's tokenizer, preserving prompt boundaries.
    pub fn prepare_chat(
        &self,
        request: &Value,
        defaults: &HashMap<String, Value>,
    ) -> Result<PreparedChat, TemplateError> {
        self.prepare_chat_with(request, defaults, ChatPrepareOptions::default())
    }

    /// [`Self::prepare_chat`] with caller-selected validation options.
    pub fn prepare_chat_with(
        &self,
        request: &Value,
        defaults: &HashMap<String, Value>,
        options: ChatPrepareOptions,
    ) -> Result<PreparedChat, TemplateError> {
        Self::validate_chat_input(request, options)?;
        self.prepare_chat_input(request.clone(), defaults, ChatInput::Chat, false)
    }

    fn prepare_chat_input(
        &self,
        request: Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
        is_multimodal: bool,
    ) -> Result<PreparedChat, TemplateError> {
        let mut prepared = self.render_chat_request(request, defaults, input, is_multimodal)?;
        match self {
            // Multimodal legacy deployments return text that /tokenize encodes
            // without specials. Text deployments encode in the conversation path.
            Self::Legacy(_) => prepared.add_special_tokens = !is_multimodal,
            Self::DeepSeekV4(tokenizer) | Self::DeepSeekV41(tokenizer) => {
                let tokenizer =
                    tokenizer
                        .as_ref()
                        .ok_or_else(|| TemplateError::NeedsRenderFallback {
                            message: "DeepSeek prompts without the checkpoint tokenizer".into(),
                        })?;
                prepared.ids = Some(
                    tokenizer
                        .encode(&prepared.prompt)
                        .map_err(|message| TemplateError::Renderer { message })?,
                );
            }
            _ => {}
        }
        Ok(prepared)
    }

    /// The explicit formatting mode of Python's `TokenizeRequest`.
    pub fn prepare_chat_format(
        &self,
        request: Value,
        defaults: &HashMap<String, Value>,
        add_generation_prompt: bool,
        add_special_tokens: bool,
        options: ChatPrepareOptions,
    ) -> Result<PreparedChat, TemplateError> {
        self.validate_chat_format(&request, add_generation_prompt, options)?;
        let mut prepared = self.render_chat_request(
            request,
            defaults,
            ChatInput::Tokenize(Some(add_generation_prompt)),
            false,
        )?;
        prepared.add_special_tokens = add_special_tokens;
        Ok(prepared)
    }

    /// Validate explicit tokenize options before rendering or using existing IDs.
    pub fn validate_chat_format(
        &self,
        request: &Value,
        add_generation_prompt: bool,
        options: ChatPrepareOptions,
    ) -> Result<(), TemplateError> {
        Self::validate_chat_input(request, options)?;
        self.validate_chat_format_mode(request, add_generation_prompt)
    }

    fn validate_chat_format_mode(
        &self,
        request: &Value,
        add_generation_prompt: bool,
    ) -> Result<(), TemplateError> {
        match self {
            // `serving_tokenize.py::_tokenize_chat_request`: legacy conversation
            // templates and native `chat_encoding_spec` encoders reject explicit
            // `add_generation_prompt` with 400.
            Self::Legacy(_)
            | Self::KimiK3
            | Self::KimiK31
            | Self::DeepSeekV4(_)
            | Self::DeepSeekV41(_) => {
                return Err(TemplateError::Renderer {
                    message: "add_generation_prompt is supported only with a Jinja chat template."
                        .into(),
                });
            }
            Self::HuggingFace { jinja: None, .. } => {
                return Err(TemplateError::NeedsRenderFallback {
                    message: "explicit formatting with this chat template".into(),
                });
            }
            Self::HuggingFace { jinja: Some(_), .. }
            | Self::KimiK25 { .. }
            | Self::Glm53(..)
            | Self::Qwen38 { .. }
            | Self::Step3p5 { .. }
            | Self::MiniMaxM3 { .. } => {}
        }
        if !add_generation_prompt
            && continues_final_message(request).map_err(RenderError::Failed)?
        {
            return Err(TemplateError::Renderer {
                message:
                    "continue_final_message needs add_generation_prompt to open the assistant turn"
                        .into(),
            });
        }
        Ok(())
    }

    /// The tokenization endpoint's front-door coercion, before Chat validation.
    pub fn normalize_tokenize_effort(request: &mut Value) -> Result<(), TemplateError> {
        if let Some(effort) = request.get_mut("reasoning_effort").filter(|v| !v.is_null()) {
            *effort = crate::reasoning::tokenize_effort(effort).map_err(RenderError::Failed)?;
        }
        Ok(())
    }

    pub fn validate_chat_effort(request: &Value) -> Result<(), TemplateError> {
        crate::reasoning::normalized_request_effort(request)
            .map(|_| ())
            .map_err(|message| TemplateError::Renderer { message })
    }

    /// Validate the SGLang message fields needed before explicit rendering or
    /// accepting already-tokenized input, including SGLang-specific roles.
    /// Return the effective tool declarations for generation with supplied IDs.
    pub fn validate_chat_input(
        request: &Value,
        options: ChatPrepareOptions,
    ) -> Result<Vec<Value>, TemplateError> {
        let messages = Self::validate_chat_fields(request)?;
        self::models::validated_tools(request, messages, options.allow_unverified_schema_regex)
            .map_err(TemplateError::from)
    }

    fn validate_chat_fields(request: &Value) -> Result<&[Value], TemplateError> {
        let messages = request["messages"]
            .as_array()
            .filter(|messages| !messages.is_empty())
            .ok_or_else(|| TemplateError::Renderer {
                message: "messages must be a nonempty array".into(),
            })?;
        for (index, message) in messages.iter().enumerate() {
            if !crate::chat_protocol::valid_message(message, self::media::valid_content_part) {
                return Err(TemplateError::Renderer {
                    message: format!("invalid chat message at index {index}"),
                });
            }
        }
        if !request["chat_template_kwargs"].is_null()
            && !request["chat_template_kwargs"].is_object()
        {
            return Err(TemplateError::Renderer {
                message: "chat_template_kwargs must be an object".into(),
            });
        }
        if request["chat_template_kwargs"]
            .get("chat_template")
            .is_some()
        {
            return Err(TemplateError::Renderer {
                message: "request-supplied chat_template is not allowed".into(),
            });
        }
        Self::validate_metadata_flags(request)?;
        Self::validate_chat_effort(request)?;
        continues_final_message(request).map_err(RenderError::Failed)?;
        Ok(messages)
    }

    /// `serving_chat.py::_validate_request`: metadata-only sampling outputs
    /// require `return_meta_info=true`.
    pub fn validate_metadata_flags(request: &Value) -> Result<(), TemplateError> {
        let enabled = |key: &str| request.get(key).map_or(Ok(false), crate::pydantic_bool);
        for flag in [
            "return_sampling_mask",
            "return_flat_raw_output_top_logprobs",
            "return_flat_raw_sampling_mask",
        ] {
            if enabled(flag).map_err(RenderError::Failed)?
                && !enabled("return_meta_info").map_err(RenderError::Failed)?
            {
                return Err(TemplateError::Renderer {
                    message: format!("{flag} requires return_meta_info=true."),
                });
            }
        }
        Ok(())
    }

    /// Run model-level serving validation when supplied IDs skip rendering.
    /// The message schema is validated by `validate_chat_input` first.
    pub fn validate_pretokenized_chat(
        formatter: Option<&Self>,
        request: &Value,
        model_type: Option<&str>,
        defaults: &HashMap<String, Value>,
        tokenize: bool,
    ) -> Result<(), TemplateError> {
        if let Some(formatter) = formatter {
            formatter.validate_model_request(request)?;
        }
        let hooks = formatter.map_or_else(
            || ModelReasoningHooks::from_model_type(model_type),
            |formatter| formatter.pretokenized_hooks(model_type),
        );
        hooks
            .validate_chat_request(request)
            .map_err(RenderError::Failed)?;
        if hooks.needs_effort_validation() {
            let input = if tokenize {
                ChatInput::Tokenize(None)
            } else {
                ChatInput::Chat
            };
            TemplateArgs::from_request(request, defaults, input, hooks)?;
        }
        Ok(())
    }

    fn validate_model_request(&self, request: &Value) -> Result<(), TemplateError> {
        match self {
            Self::KimiK3 | Self::KimiK31 => {
                models::validate_kimi_request(request).map_err(RenderError::Failed)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn pretokenized_hooks(&self, model_type: Option<&str>) -> ModelReasoningHooks {
        match self {
            Self::Legacy(legacy) => legacy.effective_hooks().merge_model_type(model_type),
            Self::HuggingFace {
                jinja: Some(jinja), ..
            } => jinja.effective_hooks().merge_model_type(model_type),
            Self::MiniMaxM3 { .. } => {
                let mut hooks = ModelReasoningHooks::from_model_type(model_type);
                hooks.minimax_m3 = true;
                hooks
            }
            _ => ModelReasoningHooks::from_model_type(model_type),
        }
    }

    /// Whether a host may fall back to typed compatibility rendering when
    /// `prepare_chat` declines a request.
    pub fn allows_compat_fallback(&self) -> bool {
        !matches!(self, Self::KimiK3 | Self::KimiK31)
    }

    /// Whether this formatter can serve OpenAI requests through `/generate`
    /// lowering (legacy conversation templates require host-side stop merging).
    pub fn supports_openai_lowering(&self) -> bool {
        self.stop_strs().is_none()
    }

    /// Whether this formatter is a native-only Dynamo fallback without a verified
    /// SGLang raw-request renderer (e.g. DeepSeek-V3.2 / Inkling / Kimi-K2.5).
    pub fn is_unverified_native(&self) -> bool {
        matches!(
            self,
            Self::HuggingFace { jinja: None, .. } | Self::KimiK25 { .. }
        )
    }

    /// Whether this formatter owns and invokes its own checkpoint tokenizer.
    pub fn owns_tokenizer(&self) -> bool {
        matches!(self, Self::DeepSeekV4(Some(_)) | Self::DeepSeekV41(Some(_)))
    }

    /// Whether this formatter is Kimi-K3 or Kimi-K3.1.
    pub fn is_kimi_k3(&self) -> bool {
        matches!(self, Self::KimiK3 | Self::KimiK31)
    }

    /// Whether this formatter is MiniMax-M3.1 (always-adaptive thinking, no
    /// `thinking_mode` switch in the selected template).
    pub fn is_minimax_m31(&self) -> bool {
        matches!(
            self,
            Self::MiniMaxM3 {
                minimax_m31: true,
                ..
            }
        )
    }

    /// Forwarding eligibility scope for router-rendered `input_ids`.
    /// Exhaustively matches every variant so new formatters must opt in.
    pub fn forwarding_scope(&self) -> ChatForwardingScope {
        match self {
            Self::HuggingFace { jinja: None, .. }
            | Self::KimiK25 { .. }
            | Self::Legacy(_)
            | Self::DeepSeekV4(None)
            | Self::DeepSeekV41(None) => ChatForwardingScope::Never,
            Self::HuggingFace { jinja: Some(_), .. } => ChatForwardingScope::Guarded,
            Self::DeepSeekV4(Some(_))
            | Self::DeepSeekV41(Some(_))
            | Self::Glm53(..)
            | Self::KimiK3
            | Self::KimiK31
            | Self::MiniMaxM3 { .. }
            | Self::Qwen38 { .. }
            | Self::Step3p5 { .. } => ChatForwardingScope::AllText,
        }
    }

    /// Whether this formatter's prompt encoding is compatible with a worker's
    /// configured reasoning and tool-call parsers.
    pub fn compatible_with_parsers(
        &self,
        reasoning_parser: Option<&str>,
        tool_call_parser: Option<&str>,
        has_prompt_affixes: bool,
    ) -> bool {
        if matches!(self, Self::DeepSeekV4(None) | Self::DeepSeekV41(None)) {
            return false;
        }
        if !has_prompt_affixes && !self.owns_tokenizer() {
            return false;
        }
        let reasoning = reasoning_parser.map(str::to_ascii_lowercase);
        if matches!(self, Self::Legacy(_)) && reasoning.is_some() {
            return false;
        }
        if matches!(
            reasoning.as_deref(),
            Some("hunyuan" | "beam" | "response_template")
        ) {
            return false;
        }
        let tool_parser = tool_call_parser.map(str::to_ascii_lowercase);
        match tool_parser.as_deref() {
            Some("deepseekv4") => matches!(self, Self::DeepSeekV4(Some(_))),
            Some("deepseekv41") => matches!(self, Self::DeepSeekV41(Some(_))),
            Some("kimi_k3") => self.is_kimi_k3(),
            Some("deepseekv32") => false,
            _ => true,
        }
    }

    fn has_response_template_parser(&self) -> bool {
        match self {
            Self::HuggingFace {
                jinja: Some(jinja), ..
            } => jinja.response_template_parser,
            Self::Glm53(_, response_template_parser, _)
            | Self::KimiK25 {
                response_template_parser,
                ..
            }
            | Self::MiniMaxM3 {
                response_template_parser,
                ..
            }
            | Self::Qwen38 {
                response_template_parser,
                ..
            }
            | Self::Step3p5 {
                response_template_parser,
                ..
            } => *response_template_parser,
            _ => false,
        }
    }

    /// Render and encode the request through one set of SGLang prompt rules.
    #[cfg(feature = "tokenizer")]
    pub fn encode_chat_request(
        &self,
        request: &Value,
        defaults: &HashMap<String, Value>,
        tokenizer: &dyn crate::TextTokenizer,
    ) -> Result<Vec<i32>, TemplateError> {
        self.encode_chat_request_with(request, defaults, tokenizer, ChatPrepareOptions::default())
    }

    /// [`Self::encode_chat_request`] with caller-selected validation options.
    #[cfg(feature = "tokenizer")]
    pub fn encode_chat_request_with(
        &self,
        request: &Value,
        defaults: &HashMap<String, Value>,
        tokenizer: &dyn crate::TextTokenizer,
        options: ChatPrepareOptions,
    ) -> Result<Vec<i32>, TemplateError> {
        self.prepare_chat_with(request, defaults, options)?
            .encode(tokenizer)
            .map_err(TemplateError::Tokenize)
    }

    /// DeepSeek-V4 or V4.1 through deepseek-recipe; `tokenizer_json`, the
    /// checkpoint's `tokenizer.json` text, lets [`Self::encode_request`] return ids.
    pub fn deepseek_v4(v41: bool, tokenizer_json: Option<&str>) -> Result<Self, String> {
        let tokenizer = tokenizer_json
            .map(DeepSeekTokenizer::from_json)
            .transpose()?
            .map(Arc::new);
        Ok(if v41 {
            ChatFormatter::DeepSeekV41(tokenizer)
        } else {
            ChatFormatter::DeepSeekV4(tokenizer)
        })
    }

    /// The prompt ids of [`Self::render_request`], for formatters that encode
    /// their own prompts: DeepSeek-V4 and V4.1 with their checkpoint tokenizer,
    /// whose plain text never parses as special tokens. `None` for the others.
    pub fn encode_request(
        &self,
        request: Value,
        default_kwargs: &HashMap<String, Value>,
    ) -> Option<Result<Vec<u32>, TemplateError>> {
        let tokenizer = match self {
            ChatFormatter::DeepSeekV4(tokenizer) | ChatFormatter::DeepSeekV41(tokenizer) => {
                tokenizer.as_ref()?
            }
            _ => return None,
        };
        Some(
            self.render_request(request, default_kwargs)
                .and_then(|(prompt, _)| {
                    tokenizer
                        .encode(&prompt)
                        .map_err(|message| TemplateError::Renderer { message })
                }),
        )
    }

    /// [`Self::encode_request`] on a multimodal server: the prompt, its ids, and
    /// its image sources in recipe's placeholder order. `None` unless DeepSeek.
    pub fn encode_multimodal_request(
        &self,
        request: Value,
        default_kwargs: &HashMap<String, Value>,
    ) -> Option<Result<EncodedPrompt, TemplateError>> {
        let (v41, tokenizer) = match self {
            ChatFormatter::DeepSeekV4(tokenizer) => (false, tokenizer.as_ref()?),
            ChatFormatter::DeepSeekV41(tokenizer) => (true, tokenizer.as_ref()?),
            _ => return None,
        };
        let encoded = render_deepseek_v4(v41, ChatInput::Chat, request, default_kwargs).and_then(
            |(prompt, images)| {
                Ok(EncodedPrompt {
                    ids: tokenizer.encode(&prompt)?,
                    text: prompt.into_text(),
                    images,
                })
            },
        );
        Some(encoded.map_err(|message| TemplateError::Renderer { message }))
    }

    /// The template's stop strings — Python `Conversation.stop_str`
    /// (`str | list[str] | None`). Legacy/builtin templates define them (e.g.
    /// chatml's `<|im_end|>`); the HuggingFace renderer carries none, matching
    /// Python's jinja path, which keeps only the request's own stops.
    pub fn stop_strs(&self) -> Option<OneOrMany<String>> {
        match self {
            ChatFormatter::HuggingFace { .. }
            | ChatFormatter::KimiK25 { .. }
            | ChatFormatter::DeepSeekV4(_)
            | ChatFormatter::DeepSeekV41(_)
            | ChatFormatter::Glm53(..)
            | ChatFormatter::KimiK3
            | ChatFormatter::KimiK31
            | ChatFormatter::MiniMaxM3 { .. }
            | ChatFormatter::Qwen38 { .. }
            | ChatFormatter::Step3p5 { .. } => None,
            ChatFormatter::Legacy(formatter) => formatter.spec.stop_str.clone(),
        }
    }

    /// Whether the template always reasons, as `template_detection` resolves
    /// GLM-5.3's (`glm53_always_think`) and the Jinja templates it detects.
    pub fn always_thinks(&self) -> bool {
        match self {
            ChatFormatter::Glm53(..) => true,
            ChatFormatter::HuggingFace { thinking, .. }
            | ChatFormatter::KimiK25 { thinking, .. }
            | ChatFormatter::Step3p5 { thinking, .. } => {
                thinking.default_policy() == ThinkingPolicy::Always
            }
            _ => false,
        }
    }

    /// The template's reasoning toggle kwarg and its default, as
    /// `template_detection` resolves Qwen3.8's (`enable_thinking_default_true`)
    /// and the Jinja templates it detects.
    pub fn reasoning_toggle(&self) -> Option<(&'static str, bool)> {
        match self {
            ChatFormatter::Qwen38 { .. } => Some(("enable_thinking", true)),
            ChatFormatter::HuggingFace { thinking, .. }
            | ChatFormatter::KimiK25 { thinking, .. }
            | ChatFormatter::Step3p5 { thinking, .. } => match thinking.default_policy() {
                ThinkingPolicy::TemplateToggle {
                    key,
                    default_enabled,
                } => Some((key, default_enabled)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Resolve the template's effective thinking mode and materialize its
    /// default under the exact kwarg the template consumes.
    pub fn resolve_thinking(
        &self,
        args: &mut Option<HashMap<String, Value>>,
        tools_enabled: bool,
        named_tool_choice: bool,
    ) -> Option<bool> {
        match self {
            ChatFormatter::HuggingFace { thinking, .. }
            | ChatFormatter::KimiK25 { thinking, .. }
            | ChatFormatter::Qwen38 { thinking, .. }
            | ChatFormatter::Step3p5 { thinking, .. } => thinking
                .for_request(tools_enabled)
                .apply(args, named_tool_choice),
            ChatFormatter::KimiK3 | ChatFormatter::KimiK31 => ThinkingTemplates::native(true, true)
                .for_request(tools_enabled)
                .apply(args, named_tool_choice),
            ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_) => {
                let enabled = deepseek_v4_thinking(
                    &serde_json::json!({ "chat_template_kwargs": args }),
                    &HashMap::new(),
                );
                args.get_or_insert_default()
                    .insert("thinking".into(), Value::Bool(enabled));
                Some(enabled)
            }
            // `template_detection`'s `glm53_always_think`.
            ChatFormatter::Glm53(..) => Some(true),
            // M3 reads `thinking_mode`, which its reasoning parser resolves.
            ChatFormatter::MiniMaxM3 { .. } | ChatFormatter::Legacy(_) => None,
        }
    }
}

fn reject_input_ids_for_render(request: &Value) -> Result<(), TemplateError> {
    if !request["input_ids"].is_null() {
        return Err(TemplateError::NeedsRenderFallback {
            message: "rendering messages when input_ids are supplied".into(),
        });
    }
    Ok(())
}

fn validate_parser_continuation(needs_prefix: bool) -> Result<(), TemplateError> {
    if needs_prefix {
        return Err(TemplateError::NeedsRenderFallback {
            message: "the Python response template's assistant continuation prefix".into(),
        });
    }
    Ok(())
}

fn has_developer_turn(request: &dyn OAIChatLikeRequest) -> bool {
    request.messages().try_iter().is_ok_and(|mut messages| {
        messages.any(|message| {
            message
                .get_attr("role")
                .is_ok_and(|role| role.as_str() == Some("developer"))
        })
    })
}

fn render_oai(
    formatter: &PromptFormatter,
    request: &dyn OAIChatLikeRequest,
) -> Result<RenderedPrompt, TemplateError> {
    let PromptFormatter::OAI(formatter) = formatter;
    formatter
        .render_prompt(request)
        .map_err(|error| TemplateError::Renderer {
            message: error.to_string(),
        })
}

/// Formatter-facing request view over adapted template arguments.
/// Native effort access and template arguments share the adapted value without
/// changing the original request; `messages` and `tools` replace its own when set.
struct TemplateArgsRequest<'a> {
    request: &'a dyn OAIChatLikeRequest,
    args: HashMap<String, Value>,
    messages: Option<minijinja::Value>,
    tools: Option<Option<Value>>,
}

impl OAIChatLikeRequest for TemplateArgsRequest<'_> {
    fn model(&self) -> String {
        self.request.model()
    }

    fn messages(&self) -> minijinja::Value {
        match &self.messages {
            Some(messages) => messages.clone(),
            None => self.request.messages(),
        }
    }

    fn typed_messages(&self) -> Option<&[ChatCompletionRequestMessage]> {
        match self.messages {
            Some(_) => None,
            None => self.request.typed_messages(),
        }
    }

    fn tools(&self) -> Option<minijinja::Value> {
        match &self.tools {
            Some(tools) => tools.as_ref().map(minijinja::Value::from_serialize),
            None => self.request.tools(),
        }
    }

    fn tool_choice(&self) -> Option<minijinja::Value> {
        self.request.tool_choice()
    }

    fn response_format(&self) -> Option<minijinja::Value> {
        self.request.response_format()
    }

    fn reasoning_effort(&self) -> Option<minijinja::Value> {
        // Native formatters read this accessor before consulting template arguments.
        self.args
            .get("reasoning_effort")
            .map(minijinja::Value::from_serialize)
            .or_else(|| self.request.reasoning_effort())
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.request.should_add_generation_prompt()
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

/// Why a parity renderer did not render a request.
#[derive(Debug)]
pub(crate) enum RenderError {
    /// A valid request it cannot render exactly as SGLang does, named by what
    /// it declines; [`ChatFormatter::render_request`] maps it to
    /// [`TemplateError::NeedsRenderFallback`].
    Declined(String),
    /// An invalid request, or one the template rejects.
    Failed(String),
}

impl From<String> for RenderError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

impl From<&str> for RenderError {
    fn from(message: &str) -> Self {
        Self::Failed(message.to_owned())
    }
}

impl From<RenderError> for TemplateError {
    fn from(error: RenderError) -> Self {
        match error {
            RenderError::Declined(message) => Self::NeedsRenderFallback { message },
            RenderError::Failed(message) => Self::Renderer { message },
        }
    }
}

impl From<TemplateError> for RenderError {
    fn from(error: TemplateError) -> Self {
        match error {
            TemplateError::NeedsRenderFallback { message } => Self::Declined(message),
            TemplateError::Renderer { message } => Self::Failed(message),
            error => Self::Failed(error.to_string()),
        }
    }
}

#[derive(Debug, Error)]
pub enum TemplateError {
    #[error("failed to read {kind} `{path}`: {source}")]
    Read {
        kind: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse {kind} `{path}`: {source}")]
    Parse {
        kind: &'static str,
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("chat template `{path}` is not a built-in name or a valid file path")]
    NotFound { path: PathBuf },

    #[error("chat template `{path}` is not a file")]
    NotFile { path: PathBuf },

    #[error("tokenizer config must be a JSON object")]
    ConfigNotObject,

    #[error("invalid chat template config: {source}")]
    Config {
        #[source]
        source: serde_json::Error,
    },

    #[error("tokenizer has no chat template")]
    Missing,

    #[error("tokenizer_config.json is required for this chat template source but was not found")]
    MissingConfig,

    #[error(transparent)]
    Tokenize(crate::ProcessorError),

    #[error("invalid chat template: {message}")]
    Renderer { message: String },

    /// A valid request [`ChatFormatter::render_request`] cannot render exactly as
    /// SGLang does; the host should render it another way, not reject it.
    #[error("the parity renderer declines {message}")]
    NeedsRenderFallback { message: String },

    #[error("legacy chat template `{path}` must be a JSON object")]
    LegacyNotObject { path: PathBuf },

    #[error("legacy chat template `{path}` requires string field `{field}`")]
    LegacyMissingField { path: PathBuf, field: String },

    #[error("unknown separator style `{style}` in `{path}`")]
    UnknownStyle { path: PathBuf, style: String },

    #[error("unknown separator style `{style}`")]
    InvalidStyle { style: String },

    #[error("sep2 is required for separator style `{style}` but is not set")]
    MissingSep2 { style: String },

    #[error("stop_str must be a single string for separator style `{style}`")]
    InvalidStopString { style: String },

    #[error("the {role} message should be a single text")]
    NonTextContent { role: &'static str },

    #[error("multimodal {role} message content is not supported by legacy templates")]
    MediaContent { role: &'static str },

    #[error("unsupported message role `{role}` in legacy chat template")]
    UnsupportedRole { role: &'static str },
}

#[cfg(test)]
mod tests {
    use super::{ChatFormatter, ChatForwardingScope};

    #[test]
    fn deepseek_without_checkpoint_tokenizer_never_forwards_or_matches_parsers() {
        for (v41, parser) in [(false, "deepseekv4"), (true, "deepseekv41")] {
            let fmt = ChatFormatter::deepseek_v4(v41, None).unwrap();
            assert_eq!(fmt.forwarding_scope(), ChatForwardingScope::Never);
            assert!(!fmt.compatible_with_parsers(None, Some(parser), true));
            assert!(!fmt.compatible_with_parsers(None, None, true));
        }
    }
}
