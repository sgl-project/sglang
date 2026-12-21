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
pub use self::media::{
    MediaKind, MediaPlaceholders, MediaPrompt, MediaRef, extract_images, extract_videos,
    has_image_parts,
};
pub(crate) use self::models::deepseek_v4_thinking;
#[cfg(feature = "tokenizer")]
pub use self::models::kimi_k3_chunks;
pub use self::models::{DeepSeekTokenizer, continues_final_message};
use self::models::{
    MINIMAX_M3_IMAGE_TOKEN, MiniMaxM3RenderTarget, ModelReasoningHooks, QWEN38_DEVELOPER_ERROR,
    deep_sort, encode_tools_to_typescript, is_beam, is_glm53, is_minimax_m3, is_qwen38, is_step3p5,
    preserve_messages, prints_arguments_as_xml, render_beam, render_deepseek_v4, render_glm53,
    render_kimi_k3, render_minimax_m3, render_qwen38, render_step3p5, takes_content_parts,
};
#[cfg(feature = "openai")]
pub(crate) use self::models::{
    deepseek_v4_continued_message, deepseek_v4_parse_start, deepseek_v4_special_tokens,
    deepseek_v4_task,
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

/// Options controlling shared chat request preparation and validation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChatPrepareOptions {
    /// Standalone hosts without a Python engine fallback can allow tool
    /// schemas containing `pattern` or `patternProperties` after structural
    /// Draft 2020-12 meta-schema validation passes across all tools.
    pub allow_unverified_schema_regex: bool,
}

/// Chunking strategy applied when encoding a [`PreparedChat`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PromptChunking {
    #[default]
    None,
    KimiK3,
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
        /// Preserved text-part flattening flag when strict Jinja rendering is
        /// disabled (true when the template uses the string content format).
        compat_flatten_text_parts: bool,
        /// Preserved `flattens_tool_content()` hook when strict Jinja rendering
        /// is disabled so models like GigaChat4 keep tool text part lists.
        compat_flatten_tool_content: bool,
        /// Whether `--reasoning-parser` uses a response template (`beam` / `response_template`).
        response_template_parser: bool,
        /// Model-specific reasoning validation and effort hooks preserved even on
        /// compat and native-fallback formatters.
        model_hooks: models::ModelReasoningHooks,
    },
    KimiK25 {
        formatter: PromptFormatter,
        thinking: ThinkingTemplates,
        response_template_parser: bool,
    },
    /// Beam's Jinja template, which `render_request` renders as SGLang does.
    Beam {
        formatter: PromptFormatter,
        /// Private context key, chosen not to collide with template variables.
        message_context: String,
        response_template_parser: bool,
    },
    /// DeepSeek-V4 through deepseek-recipe, with the checkpoint tokenizer when known.
    DeepSeekV4(Option<Arc<DeepSeekTokenizer>>),
    /// DeepSeek-V4.1 through deepseek-recipe, with the checkpoint tokenizer when known.
    DeepSeekV41(Option<Arc<DeepSeekTokenizer>>),
    /// GLM-5.3's Jinja template, which `render_request` renders as SGLang does.
    Glm53 {
        formatter: PromptFormatter,
        message_context: String,
        response_template_parser: bool,
        content_parts: Option<bool>,
    },
    /// Dynamo's K3 formatter: [`Self::render_prompt`] keeps Dynamo's request
    /// semantics, while [`Self::render_request`] follows SGLang's.
    KimiK3,
    /// Kimi-K3.1 (`model_type == "kimi_k31"`), which adds `"medium"` effort.
    KimiK31,
    /// MiniMax-M3's and M3.1's Jinja template, which `render_request` renders as SGLang does.
    MiniMaxM3 {
        formatter: PromptFormatter,
        /// The template prints tool-call argument scalars through M3's `to_xml`.
        xml_arguments: bool,
        /// Python's content format; unknown formats decline parts-list requests.
        content_parts: Option<bool>,
        /// Private context key, chosen not to collide with template variables.
        message_context: String,
        response_template_parser: bool,
        /// MiniMax-M3.1 (template has no `thinking_mode` switch).
        minimax_m31: bool,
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
    #[cfg(any(feature = "tokenizer", test))]
    pub(crate) fn truncate_prompt_ids(&self, ids: &mut Vec<i32>) {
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
    pub fn new(
        body: Value,
        defaults: &HashMap<String, Value>,
        options: ChatPrepareOptions,
    ) -> Result<Self, TemplateError> {
        ChatFormatter::validate_chat_request(&body, Some(defaults), options)?;
        Ok(Self(body))
    }

    pub fn with_tools(
        body: Value,
        defaults: &HashMap<String, Value>,
        options: ChatPrepareOptions,
    ) -> Result<(Self, Vec<Value>), TemplateError> {
        let tools = ChatFormatter::validate_chat_input(&body, defaults, options)?;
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
        formatter.prepare_chat_input(&self.0, defaults, ChatInput::Chat, false)
    }
}

/// An ordinary chat-tokenize request with validated, normalized tool schemas.
pub struct ValidatedTokenizeChat(Value);

impl ValidatedTokenizeChat {
    pub fn new(
        mut body: Value,
        defaults: &HashMap<String, Value>,
        options: ChatPrepareOptions,
    ) -> Result<Self, TemplateError> {
        ChatFormatter::validate_chat_fields(&body, Some(defaults))?;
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
            &self.0,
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
            ChatFormatter::Glm53 {
                formatter,
                message_context,
                ..
            } => {
                let mut messages = match request.typed_messages() {
                    Some(messages) => serde_json::to_value(messages),
                    None => serde_json::to_value(request.messages()),
                }
                .map_err(|error| TemplateError::Renderer {
                    message: error.to_string(),
                })?;
                dynamo_renderer::request_rules::normalize_tool_call_arguments(&mut messages)
                    .map_err(|error| TemplateError::Renderer {
                        message: error.to_string(),
                    })?;
                if let Some(messages) = messages.as_array_mut() {
                    messages.iter_mut().for_each(models::normalize_tool_content);
                }
                let mut args = request.chat_template_args().cloned().unwrap_or_default();
                args.insert(message_context.clone(), messages);
                render_oai(
                    formatter,
                    &TemplateArgsRequest {
                        request,
                        args,
                        messages: None,
                        tools: None,
                        add_generation_prompt: None,
                    },
                )
            }
            ChatFormatter::Beam { formatter, .. }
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
                        add_generation_prompt: None,
                    },
                )
            }
            ChatFormatter::KimiK3 => {
                KimiK3Formatter::new(true)
                    .render_prompt(request)
                    .map_err(|error| TemplateError::Renderer {
                        message: error.to_string(),
                    })
            }
            ChatFormatter::KimiK31 => KimiK3Formatter::new_k31(true)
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
    /// Validates effective tool declarations, Draft 2020-12 tool `parameters`
    /// schemas (declining unverified schema regexes), and `tool_choice` before
    /// dispatching; callers that need full chat-field validation first can use
    /// [`Self::prepare_chat`] or [`Self::validate_chat_input`]. Generic
    /// HuggingFace Jinja templates (`HuggingFace { jinja: Some(_), .. }`),
    /// Beam, DeepSeek-V4, V4.1, GLM-5.3, Kimi K3, Kimi K3.1, Legacy,
    /// MiniMax-M3, Qwen3.8 and StepFun render this way; downgraded/native
    /// `HuggingFace { jinja: None, .. }` and Kimi K2.5 decline with
    /// [`TemplateError::NeedsRenderFallback`] and use [`Self::render_prompt`]
    /// or [`Self::prepare_chat_compat`].
    pub fn render_request(
        &self,
        request: Value,
        default_kwargs: &HashMap<String, Value>,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        reject_input_ids_for_render(&request)?;
        if let Some(messages) = request["messages"].as_array()
            && !matches!(
                self,
                ChatFormatter::HuggingFace { jinja: None, .. } | ChatFormatter::KimiK25 { .. }
            )
        {
            self::models::validate_tools_only(&request, messages, false)?;
        }
        let prepared =
            self.render_chat_request(&request, default_kwargs, ChatInput::Chat, false)?;
        if prepared.truncate_prompt_to.is_some() {
            return Err(TemplateError::NeedsRenderFallback {
                message: "token-level truncation requires encoding the prompt".into(),
            });
        }
        Ok((prepared.prompt, prepared.continuation))
    }

    fn render_chat_request(
        &self,
        request: &Value,
        default_kwargs: &HashMap<String, Value>,
        input: ChatInput,
        is_multimodal: bool,
    ) -> Result<PreparedChat, TemplateError> {
        reject_input_ids_for_render(request)?;
        let text = |(prompt, prefix)| (RenderedPrompt::text(prompt), prefix);
        let rendered = match self {
            ChatFormatter::Beam {
                formatter,
                message_context,
                ..
            } => render_beam(formatter, message_context, request, default_kwargs, input).map(text),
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
            ChatFormatter::Glm53 {
                formatter,
                message_context,
                ..
            } => render_glm53(formatter, message_context, request, default_kwargs, input).map(text),
            ChatFormatter::KimiK3 | ChatFormatter::KimiK31 => {
                let is_k31 = matches!(self, ChatFormatter::KimiK31);
                return render_kimi_k3(is_k31, request, default_kwargs, input)
                    .map_err(TemplateError::from);
            }
            ChatFormatter::MiniMaxM3 {
                formatter,
                xml_arguments,
                content_parts,
                message_context,
                ..
            } => render_minimax_m3(
                MiniMaxM3RenderTarget {
                    formatter,
                    xml_arguments: *xml_arguments,
                    content_parts: *content_parts,
                    message_context,
                },
                request,
                default_kwargs,
                None,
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

    /// Whether prompts from this formatter encode with tokenizer special tokens
    /// (`add_special_tokens=true` for legacy conversation templates, `false` for
    /// Jinja and native templates).
    pub fn adds_special_tokens_on_encode(&self) -> bool {
        matches!(self, ChatFormatter::Legacy(_))
    }

    /// Placeholder tokens this formatter emits in
    /// [`Self::render_request_with_media`], by modality. All fields are `None`
    /// for formatters that decline media.
    pub fn media_placeholders(&self) -> MediaPlaceholders {
        match self {
            ChatFormatter::MiniMaxM3 {
                content_parts: Some(true),
                ..
            } => MediaPlaceholders {
                image: Some(MINIMAX_M3_IMAGE_TOKEN),
                ..MediaPlaceholders::default()
            },
            _ => MediaPlaceholders::default(),
        }
    }

    /// Render an SGLang chat request body with its supported media parts as
    /// placeholders: validates effective tool declarations, Draft 2020-12
    /// parameter schemas, and `tool_choice`, then returns the prompt,
    /// continuation prefix, media items in placeholder order, and placeholder
    /// tokens.
    pub fn render_request_with_media(
        &self,
        request: Value,
        default_kwargs: &HashMap<String, Value>,
    ) -> Result<MediaPrompt, TemplateError> {
        let ChatFormatter::MiniMaxM3 {
            formatter,
            xml_arguments,
            content_parts,
            message_context,
            ..
        } = self
        else {
            return Err(TemplateError::from(RenderError::Declined(
                "this formatter's media".into(),
            )));
        };
        reject_input_ids_for_render(&request)?;
        if let Some(messages) = request["messages"].as_array() {
            self::models::validate_tools_only(&request, messages, false)?;
        }
        let mut media = Vec::new();
        let (prompt, prefix) = render_minimax_m3(
            MiniMaxM3RenderTarget {
                formatter,
                xml_arguments: *xml_arguments,
                content_parts: *content_parts,
                message_context,
            },
            &request,
            default_kwargs,
            Some(&mut media),
            ChatInput::Chat,
        )
        .map_err(TemplateError::from)?;
        validate_parser_continuation(self.has_response_template_parser() && !prefix.is_empty())?;
        Ok(MediaPrompt {
            prompt: RenderedPrompt::text(prompt),
            prefix,
            media,
            placeholders: self.media_placeholders(),
        })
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
        Self::validate_chat_request(request, Some(defaults), options)?;
        self.prepare_chat_input(request, defaults, ChatInput::Chat, false)
    }

    fn prepare_chat_input(
        &self,
        request: &Value,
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
        request: &Value,
        defaults: &HashMap<String, Value>,
        add_generation_prompt: bool,
        add_special_tokens: bool,
        options: ChatPrepareOptions,
    ) -> Result<PreparedChat, TemplateError> {
        Self::validate_chat_request(request, Some(defaults), options)?;
        self.validate_chat_format_mode(request, add_generation_prompt, false)?;
        let mut prepared = self.render_chat_request(
            request,
            defaults,
            ChatInput::Tokenize(add_generation_prompt),
            false,
        )?;
        prepared.add_special_tokens = add_special_tokens;
        Ok(prepared)
    }

    /// Validate explicit tokenize options before rendering or using existing IDs.
    pub fn validate_chat_format(
        &self,
        request: &Value,
        defaults: &HashMap<String, Value>,
        add_generation_prompt: bool,
        options: ChatPrepareOptions,
    ) -> Result<(), TemplateError> {
        Self::validate_chat_request(request, Some(defaults), options)?;
        self.validate_chat_format_mode(request, add_generation_prompt, false)
    }

    fn validate_chat_request(
        request: &Value,
        defaults: Option<&HashMap<String, Value>>,
        options: ChatPrepareOptions,
    ) -> Result<(), TemplateError> {
        let messages = Self::validate_chat_fields(request, defaults)?;
        models::validate_tools_only(request, messages, options.allow_unverified_schema_regex)
            .map_err(TemplateError::from)
    }

    pub(super) fn validate_chat_format_mode(
        &self,
        request: &Value,
        add_generation_prompt: bool,
        allow_compat_fallback: bool,
    ) -> Result<(), TemplateError> {
        // `serving_tokenize.py::_tokenize_chat_request`: legacy conversation
        // templates and native `chat_encoding_spec` encoders reject explicit
        // `add_generation_prompt` with 400.
        let needs_compat = match self {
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
            Self::HuggingFace { jinja: None, .. } | Self::KimiK25 { .. } => true,
            Self::HuggingFace { jinja: Some(_), .. }
            | Self::Beam { .. }
            | Self::Glm53 { .. }
            | Self::Qwen38 { .. }
            | Self::Step3p5 { .. }
            | Self::MiniMaxM3 { .. } => false,
        };
        if !add_generation_prompt
            && continues_final_message(request).map_err(RenderError::Failed)?
        {
            return Err(TemplateError::Renderer {
                message:
                    "continue_final_message needs add_generation_prompt to open the assistant turn"
                        .into(),
            });
        }
        if needs_compat && !allow_compat_fallback {
            return Err(TemplateError::NeedsRenderFallback {
                message: "explicit formatting with this chat template".into(),
            });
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
    ) -> Result<(), TemplateError> {
        if let Some(message) = self::models::request_chat_template_error(request, Some(defaults)) {
            return Err(TemplateError::Renderer {
                message: message.into(),
            });
        }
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
            template::template_reasoning_args(request, defaults, hooks)
                .map_err(TemplateError::from)?;
        }
        Ok(())
    }

    fn validate_model_request(&self, request: &Value) -> Result<(), TemplateError> {
        if matches!(self, Self::KimiK3 | Self::KimiK31) {
            models::validate_kimi_request(request).map_err(RenderError::Failed)?;
        }
        Ok(())
    }

    fn pretokenized_hooks(&self, model_type: Option<&str>) -> ModelReasoningHooks {
        self.effective_hooks().merge_model_type(model_type)
    }

    /// Whether a host may fall back to typed compatibility rendering when
    /// `prepare_chat` declines a request.
    pub fn allows_compat_fallback(&self) -> bool {
        !matches!(
            self,
            Self::KimiK3 | Self::KimiK31 | Self::DeepSeekV4(_) | Self::DeepSeekV41(_)
        )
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
            | Self::Beam { .. }
            | Self::Legacy(_)
            | Self::DeepSeekV4(None)
            | Self::DeepSeekV41(None) => ChatForwardingScope::Never,
            Self::HuggingFace { jinja: Some(_), .. } => ChatForwardingScope::Guarded,
            Self::DeepSeekV4(Some(_))
            | Self::DeepSeekV41(Some(_))
            | Self::Glm53 { .. }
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
        if self.is_unverified_native()
            || matches!(self, Self::DeepSeekV4(None) | Self::DeepSeekV41(None))
        {
            return false;
        }
        if !has_prompt_affixes && !self.owns_tokenizer() {
            return false;
        }
        let reasoning = reasoning_parser.map(str::to_ascii_lowercase);
        if matches!(self, Self::Legacy(_)) && reasoning.is_some() {
            return false;
        }
        // Parsers that require worker-side request normalization (`qwen4`, `hunyuan`),
        // custom Python-only encoders (`ergo`, `ernie55`, `inkling`), or worker-rendered
        // prompt text to determine initial reasoning state (`beam`, `response_template`,
        // `gemma4`, `minimax-m3`).
        match reasoning.as_deref() {
            Some(
                "hunyuan" | "beam" | "response_template" | "qwen4" | "gemma4" | "minimax-m3"
                | "ergo" | "ernie55" | "inkling",
            ) => return false,
            Some("deepseek-v4") if !matches!(self, Self::DeepSeekV4(Some(_))) => return false,
            Some("deepseek-v41") if !matches!(self, Self::DeepSeekV41(Some(_))) => return false,
            Some("kimi_k3") if !self.is_kimi_k3() => return false,
            _ => {}
        }
        let tool_parser = tool_call_parser.map(str::to_ascii_lowercase);
        match tool_parser.as_deref() {
            Some("deepseekv4") => matches!(self, Self::DeepSeekV4(Some(_))),
            Some("deepseekv41") => matches!(self, Self::DeepSeekV41(Some(_))),
            Some("kimi_k3") => self.is_kimi_k3(),
            Some("deepseekv32" | "ergo" | "ernie55") => false,
            _ => true,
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

    /// Select `KimiK31` vs `KimiK3` matching `dynamo_renderer::kimi_k3_formatter_for`:
    /// `model_type` is authoritative; fall back to display name only when absent.
    pub fn kimi_k3_for(model_type: Option<&str>, display_name: &str) -> Self {
        let is_k31 = match model_type {
            Some(model_type) => model_type.eq_ignore_ascii_case("kimi_k31"),
            None => {
                let lower = display_name.to_ascii_lowercase();
                [
                    "kimi-k3.1",
                    "kimi_k3.1",
                    "kimik3.1",
                    "kimi-k31",
                    "kimi_k31",
                    "kimik31",
                ]
                .iter()
                .any(|needle| lower.contains(needle))
            }
        };
        if is_k31 { Self::KimiK31 } else { Self::KimiK3 }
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

    /// [`Self::encode_request`] on a multimodal server: validates effective
    /// tool declarations, Draft 2020-12 parameter schemas, and `tool_choice`,
    /// then returns the prompt, its ids, and its image sources in recipe's
    /// placeholder order. `None` unless DeepSeek.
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
        if let Some(messages) = request["messages"].as_array()
            && let Err(error) = self::models::validate_tools_only(&request, messages, false)
        {
            return Some(Err(TemplateError::from(error)));
        }
        let encoded = render_deepseek_v4(v41, ChatInput::Chat, &request, default_kwargs).and_then(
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
            | ChatFormatter::Beam { .. }
            | ChatFormatter::KimiK25 { .. }
            | ChatFormatter::DeepSeekV4(_)
            | ChatFormatter::DeepSeekV41(_)
            | ChatFormatter::Glm53 { .. }
            | ChatFormatter::KimiK3
            | ChatFormatter::KimiK31
            | ChatFormatter::MiniMaxM3 { .. }
            | ChatFormatter::Qwen38 { .. }
            | ChatFormatter::Step3p5 { .. } => None,
            ChatFormatter::Legacy(formatter) => formatter.spec.stop_str.clone(),
        }
    }

    /// Whether the template always reasons (Beam, GLM-5.3, and detected Jinja
    /// templates).
    pub fn always_thinks(&self) -> bool {
        match self {
            ChatFormatter::Beam { .. } | ChatFormatter::Glm53 { .. } => true,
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
        _tools_enabled: bool,
        named_tool_choice: bool,
    ) -> Option<bool> {
        match self {
            ChatFormatter::HuggingFace { thinking, .. }
            | ChatFormatter::KimiK25 { thinking, .. }
            | ChatFormatter::Qwen38 { thinking, .. }
            | ChatFormatter::Step3p5 { thinking, .. } => {
                thinking.default_policy().apply(args, named_tool_choice)
            }
            ChatFormatter::KimiK3 | ChatFormatter::KimiK31 => ThinkingTemplates::native(true, true)
                .default_policy()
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
            ChatFormatter::Beam { .. } | ChatFormatter::Glm53 { .. } => Some(true),
            // M3 reads `thinking_mode`, which its reasoning parser resolves.
            ChatFormatter::MiniMaxM3 { .. } | ChatFormatter::Legacy(_) => None,
        }
    }

    /// The tokenization endpoint's front-door coercion, before Chat validation.
    pub fn normalize_tokenize_effort(request: &mut Value) -> Result<(), TemplateError> {
        if let Some(effort) = request.get_mut("reasoning_effort").filter(|v| !v.is_null()) {
            *effort = crate::reasoning::tokenize_effort(effort)
                .map_err(|message| TemplateError::Renderer { message })?;
        }
        Ok(())
    }

    /// Validate the request's reasoning effort (`thinking.effort`,
    /// `reasoning.effort` / `reasoning.reasoning_effort`, or `reasoning_effort`)
    /// against `protocol.py`'s `ReasoningEffortType` tiers and `[0, 0.99]` range.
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
        defaults: &HashMap<String, Value>,
        options: ChatPrepareOptions,
    ) -> Result<Vec<Value>, TemplateError> {
        let messages = Self::validate_chat_fields(request, Some(defaults))?;
        self::models::validated_tools(request, messages, options.allow_unverified_schema_regex)
            .map_err(TemplateError::from)
    }

    fn validate_chat_fields<'a>(
        request: &'a Value,
        defaults: Option<&HashMap<String, Value>>,
    ) -> Result<&'a [Value], TemplateError> {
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
        if let Some(message) = self::models::request_chat_template_error(request, defaults) {
            return Err(TemplateError::Renderer {
                message: message.into(),
            });
        }
        Self::validate_metadata_flags(request)?;
        Self::validate_chat_effort(request)?;
        continues_final_message(request).map_err(|message| TemplateError::Renderer { message })?;
        Ok(messages)
    }

    /// `serving_chat.py::_validate_request`: metadata-only sampling outputs
    /// require `return_meta_info=true`.
    pub fn validate_metadata_flags(request: &Value) -> Result<(), TemplateError> {
        let parse = |key: &str| {
            request
                .get(key)
                .map_or(Ok(false), crate::pydantic_bool)
                .map_err(|error| TemplateError::Renderer {
                    message: format!("{key}: {error}"),
                })
        };
        let meta = parse("return_meta_info")?;
        let mut required_by = None;
        for flag in [
            "return_sampling_mask",
            "return_flat_raw_output_top_logprobs",
            "return_flat_raw_sampling_mask",
        ] {
            if parse(flag)? && !meta {
                required_by.get_or_insert(flag);
            }
        }
        if let Some(flag) = required_by {
            return Err(TemplateError::Renderer {
                message: format!("{flag} requires return_meta_info=true."),
            });
        }
        Ok(())
    }
    pub(super) fn has_response_template_parser(&self) -> bool {
        match self {
            Self::HuggingFace {
                response_template_parser,
                ..
            }
            | Self::Beam {
                response_template_parser,
                ..
            }
            | Self::Glm53 {
                response_template_parser,
                ..
            }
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
    tools: Option<Option<&'a Value>>,
    add_generation_prompt: Option<bool>,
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
        self.add_generation_prompt
            .unwrap_or_else(|| self.request.should_add_generation_prompt())
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

/// Why a parity renderer did not render a request.
#[derive(Debug, Clone)]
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

    #[error("invalid chat template: {message}")]
    NamedTemplate { message: String },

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
    use std::collections::HashMap;

    use dynamo_renderer::RenderedPrompt;
    use serde_json::json;

    use super::{
        ChatFormatter, ChatForwardingScope, ChatPrepareOptions, PreparedChat, TemplateError,
    };

    fn from_template(template: &str) -> ChatFormatter {
        ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap()
    }

    #[test]
    fn explicit_renderers_decline_assistant_thinking_content_parts() {
        let formatters: [(&str, ChatFormatter); 7] = [
            (
                "glm53",
                from_template(
                    "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>{{ messages }}",
                ),
            ),
            (
                "beam",
                from_template("{# <|channel|> <rfl:parameter #}{{ messages }}"),
            ),
            (
                "step3p5",
                from_template(
                    "{# <|im_start|>tool_response <im_patch> <function= <parameter= image #}{{ messages }}",
                ),
            ),
            (
                "qwen38_string",
                from_template(
                    "{# <|im_start|> <function= <parameter= preserve_thinking Reasoning effort is set to #}{{ messages }}",
                ),
            ),
            (
                "qwen38_parts",
                from_template(
                    "{# <|im_start|> <function= <parameter= preserve_thinking Reasoning effort is set to <|vision_start|> #}{{ messages }}",
                ),
            ),
            ("kimi_k3", ChatFormatter::KimiK3),
            ("kimi_k31", ChatFormatter::KimiK31),
        ];
        assert!(matches!(formatters[0].1, ChatFormatter::Glm53 { .. }));
        assert!(matches!(formatters[1].1, ChatFormatter::Beam { .. }));
        assert!(matches!(
            formatters[2].1,
            ChatFormatter::Step3p5 {
                content_parts: Some(true),
                ..
            }
        ));
        assert!(matches!(
            formatters[3].1,
            ChatFormatter::Qwen38 {
                content_parts: false,
                ..
            }
        ));
        assert!(matches!(
            formatters[4].1,
            ChatFormatter::Qwen38 {
                content_parts: true,
                ..
            }
        ));

        let parts = [
            (
                "thinking",
                json!({"type": "thinking", "thinking": "step 1"}),
            ),
            ("reasoning", json!({"type": "reasoning", "text": "step 2"})),
        ];
        for (name, formatter) in &formatters {
            for (kind, part) in &parts {
                let request = json!({
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": [part, {"type": "text", "text": "Answer"}]},
                        {"role": "user", "content": "Next"},
                    ]
                });
                match formatter.render_request(request, &HashMap::new()) {
                    Err(TemplateError::NeedsRenderFallback { message }) => {
                        assert!(
                            message.contains("thinking content parts"),
                            "{name} {kind}: unexpected decline message: {message}"
                        );
                    }
                    other => panic!(
                        "{name} {kind}: expected thinking-part decline, got {:?}",
                        other.map(|(prompt, prefix)| (prompt.into_text(), prefix))
                    ),
                }
            }
        }
    }

    #[test]
    fn validate_metadata_flags_checks_return_meta_info_unconditionally_and_requires_it_for_masks() {
        for valid in [
            json!({}),
            json!({"return_meta_info": false}),
            json!({"return_meta_info": "yes", "return_sampling_mask": 1}),
            json!({
                "return_meta_info": 1,
                "return_sampling_mask": "on",
                "return_flat_raw_output_top_logprobs": "true",
                "return_flat_raw_sampling_mask": true,
            }),
            json!({
                "return_meta_info": 0,
                "return_sampling_mask": "off",
                "return_flat_raw_output_top_logprobs": false,
                "return_flat_raw_sampling_mask": 0,
            }),
        ] {
            ChatFormatter::validate_metadata_flags(&valid)
                .unwrap_or_else(|err| panic!("{valid}: unexpected error: {err}"));
        }

        // `return_meta_info` is validated even when no mask flag is enabled.
        for bad_meta in [
            json!({"return_meta_info": "maybe"}),
            json!({"return_meta_info": null}),
            json!({"return_meta_info": 2, "return_sampling_mask": false}),
        ] {
            match ChatFormatter::validate_metadata_flags(&bad_meta) {
                Err(TemplateError::Renderer { message }) => {
                    assert!(
                        message.contains("return_meta_info")
                            && message.contains("expected a boolean"),
                        "{bad_meta}: {message}"
                    );
                }
                other => panic!("{bad_meta}: expected Renderer error, got {other:?}"),
            }
        }

        // Mask flags must also be valid booleans before reporting missing `return_meta_info`.
        for (req, expected_field) in [
            (
                json!({"return_sampling_mask": "maybe"}),
                "return_sampling_mask",
            ),
            (
                json!({"return_sampling_mask": true, "return_flat_raw_sampling_mask": null}),
                "return_flat_raw_sampling_mask",
            ),
            (
                json!({"return_flat_raw_output_top_logprobs": 2}),
                "return_flat_raw_output_top_logprobs",
            ),
        ] {
            match ChatFormatter::validate_metadata_flags(&req) {
                Err(TemplateError::Renderer { message }) => {
                    assert!(
                        message.contains(expected_field) && message.contains("expected a boolean"),
                        "{req}: {message}"
                    );
                }
                other => panic!("{req}: expected Renderer error, got {other:?}"),
            }
        }

        for flag in [
            "return_sampling_mask",
            "return_flat_raw_output_top_logprobs",
            "return_flat_raw_sampling_mask",
        ] {
            let req = json!({flag: true, "return_meta_info": false});
            match ChatFormatter::validate_metadata_flags(&req) {
                Err(TemplateError::Renderer { message }) => {
                    assert_eq!(message, format!("{flag} requires return_meta_info=true."));
                }
                other => panic!("{req}: expected Renderer error, got {other:?}"),
            }
        }
    }

    #[test]
    fn normalize_tokenize_effort_coerces_and_reports_concrete_errors() {
        let mut absent = json!({});
        ChatFormatter::normalize_tokenize_effort(&mut absent).unwrap();
        assert_eq!(absent, json!({}));

        let mut null_effort = json!({"reasoning_effort": null});
        ChatFormatter::normalize_tokenize_effort(&mut null_effort).unwrap();
        assert_eq!(null_effort["reasoning_effort"], json!(null));

        for (raw, want) in [(json!("off"), json!("none")), (json!(false), json!(0.0))] {
            let mut body = json!({"reasoning_effort": raw});
            ChatFormatter::normalize_tokenize_effort(&mut body).unwrap();
            assert_eq!(body["reasoning_effort"], want);
        }

        let mut bad = json!({"reasoning_effort": true});
        assert!(matches!(
            ChatFormatter::normalize_tokenize_effort(&mut bad),
            Err(TemplateError::Renderer { ref message })
                if message.contains("must be in [0, 0.99], got 1")
        ));
    }

    #[test]
    fn validate_chat_effort_accepts_valid_shapes_and_reports_concrete_errors() {
        ChatFormatter::validate_chat_effort(&json!({})).unwrap();
        ChatFormatter::validate_chat_effort(&json!({"reasoning": {"effort": "off"}})).unwrap();

        assert!(matches!(
            ChatFormatter::validate_chat_effort(&json!({"reasoning_effort": 1.0})),
            Err(TemplateError::Renderer { ref message }) if message.contains("must be in [0, 0.99]")
        ));
        assert!(matches!(
            ChatFormatter::validate_chat_effort(&json!({"reasoning_effort": "bogus"})),
            Err(TemplateError::Renderer { ref message })
                if message.contains("invalid reasoning effort")
        ));
    }

    #[test]
    fn multimodal_entry_points_validate_tool_schemas_and_tool_choice() {
        let minimax = ChatFormatter::from_tokenizer_config_with_type(
            &json!({
                "chat_template": "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}]<]image[>[{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}"
            }),
            Some("minimax_m3_vl"),
        )
        .unwrap();
        let minimal_tokenizer = json!({
            "added_tokens": [],
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "hi": 1}},
        })
        .to_string();
        let dsv4 = ChatFormatter::deepseek_v4(false, Some(&minimal_tokenizer)).unwrap();
        let dsv41 = ChatFormatter::deepseek_v4(true, Some(&minimal_tokenizer)).unwrap();
        let defaults = HashMap::new();

        let bad_schema = json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "text", "text": "describe"},
            ]}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {"type": "object", "properties": ["bad"]},
                },
            }],
        });
        let required_without_tools = json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "text", "text": "describe"},
            ]}],
            "tool_choice": "required",
        });
        let regex_schema = json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "text", "text": "describe"},
            ]}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "match_id",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "string", "pattern": "^[a-z]+$"}},
                    },
                },
            }],
        });

        enum ExpectedErr {
            RendererExact(&'static str),
            RendererContains(&'static str),
            FallbackExact(&'static str),
        }
        let check =
            |label: &str, case: &str, err: TemplateError, want: &ExpectedErr| match (want, err) {
                (ExpectedErr::RendererExact(msg), TemplateError::Renderer { message }) => {
                    assert_eq!(message, *msg, "{label} {case}");
                }
                (ExpectedErr::RendererContains(sub), TemplateError::Renderer { message }) => {
                    assert!(message.contains(sub), "{label} {case}: {message}");
                }
                (
                    ExpectedErr::FallbackExact(msg),
                    TemplateError::NeedsRenderFallback { message },
                ) => {
                    assert_eq!(message, *msg, "{label} {case}");
                }
                (_, other) => panic!("{label} {case}: unexpected error {other:?}"),
            };

        for (case, payload, want) in [
            (
                "bad_schema",
                bad_schema,
                ExpectedErr::RendererContains("Tool 0 function has invalid 'parameters' schema:"),
            ),
            (
                "required_without_tools",
                required_without_tools,
                ExpectedErr::RendererExact(
                    "Tools cannot be empty if tool choice is set to required.",
                ),
            ),
            (
                "regex_schema",
                regex_schema,
                ExpectedErr::FallbackExact("Tool 0 tool schema regex requires Python validation"),
            ),
        ] {
            let err = minimax
                .render_request_with_media(payload.clone(), &defaults)
                .unwrap_err();
            check("minimax", case, err, &want);
            for (name, formatter) in [("deepseek_v4", &dsv4), ("deepseek_v41", &dsv41)] {
                let err = formatter
                    .encode_multimodal_request(payload.clone(), &defaults)
                    .unwrap_or_else(|| panic!("{name} {case}: expected Some(Err)"))
                    .unwrap_err();
                check(name, case, err, &want);
            }
        }
    }

    #[test]
    fn validate_chat_input_and_prepare_options_match_protocol() {
        let valid = json!({
            "messages": [
                {
                    "role": "root",
                    "content": "be concise",
                    "tools": [{
                        "function": {
                            "name": "msg_tool",
                            "parameters": {"$id": "#msg", "type": "OBJECT"},
                        }
                    }],
                },
                {"role": "developer", "content": "follow rules"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "default"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "plan"},
                        {"type": "text", "text": "done"},
                    ],
                    "phase": "commentary",
                    "prefix": "false",
                },
                {"role": "latest_reminder", "content": "stay brief"},
            ],
            "tools": [{
                "type": "function",
                "defer_loading": "true",
                "function": {
                    "name": "req_tool",
                    "parameters": {"type": "OBJECT", "properties": {"id": {"type": "Int32"}}},
                },
            }],
            "tool_choice": {"type": "function", "function": {"name": "msg_tool"}},
            "return_meta_info": true,
            "return_sampling_mask": true,
            "reasoning_effort": "off",
            "continue_final_message": "false",
        });
        let empty = HashMap::new();
        let tools =
            ChatFormatter::validate_chat_input(&valid, &empty, ChatPrepareOptions::default())
                .unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["function"]["name"], "req_tool");
        assert_eq!(tools[0]["defer_loading"], true);
        assert_eq!(tools[0]["function"]["defer_loading"], true);
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
        assert_eq!(
            tools[0]["function"]["parameters"]["properties"]["id"]["type"],
            "integer"
        );
        assert_eq!(tools[1]["type"], "function");
        assert_eq!(tools[1]["function"]["name"], "msg_tool");
        assert_eq!(tools[1]["function"]["parameters"]["$id"], "#msg");
        assert_eq!(tools[1]["function"]["parameters"]["type"], "object");

        // `ChatPrepareOptions::allow_unverified_schema_regex` controls regex decline vs acceptance.
        let with_regex = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "match_id",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "string", "pattern": "^[a-z]+$"}},
                    },
                },
            }],
        });
        match ChatFormatter::validate_chat_input(&with_regex, &empty, ChatPrepareOptions::default())
        {
            Err(TemplateError::NeedsRenderFallback { message }) => {
                assert_eq!(
                    message,
                    "Tool 0 tool schema regex requires Python validation"
                );
            }
            other => panic!("expected regex fallback decline, got {other:?}"),
        }
        let allowed = ChatFormatter::validate_chat_input(
            &with_regex,
            &empty,
            ChatPrepareOptions {
                allow_unverified_schema_regex: true,
            },
        )
        .unwrap();
        assert_eq!(allowed.len(), 1);
        assert_eq!(allowed[0]["function"]["name"], "match_id");

        // Concrete validation errors for every checked field.
        for (req, expected) in [
            (json!({}), "messages must be a nonempty array"),
            (json!({"messages": []}), "messages must be a nonempty array"),
            (
                json!({"messages": [{"role": "user", "content": "ok"}, {"role": "user", "content": [{"type": "thinking", "thinking": "nope"}]}]}),
                "invalid chat message at index 1",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AA==", "format": "ogg"}}]}]}),
                "invalid chat message at index 0",
            ),
            (
                json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "bad"}),
                "chat_template_kwargs must be an object",
            ),
            (
                json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"chat_template": "x"}}),
                "Request-supplied chat_template is not allowed.",
            ),
            (
                json!({"messages": [{"role": "user", "content": "hi"}], "return_sampling_mask": true}),
                "return_sampling_mask requires return_meta_info=true.",
            ),
            (
                json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "bogus"}),
                "invalid reasoning effort",
            ),
            (
                json!({"messages": [{"role": "user", "content": "hi"}], "continue_final_message": "maybe"}),
                "expected a boolean",
            ),
            (
                json!({"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"}),
                "Tools cannot be empty if tool choice is set to required.",
            ),
        ] {
            match ChatFormatter::validate_chat_input(&req, &empty, ChatPrepareOptions::default()) {
                Err(TemplateError::Renderer { message }) => {
                    assert!(
                        message.contains(expected),
                        "{req}: expected `{expected}`, got `{message}`"
                    );
                }
                other => panic!("{req}: expected Renderer error, got {other:?}"),
            }
        }

        // `request_chat_template_error` allows a request carrying the exact
        // server-default `chat_template` value, matching `serving_base.py`.
        let req = json!({"chat_template_kwargs": {"chat_template": "T"}});
        let matching = HashMap::from([("chat_template".into(), json!("T"))]);
        let different = HashMap::from([("chat_template".into(), json!("OTHER"))]);
        assert_eq!(
            super::models::request_chat_template_error(&req, Some(&matching)),
            None
        );
        assert_eq!(
            super::models::request_chat_template_error(&req, Some(&different)),
            Some("Request-supplied chat_template is not allowed.")
        );
        assert_eq!(
            super::models::request_chat_template_error(&req, None),
            Some("Request-supplied chat_template is not allowed.")
        );
    }

    #[test]
    fn legacy_render_request_validates_tools_and_tool_choice() {
        let formatter = super::load_chat_formatter(None, None, None, Some("llama-2")).unwrap();
        assert!(matches!(formatter, ChatFormatter::Legacy(_)));
        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "required",
        });
        match formatter.render_request(req, &HashMap::new()) {
            Err(TemplateError::Renderer { message }) => {
                assert!(
                    message.contains("Tools cannot be empty if tool choice is set to required."),
                    "unexpected error: {message}"
                );
            }
            other => panic!("expected Renderer validation error, got {other:?}"),
        }
    }

    #[test]
    fn reject_input_ids_for_render_guards_legacy_and_minimax_media() {
        let none = HashMap::new();
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "input_ids": [1, 2, 3],
        });

        let legacy = super::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
        match legacy.render_request(body.clone(), &none) {
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("input_ids") => {}
            other => panic!("legacy render_request with input_ids: {other:?}"),
        }

        let m3 = ChatFormatter::from_tokenizer_config_with_type(
            &json!({
                "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"
            }),
            Some("minimax_m3_vl"),
        )
        .unwrap();
        match m3.render_request_with_media(body, &none) {
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("input_ids") => {}
            other => panic!("minimax render_request_with_media with input_ids: {other:?}"),
        }
    }

    #[test]
    fn prepared_chat_truncate_prompt_ids_handles_positive_negative_and_bounds() {
        let cases: &[(Option<i64>, &[i32])] = &[
            (None, &[10, 20, 30, 40, 50]),
            (Some(3), &[10, 20, 30]),
            (Some(0), &[]),
            (Some(10), &[10, 20, 30, 40, 50]),
            (Some(-2), &[10, 20, 30]),
            (Some(-5), &[]),
            (Some(-99), &[]),
        ];
        for &(limit, expected) in cases {
            let mut prepared =
                PreparedChat::new(RenderedPrompt::text(String::new()), String::new());
            prepared.truncate_prompt_to = limit;
            let mut ids = vec![10, 20, 30, 40, 50];
            prepared.truncate_prompt_ids(&mut ids);
            assert_eq!(ids, expected, "limit={limit:?}");
        }
    }

    #[test]
    fn router_host_contract_scopes_capabilities_and_parser_compatibility() {
        for (v41, parser) in [(false, "deepseekv4"), (true, "deepseekv41")] {
            let fmt = ChatFormatter::deepseek_v4(v41, None).unwrap();
            assert!(!fmt.owns_tokenizer());
            assert_eq!(fmt.forwarding_scope(), ChatForwardingScope::Never);
            assert!(!fmt.compatible_with_parsers(None, Some(parser), true));
            assert!(!fmt.compatible_with_parsers(None, None, true));
        }

        let jinja = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"
        }))
        .unwrap();
        assert_eq!(jinja.forwarding_scope(), ChatForwardingScope::Guarded);
        assert!(!jinja.is_unverified_native());
        assert!(!jinja.is_kimi_k3());
        assert!(!jinja.is_minimax_m31());
        assert!(jinja.compatible_with_parsers(None, None, true));
        assert!(!jinja.compatible_with_parsers(None, None, false));
        assert!(!jinja.compatible_with_parsers(Some("Hunyuan"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("BEAM"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("response_template"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("Qwen4"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("Gemma4"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("ergo"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("ERNIE55"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("inkling"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("deepseek-v4"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("deepseek-v41"), None, true));
        assert!(!jinja.compatible_with_parsers(Some("kimi_k3"), None, true));
        assert!(!jinja.compatible_with_parsers(None, Some("DEEPSEEKV32"), true));
        assert!(!jinja.compatible_with_parsers(None, Some("deepseekv4"), true));
        assert!(!jinja.compatible_with_parsers(None, Some("deepseekv41"), true));
        assert!(!jinja.compatible_with_parsers(None, Some("ergo"), true));
        assert!(!jinja.compatible_with_parsers(None, Some("ernie55"), true));
        assert!(!jinja.compatible_with_parsers(None, Some("KIMI_K3"), true));
        // Positive fallthrough arms for generic reasoning and tool-call parsers.
        assert!(jinja.compatible_with_parsers(Some("qwen3"), Some("qwen25"), true));
        assert!(jinja.compatible_with_parsers(Some("deepseek-r1"), Some("llama3"), true));

        // Tokenizer-loaded `DeepSeekV4(Some)` and `DeepSeekV41(Some)` own their tokenizer
        // (`has_prompt_affixes = false` passes) and strictly reject cross-version parsers.
        let tok_json = include_str!("../../tests/fixtures/tiny-chat/tokenizer.json");
        let ds_v4 = ChatFormatter::deepseek_v4(false, Some(tok_json)).unwrap();
        assert!(ds_v4.owns_tokenizer());
        assert!(!ds_v4.is_unverified_native());
        assert_eq!(ds_v4.forwarding_scope(), ChatForwardingScope::AllText);
        assert!(ds_v4.compatible_with_parsers(None, None, false));
        assert!(ds_v4.compatible_with_parsers(Some("deepseek-v4"), None, false));
        assert!(ds_v4.compatible_with_parsers(None, Some("deepseekv4"), false));
        assert!(ds_v4.compatible_with_parsers(Some("DEEPSEEK-V4"), Some("DEEPSEEKV4"), false));
        assert!(!ds_v4.compatible_with_parsers(Some("deepseek-v41"), None, true));
        assert!(!ds_v4.compatible_with_parsers(None, Some("deepseekv41"), true));
        assert!(!ds_v4.compatible_with_parsers(Some("kimi_k3"), None, true));

        let ds_v41 = ChatFormatter::deepseek_v4(true, Some(tok_json)).unwrap();
        assert!(ds_v41.owns_tokenizer());
        assert!(!ds_v41.is_unverified_native());
        assert_eq!(ds_v41.forwarding_scope(), ChatForwardingScope::AllText);
        assert!(ds_v41.compatible_with_parsers(None, None, false));
        assert!(ds_v41.compatible_with_parsers(Some("deepseek-v41"), None, false));
        assert!(ds_v41.compatible_with_parsers(None, Some("deepseekv41"), false));
        assert!(ds_v41.compatible_with_parsers(Some("DEEPSEEK-V41"), Some("DEEPSEEKV41"), false));
        assert!(!ds_v41.compatible_with_parsers(Some("deepseek-v4"), None, true));
        assert!(!ds_v41.compatible_with_parsers(None, Some("deepseekv4"), true));
        assert!(!ds_v41.compatible_with_parsers(Some("kimi_k3"), None, true));

        // Downgraded `HuggingFace { jinja: None, .. }` is unverified native and never forwards.
        let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny-chat");
        let (downgraded, err) = super::select_chat_formatter(&super::ChatFormatterOptions {
            tokenizer_path: tiny.into(),
            tool_call_parser: Some("kimi_k3".into()),
            ..Default::default()
        });
        assert!(err.is_none(), "{err:?}");
        let downgraded = downgraded.unwrap();
        assert!(matches!(
            downgraded,
            ChatFormatter::HuggingFace { jinja: None, .. }
        ));
        assert!(downgraded.is_unverified_native());
        assert_eq!(downgraded.forwarding_scope(), ChatForwardingScope::Never);
        assert!(!downgraded.compatible_with_parsers(None, None, true));
        assert!(!downgraded.compatible_with_parsers(Some("qwen3"), Some("qwen25"), true));

        let legacy = super::load_chat_formatter(None, None, None, Some("llama-2")).unwrap();
        assert_eq!(legacy.forwarding_scope(), ChatForwardingScope::Never);
        assert!(legacy.compatible_with_parsers(None, None, true));
        assert!(!legacy.compatible_with_parsers(Some("qwen3"), None, true));

        let beam = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{#- <|channel|> <rfl:parameter -#}{% for m in messages %}{{ m.content }}{% endfor %}"
        }))
        .unwrap();
        assert!(matches!(beam, ChatFormatter::Beam { .. }));
        assert_eq!(beam.forwarding_scope(), ChatForwardingScope::Never);

        let m3 = ChatFormatter::from_tokenizer_config_with_type(
            &json!({"chat_template": "{% if thinking_mode %}<mm:think>{% endif %}{{ messages[0].content }}"}),
            Some("minimax_m3_vl"),
        )
        .unwrap();
        assert_eq!(m3.forwarding_scope(), ChatForwardingScope::AllText);
        assert!(!m3.is_minimax_m31());
        assert!(m3.compatible_with_parsers(None, None, true));
        assert!(!m3.compatible_with_parsers(Some("MiniMax-M3"), None, true));

        let m31 = ChatFormatter::from_tokenizer_config_with_type(
            &json!({"chat_template": "<mm:think>{{ messages[0].content }}"}),
            Some("minimax_m3_vl"),
        )
        .unwrap();
        assert_eq!(m31.forwarding_scope(), ChatForwardingScope::AllText);
        assert!(m31.is_minimax_m31());

        let glm53 = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{#- [gMASK]<sop> Reasoning Effort: <tool_call> <arg_key> <arg_value> -#}{{ messages[0].content }}"
        }))
        .unwrap();
        assert!(matches!(glm53, ChatFormatter::Glm53 { .. }));
        assert_eq!(glm53.forwarding_scope(), ChatForwardingScope::AllText);
        assert!(!glm53.is_unverified_native());

        let qwen38 = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{#- <|im_start|> <function= <parameter= preserve_thinking Reasoning effort is set to -#}{{ messages[0].content }}"
        }))
        .unwrap();
        assert!(matches!(qwen38, ChatFormatter::Qwen38 { .. }));
        assert!(qwen38.compatible_with_parsers(None, None, true));
        assert!(!qwen38.compatible_with_parsers(Some("qwen4"), None, true));
        assert_eq!(qwen38.forwarding_scope(), ChatForwardingScope::AllText);
        assert!(!qwen38.is_unverified_native());

        let step3p5 = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{#- <|im_start|>tool_response <im_patch> <function= <parameter= -#}{{ messages[0].content }}"
        }))
        .unwrap();
        assert!(matches!(step3p5, ChatFormatter::Step3p5 { .. }));
        assert_eq!(step3p5.forwarding_scope(), ChatForwardingScope::AllText);
        assert!(!step3p5.is_unverified_native());

        let ChatFormatter::HuggingFace {
            formatter: inner,
            thinking,
            ..
        } = jinja
        else {
            panic!("expected HuggingFace formatter");
        };
        let kimi_k25 = ChatFormatter::KimiK25 {
            formatter: inner,
            thinking,
            response_template_parser: false,
        };
        assert!(kimi_k25.is_unverified_native());
        assert_eq!(kimi_k25.forwarding_scope(), ChatForwardingScope::Never);
        assert!(!kimi_k25.compatible_with_parsers(None, None, true));

        assert!(ChatFormatter::KimiK3.is_kimi_k3());
        assert!(ChatFormatter::KimiK31.is_kimi_k3());
        assert_eq!(
            ChatFormatter::KimiK3.forwarding_scope(),
            ChatForwardingScope::AllText
        );
        assert!(ChatFormatter::KimiK3.compatible_with_parsers(
            Some("kimi_k3"),
            Some("KIMI_K3"),
            true
        ));
        assert!(ChatFormatter::KimiK3.compatible_with_parsers(Some("kimi_k3"), None, true));
        assert!(!ChatFormatter::KimiK3.compatible_with_parsers(Some("deepseek-v4"), None, true));
        assert!(!ChatFormatter::KimiK3.compatible_with_parsers(None, Some("deepseekv4"), true));

        assert_eq!(
            ChatFormatter::KimiK31.forwarding_scope(),
            ChatForwardingScope::AllText
        );
        assert!(ChatFormatter::KimiK31.compatible_with_parsers(
            Some("kimi_k3"),
            Some("KIMI_K3"),
            true
        ));
        assert!(!ChatFormatter::KimiK31.compatible_with_parsers(
            Some("kimi_k3"),
            Some("KIMI_K3"),
            false
        ));
        assert!(!ChatFormatter::KimiK31.compatible_with_parsers(Some("deepseek-v41"), None, true));
        assert!(!ChatFormatter::KimiK31.compatible_with_parsers(None, Some("deepseekv41"), true));
    }
}
