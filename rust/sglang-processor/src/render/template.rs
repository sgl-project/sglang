//! Generic strict HuggingFace Jinja rendering (`JinjaTemplate`), shared
//! request-to-template argument resolution (`TemplateArgs`,
//! `template_reasoning_args`), `continue_final_message` handling, and legacy
//! reasoning request rendering.

use std::collections::HashMap;

use dynamo_protocols::types::{ChatCompletionRequestMessage, CreateChatCompletionRequest};
use dynamo_renderer::{PromptFormatter, RenderedPrompt};
use serde_json::{Value, json};

use super::models::{
    BorrowedTemplateRequest, ModelReasoningHooks, TokenizationKwargMode, continues_final_message,
    engine_message, normalize_tools, parse_tool_arguments, prints_unlike_python,
    split_jinja_continuation, template_tools, validate_jinja_kwargs,
};
use super::{
    ChatFormatter, PreparedChat, RenderError, TemplateArgsRequest, TemplateError,
    reject_input_ids_for_render, render_oai, requested_thinking, validate_parser_continuation,
};
use crate::chat_protocol::thinking_part_text;
use crate::reasoning::normalized_request_effort;

/// What SGLang's chat layer reads off a raw chat body (not re-validated) for its template.
#[derive(Debug, Clone)]
pub struct TemplateArgs {
    reasoning: Result<(HashMap<String, Value>, Option<Value>), RenderError>,
    /// Deferred minimal reasoning inputs `(slim_body, defaults)` kept only by
    /// [`Self::new`] so [`ChatFormatter::render_template`] can replay model
    /// hooks without cloning `messages` or `tools`.
    deferred: Option<Box<(Value, HashMap<String, Value>)>>,
    continuing: Result<bool, String>,
    tools: Result<Option<Value>, String>,
}

/// Extract only the small reasoning/kwargs fields read by
/// `template_reasoning_args` and `ModelReasoningHooks`, avoiding
/// cloning large `messages` or `tools` payloads on `TemplateArgs::new`.
fn deferred_reasoning_body(body: &Value) -> Value {
    let mut slim = serde_json::Map::new();
    for key in [
        "thinking",
        "reasoning",
        "reasoning_effort",
        "chat_template_kwargs",
    ] {
        if let Some(value) = body.get(key)
            && !value.is_null()
        {
            slim.insert(key.into(), value.clone());
        }
    }
    Value::Object(slim)
}

#[derive(Clone, Copy)]
pub(in crate::render) enum ChatInput {
    Chat,
    Tokenize(bool),
    ValidatedTokenize,
}

impl ChatInput {
    pub(in crate::render) fn normalize_schema(self, parameters: &mut Value) {
        if !matches!(self, Self::ValidatedTokenize) {
            super::models::normalize_json_schema_types(parameters);
        }
    }

    pub(in crate::render) fn format(self) -> Option<bool> {
        match self {
            Self::Chat | Self::ValidatedTokenize => None,
            Self::Tokenize(add_generation_prompt) => Some(add_generation_prompt),
        }
    }
}

impl TemplateArgs {
    /// Resolve `chat_template_kwargs`, thinking toggles, and `reasoning_effort`
    /// matching `_prepare_reasoning_effort` + `_apply_request_defaults`:
    /// explicit non-null `chat_template_kwargs.reasoning_effort` beats server
    /// defaults, while server defaults override top-level `reasoning_effort` and
    /// backfill an unset effort.
    pub fn new(body: &Value, defaults: &HashMap<String, Value>) -> Self {
        Self {
            reasoning: template_reasoning_args(body, defaults, ModelReasoningHooks::default()),
            deferred: Some(Box::new((deferred_reasoning_body(body), defaults.clone()))),
            continuing: continues_final_message(body),
            tools: template_tools(body, ChatInput::Chat).map(|tools| tools.map(Value::Array)),
        }
    }

    fn resolve_for_hooks(
        &self,
        hooks: ModelReasoningHooks,
    ) -> Result<(HashMap<String, Value>, Option<Value>), TemplateError> {
        if hooks != ModelReasoningHooks::default()
            && let Some((body, defaults)) = self.deferred.as_deref()
        {
            hooks
                .validate_reasoning_inputs(body)
                .map_err(RenderError::Failed)?;
            return template_reasoning_args(body, defaults, hooks).map_err(TemplateError::from);
        }
        self.reasoning.clone().map_err(TemplateError::from)
    }
}

fn merge_effort_into_kwargs(
    mut kwargs: HashMap<String, Value>,
    effort: Option<Value>,
) -> HashMap<String, Value> {
    if let Some(effort) = effort {
        kwargs.entry("reasoning_effort".into()).or_insert(effort);
    }
    kwargs
}

/// `_convert_to_internal_request` followed by the normalization at the start
/// of `_process_messages`. The request effort and template kwargs stay distinct.
pub(in crate::render) fn template_reasoning_args(
    body: &Value,
    defaults: &HashMap<String, Value>,
    hooks: ModelReasoningHooks,
) -> Result<(HashMap<String, Value>, Option<Value>), RenderError> {
    let mut effort = normalized_request_effort(body)?;
    let mut kwargs: HashMap<_, _> = match &body["chat_template_kwargs"] {
        Value::Null => HashMap::new(),
        Value::Object(kwargs) => kwargs.clone().into_iter().collect(),
        _ => return Err("chat_template_kwargs must be an object".into()),
    };
    if let Some(thinking) = requested_thinking(body) {
        for key in ["thinking", "enable_thinking"] {
            kwargs.entry(key.into()).or_insert(thinking.into());
        }
    }
    if hooks.moves_kwargs_effort_to_request() {
        // `_prepare_reasoning_effort`: keep explicit non-null kwargs effort so
        // server `defaults` do not overwrite it; pop explicit null.
        let kwargs_effort = match kwargs.get("reasoning_effort") {
            Some(value) if !value.is_null() => Some(value.clone()),
            Some(_) => {
                kwargs.remove("reasoning_effort");
                None
            }
            None => None,
        };
        hooks.validate_kwargs_effort(kwargs_effort.as_ref())?;
        if let Some(value) = kwargs_effort {
            effort = Some(value);
        }
    }
    hooks.before_defaults(&mut kwargs, &mut effort, body);
    if !defaults.is_empty() {
        for (key, value) in defaults {
            kwargs.entry(key.clone()).or_insert_with(|| value.clone());
        }
        if effort.is_none() {
            effort = kwargs
                .get("reasoning_effort")
                .filter(|value| !value.is_null())
                .cloned();
        }
    }
    hooks.after_defaults(&mut kwargs, &mut effort, body)?;
    Ok((kwargs, effort))
}

/// Standard top-level HF chat-template variables and MiniJinja built-in
/// globals reproduced faithfully by [`JinjaTemplate::render`]. Excludes
/// `strftime_now` (clock/timezone and format-specifier drift across hosts)
/// and any unknown custom variables or functions.
const STRICT_ALL_TEXT_ALLOWED_VARS: &[&str] = &[
    // Core `apply_chat_template` inputs.
    "messages",
    "tools",
    "add_generation_prompt",
    "documents",
    // Special tokens supplied from `tokenizer_config.json` / `special_tokens_map.json`.
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "cls_token",
    "sep_token",
    "mask_token",
    // `additional_special_tokens` is omitted because Transformers v5's
    // `special_tokens_map` excludes it (templates reading it stay `Guarded`).
    // Standard HF / SGLang reasoning and multimodal controls.
    "enable_thinking",
    "thinking",
    "reasoning_effort",
    "low_effort",
    "truncate_history_thinking",
    "preserve_thinking",
    "add_vision_id",
    // Safe to admit because `reads_response_format` declines non-null `response_format`.
    "response_format",
    // Built-in Jinja/HF globals reported by `Template::undeclared_variables`.
    "namespace",
    "range",
    "dict",
    "raise_exception",
];

/// Stock MiniMax-M2 generation block rewritten by `dynamo-renderer` to honor
/// thinking toggles that upstream HF `apply_chat_template` ignores.
const DYNAMO_MINIMAX_M2_GENERATION_BLOCK: &str = r"{%- if add_generation_prompt -%}
{{- ']~b]ai' ~ '\n' ~ '<think>' ~ '\n' }}
{%- endif -%}";

const DYNAMO_GPT_OSS_EFFORT_LINE: &str = r#"{{- "Reasoning: " + reasoning_effort + "\n\n" }}"#;
const DYNAMO_BEAM_EFFORT_LINE: &str =
    r#"{{- "\n\nReasoning effort: " + (reasoning_effort | string) }}"#;
const DYNAMO_GLM52_EFFORT_DEFAULT: &str = "{%- set effective_reasoning_effort = 'high' if reasoning_effort is defined and reasoning_effort == 'high' else 'max' -%}";
const DYNAMO_GLM53_EFFORT_DEFAULT: &str = "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}";

/// Whether `dynamo-renderer::normalize_chat_template` mutates `source` in ways
/// that diverge from stock Python HF `apply_chat_template`.
fn dynamo_rewrites_template(source: &str) -> bool {
    let minimax_m2 = source.contains("<minimax:tool_call>")
        && source
            .trim_end()
            .ends_with(DYNAMO_MINIMAX_M2_GENERATION_BLOCK);
    let gemma4_reasoning = source.contains("<|channel>thought")
        && source.contains("<|tool_call>call:")
        && (source.contains("message.get('reasoning')")
            || source.contains("message.get(\"reasoning\")"))
        && !source.contains("reasoning_content");
    let effort_template = (source.contains("{%- macro build_system_message() -%}")
        && source.contains(r#"{%- set reasoning_effort = "medium" %}"#)
        && source.contains(DYNAMO_GPT_OSS_EFFORT_LINE))
        || (source.starts_with("[gMASK]<sop>")
            && source.contains(
                "<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}",
            )
            && [DYNAMO_GLM52_EFFORT_DEFAULT, DYNAMO_GLM53_EFFORT_DEFAULT]
                .iter()
                .any(|tag| source.contains(tag)))
        || (source.contains("{%- macro build_system_message(builtin_tool_definitions) -%}")
            && source.contains("{%- set reasoning_effort = 512 %}")
            && source.contains(DYNAMO_BEAM_EFFORT_LINE))
        || (source.contains("{%- macro render_reasoning() -%}")
            && source.contains(
                "set rs = reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high'",
            )
            && source.contains("{{- render_reasoning() -}}"));
    minimax_m2 || gemma4_reasoning || effort_template
}

/// Precomputed strict Jinja template flags evaluated before
/// `preserve_jinja_context` rewrites `config["chat_template"]`.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct StrictTemplateAnalysis {
    reads_response_format: bool,
    eligible_for_all_text: bool,
}

impl StrictTemplateAnalysis {
    pub(super) fn analyze(raw_template: Option<&str>, content_parts: Option<bool>) -> Self {
        let summary = raw_template.and_then(|source| {
            super::thinking::summarize_undeclared(source, STRICT_ALL_TEXT_ALLOWED_VARS)
        });
        let reads_response_format = match summary {
            Some(summary) => summary.reads_response_format,
            None => raw_template.is_some_and(|template| template.contains("response_format")),
        };
        let eligible_for_all_text = content_parts.is_some()
            && raw_template.is_some_and(|source| !dynamo_rewrites_template(source))
            && summary.is_some_and(|summary| summary.all_in_allowlist);
        Self {
            reads_response_format,
            eligible_for_all_text,
        }
    }
}

/// SGLang's content format and prepared message context for actual HF templates.
#[derive(Clone)]
pub struct JinjaTemplate {
    context: String,
    special_tokens: HashMap<String, Value>,
    content_parts: Option<bool>,
    reads_response_format: bool,
    eligible_for_all_text: bool,
}

impl JinjaTemplate {
    pub(super) fn new(
        config: &Value,
        context: String,
        content_parts: Option<bool>,
        analysis: StrictTemplateAnalysis,
    ) -> Self {
        Self {
            context,
            special_tokens: [
                "bos_token",
                "eos_token",
                "unk_token",
                "pad_token",
                "cls_token",
                "sep_token",
                "mask_token",
                "additional_special_tokens",
            ]
            .into_iter()
            .filter_map(|key| {
                config
                    .get(key)
                    .filter(|v| !v.is_null())
                    .map(|value| (key.into(), value.clone()))
            })
            .collect(),
            content_parts,
            reads_response_format: analysis.reads_response_format,
            eligible_for_all_text: analysis.eligible_for_all_text,
        }
    }

    pub(super) fn is_eligible_for_all_text(&self) -> bool {
        self.eligible_for_all_text
    }

    pub(super) fn render(
        &self,
        formatter: &PromptFormatter,
        hooks: ModelReasoningHooks,
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        let error = |message: &str| TemplateError::Renderer {
            message: message.into(),
        };
        if self.reads_response_format && !body["response_format"].is_null() {
            return Err(TemplateError::NeedsRenderFallback {
                message: "response_format template injection".into(),
            });
        }
        hooks
            .validate_chat_request(body)
            .map_err(RenderError::Failed)?;
        let (mut kwargs, effort) = template_reasoning_args(body, defaults, hooks)?;
        if let Some(effort) = effort {
            kwargs.entry("reasoning_effort".into()).or_insert(effort);
        }
        let continuing = continues_final_message(body).map_err(|message| error(&message))?;
        let format = input.format();
        let add_generation_prompt = format.unwrap_or(true);
        let tools = template_tools(body, input).map_err(|message| error(&message))?;
        kwargs.entry("documents".into()).or_insert(Value::Null);
        validate_jinja_kwargs(
            body,
            defaults,
            &mut kwargs,
            add_generation_prompt,
            TokenizationKwargMode::Decline,
            false,
        )?;
        let Some(messages) = body["messages"].as_array() else {
            return Err(error("no messages to render"));
        };
        if messages.is_empty() {
            return Err(error("no messages to render"));
        }
        let messages = hooks.canonicalize_messages(
            messages
                .iter()
                .map(engine_message)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|message| error(&message))?,
        );
        let mut messages = messages
            .into_iter()
            .map(|message| {
                prepare_jinja_message(
                    message,
                    self.content_parts,
                    hooks.flattens_tool_content(),
                    input,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let continuation = split_jinja_continuation(&mut messages, continuing, format);
        if messages.is_empty() {
            return Err(error("no messages to render"));
        }
        if messages
            .iter()
            .chain(tools.iter().flatten())
            .chain(kwargs.values())
            .any(prints_unlike_python)
        {
            return Err(TemplateError::NeedsRenderFallback {
                message: "numbers serde_json prints unlike Python".into(),
            });
        }
        for (key, value) in &self.special_tokens {
            kwargs.entry(key.clone()).or_insert_with(|| value.clone());
        }
        let mut context = serde_json::Map::from_iter([("messages".into(), Value::Array(messages))]);
        for key in ["bos_token", "eos_token", "unk_token"] {
            if let Some(value) = kwargs.remove(key) {
                context.insert(key.into(), value);
            }
        }
        kwargs.insert(self.context.clone(), Value::Object(context));
        let request = BorrowedTemplateRequest {
            messages: &[],
            tools: tools.as_deref(),
            args: &kwargs,
            add_generation_prompt,
        };
        let prompt = match render_oai(formatter, &request) {
            Ok(rendered) => rendered.into_text(),
            Err(first_err) => {
                // Mirror `serving_chat.py`: retry once with flat function-only tools
                // for Mistral-style templates that expect `tool.name` directly.
                if let Some(tool_list) = tools {
                    let flat_tools: Vec<Value> = tool_list
                        .into_iter()
                        .map(|mut t| {
                            t.as_object_mut()
                                .and_then(|obj| obj.remove("function"))
                                .unwrap_or(t)
                        })
                        .collect();
                    let flat_request = BorrowedTemplateRequest {
                        messages: &[],
                        tools: Some(&flat_tools),
                        args: &kwargs,
                        add_generation_prompt,
                    };
                    render_oai(formatter, &flat_request)?.into_text()
                } else {
                    return Err(first_err);
                }
            }
        };
        Ok((RenderedPrompt::text(prompt), continuation))
    }
}

fn prepare_jinja_message(
    mut message: Value,
    content_parts: Option<bool>,
    flatten_tool_content: bool,
    input: ChatInput,
) -> Result<Value, TemplateError> {
    if let Some(Value::Array(tools)) = message.get("tools") {
        let tool_input = if matches!(
            message["role"].as_str(),
            Some("root" | "system" | "developer")
        ) {
            input
        } else {
            ChatInput::ValidatedTokenize
        };
        let dumped = normalize_tools(tools, tool_input)
            .map_err(|message| TemplateError::Renderer { message })?;
        message["tools"] = Value::Array(dumped);
    }
    let error = |message: &str| TemplateError::Renderer {
        message: message.into(),
    };
    if let Some(parts) = message["content"].as_array() {
        let content_parts = content_parts.ok_or_else(|| TemplateError::NeedsRenderFallback {
            message: "parts-list content with an unknown Jinja content format".into(),
        })?;
        // Mirror `jinja_template_utils.process_content_for_template_format`: fold
        // assistant thinking/reasoning parts into `reasoning_content` when unset/null.
        let mut folded_thinking: Option<String> = None;
        let fold_thinking = message["role"] == "assistant"
            && message.get("reasoning_content").is_none_or(Value::is_null);
        let mut texts = Vec::new();
        for part in parts {
            match part["type"].as_str() {
                Some("text") => {
                    let text = part["text"]
                        .as_str()
                        .ok_or_else(|| error("text part must contain a string"))?;
                    texts.push(text);
                }
                Some("thinking" | "reasoning") => {
                    let text = thinking_part_text(part).ok_or_else(|| {
                        error("thinking parts require exactly one of 'thinking' or 'text'")
                    })?;
                    if message["role"] != "assistant" {
                        return Err(error(
                            "thinking content parts are only valid in assistant messages",
                        ));
                    }
                    if fold_thinking {
                        folded_thinking
                            .get_or_insert_with(String::new)
                            .push_str(text);
                    }
                }
                _ => {
                    return Err(TemplateError::NeedsRenderFallback {
                        message: "non-text content parts".into(),
                    });
                }
            }
        }
        let tool_text = flatten_tool_content && message["role"] == "tool";
        let content = if content_parts && !tool_text {
            Value::Array(
                texts
                    .into_iter()
                    .map(|text| json!({"type": "text", "text": text}))
                    .collect(),
            )
        } else {
            texts.join(" ").into()
        };
        if let Some(thinking) = folded_thinking {
            message["reasoning_content"] = Value::String(thinking);
        }
        if content_parts {
            // The OpenAI content converter appends content after the other fields.
            message.as_object_mut().unwrap().shift_remove("content");
        }
        message["content"] = content;
    } else if !message["content"].is_string() {
        return Err(error("invalid Jinja message content"));
    }
    parse_tool_arguments(&mut message)?;
    Ok(message)
}

impl ChatFormatter {
    pub(super) fn render_legacy_request(
        &self,
        body: &Value,
        defaults: &HashMap<String, Value>,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        let Self::Legacy(legacy) = self else {
            return Err(TemplateError::NeedsRenderFallback {
                message: "not a legacy formatter".into(),
            });
        };
        legacy
            .model_hooks
            .validate_chat_request(body)
            .map_err(RenderError::Failed)?;
        if let Some(message) = super::models::request_chat_template_error(body, Some(defaults)) {
            return Err(TemplateError::Renderer {
                message: message.into(),
            });
        }
        let (kwargs, _effort) = template_reasoning_args(body, defaults, self.effective_hooks())?;
        let continuing =
            continues_final_message(body).map_err(|message| TemplateError::Renderer { message })?;
        let last_is_assistant = body["messages"]
            .as_array()
            .and_then(|messages| messages.last())
            .and_then(|message| message["role"].as_str())
            .is_some_and(|role| role.eq_ignore_ascii_case("assistant"));
        let continuing_assistant = continuing && last_is_assistant;
        if !continuing_assistant && legacy.may_append_reasoning_prefix(&kwargs) {
            return Err(TemplateError::NeedsRenderFallback {
                message: "the Python legacy reasoning prefix".into(),
            });
        }
        legacy
            .render_raw_with_continuation(body, continuing)
            .map(|prompt| (RenderedPrompt::text(prompt), String::new()))
    }

    pub(super) fn effective_hooks(&self) -> ModelReasoningHooks {
        match self {
            Self::Legacy(legacy) => legacy.model_hooks,
            Self::HuggingFace { model_hooks, .. } => *model_hooks,
            Self::MiniMaxM3 { .. } => ModelReasoningHooks::from_model_type(Some("minimax_m3_vl")),
            _ => ModelReasoningHooks::default(),
        }
    }

    /// Prepare a typed compatibility render, with the same encoding mode as
    /// the request path.
    pub fn prepare_chat_compat(
        &self,
        request: &CreateChatCompletionRequest,
        body: &Value,
        defaults: &HashMap<String, Value>,
    ) -> Result<PreparedChat, TemplateError> {
        self.prepare_typed(request, body, defaults, ChatInput::Chat, false)
    }

    /// Prepare a typed compatibility render for `/v1/tokenize` with explicit
    /// `add_generation_prompt` and `add_special_tokens`.
    pub fn prepare_chat_format_compat(
        &self,
        request: &CreateChatCompletionRequest,
        body: &Value,
        defaults: &HashMap<String, Value>,
        add_generation_prompt: bool,
        add_special_tokens: bool,
    ) -> Result<PreparedChat, TemplateError> {
        let body = Self::with_normalized_tokenize_effort(body)?;
        self.validate_chat_format_mode(&body, add_generation_prompt, true)?;
        let mut prepared = self.prepare_typed(
            request,
            &body,
            defaults,
            ChatInput::Tokenize(add_generation_prompt),
            false,
        )?;
        prepared.add_special_tokens = add_special_tokens;
        Ok(prepared)
    }

    pub(super) fn prepare_typed(
        &self,
        request: &CreateChatCompletionRequest,
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
        is_multimodal: bool,
    ) -> Result<PreparedChat, TemplateError> {
        if !self.allows_compat_fallback() {
            return Err(TemplateError::NeedsRenderFallback {
                message: "this formatter does not support typed compatibility rendering".into(),
            });
        }
        self.effective_hooks()
            .validate_chat_request(body)
            .map_err(RenderError::Failed)?;
        reject_input_ids_for_render(body)?;
        let (mut kwargs, effort) = template_reasoning_args(body, defaults, self.effective_hooks())?;
        if matches!(self, Self::Legacy(_)) {
            if let Some(message) = super::models::request_chat_template_error(body, Some(defaults))
            {
                return Err(TemplateError::Renderer {
                    message: message.into(),
                });
            }
        } else {
            let tokenization_mode =
                if matches!(self, Self::HuggingFace { .. } | Self::KimiK25 { .. }) {
                    TokenizationKwargMode::Decline
                } else {
                    TokenizationKwargMode::Strip
                };
            validate_jinja_kwargs(
                body,
                defaults,
                &mut kwargs,
                input.format().unwrap_or(true),
                tokenization_mode,
                false,
            )?;
        }
        let continuing =
            continues_final_message(body).map_err(|message| TemplateError::Renderer { message })?;
        let tools = if self.uses_jinja_tools() {
            template_tools(body, input)
                .map(|tools| tools.map(Value::Array))
                .map_err(|message| TemplateError::Renderer { message })?
        } else {
            None
        };
        let (prompt, continuation) = self.render_template_parts(
            request,
            kwargs,
            effort,
            continuing,
            tools.as_ref(),
            input.format(),
        )?;
        let mut prepared = PreparedChat::new(prompt, continuation);
        prepared.add_special_tokens = matches!(self, Self::Legacy(_)) && !is_multimodal;
        Ok(prepared)
    }

    fn uses_jinja_tools(&self) -> bool {
        matches!(
            self,
            ChatFormatter::HuggingFace { .. }
                | ChatFormatter::Beam { .. }
                | ChatFormatter::Glm53 { .. }
                | ChatFormatter::KimiK25 { .. }
                | ChatFormatter::MiniMaxM3 { .. }
                | ChatFormatter::Qwen38 { .. }
                | ChatFormatter::Step3p5 { .. }
        )
    }

    pub(super) fn text_part_flattening(&self) -> (bool, bool) {
        match self {
            Self::HuggingFace {
                mode: super::HuggingFaceMode::Strict(jinja),
                model_hooks,
                ..
            } => (
                jinja.content_parts == Some(false),
                model_hooks.flattens_tool_content(),
            ),
            Self::HuggingFace {
                mode: super::HuggingFaceMode::CompatJinja | super::HuggingFaceMode::EncodingSpec,
                compat_flatten_text_parts,
                compat_flatten_tool_content,
                ..
            } => (*compat_flatten_text_parts, *compat_flatten_tool_content),
            Self::Beam { .. } => (true, true),
            Self::Glm53 { content_parts, .. }
            | Self::Step3p5 { content_parts, .. }
            | Self::MiniMaxM3 { content_parts, .. } => (*content_parts == Some(false), true),
            Self::Qwen38 { content_parts, .. } => (!*content_parts, true),
            Self::KimiK25 { .. } => (false, true),
            _ => (false, false),
        }
    }

    /// Render `request` through the formatter's own template as SGLang's chat
    /// layer does, returning the prompt and the `continue_final_message` text.
    pub fn render_template(
        &self,
        request: &CreateChatCompletionRequest,
        args: &TemplateArgs,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        let (kwargs, effort) = args.resolve_for_hooks(self.effective_hooks())?;
        let continuing = args
            .continuing
            .as_ref()
            .map_err(|message| TemplateError::Renderer {
                message: message.clone(),
            })
            .copied()?;
        let tools = if self.uses_jinja_tools() {
            Some(
                args.tools
                    .as_ref()
                    .map_err(|message| TemplateError::Renderer {
                        message: message.clone(),
                    })?
                    .as_ref(),
            )
        } else {
            None
        };
        self.render_template_parts(request, kwargs, effort, continuing, tools.flatten(), None)
    }

    fn render_template_parts(
        &self,
        request: &CreateChatCompletionRequest,
        kwargs: HashMap<String, Value>,
        effort: Option<Value>,
        continuing: bool,
        tools: Option<&Value>,
        format: Option<bool>,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        if let ChatFormatter::Legacy(formatter) = self {
            let continuing_assistant = continuing
                && matches!(
                    request.messages.last(),
                    Some(ChatCompletionRequestMessage::Assistant(_))
                );
            if !continuing_assistant && formatter.may_append_reasoning_prefix(&kwargs) {
                return Err(TemplateError::NeedsRenderFallback {
                    message: "the Python legacy reasoning prefix".into(),
                });
            }
            return formatter
                .render_with_continuation(request, continuing, None)
                .map(|prompt| (RenderedPrompt::text(prompt), String::new()));
        }
        let response_template_parser = self.has_response_template_parser();
        let (flatten_text_parts, flatten_tool_text_parts) = self.text_part_flattening();
        let (messages, continuation) = match self {
            // SGLang's K3 encoder splits a trailing assistant turn off only to continue it.
            ChatFormatter::KimiK3 | ChatFormatter::KimiK31 if !continuing => None,
            _ => prepare_typed_messages(
                request,
                continuing,
                format,
                response_template_parser,
                flatten_text_parts,
                flatten_tool_text_parts,
            )?,
        }
        .unzip();
        let tools = self.uses_jinja_tools().then_some(tools);
        let request = TemplateArgsRequest {
            request,
            args: merge_effort_into_kwargs(kwargs, effort),
            messages,
            tools,
            add_generation_prompt: format,
        };
        let prompt = self.render_prompt(&request)?;
        Ok((prompt, continuation.unwrap_or_default()))
    }
}

/// Normalize text part lists as `jinja_template_utils.py` does, and apply
/// [`split_jinja_continuation`] on a trailing assistant turn.
fn prepare_typed_messages(
    request: &CreateChatCompletionRequest,
    continuing: bool,
    format: Option<bool>,
    response_template_parser: bool,
    flatten_text_parts: bool,
    flatten_tool_text_parts: bool,
) -> Result<Option<(minijinja::Value, String)>, TemplateError> {
    let trailing_assistant = matches!(
        request.messages.last(),
        Some(ChatCompletionRequestMessage::Assistant(_))
    );
    if !trailing_assistant && !flatten_text_parts && !flatten_tool_text_parts {
        return Ok(None);
    }
    let Ok(Value::Array(mut messages)) = serde_json::to_value(&request.messages) else {
        return Ok(None);
    };
    let mut modified = false;
    if flatten_text_parts || flatten_tool_text_parts {
        for message in &mut messages {
            let flatten = flatten_text_parts
                || (flatten_tool_text_parts
                    && message["role"]
                        .as_str()
                        .is_some_and(|role| role.eq_ignore_ascii_case("tool")));
            if flatten
                && let Some(parts) = message["content"].as_array()
                && parts
                    .iter()
                    .all(|part| part["type"].as_str() == Some("text"))
                && parts.iter().all(|part| part["text"].is_string())
            {
                let joined = parts
                    .iter()
                    .filter_map(|part| part["text"].as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                message["content"] = joined.into();
                modified = true;
            }
        }
    }
    if !trailing_assistant {
        return Ok(modified.then(|| (minijinja::Value::from_serialize(&messages), String::new())));
    }
    if continuing && response_template_parser {
        let content = &messages
            .last()
            .expect("checked the final assistant message")["content"];
        // A text Jinja template may flatten parts to a prefix even when the
        // compatibility renderer would keep the final message as a list.
        validate_parser_continuation(
            content.as_str().is_some_and(|text| !text.is_empty())
                || content.as_array().is_some_and(|parts| !parts.is_empty()),
        )?;
    }
    if let Some(content) = messages.last_mut().map(|last| &mut last["content"])
        && content.is_null()
    {
        *content = "".into();
    }
    let prefix = split_jinja_continuation(&mut messages, continuing, format);
    // `apply_chat_template` fails on an empty conversation.
    if messages.is_empty() {
        return Err(TemplateError::Renderer {
            message: "no messages to render".into(),
        });
    }
    Ok(Some((minijinja::Value::from_serialize(&messages), prefix)))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn jinja(template: &str) -> ChatFormatter {
        ChatFormatter::from_tokenizer_config(&json!({ "chat_template": template })).unwrap()
    }

    fn render(
        formatter: &ChatFormatter,
        mut body: Value,
        defaults: &HashMap<String, Value>,
    ) -> (String, String) {
        body["model"] = "m".into();
        let request = serde_json::from_value(body.clone()).unwrap();
        let (prompt, continuation) = formatter
            .render_template(&request, &TemplateArgs::new(&body, defaults))
            .unwrap();
        (prompt.into_text(), continuation)
    }

    fn trailing(content: Value) -> Value {
        json!([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": content}])
    }

    /// Python's `_handle_last_assistant_message`: a trailing assistant turn is
    /// continued apart from the prompt, or asked as a user turn.
    #[test]
    fn trailing_assistant_message_is_continued_or_asked() {
        let formatter = jinja(
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}\
             {% if add_generation_prompt %}<assistant>{% endif %}",
        );
        let none = HashMap::new();
        // pydantic's lax `bool`, as Python's request model reads the flag.
        for flag in [json!(true), json!(1), json!("true")] {
            let body = json!({"messages": trailing("Hel".into()), "continue_final_message": flag});
            let expected = ("<user>Hi<assistant>".into(), "Hel".into());
            assert_eq!(render(&formatter, body, &none), expected);
        }
        let body = json!({"messages": trailing("Hel".into())});
        let expected = ("<user>Hi<user>Hel<assistant>".into(), String::new());
        assert_eq!(render(&formatter, body, &none), expected);

        // The DeepSeek API spelling of the same continuation.
        let mut messages = trailing("Hel".into());
        messages[1]["prefix"] = json!(true);
        let body = json!({"messages": messages});
        let expected = ("<user>Hi<assistant>".into(), "Hel".into());
        assert_eq!(render(&formatter, body, &none), expected);

        // A null content is "" first, so the turn is still asked as a user's.
        let mut messages = trailing(Value::Null);
        messages[1]["tool_calls"] =
            json!([{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]);
        let (prompt, _) = render(&formatter, json!({"messages": messages}), &none);
        assert_eq!(prompt, "<user>Hi<user><assistant>");

        // Continuing the only turn leaves nothing for `apply_chat_template`.
        let body = json!({
            "model": "m",
            "messages": [{"role": "assistant", "content": "Hel"}],
            "continue_final_message": true,
        });
        let request = serde_json::from_value(body.clone()).unwrap();
        let args = TemplateArgs::new(&body, &none);
        assert!(matches!(
            formatter.render_template(&request, &args),
            Err(TemplateError::Renderer { ref message }) if message == "no messages to render"
        ));
    }

    /// A Jinja template sees the tools as Python's `Tool.model_dump()`, not as sent.
    #[test]
    fn jinja_template_sees_dumped_tools() {
        let formatter = jinja("{{ tools | tojson }}");
        // An unset tool-level `defer_loading`, sent as null or not at all, is left out.
        let dumped = r#"[{"type": "function", "function": {"name": "f", "parameters": {}, "description": null}}]"#;
        for tool in [
            json!({"type": "function", "function": {"name": "f", "parameters": {}}}),
            json!({"type": "function", "defer_loading": null,
                "function": {"name": "f", "parameters": {}}}),
        ] {
            let body = json!({"messages": [{"role": "user", "content": "Hi"}], "tools": [tool]});
            assert_eq!(render(&formatter, body, &HashMap::new()).0, dumped);
        }
        // A set `strict` stays where the client put it; a tool-level flag propagates.
        let tool = json!({"type": "function", "defer_loading": true,
            "function": {"strict": true, "name": "f", "description": "d"}});
        let body = json!({"messages": [{"role": "user", "content": "Hi"}], "tools": [tool]});
        let dumped = r#"[{"type": "function", "function": {"strict": true, "name": "f", "description": "d", "parameters": null, "defer_loading": true}, "defer_loading": true}]"#;
        assert_eq!(render(&formatter, body, &HashMap::new()).0, dumped);
    }

    /// Kimi K3's template fallback, like SGLang's K3 encoder, splits a trailing
    /// assistant turn off only to continue it.
    #[test]
    fn kimi_k3_trailing_assistant_message_is_only_continued() {
        let formatter = ChatFormatter::KimiK3;
        let none = HashMap::new();
        let body = json!({"model": "m", "messages": trailing("Hel".into())});
        let request: CreateChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let closed = formatter.render_prompt(&request).unwrap().into_text();
        assert_eq!(render(&formatter, body, &none), (closed, String::new()));

        let body = json!({"messages": trailing("Hel".into()), "continue_final_message": true});
        let (prompt, continuation) = render(&formatter, body, &none);
        assert_eq!(continuation, "Hel");
        assert!(!prompt.contains("Hel"), "{prompt}");

        // The DeepSeek `prefix: true` spelling, through the processor's own
        // `render_request` path (K3's internal flag read).
        let body = json!({"model": "m", "messages": trailing("Hel".into()),
            "continue_final_message": true});
        let flagged = formatter.render_request(body, &none).unwrap();
        let mut messages = trailing("Hel".into());
        messages[1]["prefix"] = json!(true);
        let body = json!({"model": "m", "messages": messages});
        let spelled = formatter.render_request(body, &none).unwrap();
        assert_eq!(spelled.1, flagged.1);
        assert_eq!(spelled.0.into_text(), flagged.0.into_text());
    }

    /// The `prefix: true` spelling through every renderer that takes
    /// `messages` out of the request before reading the flag.
    #[test]
    fn prefix_spelling_reaches_every_renderer() {
        let body = "{%- for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor -%}\
             {%- if add_generation_prompt %}<assistant>{% endif -%}";
        let none = HashMap::new();
        for markers in [
            // GLM-5.3
            "[gMASK]<sop> Reasoning Effort: <tool_call><arg_key><arg_value>",
            // MiniMax-M3
            "<mm:think>",
            // Qwen3.8
            "<|im_start|><function=<parameter= preserve_thinking Reasoning effort is set to",
            // StepFun
            "<|im_start|>tool_response <im_patch><function=<parameter=",
            // Beam
            "<|channel|><rfl:parameter",
        ] {
            let template = format!("{{#- {markers} -#}}{body}");
            let formatter =
                ChatFormatter::from_tokenizer_config(&json!({ "chat_template": template }))
                    .unwrap();
            assert!(
                !matches!(formatter, ChatFormatter::HuggingFace { .. }),
                "{markers}"
            );
            let body = json!({"model": "m", "messages": trailing("Hel".into()),
                "continue_final_message": true});
            let flagged = formatter.render_request(body, &none).unwrap();
            let mut messages = trailing("Hel".into());
            messages[1]["prefix"] = json!(true);
            let body = json!({"model": "m", "messages": messages});
            let spelled = formatter.render_request(body, &none).unwrap();
            assert_eq!(flagged.1, "Hel", "{markers}");
            assert_eq!(spelled.1, flagged.1, "{markers}");
            assert_eq!(spelled.0.into_text(), flagged.0.into_text(), "{markers}");
        }
    }

    /// The request's effort and the thinking toggle it implies sit beneath its
    /// own `chat_template_kwargs`; a server default effort wins, as on Python.
    #[test]
    fn template_sees_the_requested_effort() {
        let formatter = jinja("{{ reasoning_effort }}|{{ thinking }}|{{ enable_thinking }}");
        let render = |effort: &str, kwargs: Value, defaults: &HashMap<String, Value>| {
            let messages = json!([{"role": "user", "content": "Hi"}]);
            let body = json!({
                "messages": messages,
                "reasoning_effort": effort,
                "chat_template_kwargs": kwargs
            });
            render(&formatter, body, defaults).0
        };
        let none = HashMap::new();
        assert_eq!(render("none", json!({}), &none), "none|False|False");
        let kwargs = json!({"enable_thinking": false});
        assert_eq!(render("high", kwargs, &none), "high|True|False");
        // A null kwargs effort is no effort, so the request's still applies.
        let kwargs = json!({"reasoning_effort": null});
        assert_eq!(render("high", kwargs, &none), "high|True|True");
        let defaults = HashMap::from([("reasoning_effort".into(), json!("low"))]);
        assert_eq!(render("high", json!({}), &defaults), "low|True|True");
    }

    /// `reasoning_effort` sets both thinking toggles beneath the request's own
    /// kwargs, and the server defaults fill in only what is left.
    #[test]
    fn effort_sets_thinking_beneath_the_requests_kwargs() {
        let defaults = HashMap::from([
            ("enable_thinking".to_owned(), json!(true)),
            ("other".to_owned(), json!(1)),
        ]);
        let body = json!({
            "reasoning_effort": "none",
            "chat_template_kwargs": {"thinking": true},
        });
        let args = TemplateArgs::new(&body, &defaults);
        let (kwargs, effort) = args.reasoning.expect("valid test TemplateArgs");
        assert_eq!(
            super::merge_effort_into_kwargs(kwargs, effort),
            HashMap::from([
                ("reasoning_effort".to_owned(), json!("none")),
                ("thinking".to_owned(), json!(true)),
                ("enable_thinking".to_owned(), json!(false)),
                ("other".to_owned(), json!(1)),
            ])
        );
    }

    /// Legacy templates honor `continue_final_message` across both `render_template`
    /// and `render_request`, stripping trailing `stop_str`, `sep`, and `sep2` without
    /// splitting off a separate continuation prefix.
    #[test]
    fn legacy_trailing_assistant_message_continues_and_strips_suffixes() {
        let none = HashMap::new();
        let assert_both = |template_name: &str, body: Value, expected: &str| {
            let formatter =
                super::super::load_chat_formatter(None, None, None, Some(template_name)).unwrap();
            let (raw_prompt, raw_cont) = formatter.render_request(body.clone(), &none).unwrap();
            assert_eq!(
                (raw_prompt.into_text(), raw_cont),
                (expected.to_owned(), String::new()),
                "{template_name} (render_request)"
            );
            assert_eq!(
                render(&formatter, body, &none),
                (expected.to_owned(), String::new()),
                "{template_name} (render_template)"
            );
        };

        // `llama-2` strips `sep2` (" </s><s>"); lax boolean forms also continue.
        for flag in [json!(true), json!(1), json!("true")] {
            assert_both(
                "llama-2",
                json!({"messages": trailing("Hel".into()), "continue_final_message": flag}),
                "[INST] Hi [/INST] Hel",
            );
        }
        // Without a trailing assistant turn, `continue_final_message: true` still opens assistant.
        assert_both(
            "llama-2",
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "continue_final_message": true,
            }),
            "[INST] Hi [/INST]",
        );
        // `gme-qwen2-vl` strips single `stop_str` ("<|endoftext|>") and then `sep` ("<|im_end|>\n").
        assert_both(
            "gme-qwen2-vl",
            json!({"messages": trailing("Hel".into()), "continue_final_message": true}),
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHel",
        );
        // `llama-4` strips the matching entry from multi-stop `stop_str` ("<|eot|>").
        assert_both(
            "llama-4",
            json!({"messages": trailing("Hel".into()), "continue_final_message": true}),
            "<|header_start|>user<|header_end|>\n\nHi<|eot|>\
             <|header_start|>assistant<|header_end|>\n\nHel",
        );
    }

    #[test]
    fn tool_choice_none_still_validates_malformed_tool_definition() {
        let formatter = jinja("{{ tools | default([]) | length }}");
        let none = HashMap::new();
        let request: CreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
        }))
        .unwrap();
        let body = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": null, "function": {"name": "f"}}],
            "tool_choice": "none",
        });
        match formatter.render_template(&request, &TemplateArgs::new(&body, &none)) {
            Err(TemplateError::Renderer { ref message })
                if message.contains("invalid tool definition") => {}
            other => panic!("expected invalid tool definition error, got {other:?}"),
        }
    }

    #[test]
    fn jinja_template_folds_assistant_thinking_and_rejects_malformed_parts() {
        let formatter = jinja(concat!(
            "{% for m in messages %}<{{ m.role }}>",
            "{% if m.reasoning_content is defined %}[R:{{ m.reasoning_content }}]{% endif %}",
            "{{ m.content }}{% endfor %}"
        ));
        let none = HashMap::new();

        for (body, expected) in [
            (
                json!({"messages": [
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "step 1"},
                        {"type": "reasoning", "text": " step 2"},
                        {"type": "text", "text": "ans"},
                    ]},
                    {"role": "user", "content": "next"},
                ]}),
                "<user>Q<assistant>[R:step 1 step 2]ans<user>next",
            ),
            (
                json!({"messages": [
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "reasoning_content": "kept", "content": [
                        {"type": "thinking", "thinking": "ignored"},
                        {"type": "text", "text": "ans"},
                    ]},
                    {"role": "user", "content": "next"},
                ]}),
                "<user>Q<assistant>[R:kept]ans<user>next",
            ),
        ] {
            assert_eq!(
                formatter.render_request(body, &none).unwrap().0.into_text(),
                expected
            );
        }

        // OpenAI `content_parts == true`: thinking-only assistant turn folds into
        // `reasoning_content`, sets `content: []`, and moves `"content"` last.
        let openai_fmt = jinja(
            "{% for m in messages %}{% for part in m.content %}{% if part.type == 'text' %}{{ part.text }}{% endif %}{% endfor %}\
             {% if m.role == 'assistant' %}|KEYS={% for k in m %}{{ k }},{% endfor %}|RC={{ m.reasoning_content }}|LEN={{ m.content | length }}{% endif %}{% endfor %}",
        );
        assert_eq!(
            openai_fmt
                .render_request(
                    json!({"messages": [
                        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "R"}]},
                        {"role": "user", "content": [{"type": "text", "text": "Next"}]},
                    ]}),
                    &none,
                )
                .unwrap()
                .0
                .into_text(),
            "Hi|KEYS=role,reasoning_content,content,|RC=R|LEN=0Next"
        );

        for (body, expected) in [
            (
                json!({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "a", "text": "b"}]}]}),
                "thinking parts require exactly one",
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "thinking", "thinking": "nope"}]}]}),
                "only valid in assistant messages",
            ),
        ] {
            assert!(
                matches!(
                    formatter.render_request(body.clone(), &none),
                    Err(TemplateError::Renderer { ref message }) if message.contains(expected)
                ),
                "{body}: expected `{expected}`"
            );
        }
    }

    #[test]
    fn jinja_template_declines_negative_zero_and_python_divergent_floats() {
        let formatter = jinja("{{ messages | tojson }}|{{ tools | tojson }}|{{ x }}");
        let none = HashMap::new();
        assert!(
            formatter
                .render_request(
                    json!({"messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"x": 1.5}}),
                    &none
                )
                .is_ok()
        );

        let tool_arg = |val: &str| {
            json!({"messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c", "type": "function", "function": {"name": "f", "arguments": format!("{{\"x\":{val}}}")}}
                ]},
                {"role": "tool", "tool_call_id": "c", "content": "ok"},
            ]})
        };
        let parse = |s: &str| serde_json::from_str::<Value>(s).unwrap();
        for body in [
            tool_arg("1e20"),
            parse(
                r#"{"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","default":1e-6}}}]}"#,
            ),
            parse(
                r#"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"x":-0}}"#,
            ),
        ] {
            assert!(matches!(
                formatter.render_request(body, &none),
                Err(TemplateError::NeedsRenderFallback { ref message })
                    if message == "numbers serde_json prints unlike Python"
            ));
        }
    }

    #[test]
    fn jinja_template_special_tokens_context_isolation_and_null_bos_override() {
        let formatter = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{{ cls_token }}/{{ sep_token }}/{{ mask_token }}|{{ __sglang_chat_context | default('UNSET') }}|{{ bos_token | default('NONE', true) }}:{{ messages[0].content }}",
            "bos_token": "<s>",
            "cls_token": {"__type": "AddedToken", "content": "<CLS>"},
            "sep_token": {"__type": "AddedToken", "content": "<SEP>"},
            "mask_token": {"__type": "AddedToken", "content": "<MASK>"},
        }))
        .unwrap();
        let none = HashMap::new();
        assert_eq!(
            formatter
                .render_request(
                    json!({"messages": [{"role": "user", "content": "Hi"}]}),
                    &none
                )
                .unwrap()
                .0
                .into_text(),
            "<CLS>/<SEP>/<MASK>|UNSET|<s>:Hi"
        );
        assert_eq!(
            formatter
                .render_request(
                    json!({"messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"__sglang_chat_context": "USER", "bos_token": null}}),
                    &none
                )
                .unwrap()
                .0
                .into_text(),
            "<CLS>/<SEP>/<MASK>|USER|NONE:Hi"
        );
    }

    #[test]
    fn beam_and_minimax_m3_render_template_match_render_request() {
        let none = HashMap::new();
        let beam = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{#- <|channel|> <rfl:parameter -#}{% for m in messages %}[{{ m.role }}|{{ m.content is string }}|{{ m.content }}]{% endfor %}"
        }))
        .unwrap();
        assert!(matches!(beam, ChatFormatter::Beam { .. }));
        let beam_body = json!({"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]}]});
        assert_eq!(
            beam.render_request(beam_body.clone(), &none)
                .unwrap()
                .0
                .into_text(),
            "[user|True|A B]"
        );
        assert_eq!(render(&beam, beam_body, &none).0, "[user|True|A B]");

        let m3 = ChatFormatter::from_tokenizer_config_with_type(
            &json!({"chat_template": "<mm:think>effort={{ reasoning_effort | default('unset') }}|mode={{ thinking_mode | default('unset') }}|{{ messages[0].content }}"}),
            Some("minimax_m3_vl"),
        )
        .unwrap();
        assert!(matches!(m3, ChatFormatter::MiniMaxM3 { .. }));
        let defaults = HashMap::from([("reasoning_effort".into(), json!("low"))]);
        for (body, expected) in [
            (
                json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "none"}}),
                "<mm:think>effort=low|mode=unset|Hi",
            ),
            (
                json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "none"}, "thinking": {"type": "disabled"}}),
                "<mm:think>effort=unset|mode=disabled|Hi",
            ),
        ] {
            assert_eq!(
                m3.render_request(body.clone(), &defaults)
                    .unwrap()
                    .0
                    .into_text(),
                expected
            );
            assert_eq!(render(&m3, body, &defaults).0, expected);
        }
    }

    #[test]
    fn jinja_template_continuation_unported_effort_and_flat_tool_retry() {
        let none = HashMap::new();
        let formatter = jinja(
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}",
        );
        let (prompt, cont) = formatter
            .render_request(
                json!({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hel", "prefix": true}]}),
                &none,
            )
            .unwrap();
        assert_eq!(
            (prompt.as_str(), cont.as_str()),
            ("<user>Hi</user><assistant>", "Hel")
        );

        let hi = json!({"messages": [{"role": "user", "content": "Hi"}]});
        for template in [
            "Reasoning effort is set to high {{ preserve_thinking }} <function=f><parameter=x>{{ messages[0].content }}",
            "[THINK]{{ reasoning_effort | default('') }}{{ messages[0].content }}",
        ] {
            assert!(matches!(
                jinja(template).render_request(hi.clone(), &none),
                Err(TemplateError::NeedsRenderFallback { ref message })
                    if message.contains("this formatter's requests")
            ));
        }

        let with_tool = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
        });
        let mistral_like = jinja(
            "{% for t in tools %}{% if t.name is not defined %}{{ raise_exception('need flat tool') }}{% endif %}FN:{{ t.name }}{% endfor %}|{{ messages[0].content }}",
        );
        assert_eq!(
            mistral_like
                .render_request(with_tool.clone(), &none)
                .unwrap()
                .0
                .into_text(),
            "FN:ping|Hi"
        );
        let always_fails = jinja(
            "{% if tools %}{{ raise_exception('late system') }}{% endif %}{{ messages[0].content }}",
        );
        assert!(matches!(
            always_fails.render_request(with_tool, &none),
            Err(TemplateError::Renderer { ref message }) if message.contains("late system")
        ));
    }

    #[test]
    fn strict_jinja_all_text_eligibility_and_response_format_detection() {
        use super::super::ChatForwardingScope;
        let qwen35: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/parity/qwen3.5-9b.json"))
                .unwrap();
        let qwen3vl: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/parity/qwen3-vl-2b-instruct.json"
        ))
        .unwrap();
        for template in [
            "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}A{% endif %}",
            "{% set x = 'a' %}{% set x = x ~ 'b' %}{{ x }}{{ messages[0].content }}",
            "{% if messages %}{% set loop_messages = messages %}{% else %}{% set loop_messages = [] %}{% endif %}{% for m in loop_messages %}{{ m.content }}{% endfor %}",
            "{% if response_format is defined %}{{ response_format.type }}{% endif %}{{ messages[0].content }}",
            qwen35["chat_template"].as_str().unwrap(),
            qwen3vl["chat_template"].as_str().unwrap(),
        ] {
            let fmt = jinja(template);
            assert_eq!(
                fmt.forwarding_scope(),
                ChatForwardingScope::AllText,
                "{template}"
            );
            assert!(fmt.requires_worker_jinja_capabilities());
        }
        for template in [
            "{{ strftime_now('%Y-%m-%d') }}{{ messages[0].content }}",
            "{{ custom_system_prompt }}{{ messages[0].content }}",
            "{{ additional_special_tokens }}{{ messages[0].content }}",
            "{{ custom_var[:5] }}{{ messages[0].content }}",
            "{% set custom_var = custom_var | default('x') %}{{ custom_var }}{{ messages[0].content }}",
            "{% set custom_ns.x = 1 %}{{ messages[0].content }}",
            "{% if messages %}{% set loop_messages = messages %}{% endif %}{% for m in loop_messages %}{{ m.content }}{% endfor %}",
            "{% for m in messages if loop %}{{ m.content }}{% endfor %}",
            "{% include 'default' %}{{ messages[0].content }}",
            "{% with a = 1, b = a %}{{ a }}{{ b }}{{ messages[0].content }}{% endwith %}",
            "{% set custom_var %}{{ custom_var | default('x') }}{% endset %}{{ custom_var }}{{ messages[0].content }}",
            "{% set x | default(custom_var) %}a{% endset %}{{ x }}{{ messages[0].content }}",
            "{% macro f(a=a) %}{{ a }}{% endmacro %}{{ f() }}{{ messages[0].content }}",
            "{% generation %}{{ messages[0].content }}{% endgeneration %}",
            "<minimax:tool_call>{{ messages[0].content }}{%- if add_generation_prompt -%}\n{{- ']~b]ai' ~ '\\n' ~ '<think>' ~ '\\n' }}\n{%- endif -%}",
            "<|channel>thought<|tool_call>call:{% for message in messages %}{{ message.get('reasoning') }}{{ message.content }}{% endfor %}",
            "{# emit_default_thinking_effort #}{%- macro build_system_message() -%}{%- set reasoning_effort = \"medium\" %}{{- \"Reasoning: \" + reasoning_effort + \"\\n\\n\" }}{%- endmacro -%}{{ messages[0].content }}",
            "[gMASK]<sop>{%- set effective_reasoning_effort = 'high' if reasoning_effort is defined and reasoning_effort == 'high' else 'max' -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{{ messages[0].content }}",
        ] {
            assert_eq!(
                jinja(template).forwarding_scope(),
                ChatForwardingScope::Guarded,
                "{template}"
            );
        }
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object"}});
        let none = HashMap::new();
        let comment_only =
            jinja("{# response_format #}{{ 'response_format' }}{{ messages[0].content }}");
        assert_eq!(
            comment_only
                .render_request(req.clone(), &none)
                .unwrap()
                .0
                .as_str(),
            "response_formathi"
        );
        let reads_rf = jinja(
            "{% if response_format is defined %}{{ response_format.type }}{% endif %}{{ messages[0].content }}",
        );
        assert!(matches!(
            reads_rf.render_request(req, &none),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "response_format template injection"
        ));
    }

    #[test]
    fn special_tokens_map_merges_only_without_added_tokens_decoder() {
        use super::super::{ChatFormatterOptions, select_chat_formatter};
        let template =
            "{{ bos_token | default('') }}|{{ pad_token | default('') }}|{{ messages[0].content }}";
        let req = json!({"messages": [{"role": "user", "content": "hi"}]});
        let none = HashMap::new();
        let make_dir = |tag: &str, tok_cfg: Option<Value>, stm: Value| {
            let dir = std::env::temp_dir().join(format!("sglang-stm-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
            if let Some(cfg) = tok_cfg {
                std::fs::write(dir.join("tokenizer_config.json"), cfg.to_string()).unwrap();
            }
            std::fs::write(dir.join("special_tokens_map.json"), stm.to_string()).unwrap();
            let fmt = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir.to_string_lossy().into_owned(),
                ..Default::default()
            })
            .0
            .unwrap();
            let out = fmt
                .render_request(req.clone(), &none)
                .unwrap()
                .0
                .into_text();
            let _ = std::fs::remove_dir_all(&dir);
            out
        };
        let stm = json!({"bos_token": {"content": "<s>", "special": true}, "pad_token": "<pad>"});
        assert_eq!(make_dir("no-cfg", None, stm.clone()), "<s>|<pad>|hi");
        assert_eq!(
            make_dir("no-decoder", Some(json!({})), stm.clone()),
            "<s>|<pad>|hi"
        );
        assert_eq!(
            make_dir(
                "with-decoder",
                Some(
                    json!({"added_tokens_decoder": {"1": {"content": "<s>", "special": true, "lstrip": false, "rstrip": false, "normalized": false, "single_word": false}}})
                ),
                stm
            ),
            "||hi"
        );
    }
}
