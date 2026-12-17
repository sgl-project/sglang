//! Generic strict HuggingFace Jinja rendering (`JinjaTemplate`), shared
//! request-to-template argument resolution (`TemplateArgs`,
//! `template_reasoning_args`), `continue_final_message` handling, and legacy
//! reasoning request rendering.

use std::collections::HashMap;

use dynamo_protocols::types::{ChatCompletionRequestMessage, CreateChatCompletionRequest};
use dynamo_renderer::{PromptFormatter, RenderedPrompt};
use serde_json::{Value, json};

use super::content_format::takes_content_parts;
use super::models::{
    ModelEffort, ModelReasoningHooks, PreservedRefRequest, TokenizationKwargMode,
    continues_final_message, engine_message, normalize_tools, parse_tool_arguments,
    prints_unlike_python, split_jinja_continuation, tool_model_dump, validate_jinja_kwargs,
};
use super::{
    ChatFormatter, PreparedChat, RenderError, TemplateArgsRequest, TemplateError,
    reject_input_ids_for_render, render_oai, requested_effort, requested_thinking,
    validate_parser_continuation,
};
use crate::reasoning::normalized_request_effort;

/// What SGLang's chat layer reads off a raw chat body (not re-validated) for its template.
#[derive(Debug, Clone)]
pub struct TemplateArgs {
    kwargs: HashMap<String, Value>,
    effort: Option<Value>,
    thinking: Option<Value>,
    explicit_thinking_mode: bool,
    own_request_effort: Option<Value>,
    own_kwargs_effort: Option<Value>,
    explicit_null_kwargs_effort: bool,
    default_effort: Option<Value>,
    hooks_applied: bool,
    continuing: Result<bool, String>,
    tools: Option<Value>,
}

#[derive(Clone, Copy)]
pub(in crate::render) enum ChatInput {
    Chat,
    Tokenize(Option<bool>),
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
            Self::Tokenize(format) => format,
        }
    }
}

impl TemplateArgs {
    /// Resolve `chat_template_kwargs`, thinking toggles, and `reasoning_effort`
    /// matching `_prepare_reasoning_effort` + `_apply_request_defaults`:
    /// explicit non-null `chat_template_kwargs.reasoning_effort` beats server
    /// defaults, while server defaults override top-level `reasoning_effort` and
    /// backfill an unset effort.
    /// Retained for hosts expecting an infallible constructor; strict callers
    /// should use [`Self::try_new`].
    pub fn new(body: &Value, defaults: &HashMap<String, Value>) -> Self {
        let (kwargs, effort) =
            resolve_template_reasoning_args(body, defaults, ModelReasoningHooks::default(), false)
                .expect("non-strict template_reasoning_args is infallible");
        Self::build(body, defaults, kwargs, effort, ChatInput::Chat, false)
    }

    /// Validated template argument preparation for a template without model overrides.
    pub fn try_new(body: &Value, defaults: &HashMap<String, Value>) -> Result<Self, TemplateError> {
        reject_input_ids_for_render(body)?;
        let (kwargs, effort) =
            template_reasoning_args(body, defaults, ModelReasoningHooks::default())?;
        Ok(Self::build(
            body,
            defaults,
            kwargs,
            effort,
            ChatInput::Chat,
            false,
        ))
    }

    pub(super) fn from_request(
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
        hooks: ModelReasoningHooks,
    ) -> Result<Self, TemplateError> {
        let (kwargs, effort) = template_reasoning_args(body, defaults, hooks)?;
        Ok(Self::build(body, defaults, kwargs, effort, input, true))
    }

    fn build(
        body: &Value,
        defaults: &HashMap<String, Value>,
        kwargs: HashMap<String, Value>,
        effort: Option<Value>,
        input: ChatInput,
        hooks_applied: bool,
    ) -> Self {
        let thinking = body.get("thinking").filter(|v| !v.is_null()).cloned();
        let own_request_effort = (!hooks_applied)
            .then(|| {
                normalized_request_effort(body)
                    .ok()
                    .flatten()
                    .or_else(|| requested_effort(body).cloned())
            })
            .flatten();
        let own_kwargs = body["chat_template_kwargs"].as_object();
        let explicit_thinking_mode = own_kwargs.is_some_and(|m| m.contains_key("thinking_mode"));
        let own_kwargs_effort_entry = own_kwargs.and_then(|m| m.get("reasoning_effort"));
        let explicit_null_kwargs_effort = own_kwargs_effort_entry.is_some_and(Value::is_null);
        let own_kwargs_effort = own_kwargs_effort_entry.filter(|v| !v.is_null()).cloned();
        let default_effort = defaults.get("reasoning_effort").cloned();
        Self {
            kwargs,
            effort,
            thinking,
            explicit_thinking_mode,
            own_request_effort,
            own_kwargs_effort,
            explicit_null_kwargs_effort,
            default_effort,
            hooks_applied,
            continuing: continues_final_message(body),
            tools: jinja_tools(body, input),
        }
    }

    fn apply_hooks(&mut self, hooks: ModelReasoningHooks) -> Result<(), TemplateError> {
        if self.hooks_applied || hooks == ModelReasoningHooks::default() {
            return Ok(());
        }
        if hooks.moves_kwargs_effort_to_request() {
            hooks
                .validate_kwargs_effort(self.own_kwargs_effort.as_ref())
                .map_err(|message| TemplateError::Renderer { message })?;
        } else if self.explicit_null_kwargs_effort {
            // `resolve_template_reasoning_args` keeps explicit null in kwargs so
            // server `defaults["reasoning_effort"]` does not leak into kwargs or effort.
            self.kwargs.insert("reasoning_effort".into(), Value::Null);
            self.effort = self.own_request_effort.clone();
        } else if let Some(effort) = &self.own_request_effort {
            self.effort = Some(effort.clone());
        }
        if hooks.minimax_m3 {
            if !self.explicit_thinking_mode
                && let Some(thinking) = &self.thinking
            {
                self.kwargs
                    .insert("thinking_mode".into(), thinking["type"].clone());
            }
            let thinking = self.thinking.as_ref().unwrap_or(&Value::Null);
            super::models::minimax_m3::normalize(&mut self.kwargs, &mut self.effort, thinking);
            if self.effort.is_none()
                && !self.kwargs.contains_key("reasoning_effort")
                && let Some(default_effort) = &self.default_effort
            {
                self.kwargs
                    .insert("reasoning_effort".into(), default_effort.clone());
                if !default_effort.is_null() {
                    self.effort = Some(default_effort.clone());
                }
            }
            super::models::minimax_m3::normalize(&mut self.kwargs, &mut self.effort, thinking);
        }
        hooks
            .apply_hunyuan_effort(&mut self.kwargs, &mut self.effort)
            .map_err(|message| TemplateError::Renderer { message })?;
        self.hooks_applied = true;
        Ok(())
    }

    pub(super) fn into_kwargs(self) -> HashMap<String, Value> {
        let mut kwargs = self.kwargs;
        if let Some(effort) = self.effort {
            kwargs.entry("reasoning_effort".into()).or_insert(effort);
        }
        kwargs
    }
}

/// `_convert_to_internal_request` followed by the normalization at the start
/// of `_process_messages`. The request effort and template kwargs stay distinct.
pub(in crate::render) fn template_reasoning_args(
    body: &Value,
    defaults: &HashMap<String, Value>,
    hooks: ModelReasoningHooks,
) -> Result<(HashMap<String, Value>, Option<Value>), RenderError> {
    resolve_template_reasoning_args(body, defaults, hooks, true)
}

fn resolve_template_reasoning_args(
    body: &Value,
    defaults: &HashMap<String, Value>,
    hooks: ModelReasoningHooks,
    strict: bool,
) -> Result<(HashMap<String, Value>, Option<Value>), RenderError> {
    let mut effort = if strict {
        normalized_request_effort(body)?
    } else {
        normalized_request_effort(body)
            .ok()
            .flatten()
            .or_else(|| requested_effort(body).cloned())
    };
    let mut kwargs: HashMap<_, _> = match &body["chat_template_kwargs"] {
        Value::Null => HashMap::new(),
        Value::Object(kwargs) => kwargs.clone().into_iter().collect(),
        _ if !strict => HashMap::new(),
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
        if strict {
            hooks.validate_kwargs_effort(kwargs_effort.as_ref())?;
        }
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

/// SGLang's content format and prepared message context for actual HF templates.
#[derive(Clone)]
pub struct JinjaTemplate {
    context: String,
    special_tokens: HashMap<String, Value>,
    content_parts: Option<bool>,
    effort: ModelEffort,
    pub(super) response_template_parser: bool,
    model_hooks: ModelReasoningHooks,
}

impl JinjaTemplate {
    pub(super) fn new(config: &Value, context: String, model_type: Option<&str>) -> Self {
        let template = config["chat_template"].as_str();
        let content_parts = template.and_then(takes_content_parts);
        let effort = template.map(ModelEffort::detect).unwrap_or_default();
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
            effort,
            response_template_parser: false,
            model_hooks: ModelReasoningHooks::from_model_type(model_type),
        }
    }

    pub(super) fn configure_reasoning_parser(&mut self, parser: Option<&str>) {
        self.model_hooks
            .configure_template_parser(parser, self.effort);
    }

    pub(super) fn effective_hooks(&self) -> ModelReasoningHooks {
        self.model_hooks
    }

    pub(super) fn content_parts(&self) -> Option<bool> {
        self.content_parts
    }

    pub(super) fn render(
        &self,
        formatter: &PromptFormatter,
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        let error = |message: &str| TemplateError::Renderer {
            message: message.into(),
        };
        let mut args = TemplateArgs::from_request(body, defaults, input, self.effective_hooks())?;
        self.effort.apply(args.effort.as_ref(), &mut args.kwargs);
        let continuing = args
            .continuing
            .as_ref()
            .map_err(|message| error(message))
            .copied()?;
        let format = input.format();
        let add_generation_prompt = format.unwrap_or(true);
        let tools = args.tools.take().and_then(|tools| match tools {
            Value::Array(items) => Some(items),
            _ => None,
        });
        let mut kwargs = args.into_kwargs();
        kwargs.entry("documents".into()).or_insert(Value::Null);
        let continue_in_template = validate_jinja_kwargs(
            body,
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
        let hooks = self.effective_hooks();
        let messages = hooks.canonicalize_messages(messages.iter().map(engine_message).collect());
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
        let final_text = mark_jinja_continuation(&mut messages, continue_in_template)?;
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
        let request = PreservedRefRequest {
            tools: tools.as_deref(),
            args: &kwargs,
            add_generation_prompt,
        };
        let mut prompt = match render_oai(formatter, &request) {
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
                    let flat_request = PreservedRefRequest {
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
        finish_jinja_continuation(&mut prompt, final_text)?;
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
        let dumped =
            normalize_tools(tools, input).map_err(|message| TemplateError::Renderer { message })?;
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
                Some("text" | "input_text") => {
                    let text = part["text"]
                        .as_str()
                        .ok_or_else(|| error("text part must contain a string"))?;
                    texts.push(text);
                }
                Some("thinking" | "reasoning") => {
                    let text = match (
                        part.get("thinking").filter(|v| !v.is_null()),
                        part.get("text").filter(|v| !v.is_null()),
                    ) {
                        (Some(Value::String(s)), None) | (None, Some(Value::String(s))) => {
                            s.as_str()
                        }
                        _ => {
                            return Err(error(
                                "thinking parts require exactly one of 'thinking' or 'text'",
                            ));
                        }
                    };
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

fn mark_final_content(content: &mut Value, marker: &str) -> Result<String, TemplateError> {
    let text = if let Some(parts) = content.as_array_mut() {
        parts.iter_mut().rev().find_map(|part| part.get_mut("text"))
    } else {
        Some(content)
    };
    let text = text
        .filter(|text| text.is_string())
        .ok_or_else(|| TemplateError::Renderer {
            message: "continue_final_message requires text in the last message".into(),
        })?;
    let original = text.as_str().unwrap_or_default().to_owned();
    *text = format!("{original}{marker}").into();
    Ok(original)
}

const END_MARKER: &str = "CONTINUE_FINAL_MESSAGE_TAG ";

fn mark_jinja_continuation(
    messages: &mut [Value],
    continuing: bool,
) -> Result<Option<String>, TemplateError> {
    let last = messages.last_mut().ok_or_else(|| TemplateError::Renderer {
        message: "no messages to render".into(),
    })?;
    continuing
        .then(|| mark_final_content(&mut last["content"], END_MARKER))
        .transpose()
}

/// Apply the Transformers `continue_final_message` marker in explicit Jinja mode
/// after `validate_jinja_kwargs` checked kwarg compatibility.
pub(in crate::render) fn explicit_jinja_continuation(
    format: Option<bool>,
    continuing: bool,
    messages: &mut [Value],
) -> Result<Option<String>, RenderError> {
    if format.is_none() {
        return Ok(None);
    }
    mark_jinja_continuation(messages, continuing).map_err(RenderError::from)
}

pub(in crate::render) fn finish_jinja_continuation(
    prompt: &mut String,
    final_text: Option<String>,
) -> Result<(), RenderError> {
    let Some(final_text) = final_text else {
        return Ok(());
    };
    // Transformers' render_jinja_template removes the suffix after the marker.
    let pos = prompt
        .rfind(END_MARKER.trim_end())
        .filter(|&pos| prompt[..pos].contains(final_text.trim()))
        .ok_or("final message does not appear in the rendered chat")?;
    let end = if prompt[pos..].starts_with(END_MARKER) {
        pos
    } else {
        prompt[..pos].trim_end().len()
    };
    prompt.truncate(end);
    Ok(())
}

impl ChatFormatter {
    pub(super) fn render_legacy_request(
        &self,
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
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
        let args = self.prepare_template_args(body, defaults, input)?;
        let continuing = args
            .continuing
            .clone()
            .map_err(|message| TemplateError::Renderer { message })?;
        let last_is_assistant = body["messages"]
            .as_array()
            .and_then(|messages| messages.last())
            .and_then(|message| message["role"].as_str())
            .is_some_and(|role| role.eq_ignore_ascii_case("assistant"));
        let continuing_assistant = continuing && last_is_assistant;
        if !continuing_assistant
            && legacy.may_append_reasoning_prefix(&args.kwargs, args.effort.as_ref())
        {
            return Err(TemplateError::NeedsRenderFallback {
                message: "the Python legacy reasoning prefix".into(),
            });
        }
        let add_generation_prompt = input.format().unwrap_or(true);
        legacy
            .render_raw_with_continuation(body, defaults, continuing, add_generation_prompt)
            .map(|prompt| (RenderedPrompt::text(prompt), String::new()))
    }

    fn effective_hooks(&self) -> ModelReasoningHooks {
        match self {
            Self::Legacy(legacy) => legacy.effective_hooks(),
            Self::HuggingFace {
                jinja: Some(jinja), ..
            } => jinja.effective_hooks(),
            Self::MiniMaxM3 { .. } => ModelReasoningHooks::from_model_type(Some("minimax_m3_vl")),
            _ => ModelReasoningHooks::default(),
        }
    }

    fn prepare_template_args(
        &self,
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
    ) -> Result<TemplateArgs, TemplateError> {
        reject_input_ids_for_render(body)?;
        TemplateArgs::from_request(body, defaults, input, self.effective_hooks())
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
        self.validate_chat_format_mode(body, add_generation_prompt, true)?;
        let mut prepared = self.prepare_typed(
            request,
            body,
            defaults,
            ChatInput::Tokenize(Some(add_generation_prompt)),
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
        self.effective_hooks()
            .validate_chat_request(body)
            .map_err(RenderError::Failed)?;
        let args = self.prepare_template_args(body, defaults, input)?;
        let (prompt, continuation) = self.render_template_owned(request, args, input.format())?;
        let mut prepared = PreparedChat::new(prompt, continuation);
        prepared.add_special_tokens = matches!(self, Self::Legacy(_)) && !is_multimodal;
        Ok(prepared)
    }

    fn text_part_flattening(&self) -> (bool, bool) {
        match self {
            Self::HuggingFace {
                jinja: Some(jinja), ..
            } => (
                jinja.content_parts() == Some(false),
                jinja.effective_hooks().flattens_tool_content(),
            ),
            Self::HuggingFace {
                jinja: None,
                compat_content_parts,
                compat_flatten_tool_content,
                ..
            } => (
                *compat_content_parts == Some(false),
                *compat_flatten_tool_content,
            ),
            Self::Beam { .. } => (true, true),
            Self::Glm53(_, _, content_parts)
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
        self.render_template_owned(request, args.clone(), None)
    }

    fn render_template_owned(
        &self,
        request: &CreateChatCompletionRequest,
        mut args: TemplateArgs,
        format: Option<bool>,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        args.apply_hooks(self.effective_hooks())?;
        let continuing = args
            .continuing
            .as_ref()
            .map_err(|message| TemplateError::Renderer {
                message: message.clone(),
            })
            .copied()?;
        if let ChatFormatter::Legacy(formatter) = self {
            let continuing_assistant = continuing
                && matches!(
                    request.messages.last(),
                    Some(ChatCompletionRequestMessage::Assistant(_))
                );
            if !continuing_assistant
                && formatter.may_append_reasoning_prefix(&args.kwargs, args.effort.as_ref())
            {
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
            ChatFormatter::KimiK3 if !continuing => None,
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
        let jinja = matches!(
            self,
            ChatFormatter::HuggingFace { .. }
                | ChatFormatter::Beam { .. }
                | ChatFormatter::Glm53(..)
                | ChatFormatter::MiniMaxM3 { .. }
                | ChatFormatter::Qwen38 { .. }
                | ChatFormatter::Step3p5 { .. }
        );
        if let ChatFormatter::HuggingFace {
            jinja: Some(jinja), ..
        } = self
        {
            jinja.effort.apply(args.effort.as_ref(), &mut args.kwargs);
        }
        let tools = jinja.then(|| args.tools.take());
        let request = TemplateArgsRequest {
            request,
            args: args.into_kwargs(),
            messages,
            tools,
            add_generation_prompt: format,
        };
        let prompt = self.render_prompt(&request)?;
        Ok((prompt, continuation.unwrap_or_default()))
    }
}

/// The tools Python's Jinja path hands the template: the request's (only the
/// named one under a named `tool_choice`, none under `"none"`), as `Tool.model_dump()`.
fn jinja_tools(body: &Value, input: ChatInput) -> Option<Value> {
    let tools = body["tools"].as_array()?;
    let named = match &body["tool_choice"] {
        Value::String(choice) if choice == "none" => return None,
        choice => choice["function"]["name"].as_str(),
    };
    let tools: Vec<Value> = tools
        .iter()
        .filter(|tool| named.is_none_or(|name| tool["function"]["name"] == name))
        // A tool Python's validation rejects never reaches its template.
        .filter_map(|tool| tool_model_dump(tool, input).ok())
        .collect();
    (!tools.is_empty()).then_some(Value::Array(tools))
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
                    .all(|part| matches!(part["type"].as_str(), Some("text" | "input_text")))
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
            .render_template(&request, &TemplateArgs::try_new(&body, defaults).unwrap())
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
        let args = TemplateArgs::try_new(&body, &none).unwrap();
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

        // Shared `tool_model_dump` defaults missing/null `type` to `"function"`.
        let request: CreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
        }))
        .unwrap();
        for tool in [
            json!({"function": {"name": "f", "parameters": {}}}),
            json!({"type": null, "function": {"name": "f", "parameters": {}}}),
        ] {
            let body = json!({"messages": [{"role": "user", "content": "Hi"}], "tools": [tool]});
            let (prompt, _) = formatter
                .render_template(&request, &TemplateArgs::new(&body, &HashMap::new()))
                .unwrap();
            assert_eq!(
                prompt.into_text(),
                r#"[{"type": "function", "function": {"name": "f", "parameters": {}, "description": null}}]"#
            );
        }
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
        let args = TemplateArgs::try_new(&body, &defaults).unwrap();
        assert_eq!(
            args.into_kwargs(),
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
    fn off_effort_reaches_template_as_none() {
        let formatter = jinja("{{ reasoning_effort }}|{{ thinking }}|{{ enable_thinking }}");
        let none = HashMap::new();
        let request: CreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
        }))
        .unwrap();
        for body in [
            json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "off"}),
            json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning": {"effort": "off"}}),
            json!({"messages": [{"role": "user", "content": "Hi"}], "thinking": {"effort": "off"}}),
        ] {
            let (prompt, _) = formatter
                .render_template(&request, &TemplateArgs::new(&body, &none))
                .unwrap();
            assert_eq!(prompt.into_text(), "none|False|False", "{body}");
        }
    }

    #[test]
    fn explicit_kwargs_reasoning_effort_beats_server_defaults() {
        let formatter = jinja("{{ reasoning_effort }}|{{ thinking }}|{{ enable_thinking }}");
        let defaults = HashMap::from([("reasoning_effort".to_owned(), json!("low"))]);
        let request: CreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
        }))
        .unwrap();

        // Explicit non-null `chat_template_kwargs.reasoning_effort` must survive
        // server `defaults["reasoning_effort"]` across all Jinja entry points.
        let explicit = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"reasoning_effort": "high"},
        });
        assert_eq!(
            formatter
                .render_request(explicit.clone(), &defaults)
                .unwrap()
                .0
                .into_text(),
            "high||"
        );
        assert_eq!(
            formatter
                .render_template(
                    &request,
                    &TemplateArgs::try_new(&explicit, &defaults).unwrap()
                )
                .unwrap()
                .0
                .into_text(),
            "high||"
        );
        assert_eq!(
            formatter
                .render_template(&request, &TemplateArgs::new(&explicit, &defaults))
                .unwrap()
                .0
                .into_text(),
            "high||"
        );

        // Explicit non-null kwargs effort also wins over defaults when top-level effort is set.
        let both = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "minimal",
            "chat_template_kwargs": {"reasoning_effort": "high"},
        });
        assert_eq!(
            formatter
                .render_request(both.clone(), &defaults)
                .unwrap()
                .0
                .into_text(),
            "high|True|True"
        );
        assert_eq!(
            formatter
                .render_template(&request, &TemplateArgs::new(&both, &defaults))
                .unwrap()
                .0
                .into_text(),
            "high|True|True"
        );

        // Explicit null kwargs effort is popped, so server defaults still fill in.
        let explicit_null = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": null},
        });
        assert_eq!(
            formatter
                .render_request(explicit_null.clone(), &defaults)
                .unwrap()
                .0
                .into_text(),
            "low|True|True"
        );
        assert_eq!(
            formatter
                .render_template(&request, &TemplateArgs::new(&explicit_null, &defaults))
                .unwrap()
                .0
                .into_text(),
            "low|True|True"
        );
    }

    #[test]
    fn legacy_template_args_matches_render_request_for_effort_and_minimax_hooks() {
        let dir =
            std::env::temp_dir().join(format!("sglang-legacy-hooks-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        let src = dir.to_str().unwrap().to_owned();

        // 1. `PrefixPolicy::Effort` (`mistral`): default `reasoning_effort` backfills `effort`.
        let mistral_legacy =
            super::super::select_chat_formatter(&super::super::ChatFormatterOptions {
                tokenizer_path: src.clone(),
                chat_template: Some("chatml".into()),
                reasoning_parser: Some("mistral".into()),
                ..Default::default()
            })
            .0
            .unwrap();
        let defaults = HashMap::from([("reasoning_effort".to_owned(), json!("low"))]);
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
        });
        let request: CreateChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        for (label, res) in [
            (
                "render_request",
                mistral_legacy.render_request(body.clone(), &defaults),
            ),
            (
                "render_template(try_new)",
                mistral_legacy
                    .render_template(&request, &TemplateArgs::try_new(&body, &defaults).unwrap()),
            ),
            (
                "render_template(new)",
                mistral_legacy.render_template(&request, &TemplateArgs::new(&body, &defaults)),
            ),
        ] {
            assert!(
                matches!(
                    res,
                    Err(TemplateError::NeedsRenderFallback { ref message })
                        if message.contains("legacy reasoning prefix")
                ),
                "{label}: expected legacy reasoning prefix fallback, got {res:?}"
            );
        }

        // 2. `PrefixPolicy::MiniMax` (`minimax_m3_vl` + `minimax-m3`): `thinking.type`
        //    normalizes into `thinking_mode` before defaults on both paths.
        std::fs::write(dir.join("config.json"), r#"{"model_type":"minimax_m3_vl"}"#).unwrap();
        let m3_legacy = super::super::select_chat_formatter(&super::super::ChatFormatterOptions {
            tokenizer_path: src,
            chat_template: Some("chatml".into()),
            reasoning_parser: Some("minimax-m3".into()),
            ..Default::default()
        })
        .0
        .unwrap();
        let disabled_default = HashMap::from([("thinking_mode".to_owned(), json!("disabled"))]);
        let enabled_body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "enabled"},
        });
        let enabled_req: CreateChatCompletionRequest =
            serde_json::from_value(enabled_body.clone()).unwrap();
        for (label, res) in [
            (
                "render_request",
                m3_legacy.render_request(enabled_body.clone(), &disabled_default),
            ),
            (
                "render_template(try_new)",
                m3_legacy.render_template(
                    &enabled_req,
                    &TemplateArgs::try_new(&enabled_body, &disabled_default).unwrap(),
                ),
            ),
            (
                "render_template(new)",
                m3_legacy.render_template(
                    &enabled_req,
                    &TemplateArgs::new(&enabled_body, &disabled_default),
                ),
            ),
        ] {
            assert!(
                matches!(
                    res,
                    Err(TemplateError::NeedsRenderFallback { ref message })
                        if message.contains("legacy reasoning prefix")
                ),
                "{label}: expected MiniMax legacy reasoning prefix fallback, got {res:?}"
            );
        }

        let enabled_default = HashMap::from([("thinking_mode".to_owned(), json!("enabled"))]);
        let disabled_body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "disabled"},
        });
        let disabled_req: CreateChatCompletionRequest =
            serde_json::from_value(disabled_body.clone()).unwrap();
        let expected_prompt = m3_legacy
            .render_request(disabled_body.clone(), &enabled_default)
            .unwrap()
            .0
            .into_text();
        assert_eq!(
            m3_legacy
                .render_template(
                    &disabled_req,
                    &TemplateArgs::new(&disabled_body, &enabled_default)
                )
                .unwrap()
                .0
                .into_text(),
            expected_prompt
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn jinja_template_folds_assistant_thinking_and_rejects_malformed_or_non_assistant_parts() {
        let formatter = jinja(concat!(
            "{% for m in messages %}<{{ m.role }}>",
            "{% if m.reasoning_content is defined %}[R:{{ m.reasoning_content }}]{% endif %}",
            "{{ m.content }}{% endfor %}"
        ));
        let none = HashMap::new();

        // Valid assistant thinking/reasoning parts fold into `reasoning_content`.
        let folded = json!({"messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "step 1"},
                {"type": "reasoning", "text": " step 2"},
                {"type": "text", "text": "ans"},
            ]},
            {"role": "user", "content": "next"},
        ]});
        assert_eq!(
            formatter
                .render_request(folded, &none)
                .unwrap()
                .0
                .into_text(),
            "<user>Q<assistant>[R:step 1 step 2]ans<user>next"
        );

        // Empty thinking block still emits `reasoning_content: ""` (`Option<String>`).
        let empty_thinking = json!({"messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": ""},
                {"type": "text", "text": "ans"},
            ]},
            {"role": "user", "content": "next"},
        ]});
        assert_eq!(
            formatter
                .render_request(empty_thinking, &none)
                .unwrap()
                .0
                .into_text(),
            "<user>Q<assistant>[R:]ans<user>next"
        );

        // Explicit `reasoning_content` is preserved instead of overwritten by folded parts.
        let explicit_rc = json!({"messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "reasoning_content": "kept", "content": [
                {"type": "thinking", "thinking": "ignored"},
                {"type": "text", "text": "ans"},
            ]},
            {"role": "user", "content": "next"},
        ]});
        assert_eq!(
            formatter
                .render_request(explicit_rc, &none)
                .unwrap()
                .0
                .into_text(),
            "<user>Q<assistant>[R:kept]ans<user>next"
        );

        // Malformed thinking parts fail with 400 (`TemplateError::Renderer`), not fallback.
        for bad_part in [
            json!({"type": "thinking", "thinking": "a", "text": "b"}),
            json!({"type": "thinking"}),
            json!({"type": "reasoning", "thinking": null, "text": null}),
            json!({"type": "thinking", "thinking": 123}),
            json!({"type": "reasoning", "text": true}),
        ] {
            let body = json!({"messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": [bad_part.clone(), {"type": "text", "text": "ans"}]},
            ]});
            assert!(
                matches!(
                    formatter.render_request(body, &none),
                    Err(TemplateError::Renderer { ref message })
                        if message.contains("thinking parts require exactly one")
                ),
                "expected Renderer 400 for malformed thinking part {bad_part}"
            );
        }

        // Non-assistant thinking parts fail with 400 (`TemplateError::Renderer`), not fallback.
        for role in ["user", "system", "tool"] {
            let body = json!({"messages": [
                {"role": role, "content": [{"type": "thinking", "thinking": "nope"}]},
            ]});
            assert!(
                matches!(
                    formatter.render_request(body, &none),
                    Err(TemplateError::Renderer { ref message })
                        if message.contains("only valid in assistant messages")
                ),
                "expected Renderer 400 for non-assistant role={role}"
            );
        }
    }

    #[test]
    fn jinja_template_declines_negative_zero_and_python_divergent_floats() {
        let formatter = jinja("{{ messages | tojson }}|{{ tools | tojson }}|{{ x }}");
        let none = HashMap::new();

        // Normal floats render cleanly.
        let normal = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"x": 1.5},
        });
        assert!(formatter.render_request(normal, &none).is_ok());

        // `-0` parsed from JSON (stored as `-0.0` by serde_json vs `0` by orjson) declines.
        let neg_zero_arg = json!({"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{\"x\":-0}"}}
            ]},
            {"role": "tool", "tool_call_id": "c", "content": "ok"},
        ]});
        let neg_zero_tool: Value = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","default":-0}}}]}"#,
        )
        .unwrap();
        let neg_zero_kwarg: Value = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"x":-0}}"#,
        )
        .unwrap();
        for (label, body) in [
            ("tool_arg", neg_zero_arg),
            ("tool_schema", neg_zero_tool),
            ("kwarg", neg_zero_kwarg),
        ] {
            assert!(
                matches!(
                    formatter.render_request(body, &none),
                    Err(TemplateError::NeedsRenderFallback { ref message })
                        if message == "numbers serde_json prints unlike Python"
                ),
                "{label}: expected -0 decline"
            );
        }

        // Floats serde_json prints differently from Python `json.dumps` (`1e20`, `1e-6`) decline.
        let big_float_arg = json!({"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1e20}"}}
            ]},
            {"role": "tool", "tool_call_id": "c", "content": "ok"},
        ]});
        let tiny_float_tool = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "function", "function": {
                "name": "f",
                "parameters": {"type": "object", "default": 1e-6}
            }}]
        });
        let big_float_kwarg = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"x": 1e20},
        });
        for (label, body) in [
            ("tool_arg", big_float_arg),
            ("tool_schema", tiny_float_tool),
            ("kwarg", big_float_kwarg),
        ] {
            assert!(
                matches!(
                    formatter.render_request(body, &none),
                    Err(TemplateError::NeedsRenderFallback { ref message })
                        if message == "numbers serde_json prints unlike Python"
                ),
                "{label}: expected Python-divergent float decline"
            );
        }
    }

    #[test]
    fn beam_render_template_flattens_text_parts_like_render_request() {
        let template = concat!(
            "{#- <|channel|> <rfl:parameter -#}",
            "{% for m in messages %}[{{ m.role }}|{{ m.content is string }}|{{ m.content }}]{% endfor %}"
        );
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap();
        assert!(matches!(formatter, ChatFormatter::Beam { .. }));
        let body = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]},
            ]
        });
        let none = HashMap::new();
        let req_prompt = formatter
            .render_request(body.clone(), &none)
            .unwrap()
            .0
            .into_text();
        let typed: CreateChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let tpl_prompt = formatter
            .render_template(&typed, &TemplateArgs::try_new(&body, &none).unwrap())
            .unwrap()
            .0
            .into_text();
        assert_eq!(req_prompt, "[user|True|A B]");
        assert_eq!(tpl_prompt, req_prompt);
    }

    #[test]
    fn model_reasoning_hooks_enforces_gpt_oss_none_rejection_and_gigachat4_tool_handling() {
        let none = HashMap::new();
        let gpt_oss = ChatFormatter::from_tokenizer_config_with_type(
            &json!({"chat_template": "{{ reasoning_effort }}:{{ messages[0].content }}"}),
            Some("gpt_oss"),
        )
        .unwrap();
        let bad = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"reasoning_effort": "none"},
        });
        assert!(matches!(
            gpt_oss.render_request(bad, &none),
            Err(TemplateError::Renderer { ref message })
                if message == "Harmony does not support reasoning effort none"
        ));
        let ok = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"reasoning_effort": "high"},
        });
        assert_eq!(
            gpt_oss.render_request(ok, &none).unwrap().0.into_text(),
            "high:Hi"
        );

        let openai_tpl = concat!(
            "{% for m in messages %}[{{ m.role }}:",
            "{% if m.tool_call_id is defined %}{{ m.tool_call_id }}:{% endif %}",
            "{% if m.content is string %}S:{{ m.content }}",
            "{% else %}L:{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}]",
            "{% endfor %}"
        );
        let gigachat = ChatFormatter::from_tokenizer_config_with_type(
            &json!({"chat_template": openai_tpl}),
            Some("gigachat4"),
        )
        .unwrap();
        let generic = ChatFormatter::from_tokenizer_config_with_type(
            &json!({"chat_template": openai_tpl}),
            Some("custom"),
        )
        .unwrap();
        let body = json!({"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "B1"}, {"type": "text", "text": "B2"}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "A1"}, {"type": "text", "text": "A2"}]},
        ]});
        // GigaChat4 canonicalizes tool results into tool-call order (`c1` then `c2`)
        // AND keeps tool-result content as a parts list (`L:...`) rather than flattening.
        assert_eq!(
            gigachat
                .render_request(body.clone(), &none)
                .unwrap()
                .0
                .into_text(),
            "[user:S:Hi][assistant:S:][tool:c1:L:A1A2][tool:c2:L:B1B2]"
        );
        // Non-GigaChat4 keeps original order (`c2` then `c1`) and flattens tool text parts (`S:...`).
        assert_eq!(
            generic.render_request(body, &none).unwrap().0.into_text(),
            "[user:S:Hi][assistant:S:][tool:c2:S:B1 B2][tool:c1:S:A1 A2]"
        );
    }

    #[test]
    fn jinja_template_renders_cls_sep_mask_special_tokens_from_tokenizer_config() {
        let formatter = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{{ cls_token }}/{{ sep_token }}/{{ mask_token }}:{{ messages[0].content }}",
            "cls_token": {"__type": "AddedToken", "content": "<CLS>"},
            "sep_token": {"__type": "AddedToken", "content": "<SEP>"},
            "mask_token": {"__type": "AddedToken", "content": "<MASK>"},
        }))
        .unwrap();
        let req = json!({"messages": [{"role": "user", "content": "Hi"}]});
        assert_eq!(
            formatter
                .render_request(req, &HashMap::new())
                .unwrap()
                .0
                .into_text(),
            "<CLS>/<SEP>/<MASK>:Hi"
        );
    }

    #[test]
    fn minimax_m3_render_template_backfills_default_effort_when_request_effort_dropped() {
        let formatter = ChatFormatter::from_tokenizer_config_with_type(
            &json!({
                "chat_template": "<mm:think>effort={{ reasoning_effort | default('unset') }}|mode={{ thinking_mode | default('unset') }}|{{ messages[0].content }}"
            }),
            Some("minimax_m3_vl"),
        )
        .unwrap();
        assert!(matches!(formatter, ChatFormatter::MiniMaxM3 { .. }));
        let defaults = HashMap::from([("reasoning_effort".into(), json!("low"))]);

        // Valid top-level effort paired with out-of-enum kwargs effort passes M3
        // validation, drops `"none"` before defaults, and backfills `defaults["reasoning_effort"]`.
        let req_kwarg_none = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "none"},
        });
        let expected = formatter
            .render_request(req_kwarg_none.clone(), &defaults)
            .unwrap()
            .0
            .into_text();
        assert_eq!(expected, "<mm:think>effort=low|mode=unset|Hi");

        let typed: CreateChatCompletionRequest =
            serde_json::from_value(req_kwarg_none.clone()).unwrap();
        let via_new = formatter
            .render_template(&typed, &TemplateArgs::new(&req_kwarg_none, &defaults))
            .unwrap()
            .0
            .into_text();
        assert_eq!(via_new, expected);

        // Top-level out-of-enum `"none"` passed through `TemplateArgs::new` + `render_template`
        // also drops `"none"` before defaults and backfills `"low"`, matching `from_request`.
        let req_none = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "none",
        });
        let from_req_args = TemplateArgs::from_request(
            &req_none,
            &defaults,
            ChatInput::Chat,
            formatter.effective_hooks(),
        )
        .unwrap();
        let typed_none: CreateChatCompletionRequest =
            serde_json::from_value(req_none.clone()).unwrap();
        let expected_none = formatter
            .render_template(&typed_none, &from_req_args)
            .unwrap()
            .0
            .into_text();
        assert_eq!(expected_none, "<mm:think>effort=low|mode=unset|Hi");
        let via_new_none = formatter
            .render_template(&typed_none, &TemplateArgs::new(&req_none, &defaults))
            .unwrap()
            .0
            .into_text();
        assert_eq!(via_new_none, expected_none);

        // Disabled thinking still clears the backfilled default effort.
        let req_disabled = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "none"},
            "thinking": {"type": "disabled"},
        });
        let expected_disabled = formatter
            .render_request(req_disabled.clone(), &defaults)
            .unwrap()
            .0
            .into_text();
        assert_eq!(expected_disabled, "<mm:think>effort=unset|mode=disabled|Hi");
        let typed_disabled: CreateChatCompletionRequest =
            serde_json::from_value(req_disabled.clone()).unwrap();
        let via_new_disabled = formatter
            .render_template(
                &typed_disabled,
                &TemplateArgs::new(&req_disabled, &defaults),
            )
            .unwrap()
            .0
            .into_text();
        assert_eq!(via_new_disabled, expected_disabled);
    }

    #[test]
    fn kimi_k25_explicit_format_declines_after_validation() {
        let req = json!({"messages": [{"role": "user", "content": "Hi"}]});
        let ChatFormatter::HuggingFace {
            formatter: inner,
            thinking,
            ..
        } = jinja("{{ messages[0].content }}")
        else {
            panic!("expected HuggingFace formatter");
        };
        let kimi_k25 = ChatFormatter::KimiK25 {
            formatter: inner,
            thinking,
            response_template_parser: false,
        };
        assert!(matches!(
            kimi_k25.validate_chat_format(&req, true, Default::default()),
            Err(TemplateError::NeedsRenderFallback { message })
                if message.contains("explicit formatting")
        ));
        assert!(matches!(
            kimi_k25.prepare_chat_format(&req, &HashMap::new(), true, false, Default::default()),
            Err(TemplateError::NeedsRenderFallback { message })
                if message.contains("explicit formatting")
        ));
    }

    #[test]
    fn prepare_chat_format_compat_honors_generation_prompt_and_guards_mode() {
        let formatter = jinja(
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}\
             {% if add_generation_prompt %}<assistant>{% endif %}",
        );
        let body = json!({"model": "m", "messages": trailing("Hel".into())});
        let request: CreateChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let no_gen = formatter
            .prepare_chat_format_compat(&request, &body, &HashMap::new(), false, true)
            .unwrap();
        assert!(no_gen.add_special_tokens);
        assert_eq!(no_gen.into_text(), "<user>Hi<assistant>Hel");

        let with_gen = formatter
            .prepare_chat_format_compat(&request, &body, &HashMap::new(), true, false)
            .unwrap();
        assert!(!with_gen.add_special_tokens);
        assert_eq!(with_gen.into_text(), "<user>Hi<assistant>Hel<assistant>");

        // Explicit `add_generation_prompt=false` conflicts with `continue_final_message=true`.
        let conflict = json!({
            "model": "m",
            "messages": trailing("Hel".into()),
            "continue_final_message": true,
        });
        let conflict_req: CreateChatCompletionRequest =
            serde_json::from_value(conflict.clone()).unwrap();
        assert!(matches!(
            formatter.prepare_chat_format_compat(
                &conflict_req,
                &conflict,
                &HashMap::new(),
                false,
                false,
            ),
            Err(TemplateError::Renderer { message })
                if message.contains("continue_final_message needs add_generation_prompt")
        ));

        // Legacy and native formatters reject explicit `add_generation_prompt` even on compat.
        let legacy = crate::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
        for unsupported in [legacy, ChatFormatter::KimiK3] {
            assert!(matches!(
                unsupported.prepare_chat_format_compat(
                    &request,
                    &body,
                    &HashMap::new(),
                    false,
                    false,
                ),
                Err(TemplateError::Renderer { message })
                    if message.contains("add_generation_prompt is supported only with a Jinja")
            ));
        }
    }
}
