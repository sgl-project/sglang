//! Generic strict HuggingFace Jinja rendering (`JinjaTemplate`), shared
//! request-to-template argument resolution (`TemplateArgs`,
//! `template_reasoning_args`), `continue_final_message` handling, and legacy
//! reasoning request rendering.

use std::collections::HashMap;

use dynamo_protocols::types::{ChatCompletionRequestMessage, CreateChatCompletionRequest};
use dynamo_renderer::{PromptFormatter, RenderedPrompt};
use serde_json::{Value, json};

use super::models::{
    BorrowedTemplateRequest, ModelEffort, ModelReasoningHooks, TokenizationKwargMode,
    continues_final_message, engine_message, normalize_tools, parse_tool_arguments,
    prints_unlike_python, split_jinja_continuation, tool_model_dump, validate_jinja_kwargs,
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
/// `resolve_template_reasoning_args` and `ModelReasoningHooks`, avoiding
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
            tools: jinja_tools(body, ChatInput::Chat),
        }
    }

    #[cfg(test)]
    pub(super) fn from_request(
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
        hooks: ModelReasoningHooks,
    ) -> Result<Self, TemplateError> {
        let reasoning = template_reasoning_args(body, defaults, hooks)?;
        Ok(Self {
            reasoning: Ok(reasoning),
            deferred: None,
            continuing: continues_final_message(body),
            tools: jinja_tools(body, input),
        })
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

    #[cfg(test)]
    pub(super) fn into_kwargs(self) -> HashMap<String, Value> {
        let (kwargs, effort) = self.reasoning.expect("valid test TemplateArgs");
        merge_effort_into_kwargs(kwargs, effort)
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

/// SGLang's content format and prepared message context for actual HF templates.
#[derive(Clone)]
pub struct JinjaTemplate {
    context: String,
    special_tokens: HashMap<String, Value>,
    content_parts: Option<bool>,
    effort: ModelEffort,
    model_hooks: ModelReasoningHooks,
}

impl JinjaTemplate {
    pub(super) fn new(
        config: &Value,
        context: String,
        content_parts: Option<bool>,
        model_type: Option<&str>,
    ) -> Self {
        let effort = config["chat_template"]
            .as_str()
            .map(ModelEffort::detect)
            .unwrap_or_default();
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
            model_hooks: ModelReasoningHooks::from_model_type(model_type),
        }
    }

    pub(super) fn configure_reasoning_parser(&mut self, parser: Option<&str>) {
        self.model_hooks
            .configure_template_parser(parser, self.effort);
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
        let hooks = self.model_hooks;
        hooks
            .validate_chat_request(body)
            .map_err(RenderError::Failed)?;
        let (mut kwargs, effort) = template_reasoning_args(body, defaults, hooks)?;
        self.effort.apply(effort.as_ref(), &mut kwargs);
        if let Some(effort) = effort {
            kwargs.entry("reasoning_effort".into()).or_insert(effort);
        }
        let continuing = continues_final_message(body).map_err(|message| error(&message))?;
        let format = input.format();
        let add_generation_prompt = format.unwrap_or(true);
        let tools = match jinja_tools(body, input).map_err(|message| error(&message))? {
            Some(Value::Array(items)) => Some(items),
            _ => None,
        };
        kwargs.entry("documents".into()).or_insert(Value::Null);
        let continue_in_template = validate_jinja_kwargs(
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
        let request = BorrowedTemplateRequest {
            messages: &[],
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
        reject_input_ids_for_render(body)?;
        if let Some(message) = super::models::request_chat_template_error(body, Some(defaults)) {
            return Err(TemplateError::Renderer {
                message: message.into(),
            });
        }
        let (kwargs, effort) = template_reasoning_args(body, defaults, self.effective_hooks())?;
        let continuing =
            continues_final_message(body).map_err(|message| TemplateError::Renderer { message })?;
        let last_is_assistant = body["messages"]
            .as_array()
            .and_then(|messages| messages.last())
            .and_then(|message| message["role"].as_str())
            .is_some_and(|role| role.eq_ignore_ascii_case("assistant"));
        let continuing_assistant = continuing && last_is_assistant;
        if !continuing_assistant && legacy.may_append_reasoning_prefix(&kwargs, effort.as_ref()) {
            return Err(TemplateError::NeedsRenderFallback {
                message: "the Python legacy reasoning prefix".into(),
            });
        }
        let add_generation_prompt = input.format().unwrap_or(true);
        legacy
            .render_raw_with_continuation(body, defaults, continuing, add_generation_prompt)
            .map(|prompt| (RenderedPrompt::text(prompt), String::new()))
    }

    pub(super) fn effective_hooks(&self) -> ModelReasoningHooks {
        match self {
            Self::Legacy(legacy) => legacy.model_hooks,
            Self::HuggingFace {
                jinja: Some(jinja), ..
            } => jinja.model_hooks,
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
        self.validate_chat_format_mode(body, add_generation_prompt, true)?;
        let mut prepared = self.prepare_typed(
            request,
            body,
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
        if let Some(message) = super::models::request_chat_template_error(body, Some(defaults)) {
            return Err(TemplateError::Renderer {
                message: message.into(),
            });
        }
        self.effective_hooks()
            .validate_chat_request(body)
            .map_err(RenderError::Failed)?;
        reject_input_ids_for_render(body)?;
        let (mut kwargs, effort) = template_reasoning_args(body, defaults, self.effective_hooks())?;
        if !matches!(self, Self::Legacy(_)) {
            let tokenization_mode =
                if matches!(self, Self::HuggingFace { .. } | Self::KimiK25 { .. }) {
                    TokenizationKwargMode::Decline
                } else {
                    TokenizationKwargMode::Strip
                };
            let continue_in_template = validate_jinja_kwargs(
                body,
                defaults,
                &mut kwargs,
                input.format().unwrap_or(true),
                tokenization_mode,
                false,
            )?;
            if continue_in_template {
                return Err(TemplateError::NeedsRenderFallback {
                    message: "chat_template_kwargs.continue_final_message".into(),
                });
            }
        }
        let continuing =
            continues_final_message(body).map_err(|message| TemplateError::Renderer { message })?;
        let tools = if self.uses_jinja_tools() {
            jinja_tools(body, input).map_err(|message| TemplateError::Renderer { message })?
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
                | ChatFormatter::MiniMaxM3 { .. }
                | ChatFormatter::Qwen38 { .. }
                | ChatFormatter::Step3p5 { .. }
        )
    }

    pub(super) fn text_part_flattening(&self) -> (bool, bool) {
        match self {
            Self::HuggingFace {
                jinja: Some(jinja), ..
            } => (
                jinja.content_parts == Some(false),
                jinja.model_hooks.flattens_tool_content(),
            ),
            Self::HuggingFace {
                jinja: None,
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
        mut kwargs: HashMap<String, Value>,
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
            if !continuing_assistant
                && formatter.may_append_reasoning_prefix(&kwargs, effort.as_ref())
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
        if let ChatFormatter::HuggingFace {
            jinja: Some(jinja), ..
        } = self
        {
            jinja.effort.apply(effort.as_ref(), &mut kwargs);
        }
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

/// The tools Python's Jinja path hands the template: the request's (only the
/// named one under a named `tool_choice`, none under `"none"`), as `Tool.model_dump()`.
fn jinja_tools(body: &Value, input: ChatInput) -> Result<Option<Value>, String> {
    let Some(tools) = body["tools"].as_array() else {
        return Ok(None);
    };
    let dumped = tools
        .iter()
        .map(|tool| tool_model_dump(tool, input))
        .collect::<Result<Vec<_>, _>>()?;
    if matches!(&body["tool_choice"], Value::String(choice) if choice == "none") {
        return Ok(None);
    }
    let named = body["tool_choice"]["function"]["name"].as_str();
    let tools: Vec<Value> = dumped
        .into_iter()
        .filter(|tool| named.is_none_or(|name| tool["function"]["name"] == name))
        .collect();
    Ok((!tools.is_empty()).then_some(Value::Array(tools)))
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

        // Shared `tool_model_dump` defaults omitted `type` to `"function"`, while
        // rejecting explicit non-string `type` (including `null`), non-string
        // `description`, or invalid `defer_loading`.
        let request: CreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
        }))
        .unwrap();
        let body = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"function": {"name": "f", "parameters": {}}}]
        });
        let (prompt, _) = formatter
            .render_template(&request, &TemplateArgs::new(&body, &HashMap::new()))
            .unwrap();
        assert_eq!(
            prompt.into_text(),
            r#"[{"type": "function", "function": {"name": "f", "parameters": {}, "description": null}}]"#
        );
        for (bad_tool, expected) in [
            (
                json!({"type": null, "function": {"name": "f", "parameters": {}}}),
                "invalid tool definition",
            ),
            (
                json!({"type": 123, "function": {"name": "f", "parameters": {}}}),
                "invalid tool definition",
            ),
            (
                json!({"type": "function", "function": {"name": "f", "description": 42}}),
                "invalid tool definition",
            ),
            (
                json!({"type": "function", "defer_loading": "invalid", "function": {"name": "f"}}),
                "expected a boolean",
            ),
        ] {
            let body = json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [bad_tool],
            });
            assert!(
                matches!(
                    formatter.render_template(&request, &TemplateArgs::new(&body, &HashMap::new())),
                    Err(TemplateError::Renderer { ref message }) if message.contains(expected)
                ),
                "invalid tool must fail loudly with `{expected}`: {body}"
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
    fn template_args_propagates_invalid_request_effort_even_with_kwargs_override() {
        let formatter = jinja("{{ reasoning_effort }}");
        let none = HashMap::new();
        let request: CreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
        }))
        .unwrap();
        for (body, expected) in [
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "bogus"}),
                "invalid reasoning effort",
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": 1.5}),
                "must be in [0, 0.99]",
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": true}),
                "invalid reasoning effort",
            ),
            (
                json!({
                    "messages": [{"role": "user", "content": "Hi"}],
                    "reasoning": {"effort": "bogus"},
                    "thinking": {"effort": "high"},
                }),
                "invalid reasoning effort",
            ),
            (
                json!({
                    "messages": [{"role": "user", "content": "Hi"}],
                    "reasoning_effort": "bogus",
                    "chat_template_kwargs": {"reasoning_effort": "high"},
                }),
                "invalid reasoning effort",
            ),
        ] {
            let err = formatter
                .render_template(&request, &TemplateArgs::new(&body, &none))
                .expect_err("invalid request effort must fail loudly");
            match err {
                TemplateError::Renderer { ref message } if message.contains(expected) => {}
                other => panic!("{body}: expected Renderer({expected:?}), got {other:?}"),
            }
        }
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
    fn explicit_kwargs_reasoning_effort_beats_server_defaults() {
        let formatter = jinja("{{ reasoning_effort }}|{{ thinking }}|{{ enable_thinking }}");
        let defaults = HashMap::from([("reasoning_effort".to_owned(), json!("low"))]);
        let request: CreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
        }))
        .unwrap();
        let assert_both = |body: &Value, expected: &str| {
            assert_eq!(
                formatter
                    .render_request(body.clone(), &defaults)
                    .unwrap()
                    .0
                    .into_text(),
                expected,
                "render_request: {body}"
            );
            assert_eq!(
                formatter
                    .render_template(&request, &TemplateArgs::new(body, &defaults))
                    .unwrap()
                    .0
                    .into_text(),
                expected,
                "render_template: {body}"
            );
        };

        // Explicit non-null `chat_template_kwargs.reasoning_effort` must survive
        // server `defaults["reasoning_effort"]` across all Jinja entry points.
        let explicit = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"reasoning_effort": "high"},
        });
        assert_both(&explicit, "high||");

        // Explicit non-null kwargs effort also wins over defaults when top-level effort is set.
        let both = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "minimal",
            "chat_template_kwargs": {"reasoning_effort": "high"},
        });
        assert_both(&both, "high|True|True");

        // Explicit null kwargs effort is popped, so server defaults still fill in.
        let explicit_null = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": null},
        });
        assert_both(&explicit_null, "low|True|True");
    }

    #[test]
    fn legacy_template_args_matches_render_request_for_effort_and_minimax_hooks() {
        let dir =
            std::env::temp_dir().join(format!("sglang-legacy-hooks-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        let src = dir.to_str().unwrap().to_owned();

        let assert_fallback_both =
            |formatter: &ChatFormatter, body: &Value, defaults: &HashMap<String, Value>| {
                let request: CreateChatCompletionRequest =
                    serde_json::from_value(body.clone()).unwrap();
                for (label, res) in [
                    (
                        "render_request",
                        formatter.render_request(body.clone(), defaults),
                    ),
                    (
                        "render_template",
                        formatter.render_template(&request, &TemplateArgs::new(body, defaults)),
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
            };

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
        assert_fallback_both(&mistral_legacy, &body, &defaults);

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
        assert_fallback_both(&m3_legacy, &enabled_body, &disabled_default);

        let enabled_default = HashMap::from([("thinking_mode".to_owned(), json!("enabled"))]);
        let disabled_body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "disabled"},
        });
        let expected_prompt = m3_legacy
            .render_request(disabled_body.clone(), &enabled_default)
            .unwrap()
            .0
            .into_text();
        assert_eq!(
            render(&m3_legacy, disabled_body, &enabled_default).0,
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

        // `-0` (parsed as `-0.0` by serde_json vs `0` by orjson) and floats serde_json
        // prints differently from Python `json.dumps` (`1e20`, `1e-6`) all decline.
        let tool_arg = |val: &str| {
            json!({"messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c", "type": "function", "function": {"name": "f", "arguments": format!("{{\"x\":{val}}}")}}
                ]},
                {"role": "tool", "tool_call_id": "c", "content": "ok"},
            ]})
        };
        let tool_schema = |val: &str| -> Value {
            serde_json::from_str(&format!(
                r#"{{"messages":[{{"role":"user","content":"Hi"}}],"tools":[{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","default":{val}}}}}}}]}}"#
            ))
            .unwrap()
        };
        let kwarg = |val: &str| -> Value {
            serde_json::from_str(&format!(
                r#"{{"messages":[{{"role":"user","content":"Hi"}}],"chat_template_kwargs":{{"x":{val}}}}}"#
            ))
            .unwrap()
        };

        for (label, body) in [
            ("neg_zero tool_arg", tool_arg("-0")),
            ("neg_zero tool_schema", tool_schema("-0")),
            ("neg_zero kwarg", kwarg("-0")),
            ("big_float tool_arg", tool_arg("1e20")),
            ("tiny_float tool_schema", tool_schema("1e-6")),
            ("big_float kwarg", kwarg("1e20")),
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
        let tpl_prompt = render(&formatter, body, &none).0;
        assert_eq!(req_prompt, "[user|True|A B]");
        assert_eq!(tpl_prompt, req_prompt);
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
        let assert_both = |body: Value, expected: &str| {
            let via_req = formatter
                .render_request(body.clone(), &defaults)
                .unwrap()
                .0
                .into_text();
            assert_eq!(via_req, expected, "render_request: {body}");
            assert_eq!(render(&formatter, body, &defaults).0, expected);
        };

        // Valid top-level effort paired with out-of-enum kwargs effort passes M3
        // validation, drops `"none"` before defaults, and backfills `defaults["reasoning_effort"]`.
        assert_both(
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "high",
                "chat_template_kwargs": {"reasoning_effort": "none"},
            }),
            "<mm:think>effort=low|mode=unset|Hi",
        );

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
        assert_eq!(render(&formatter, req_none, &defaults).0, expected_none);

        // Disabled thinking still clears the backfilled default effort.
        assert_both(
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "high",
                "chat_template_kwargs": {"reasoning_effort": "none"},
                "thinking": {"type": "disabled"},
            }),
            "<mm:think>effort=unset|mode=disabled|Hi",
        );
    }

    #[test]
    fn legacy_and_deepseek_enforce_request_chat_template_error() {
        let legacy = crate::render::load_chat_formatter(None, None, None, Some("llama-2")).unwrap();
        let deepseek = ChatFormatter::deepseek_v4(false, None).unwrap();
        let untrusted = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"chat_template": "UNTRUSTED"},
        });
        let matching_defaults = HashMap::from([("chat_template".into(), json!("UNTRUSTED"))]);
        for (name, formatter) in [("legacy", &legacy), ("deepseek_v4", &deepseek)] {
            assert!(
                matches!(
                    formatter.render_request(untrusted.clone(), &HashMap::new()),
                    Err(TemplateError::Renderer { ref message })
                        if message == "Request-supplied chat_template is not allowed."
                ),
                "{name} must reject untrusted chat_template"
            );
            assert!(
                formatter
                    .render_request(untrusted.clone(), &matching_defaults)
                    .is_ok(),
                "{name} must allow chat_template matching server default"
            );
        }
    }

    #[test]
    fn jinja_template_rejects_lone_continued_assistant_and_supports_prefix_spelling() {
        let formatter = jinja(concat!(
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}",
            "{% if add_generation_prompt %}<assistant>{% endif %}"
        ));
        let none = HashMap::new();

        // A lone continued assistant message leaves zero messages after `split_continuation`.
        let lone = json!({
            "messages": [{"role": "assistant", "content": "Hel"}],
            "continue_final_message": true,
        });
        assert!(matches!(
            formatter.render_request(lone, &none),
            Err(TemplateError::Renderer { ref message }) if message == "no messages to render"
        ));

        // DeepSeek `prefix: true` spelling works identically on strict `JinjaTemplate`.
        let prefixed = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hel", "prefix": true},
            ],
        });
        let (prompt, cont) = formatter.render_request(prefixed, &none).unwrap();
        assert_eq!(prompt.as_str(), "<user>Hi</user><assistant>");
        assert_eq!(cont, "Hel");
    }

    #[test]
    fn generic_jinja_declines_unported_effort_templates_and_matches_minimax_case_insensitively() {
        let none = HashMap::new();
        let body = json!({"messages": [{"role": "user", "content": "Hi"}]});
        for (label, template) in [
            (
                "qwen4",
                "Reasoning effort is set to high {{ preserve_thinking }} <function=f><parameter=x>{{ messages[0].content }}",
            ),
            (
                "mistral",
                "[THINK]{{ reasoning_effort | default('') }}{{ messages[0].content }}",
            ),
        ] {
            let formatter = jinja(template);
            assert!(
                matches!(
                    formatter.render_request(body.clone(), &none),
                    Err(TemplateError::NeedsRenderFallback { ref message })
                        if message.contains("this formatter's requests")
                ),
                "{label} must decline strict Jinja rendering until its Python normalizer is ported"
            );
        }

        // Case-mismatched `MINIMAX_M3_VL` still selects `ChatFormatter::MiniMaxM3`.
        let m3 = ChatFormatter::from_tokenizer_config_with_type(
            &json!({"chat_template": "{{ messages[0].content }}"}),
            Some("MINIMAX_M3_VL"),
        )
        .unwrap();
        assert!(matches!(m3, ChatFormatter::MiniMaxM3 { .. }));
    }

    #[test]
    fn prepare_jinja_message_handles_openai_thinking_fold_malformed_parts_and_unknown_format() {
        let none = HashMap::new();

        // OpenAI `content_parts == true` template: thinking-only assistant turn folds into
        // `reasoning_content`, sets `content: []`, and moves `"content"` last via `shift_remove`.
        let openai_fmt = jinja(
            "{% for m in messages %}{% for part in m.content %}{% if part.type == 'text' %}{{ part.text }}{% endif %}{% endfor %}\
             {% if m.role == 'assistant' %}|KEYS={% for k in m %}{{ k }},{% endfor %}|RC={{ m.reasoning_content }}|LEN={{ m.content | length }}{% endif %}{% endfor %}",
        );
        let thinking_only = json!({
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "R"}]},
                {"role": "user", "content": [{"type": "text", "text": "Next"}]},
            ]
        });
        let rendered = openai_fmt
            .render_request(thinking_only, &none)
            .unwrap()
            .0
            .into_text();
        assert_eq!(
            rendered,
            "Hi|KEYS=role,reasoning_content,content,|RC=R|LEN=0Next"
        );

        // Direct `render_request` rejects malformed text parts and non-string/non-array content.
        let bad_part = json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": 123}]}]
        });
        match openai_fmt.render_request(bad_part, &none) {
            Err(TemplateError::Renderer { ref message })
                if message == "text part must contain a string" => {}
            other => panic!("expected text-part string error, got {other:?}"),
        }
        let bad_content = json!({
            "messages": [{"role": "user", "content": 42}]
        });
        match openai_fmt.render_request(bad_content, &none) {
            Err(TemplateError::Renderer { ref message })
                if message == "invalid Jinja message content" => {}
            other => panic!("expected invalid content error, got {other:?}"),
        }

        // Unknown content format (`content_parts == None`) declines parts-list content.
        match super::prepare_jinja_message(
            json!({"role": "user", "content": [{"type": "text", "text": "hi"}]}),
            None,
            true,
            super::ChatInput::Chat,
        ) {
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "parts-list content with an unknown Jinja content format" => {}
            other => panic!("expected unknown content format decline, got {other:?}"),
        }
    }

    #[test]
    fn jinja_template_retries_flat_tools_and_propagates_retry_error() {
        let none = HashMap::new();
        let body = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{
                "type": "function",
                "function": {"name": "ping", "parameters": {"type": "object"}}
            }],
        });

        // Mistral-style template expecting flat `tool.name` succeeds on retry.
        let mistral_like = jinja(
            "{% for t in tools %}{% if t.name is not defined %}{{ raise_exception('need flat tool') }}{% endif %}FN:{{ t.name }}{% endfor %}|{{ messages[0].content }}",
        );
        assert_eq!(
            mistral_like
                .render_request(body.clone(), &none)
                .unwrap()
                .0
                .into_text(),
            "FN:ping|Hi"
        );

        // When the retry also fails, the template's `raise_exception` message is preserved.
        let always_fails = jinja(
            "{% if tools %}{{ raise_exception('late system') }}{% endif %}{{ messages[0].content }}",
        );
        match always_fails.render_request(body, &none) {
            Err(TemplateError::Renderer { ref message }) if message.contains("late system") => {}
            other => panic!("expected preserved raise_exception error, got {other:?}"),
        }
    }

    #[test]
    fn jinja_template_avoids_context_name_collision_and_allows_null_bos_override() {
        let formatter = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{{ __sglang_chat_context | default('UNSET') }}|{{ bos_token | default('NONE', true) }}:{{ messages[0].content }}",
            "bos_token": "<s>",
        }))
        .unwrap();
        let none = HashMap::new();

        // Rendering a template that reads `__sglang_chat_context` must not see the internal wrapper dict.
        let plain = json!({"messages": [{"role": "user", "content": "Hi"}]});
        assert_eq!(
            formatter
                .render_request(plain, &none)
                .unwrap()
                .0
                .into_text(),
            "UNSET|<s>:Hi"
        );

        // User-supplied `__sglang_chat_context` kwarg passes through without being shadowed by the wrapper.
        let user_ctx = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"__sglang_chat_context": "USER"},
        });
        assert_eq!(
            formatter
                .render_request(user_ctx, &none)
                .unwrap()
                .0
                .into_text(),
            "USER|<s>:Hi"
        );

        // Explicit `chat_template_kwargs: {"bos_token": null}` shadows tokenizer_config `bos_token`.
        let null_bos = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"bos_token": null},
        });
        assert_eq!(
            formatter
                .render_request(null_bos, &none)
                .unwrap()
                .0
                .into_text(),
            "UNSET|NONE:Hi"
        );
    }

    #[test]
    fn explicit_jinja_continuation_handles_parts_trim_missing_model_jinja_and_compat_decline() {
        let none = HashMap::new();

        // OpenAI-parts template: marks trailing text part and truncates closing tag.
        let parts_fmt = jinja(
            "{% for m in messages %}<{{ m.role }}>{% for p in m.content %}{{ p.text }}{% endfor %}</{{ m.role }}>{% endfor %}",
        );
        let parts_req = json!({
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hel"}]},
            ],
            "chat_template_kwargs": {"continue_final_message": true},
        });
        let prepared = parts_fmt
            .prepare_chat_format(&parts_req, &none, false, false, Default::default())
            .unwrap();
        assert_eq!(prepared.prompt.as_str(), "<user>Hi</user><assistant>Hel");
        assert!(prepared.continuation.is_empty());

        // Empty content parts array -> 400.
        let empty_parts = json!({
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": []},
            ],
            "chat_template_kwargs": {"continue_final_message": true},
        });
        assert!(matches!(
            parts_fmt.prepare_chat_format(&empty_parts, &none, false, false, Default::default()),
            Err(TemplateError::Renderer { ref message })
                if message == "continue_final_message requires text in the last message"
        ));

        // `| trim` strips END_MARKER's trailing space; `finish_jinja_continuation` trims trailing
        // whitespace before `pos`, whereas a non-trimming template preserves trailing space.
        let trim_fmt = jinja(
            "{% for m in messages %}<{{ m.role }}>{{ m.content | trim }}</{{ m.role }}>{% endfor %}",
        );
        let plain_fmt = jinja(
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}",
        );
        let trailing_space_req = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hel "},
            ],
            "chat_template_kwargs": {"continue_final_message": true},
        });
        let trimmed = trim_fmt
            .prepare_chat_format(&trailing_space_req, &none, false, false, Default::default())
            .unwrap();
        assert_eq!(trimmed.prompt.as_str(), "<user>Hi</user><assistant>Hel");
        let untrimmed = plain_fmt
            .prepare_chat_format(&trailing_space_req, &none, false, false, Default::default())
            .unwrap();
        assert_eq!(untrimmed.prompt.as_str(), "<user>Hi</user><assistant>Hel ");

        let str_req = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hel"},
            ],
            "chat_template_kwargs": {"continue_final_message": true},
        });

        // Static message-dropping template -> 400 "final message does not appear".
        let dropping = jinja("STATIC_ONLY");
        assert!(matches!(
            dropping.prepare_chat_format(&str_req, &none, false, false, Default::default()),
            Err(TemplateError::Renderer { ref message })
                if message == "final message does not appear in the rendered chat"
        ));

        // Model-Jinja (`Glm53`) explicit continuation truncates after the final message.
        let glm53 = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{#- [gMASK]<sop> Reasoning Effort: <tool_call> <arg_key> <arg_value> -#}{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}"
        }))
        .unwrap();
        assert!(matches!(glm53, ChatFormatter::Glm53 { .. }));
        let glm_prepared = glm53
            .prepare_chat_format(&str_req, &none, false, false, Default::default())
            .unwrap();
        assert_eq!(
            glm_prepared.prompt.as_str(),
            "<user>Hi</user><assistant>Hel"
        );

        // `prepare_chat_format_compat` declines `chat_template_kwargs.continue_final_message`.
        let typed: CreateChatCompletionRequest = serde_json::from_value(str_req.clone()).unwrap();
        assert!(matches!(
            trim_fmt.prepare_chat_format_compat(&typed, &str_req, &none, false, false),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "chat_template_kwargs.continue_final_message"
        ));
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
            kimi_k25.validate_chat_format(&req, &HashMap::new(), true, Default::default()),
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
