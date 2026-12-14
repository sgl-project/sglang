//! The kwargs SGLang's `_process_messages` hands a template without an SGLang
//! request path (Jinja, Dynamo's encoders, legacy conversations), and its
//! `_handle_last_assistant_message`.

use std::collections::HashMap;

use dynamo_protocols::types::{ChatCompletionRequestMessage, CreateChatCompletionRequest};
use dynamo_renderer::{PromptFormatter, RenderedPrompt};
use serde_json::{Value, json};

use super::content_format::TemplateFormat;
use super::models::{
    ModelReasoningHooks, PreservedRequest, continues_final_message, engine_message,
    normalize_tools, parse_tool_arguments, split_continuation, split_jinja_continuation,
    tool_model_dump, valid_documents,
};
use super::{
    ChatFormatter, PreparedChat, RenderError, TemplateArgsRequest, TemplateError,
    reject_input_ids_for_render, render_oai, requested_thinking, validate_parser_continuation,
};
use crate::reasoning::normalized_request_effort;

/// What SGLang's chat layer reads off a raw chat body (not re-validated) for its template.
#[derive(Debug, Clone)]
pub struct TemplateArgs {
    kwargs: HashMap<String, Value>,
    effort: Option<Value>,
    continuing: Result<bool, String>,
    tools: Option<Value>,
}

#[derive(Clone, Copy)]
pub(super) enum ChatInput {
    Chat,
    Tokenize(Option<bool>),
    ValidatedTokenize,
}

impl ChatInput {
    pub(super) fn normalize_schema(self, parameters: &mut Value) {
        if !matches!(self, Self::ValidatedTokenize) {
            super::models::normalize_json_schema_types(parameters);
        }
    }

    pub(super) fn format(self) -> Option<bool> {
        match self {
            Self::Chat | Self::ValidatedTokenize => None,
            Self::Tokenize(format) => format,
        }
    }
}

impl TemplateArgs {
    /// The chat layer's argument preparation for a template without model overrides.
    pub fn new(body: &Value, defaults: &HashMap<String, Value>) -> Result<Self, TemplateError> {
        reject_input_ids_for_render(body)?;
        Self::from_request(
            body,
            defaults,
            ChatInput::Chat,
            ModelReasoningHooks::default(),
        )
    }

    pub(super) fn from_request(
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
        hooks: ModelReasoningHooks,
    ) -> Result<Self, TemplateError> {
        let (kwargs, effort) = template_reasoning_args(body, defaults, input, hooks)?;
        Ok(Self {
            kwargs,
            effort,
            continuing: continues_final_message(body),
            tools: jinja_tools(body, input),
        })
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
pub(super) fn template_reasoning_args(
    body: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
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
    if matches!(input, ChatInput::Chat) && hooks.moves_kwargs_effort_to_request() {
        let kwargs_effort = kwargs.remove("reasoning_effort");
        hooks.validate_kwargs_effort(kwargs_effort.as_ref())?;
        if let Some(value) = kwargs_effort.filter(|value| !value.is_null()) {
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
    formats: HashMap<String, TemplateFormat>,
    effort: HashMap<String, super::models::ModelEffort>,
    pub(super) response_template_parser: bool,
    model_hooks: ModelReasoningHooks,
}

impl JinjaTemplate {
    pub(super) fn new(config: &Value, context: String, model_type: Option<&str>) -> Self {
        let mut formats = HashMap::new();
        let mut effort = HashMap::new();
        let mut register = |name: &str, source: &str| {
            formats.insert(name.to_owned(), TemplateFormat::inspect(source));
            effort.insert(name.to_owned(), super::models::ModelEffort::detect(source));
        };
        match &config["chat_template"] {
            Value::String(source) => {
                register("default", source);
            }
            Value::Array(entries) => {
                for entry in entries.iter().filter_map(Value::as_object) {
                    for (name, source) in entry {
                        if let Some(source) = source.as_str() {
                            register(name, source);
                        }
                    }
                }
            }
            _ => {}
        }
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
            formats,
            effort,
            response_template_parser: false,
            model_hooks: ModelReasoningHooks::from_model_type(model_type),
        }
    }

    fn template_name(&self, tools: bool) -> &'static str {
        if tools && self.formats.contains_key("tool_use") {
            "tool_use"
        } else {
            "default"
        }
    }

    pub(super) fn configure_reasoning_parser(&mut self, parser: Option<&str>) {
        let default_effort = self.effort.get("default").copied().unwrap_or_default();
        self.model_hooks
            .configure_template_parser(parser, default_effort);
    }

    pub(super) fn effective_hooks(&self) -> ModelReasoningHooks {
        self.model_hooks
    }

    pub(super) fn content_parts_for(&self, tools: bool) -> Option<bool> {
        self.formats
            .get(self.template_name(tools))
            .and_then(|format| format.content_parts)
    }

    pub(super) fn apply_effort(
        &self,
        tools: bool,
        effort: Option<&Value>,
        kwargs: &mut HashMap<String, Value>,
    ) {
        if let Some(model_effort) = self.effort.get(self.template_name(tools)) {
            model_effort.apply(effort, kwargs);
        }
    }

    pub(super) fn render(
        &self,
        formatter: &PromptFormatter,
        body: Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        let error = |message: &str| TemplateError::Renderer {
            message: message.into(),
        };
        let mut args = TemplateArgs::from_request(&body, defaults, input, self.effective_hooks())?;
        let continuing = args
            .continuing
            .clone()
            .map_err(|message| TemplateError::Renderer { message })?;
        let format = input.format();
        let add_generation_prompt = format.unwrap_or(true);
        let template = self.template_name(args.tools.is_some());
        let template_format = self.formats.get(template).ok_or_else(|| {
            error("This model has multiple chat templates with no default specified")
        })?;
        if let Some(model_effort) = self.effort.get(template) {
            model_effort.apply(args.effort.as_ref(), &mut args.kwargs);
        }
        let tools = args
            .tools
            .take()
            .and_then(|tools| tools.as_array().cloned());
        let mut kwargs = args.into_kwargs();
        kwargs.entry("documents".into()).or_insert(Value::Null);
        let continue_in_template = check_jinja_kwargs(&mut kwargs, add_generation_prompt)?;
        let messages = body["messages"]
            .as_array()
            .filter(|messages| !messages.is_empty())
            .ok_or_else(|| error("no messages to render"))?;
        let hooks = self.effective_hooks();
        let messages = hooks.canonicalize_messages(
            messages
                .iter()
                .map(|message| engine_message(message.clone()))
                .collect(),
        );
        let mut messages = messages
            .into_iter()
            .map(|message| {
                prepare_jinja_message(
                    message,
                    template_format.content_parts,
                    hooks.flattens_tool_content(),
                    input,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let continuation = split_jinja_continuation(&mut messages, continuing, format);
        let final_text = mark_jinja_continuation(&mut messages, continue_in_template)?;
        for (key, value) in &self.special_tokens {
            kwargs.entry(key.clone()).or_insert_with(|| value.clone());
        }
        if template_format.displays_container(&kwargs) {
            return Err(TemplateError::NeedsRenderFallback {
                message: "checkpoint Jinja displays a container without explicit serialization"
                    .into(),
            });
        }
        let mut context = serde_json::Map::from_iter([("messages".into(), Value::Array(messages))]);
        for key in ["bos_token", "eos_token", "unk_token"] {
            if let Some(value) = kwargs.remove(key) {
                context.insert(key.into(), value);
            }
        }
        kwargs.insert(self.context.clone(), Value::Object(context));
        let request = PreservedRequest {
            tools: tools.clone(),
            args: kwargs,
            add_generation_prompt,
        };
        let mut prompt = match render_oai(formatter, &request) {
            Ok(rendered) => rendered.into_text(),
            Err(first_err) => {
                // Mirror `serving_chat.py`: retry once with flat function-only tools
                // for Mistral-style templates that expect `tool.name` directly.
                if let Some(ref tool_list) = tools {
                    let flat_tools: Vec<Value> = tool_list
                        .iter()
                        .map(|t| t.get("function").cloned().unwrap_or_else(|| t.clone()))
                        .collect();
                    let flat_request = PreservedRequest {
                        tools: Some(flat_tools),
                        args: request.args,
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
    match &message["content"] {
        Value::String(_) => {}
        Value::Array(parts) => {
            let content_parts =
                content_parts.ok_or_else(|| TemplateError::NeedsRenderFallback {
                    message: "parts-list content with an unknown Jinja content format".into(),
                })?;
            let texts = parts
                .iter()
                .map(|part| match part["type"].as_str() {
                    Some("text" | "input_text") => part["text"]
                        .as_str()
                        .ok_or_else(|| error("text part must contain a string")),
                    _ => Err(TemplateError::NeedsRenderFallback {
                        message: "non-text content parts".into(),
                    }),
                })
                .collect::<Result<Vec<_>, _>>()?;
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
            if content_parts {
                // The OpenAI content converter appends content after the other fields.
                message.as_object_mut().unwrap().shift_remove("content");
            }
            message["content"] = content;
        }
        _ => return Err(error("invalid Jinja message content")),
    }
    parse_tool_arguments(&mut message).map_err(|err| match err {
        RenderError::Failed(message) => TemplateError::Renderer { message },
        RenderError::Declined(message) => TemplateError::NeedsRenderFallback { message },
    })?;
    Ok(message)
}

fn check_jinja_kwargs(
    kwargs: &mut HashMap<String, Value>,
    add_generation_prompt: bool,
) -> Result<bool, TemplateError> {
    if let Some(key) = [
        "conversation",
        "messages",
        "tools",
        "add_generation_prompt",
        "tokenize",
        "return_dict",
    ]
    .into_iter()
    .find(|key| kwargs.contains_key(*key))
    {
        return Err(TemplateError::Renderer {
            message: format!("chat_template_kwargs duplicates apply_chat_template argument {key}"),
        });
    }
    if !valid_documents(kwargs.get("documents").unwrap_or(&Value::Null)) {
        return Err(TemplateError::Renderer {
            message: "chat_template_kwargs.documents must iterate as objects".into(),
        });
    }
    let continuation = kwargs
        .remove("continue_final_message")
        .is_some_and(|value| crate::py::py_truthy(&value));
    let mask = kwargs
        .remove("return_assistant_tokens_mask")
        .is_some_and(|value| crate::py::py_truthy(&value));
    if continuation && (add_generation_prompt || mask) {
        return Err(TemplateError::Renderer {
            message: "continue_final_message is incompatible with add_generation_prompt or an assistant mask".into(),
        });
    }
    if mask {
        // SGLang always calls `apply_chat_template(..., return_dict=False)`, so
        // any truthy `return_assistant_tokens_mask` raises ValueError (400).
        return Err(TemplateError::Renderer {
            message: "return_assistant_tokens_mask requires return_dict=True".into(),
        });
    }
    if let Some(key) = unsupported_tokenization_kwarg(kwargs) {
        return Err(TemplateError::NeedsRenderFallback {
            message: format!("chat_template_kwargs.{key}"),
        });
    }
    Ok(continuation)
}

fn unsupported_tokenization_kwarg(kwargs: &HashMap<String, Value>) -> Option<&'static str> {
    [
        "chat_template",
        "truncation",
        "max_length",
        "padding",
        "return_tensors",
        "tokenizer_kwargs",
    ]
    .into_iter()
    .find(|key| kwargs.contains_key(*key))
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

/// Use the same Transformers continuation checks in each model's explicit Jinja mode.
pub(in crate::render) fn explicit_jinja_continuation(
    format: Option<bool>,
    args: &mut HashMap<String, Value>,
    messages: &mut [Value],
) -> Result<Option<String>, RenderError> {
    let Some(generation) = format else {
        return Ok(None);
    };
    let continuing = check_jinja_kwargs(args, generation).map_err(RenderError::from)?;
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
        body: Value,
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
            .validate_chat_request(&body)
            .map_err(RenderError::Failed)?;
        let args = self.prepare_template_args(&body, defaults, input)?;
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
            .render_raw_with_continuation(&body, continuing, add_generation_prompt)
            .map(|prompt| (RenderedPrompt::text(prompt), String::new()))
    }

    fn prepare_template_args(
        &self,
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
    ) -> Result<TemplateArgs, TemplateError> {
        reject_input_ids_for_render(body)?;
        let hooks = match self {
            Self::Legacy(legacy) => legacy.effective_hooks(),
            Self::HuggingFace {
                jinja: Some(jinja), ..
            } => jinja.effective_hooks(),
            _ => ModelReasoningHooks::default(),
        };
        TemplateArgs::from_request(body, defaults, input, hooks)
    }

    /// Prepare a typed compatibility render, with the same encoding mode as
    /// the request path.
    pub fn prepare_chat_compat(
        &self,
        request: &CreateChatCompletionRequest,
        body: &Value,
        defaults: &HashMap<String, Value>,
    ) -> Result<PreparedChat, TemplateError> {
        if let Self::Legacy(legacy) = self {
            legacy
                .model_hooks
                .validate_chat_request(body)
                .map_err(RenderError::Failed)?;
        }
        self.prepare_typed(request, body, defaults, ChatInput::Chat, false)
    }

    pub(super) fn prepare_typed(
        &self,
        request: &CreateChatCompletionRequest,
        body: &Value,
        defaults: &HashMap<String, Value>,
        input: ChatInput,
        is_multimodal: bool,
    ) -> Result<PreparedChat, TemplateError> {
        let args = self.prepare_template_args(body, defaults, input)?;
        let (prompt, continuation) = self.render_template(request, &args)?;
        let mut prepared = PreparedChat::new(prompt, continuation);
        prepared.add_special_tokens = matches!(self, Self::Legacy(_)) && !is_multimodal;
        Ok(prepared)
    }

    fn text_part_flattening(&self, tools: bool) -> (bool, bool) {
        match self {
            Self::HuggingFace {
                jinja: Some(jinja), ..
            } => (
                jinja.content_parts_for(tools) == Some(false),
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
        let continuing = args
            .continuing
            .clone()
            .map_err(|message| TemplateError::Renderer { message })?;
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
                .render_with_continuation(request, continuing)
                .map(|prompt| (RenderedPrompt::text(prompt), String::new()));
        }
        let mut args = args.clone();
        if let Self::HuggingFace {
            jinja: Some(jinja), ..
        } = self
        {
            jinja.apply_effort(args.tools.is_some(), args.effort.as_ref(), &mut args.kwargs);
        }
        let response_template_parser = self.has_response_template_parser();
        let (flatten_text_parts, flatten_tool_text_parts) =
            self.text_part_flattening(args.tools.is_some());
        let (messages, continuation) = match self {
            // SGLang's K3 encoder splits a trailing assistant turn off only to continue it.
            ChatFormatter::KimiK3 | ChatFormatter::KimiK31 if !continuing => None,
            _ => prepare_typed_messages(
                request,
                continuing,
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
        let request = TemplateArgsRequest {
            request,
            args: args.clone().into_kwargs(),
            messages,
            tools: jinja.then(|| args.tools.clone()),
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

/// Normalize string-format text part lists (and `role == "tool"` text part
/// lists under OpenAI-format templates) with space joining, matching Python's
/// `jinja_template_utils.py`, and apply [`split_continuation`] when the last
/// turn is an assistant message.
fn prepare_typed_messages(
    request: &CreateChatCompletionRequest,
    continuing: bool,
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
    let prefix = split_continuation(&mut messages, continuing);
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
            .render_template(&request, &TemplateArgs::new(&body, defaults).unwrap())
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
        let args = TemplateArgs::new(&body, &none).unwrap();
        assert!(formatter.render_template(&request, &args).is_err());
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
        let args = TemplateArgs::new(&body, &defaults).unwrap();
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
        assert!(
            kimi_k25
                .validate_chat_format(&req, true, Default::default())
                .is_ok()
        );
        assert!(matches!(
            kimi_k25.prepare_chat_format(req, &HashMap::new(), true, false, Default::default()),
            Err(TemplateError::NeedsRenderFallback { .. })
        ));
    }
}
