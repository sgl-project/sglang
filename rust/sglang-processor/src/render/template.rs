//! Shared request-to-template argument resolution (`TemplateArgs`,
//! `template_reasoning_args`), `continue_final_message` handling, and legacy
//! reasoning request rendering.

use std::collections::HashMap;

use dynamo_protocols::types::{ChatCompletionRequestMessage, CreateChatCompletionRequest};
use dynamo_renderer::RenderedPrompt;
use serde_json::Value;

use super::models::{
    ModelReasoningHooks, continues_final_message, split_continuation, tool_model_dump,
};
use super::{
    ChatFormatter, RenderError, TemplateArgsRequest, TemplateError, reject_input_ids_for_render,
    requested_thinking, validate_parser_continuation,
};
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
            tools: jinja_tools(body),
        }
    }

    #[cfg(test)]
    pub(super) fn from_request(
        body: &Value,
        defaults: &HashMap<String, Value>,
        hooks: ModelReasoningHooks,
    ) -> Result<Self, TemplateError> {
        let reasoning = template_reasoning_args(body, defaults, hooks)?;
        Ok(Self {
            reasoning: Ok(reasoning),
            deferred: None,
            continuing: continues_final_message(body),
            tools: jinja_tools(body),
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
    hooks.normalize_kwargs(&mut kwargs, &mut effort, body);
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
    hooks.normalize_kwargs(&mut kwargs, &mut effort, body);
    Ok((kwargs, effort))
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
        legacy
            .render_raw_with_continuation(body, defaults, continuing)
            .map(|prompt| (RenderedPrompt::text(prompt), String::new()))
    }

    pub(super) fn effective_hooks(&self) -> ModelReasoningHooks {
        match self {
            Self::HuggingFace { model_hooks, .. } => *model_hooks,
            Self::Legacy(legacy) => legacy.model_hooks,
            Self::MiniMaxM3 { .. } => ModelReasoningHooks::from_model_type(Some("minimax_m3_vl")),
            _ => ModelReasoningHooks::default(),
        }
    }

    pub(super) fn text_part_flattening(&self) -> (bool, bool) {
        match self {
            Self::HuggingFace {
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
            ChatFormatter::KimiK3 if !continuing => None,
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
                | ChatFormatter::Glm53 { .. }
                | ChatFormatter::MiniMaxM3 { .. }
                | ChatFormatter::Qwen38 { .. }
                | ChatFormatter::Step3p5 { .. }
        );
        let tools = if jinja {
            Some(
                args.tools
                    .as_ref()
                    .map_err(|message| TemplateError::Renderer {
                        message: message.clone(),
                    })?
                    .clone(),
            )
        } else {
            None
        };
        let request = TemplateArgsRequest {
            request,
            args: merge_effort_into_kwargs(kwargs, effort),
            messages,
            tools,
        };
        let prompt = self.render_prompt(&request)?;
        Ok((prompt, continuation.unwrap_or_default()))
    }
}

/// The tools Python's Jinja path hands the template: the request's (only the
/// named one under a named `tool_choice`, none under `"none"`), as `Tool.model_dump()`.
fn jinja_tools(body: &Value) -> Result<Option<Value>, String> {
    let Some(tools) = body["tools"].as_array() else {
        return Ok(None);
    };
    let dumped = tools
        .iter()
        .map(tool_model_dump)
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
/// [`split_continuation`] on a trailing assistant turn.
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
        let render_tpl = |body: &Value| {
            formatter
                .render_template(&request, &TemplateArgs::new(body, &defaults))
                .unwrap()
                .0
                .into_text()
        };

        // Explicit non-null `chat_template_kwargs.reasoning_effort` must survive
        // server `defaults["reasoning_effort"]`.
        let explicit = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"reasoning_effort": "high"},
        });
        assert_eq!(render_tpl(&explicit), "high||");

        // Explicit non-null kwargs effort also wins over defaults when top-level effort is set.
        let both = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "minimal",
            "chat_template_kwargs": {"reasoning_effort": "high"},
        });
        assert_eq!(render_tpl(&both), "high|True|True");

        // Explicit null kwargs effort is popped, so server defaults still fill in.
        let explicit_null = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": null},
        });
        assert_eq!(render_tpl(&explicit_null), "low|True|True");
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
        let from_req_args =
            TemplateArgs::from_request(&req_none, &defaults, formatter.effective_hooks()).unwrap();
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
}
