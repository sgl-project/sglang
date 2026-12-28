//! The kwargs SGLang's `_process_messages` hands a template without an SGLang
//! request path (Jinja, Dynamo's encoders, legacy conversations), and its
//! `_handle_last_assistant_message`.

use std::collections::HashMap;

use dynamo_protocols::types::{ChatCompletionRequestMessage, CreateChatCompletionRequest};
use dynamo_renderer::RenderedPrompt;
use serde_json::{Value, json};

use super::models::{continues_final_message, function_dump, split_continuation};
use super::{
    ChatFormatter, TemplateArgsRequest, TemplateError, requested_effort, requested_thinking,
};
use crate::chat_protocol::pydantic_bool;

/// Python's `request_chat_template_error`: a request may replace the served
/// template only with --trust-request-chat-template, unless it repeats the
/// value already present in --default-chat-template-kwargs.
pub const REQUEST_CHAT_TEMPLATE_ERROR: &str = "Request-supplied chat_template is not allowed. \
     Start the server with --trust-request-chat-template to permit it.";

/// Why `body`'s template kwargs may not be rendered, or `None` when they may.
pub fn request_chat_template_error(
    body: &Value,
    defaults: &HashMap<String, Value>,
    trusted: bool,
) -> Option<&'static str> {
    let own = body["chat_template_kwargs"].as_object()?;
    let template = own.get("chat_template")?;
    if defaults.get("chat_template") == Some(template) || trusted {
        return None;
    }
    Some(REQUEST_CHAT_TEMPLATE_ERROR)
}

/// Resolve a selector against the checkpoint's named templates, as
/// Transformers' `get_chat_template` does; otherwise it is literal Jinja.
fn replacement_template_source(config: &Value, selector: &Value) -> Value {
    let Some(name) = selector.as_str() else {
        return selector.clone();
    };
    for entry in config["chat_template"].as_array().into_iter().flatten() {
        let len = entry.as_object().map_or(0, serde_json::Map::len);
        if len == 2 && entry["name"].as_str() == Some(name) {
            return entry["template"].clone();
        }
        if len == 1 && entry.get(name).is_some() {
            return entry[name].clone();
        }
    }
    selector.clone()
}

/// What SGLang's chat layer reads off a raw chat body (not re-validated) for its template.
#[derive(Debug, Clone)]
pub struct TemplateArgs {
    kwargs: HashMap<String, Value>,
    continuing: Result<bool, String>,
    tools: Option<Value>,
    request_template_error: Option<&'static str>,
}

impl TemplateArgs {
    /// Construct arguments without trusting a request-supplied template.
    pub fn new(body: &Value, defaults: &HashMap<String, Value>) -> Self {
        Self::new_with_trust(body, defaults, false)
    }

    /// The server `defaults`, under the request effort's thinking toggle, under its own
    /// `chat_template_kwargs`; a default effort wins (`_convert_to_internal_request`).
    pub fn new_with_trust(body: &Value, defaults: &HashMap<String, Value>, trusted: bool) -> Self {
        let request_template_error = request_chat_template_error(body, defaults, trusted);
        let mut kwargs = defaults.clone();
        if let Some(thinking) = requested_thinking(body) {
            kwargs.insert("thinking".into(), thinking.into());
            kwargs.insert("enable_thinking".into(), thinking.into());
        }
        let mut own = body["chat_template_kwargs"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        // `pop("reasoning_effort", None)`: a null keeps the request's effort.
        let effort = own
            .remove("reasoning_effort")
            .filter(|effort| !effort.is_null())
            .or_else(|| requested_effort(body).cloned());
        kwargs.extend(own);
        if let Some(effort) = effort {
            kwargs.entry("reasoning_effort".into()).or_insert(effort);
        }
        Self {
            kwargs,
            continuing: continues_final_message(body),
            tools: jinja_tools(body),
            request_template_error,
        }
    }
}

impl ChatFormatter {
    /// Render `request` through the formatter's own template as SGLang's chat
    /// layer does, returning the prompt and the `continue_final_message` text.
    pub fn render_template(
        &self,
        request: &CreateChatCompletionRequest,
        args: &TemplateArgs,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        if let Some(message) = args.request_template_error {
            return Err(TemplateError::Renderer {
                message: message.to_owned(),
            });
        }
        // Hugging Face's `apply_chat_template` takes `chat_template` as an
        // explicit argument, replacing the checkpoint's Jinja template. The
        // HTTP layer has already enforced --trust-request-chat-template; a
        // null value keeps the served template, as it does in Transformers.
        let request_formatter = match self.tokenizer_config() {
            Some(config) => args
                .kwargs
                .get("chat_template")
                .filter(|template| !template.is_null())
                .map(|template| {
                    let mut config = config.clone();
                    let source = replacement_template_source(&config, template);
                    config["chat_template"] = source;
                    // Transformers renders with
                    // `{**special_tokens_map, **kwargs}`: request/default
                    // kwargs override the checkpoint's token values.
                    for key in ["bos_token", "eos_token", "unk_token"] {
                        if let Some(value) = args.kwargs.get(key) {
                            config[key] = value.clone();
                        }
                    }
                    ChatFormatter::from_tokenizer_config(&config)
                })
                .transpose()?,
            // Native encoders without retained Jinja config keep their own
            // behavior (DeepSeek recipe, legacy conversations, Inkling, ...).
            None => None,
        };
        let formatter = request_formatter.as_ref().unwrap_or(self);
        let continuing = args
            .continuing
            .clone()
            .map_err(|message| TemplateError::Renderer { message })?;
        let (messages, continuation) = match formatter {
            ChatFormatter::Legacy(_) => None,
            // SGLang's K3 encoder splits a trailing assistant turn off only to continue it.
            ChatFormatter::KimiK3 if !continuing => None,
            _ => last_assistant_message(request, continuing)?,
        }
        .unzip();
        let jinja = matches!(
            formatter,
            ChatFormatter::HuggingFace { .. }
                | ChatFormatter::Glm53 { .. }
                | ChatFormatter::MiniMaxM3 { .. }
                | ChatFormatter::Qwen38 { .. }
                | ChatFormatter::Step3p5 { .. }
        );
        let mut template_kwargs = args.kwargs.clone();
        // `chat_template` is apply_chat_template's selector argument, not a
        // variable in the selected template's own context.
        template_kwargs.remove("chat_template");
        let request = TemplateArgsRequest {
            request,
            args: template_kwargs,
            messages,
            tools: jinja.then(|| args.tools.clone()),
        };
        let prompt = formatter.render_prompt(&request)?;
        Ok((prompt, continuation.unwrap_or_default()))
    }
}

/// The tools Python's Jinja path hands the template: the request's (only the
/// named one under a named `tool_choice`, none under `"none"`), as `Tool.model_dump()`.
fn jinja_tools(body: &Value) -> Option<Value> {
    let tools = body["tools"].as_array()?;
    let named = match &body["tool_choice"] {
        Value::String(choice) if choice == "none" => return None,
        choice => choice["function"]["name"].as_str(),
    };
    let tools: Vec<Value> = tools
        .iter()
        .filter(|tool| named.is_none_or(|name| tool["function"]["name"] == name))
        // A tool Python's validation rejects never reaches its template.
        .filter_map(tool_model_dump)
        .collect();
    (!tools.is_empty()).then_some(Value::Array(tools))
}

/// `Tool.model_dump()`, after `_validate_request` normalizes the schema types.
/// `Tool._serialize` drops an unset `defer_loading`, null included.
fn tool_model_dump(tool: &Value) -> Option<Value> {
    let defer = match &tool["defer_loading"] {
        Value::Null => None,
        defer => Some(pydantic_bool(defer).ok()?),
    };
    let kind = tool
        .get("type")
        .cloned()
        .unwrap_or_else(|| "function".into());
    let mut dump = json!({"type": kind, "function": function_dump(tool).ok()?});
    if let Some(defer) = defer {
        dump["defer_loading"] = defer.into();
    }
    Some(dump)
}

/// [`split_continuation`] over the request's messages when the last is an
/// assistant turn, its null content first set to "" as `_process_messages` does.
fn last_assistant_message(
    request: &CreateChatCompletionRequest,
    continuing: bool,
) -> Result<Option<(minijinja::Value, String)>, TemplateError> {
    if !matches!(
        request.messages.last(),
        Some(ChatCompletionRequestMessage::Assistant(_))
    ) {
        return Ok(None);
    }
    let Ok(Value::Array(mut messages)) = serde_json::to_value(&request.messages) else {
        return Ok(None);
    };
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

    fn try_render(
        formatter: &ChatFormatter,
        mut body: Value,
        defaults: &HashMap<String, Value>,
        trusted: bool,
    ) -> Result<(String, String), TemplateError> {
        body["model"] = "m".into();
        let request = serde_json::from_value(body.clone()).unwrap();
        let args = TemplateArgs::new_with_trust(&body, defaults, trusted);
        formatter
            .render_template(&request, &args)
            .map(|(prompt, continuation)| (prompt.into_text(), continuation))
    }

    fn render(
        formatter: &ChatFormatter,
        body: Value,
        defaults: &HashMap<String, Value>,
    ) -> (String, String) {
        try_render(formatter, body, defaults, false).unwrap()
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

    /// A trusted request template replaces the served Jinja template, while
    /// the remaining request and server kwargs stay available to it.
    #[test]
    fn request_template_replaces_the_served_template() {
        let formatter = jinja("served:{% for m in messages %}{{ m.content }}{% endfor %}");
        let defaults = HashMap::from([("from_default".to_owned(), json!("D"))]);
        let body = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {
                "chat_template": "custom:{{ messages[0].content }}:{{ from_default }}:{{ from_request }}:{{ chat_template }}",
                "from_request": "R",
            }
        });
        assert_eq!(
            try_render(&formatter, body, &defaults, true).unwrap().0,
            "custom:Hi:D:R:"
        );
    }

    /// The replacement inherits the served tokenizer's special-token context,
    /// while its selector is not exposed as a Jinja variable.
    #[test]
    fn request_template_keeps_tokenizer_special_tokens() {
        let formatter = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "served",
            "bos_token": "B",
            "eos_token": "E",
            "unk_token": "U",
        }))
        .unwrap();
        let mut body = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {
                "chat_template": "{{ bos_token }}|{{ eos_token }}|{{ unk_token }}|{{ messages[0].content }}|{{ chat_template }}"
            }
        });
        assert_eq!(
            try_render(&formatter, body.clone(), &HashMap::new(), true)
                .unwrap()
                .0,
            "B|E|U|Hi|"
        );
        body["chat_template_kwargs"]["bos_token"] = json!("override");
        assert_eq!(
            try_render(&formatter, body, &HashMap::new(), true)
                .unwrap()
                .0,
            "override|E|U|Hi|"
        );
    }

    /// A selector can name one of the checkpoint's templates; any other
    /// string is literal Jinja, and null preserves the served selection.
    #[test]
    fn request_template_selects_named_template_or_literal_source() {
        let formatter = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": [
                {"name": "default", "template": "D:{{ bos_token }}"},
                {"name": "tool_use", "template": "T:{{ bos_token }}"},
            ],
            "bos_token": "B",
        }))
        .unwrap();
        let body = |selector| {
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": {"chat_template": selector}
            })
        };
        for (selector, expected) in [(json!("tool_use"), "T:B"), (json!("literal"), "literal")] {
            assert_eq!(
                try_render(&formatter, body(selector), &HashMap::new(), true)
                    .unwrap()
                    .0,
                expected
            );
        }
        assert_eq!(
            try_render(&formatter, body(Value::Null), &HashMap::new(), true)
                .unwrap()
                .0,
            "D:B"
        );
    }

    /// Native formatters without retained Jinja config keep their native
    /// behavior rather than switching to generic replacement rendering.
    #[test]
    fn native_formatter_without_config_does_not_use_replacement() {
        let mut formatter = jinja("served:{{ messages[0].content }}");
        let ChatFormatter::HuggingFace {
            tokenizer_config, ..
        } = &mut formatter
        else {
            unreachable!()
        };
        *tokenizer_config = None;
        let body = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"chat_template": "custom"}
        });
        assert_eq!(
            try_render(&formatter, body, &HashMap::new(), true)
                .unwrap()
                .0,
            "served:Hi"
        );
    }

    /// A malformed trusted replacement is a render error, not a fallback to
    /// the checkpoint's template.
    #[test]
    fn invalid_request_template_is_an_error() {
        let formatter = jinja("served");
        let body = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"chat_template": "{%"}
        });
        assert!(try_render(&formatter, body, &HashMap::new(), true).is_err());
    }

    /// An untrusted request template is rejected before rendering, except
    /// when it exactly repeats the server's default value.
    #[test]
    fn request_template_requires_trust_unless_it_repeats_the_default() {
        let formatter = jinja("served");
        let template = "custom:{{ messages[0].content }}";
        let body = |selector| {
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": {"chat_template": selector}
            })
        };
        for selector in [json!(template), json!(""), json!(Value::Null)] {
            let error = try_render(&formatter, body(selector), &HashMap::new(), false).unwrap_err();
            assert!(error.to_string().contains("--trust-request-chat-template"));
        }

        for (selector, expected) in [
            (json!(template), "custom:Hi"),
            (json!(""), ""),
            (json!(Value::Null), "served"),
        ] {
            let defaults = HashMap::from([("chat_template".to_owned(), selector.clone())]);
            assert_eq!(
                try_render(&formatter, body(selector), &defaults, false)
                    .unwrap()
                    .0,
                expected
            );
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
            args.kwargs,
            HashMap::from([
                ("reasoning_effort".to_owned(), json!("none")),
                ("thinking".to_owned(), json!(true)),
                ("enable_thinking".to_owned(), json!(false)),
                ("other".to_owned(), json!(1)),
            ])
        );
    }
}
