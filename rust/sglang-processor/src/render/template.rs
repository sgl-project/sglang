//! The kwargs SGLang's `_process_messages` hands a template without an SGLang
//! request path (Jinja, Dynamo's encoders, legacy conversations), and its
//! `_handle_last_assistant_message`.

use std::collections::HashMap;

use dynamo_protocols::types::{ChatCompletionRequestMessage, CreateChatCompletionRequest};
use dynamo_renderer::RenderedPrompt;
use serde_json::Value;

use super::models::{continues_final_message, split_continuation, tool_model_dump};
use super::{ChatFormatter, TemplateArgsRequest, TemplateError, requested_thinking};
use crate::reasoning::normalized_request_effort;

/// What SGLang's chat layer reads off a raw chat body (not re-validated) for its template.
#[derive(Debug, Clone)]
pub struct TemplateArgs {
    kwargs: HashMap<String, Value>,
    effort_error: Option<String>,
    continuing: Result<bool, String>,
    tools: Result<Option<Value>, String>,
}

impl TemplateArgs {
    /// The server `defaults`, under the request effort's thinking toggle, under its own
    /// `chat_template_kwargs`; a default effort wins (`_convert_to_internal_request`).
    pub fn new(body: &Value, defaults: &HashMap<String, Value>) -> Self {
        let mut kwargs = defaults.clone();
        if let Some(thinking) = requested_thinking(body) {
            kwargs.insert("thinking".into(), thinking.into());
            kwargs.insert("enable_thinking".into(), thinking.into());
        }
        let mut own = body["chat_template_kwargs"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let (request_effort, effort_error) = match normalized_request_effort(body) {
            Ok(effort) => (effort, None),
            Err(message) => (None, Some(message)),
        };
        // `pop("reasoning_effort", None)`: a null keeps the request's effort.
        let effort = own
            .remove("reasoning_effort")
            .filter(|effort| !effort.is_null())
            .or(request_effort);
        kwargs.extend(own);
        if let Some(effort) = effort {
            kwargs.entry("reasoning_effort".into()).or_insert(effort);
        }
        Self {
            kwargs,
            effort_error,
            continuing: continues_final_message(body),
            tools: jinja_tools(body),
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
        if let Some(message) = &args.effort_error {
            return Err(TemplateError::Renderer {
                message: message.clone(),
            });
        }
        let continuing = args
            .continuing
            .clone()
            .map_err(|message| TemplateError::Renderer { message })?;
        if let ChatFormatter::Legacy(legacy) = self {
            return legacy
                .render_with_continuation(request, continuing, args.kwargs.get("enable_thinking"))
                .map(|prompt| (RenderedPrompt::text(prompt), String::new()));
        }
        let (messages, continuation) = match self {
            // SGLang's K3 encoder splits a trailing assistant turn off only to continue it.
            ChatFormatter::KimiK3 if !continuing => None,
            _ => last_assistant_message(request, continuing)?,
        }
        .unzip();
        let jinja = matches!(
            self,
            ChatFormatter::HuggingFace { .. }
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
            args: args.kwargs.clone(),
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
            args.kwargs,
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
}
