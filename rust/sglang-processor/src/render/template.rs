//! The kwargs SGLang's `_process_messages` hands a template without an SGLang
//! request path (Jinja, Dynamo's encoders, legacy conversations), along with
//! `_handle_last_assistant_message`, `process_content_for_template_format`, and
//! `normalize_tool_content`.

use std::collections::HashMap;

use dynamo_protocols::types::{ChatCompletionRequestMessage, CreateChatCompletionRequest};
use dynamo_renderer::RenderedPrompt;
use serde_json::{Value, json};

use super::models::{
    continues_final_message, function_dump, parse_tool_arguments, pydantic_bool, split_continuation,
};
use super::{
    ChatFormatter, RenderError, TemplateArgsRequest, TemplateError, requested_effort,
    requested_thinking,
};

#[derive(Debug, Clone)]
struct MessageOverride {
    index: usize,
    role: Option<String>,
    tools: Option<Value>,
    requires_preserved_context: bool,
}

/// What SGLang's chat layer reads off a raw chat body (not re-validated) for its template.
#[derive(Debug, Clone)]
pub struct TemplateArgs {
    kwargs: HashMap<String, Value>,
    continuing: Result<bool, String>,
    tools: Option<Value>,
    message_overrides: Vec<MessageOverride>,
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
        // `pop("reasoning_effort", None)`: a null keeps the request's effort.
        let effort = own
            .remove("reasoning_effort")
            .filter(|effort| !effort.is_null())
            .or_else(|| requested_effort(body).cloned());
        kwargs.extend(own);
        if let Some(effort) = effort {
            kwargs.entry("reasoning_effort".into()).or_insert(effort);
        }
        let message_overrides = body["messages"]
            .as_array()
            .map(|messages| {
                messages
                    .iter()
                    .enumerate()
                    .filter_map(|(index, msg)| {
                        let role = msg.get("role").and_then(Value::as_str)?;
                        let is_root = role.eq_ignore_ascii_case("root");
                        let is_dev = role.eq_ignore_ascii_case("developer");
                        let is_sys = role.eq_ignore_ascii_case("system");
                        let tools = (is_root || is_dev || is_sys)
                            .then(|| {
                                msg.get("tools").and_then(Value::as_array).map(|items| {
                                    Value::Array(items.iter().filter_map(tool_model_dump).collect())
                                })
                            })
                            .flatten();
                        let requires_preserved_context = is_root || (is_dev && tools.is_some());
                        (is_root || tools.is_some()).then(|| MessageOverride {
                            index,
                            role: is_root.then(|| role.to_ascii_lowercase()),
                            tools,
                            requires_preserved_context,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Self {
            kwargs,
            continuing: continues_final_message(body),
            tools: jinja_tools(body),
            message_overrides,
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
        self.render_template_with_generation_prompt(request, args, None)
    }

    pub fn render_template_with_generation_prompt(
        &self,
        request: &CreateChatCompletionRequest,
        args: &TemplateArgs,
        add_generation_prompt: Option<bool>,
    ) -> Result<(RenderedPrompt, String), TemplateError> {
        if add_generation_prompt.is_some() && !self.supports_add_generation_prompt() {
            return Err(TemplateError::Renderer {
                message: "add_generation_prompt is supported only with a Jinja chat template."
                    .into(),
            });
        }
        let continuing = args
            .continuing
            .clone()
            .map_err(|message| TemplateError::Renderer { message })?;
        if continuing && add_generation_prompt == Some(false) {
            return Err(TemplateError::Renderer {
                message:
                    "continue_final_message needs add_generation_prompt to open the assistant turn."
                        .into(),
            });
        }
        let (mut messages, continuation) = match self {
            ChatFormatter::Legacy(_) => None,
            // SGLang's K3 encoder splits a trailing assistant turn off only to continue it.
            ChatFormatter::KimiK3 if !continuing => None,
            _ if add_generation_prompt.is_some() && !continuing => None,
            _ => last_assistant_message(request, continuing)?,
        }
        .unzip();
        let jinja = matches!(
            self,
            ChatFormatter::HuggingFace { .. }
                | ChatFormatter::Glm53(_)
                | ChatFormatter::MiniMaxM3 { .. }
                | ChatFormatter::Qwen38 { .. }
                | ChatFormatter::Step3p5 { .. }
        );
        let mut kwargs = args.kwargs.clone();
        if let Some(context_key) = self.message_context() {
            kwargs.remove(context_key);
        }
        if jinja && !args.message_overrides.is_empty() {
            if let Some(context_key) = self.message_context() {
                let mut list = match messages.take() {
                    Some(list) => list,
                    None => serde_json::to_value(&request.messages)
                        .ok()
                        .and_then(|v| v.as_array().cloned())
                        .unwrap_or_default(),
                };
                let mut dynamo_list = list.clone();
                for msg in &mut dynamo_list {
                    if let Some(map) = msg.as_object_mut() {
                        map.remove("tools");
                    }
                }
                for ov in &args.message_overrides {
                    if let Some(Value::Object(map)) = list.get_mut(ov.index) {
                        if let Some(role) = &ov.role {
                            map.insert("role".into(), Value::String(role.clone()));
                        }
                        if let Some(tools) = &ov.tools {
                            map.insert("tools".into(), tools.clone());
                        }
                    }
                }
                let content_parts = self.content_parts();
                for msg in &mut list {
                    normalize_preserved_message(msg, content_parts)?;
                }
                kwargs.insert(context_key.to_owned(), Value::Array(list));
                messages = Some(dynamo_list);
            } else if args
                .message_overrides
                .iter()
                .any(|ov| ov.requires_preserved_context)
            {
                return Err(TemplateError::NeedsRenderFallback {
                    message: "message-level overrides require a preserved-message Jinja context"
                        .into(),
                });
            }
        }
        let request = TemplateArgsRequest {
            request,
            args: kwargs,
            messages: messages.map(|m| minijinja::Value::from_serialize(&m)),
            tools: jinja.then(|| args.tools.clone()),
            add_generation_prompt,
        };
        let prompt = self.render_prompt_inner(&request)?;
        Ok((prompt, continuation.unwrap_or_default()))
    }
}

fn normalize_preserved_message(
    msg: &mut Value,
    content_parts: Option<bool>,
) -> Result<(), TemplateError> {
    if let Some(map) = msg.as_object_mut()
        && map.get("content").is_none_or(Value::is_null)
    {
        map.insert("content".into(), Value::String(String::new()));
    }
    parse_tool_arguments(msg).map_err(|error| match error {
        RenderError::Declined(message) => TemplateError::NeedsRenderFallback { message },
        RenderError::Failed(message) => TemplateError::Renderer { message },
    })?;
    let Some(parts) = msg.get("content").and_then(Value::as_array) else {
        return Ok(());
    };
    let Some(takes_parts) = content_parts else {
        return Err(TemplateError::NeedsRenderFallback {
            message: "cannot determine the template's content format".into(),
        });
    };
    let all_text = parts.iter().all(|part| {
        matches!(part["type"].as_str(), Some("text" | "input_text")) && part["text"].is_string()
    });
    if !takes_parts {
        if !all_text {
            return Err(TemplateError::NeedsRenderFallback {
                message: "non-text multipart content is not supported with message overrides"
                    .into(),
            });
        }
        let joined = parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join(" ");
        msg["content"] = Value::String(joined);
    } else if msg["role"] == "tool" && all_text {
        let joined = parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join(" ");
        msg["content"] = Value::String(joined);
    }
    Ok(())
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
) -> Result<Option<(Vec<Value>, String)>, TemplateError> {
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
    Ok(Some((messages, prefix)))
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
