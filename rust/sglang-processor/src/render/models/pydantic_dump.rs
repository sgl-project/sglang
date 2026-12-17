//! The pydantic dumps of SGLang's `ChatCompletionRequest` that the model
//! renderers build their templates and encoders from.

use serde_json::{Map, Value, json};

use super::schema_types::normalize_json_schema_types;
use crate::chat_protocol::pydantic_bool;
use crate::render::RenderError;

/// The request's `continue_final_message`, coerced as pydantic's `bool`; or
/// the DeepSeek API spelling of the same continuation, a final assistant
/// message carrying `prefix: true`, which SGLang's
/// `map_deepseek_prefix_completion` validator maps onto the flag.
pub fn continues_final_message(request: &Value) -> Result<bool, String> {
    if request
        .get("continue_final_message")
        .map_or(Ok(false), pydantic_bool)?
    {
        return Ok(true);
    }
    Ok(request["messages"]
        .as_array()
        .and_then(|messages| messages.last())
        .is_some_and(|last| {
            last["prefix"] == Value::Bool(true)
                && last["role"]
                    .as_str()
                    // Raw input: pydantic lowercases the role only later.
                    .is_some_and(|role| role.eq_ignore_ascii_case("assistant"))
        }))
}

/// `_handle_last_assistant_message`: strip a continued assistant prefix, or
/// rewrite a final assistant turn to `user` when `reasoning_content` is null.
pub(crate) fn split_continuation(messages: &mut Vec<Value>, continuing: bool) -> String {
    let Some(last) = messages.last_mut().filter(|m| m["role"] == "assistant") else {
        return String::new();
    };
    let Some(content) = last["content"].as_str().map(str::to_owned) else {
        return String::new();
    };
    if continuing {
        messages.pop();
        return content;
    }
    if last["reasoning_content"].is_null() {
        *last = json!({"role": "user", "content": content});
    }
    String::new()
}

/// Lowercase roles, promote assistant `reasoning` (`_reasoning_alias`), drop
/// unknown/null fields, and blank null content.
pub(super) fn engine_message(message: Value) -> Value {
    let mut message = match message {
        Value::Object(message) => message,
        _ => Map::new(),
    };
    let role = message
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_lowercase();
    if role == "assistant"
        && message.get("reasoning_content").is_none_or(Value::is_null)
        && let Some(reasoning) = message
            .get_mut("reasoning")
            .filter(|v| v.is_string())
            .map(Value::take)
    {
        message.insert("reasoning_content".into(), reasoning);
    }
    let kept: &[&str] = if role == "user" {
        &["content"]
    } else {
        &[
            "content",
            "tool_call_id",
            "name",
            "reasoning_content",
            "tool_calls",
            "tools",
        ]
    };
    message.retain(|key, value| kept.contains(&key.as_str()) && !value.is_null());
    message.insert("role".into(), role.into());
    message.entry("content").or_insert_with(|| "".into());
    if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
        calls
            .iter_mut()
            .for_each(|call| *call = tool_call_dump(call));
    }
    message.into()
}

/// `ToolCall.model_dump()`: its declared fields only, unset ones null.
fn tool_call_dump(call: &Value) -> Value {
    let function = &call["function"];
    json!({
        "id": call["id"],
        "index": call["index"],
        "type": "function",
        "function": {"name": function["name"], "arguments": function["arguments"]},
    })
}

/// Each assistant tool call's `function.arguments`, absent ones as `null`.
pub(super) fn tool_arguments(message: &mut Value) -> impl Iterator<Item = &mut Value> {
    let is_assistant = message["role"] == "assistant";
    message
        .get_mut("tool_calls")
        .filter(|_| is_assistant)
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .filter_map(|call| call.get_mut("function")?.as_object_mut())
        .map(|function| function.entry("arguments").or_insert(Value::Null))
}

/// `Tool.model_dump()`'s `function` for each request tool, typed `"function"`;
/// the encoder serializes it verbatim.
pub(super) fn normalize_tools(tools: &[Value]) -> Result<Vec<Value>, String> {
    tools
        .iter()
        .map(|tool| Ok(json!({"type": "function", "function": function_dump(tool)?})))
        .collect()
}

/// `protocol.py::validate_assistant_tool_call_names`: every assistant tool call
/// must carry a non-empty string `function.name`.
pub(super) fn validate_tool_call_names(message: &Value) -> Result<(), RenderError> {
    if message["role"] != "assistant" {
        return Ok(());
    }
    let calls = message.get("tool_calls").and_then(Value::as_array);
    for (index, call) in calls.into_iter().flatten().enumerate() {
        let Some(function) = call.get("function").and_then(Value::as_object) else {
            continue;
        };
        if function
            .get("name")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
        {
            return Err(format!("tool_calls[{index}]: 'function.name' is required").into());
        }
    }
    Ok(())
}

/// `validate_assistant_tool_call_names` + `normalize_assistant_tool_call_arguments(strict=True)`;
/// deeply nested arguments beyond serde_json's recursion limit decline to the engine.
pub(super) fn parse_tool_arguments(message: &mut Value) -> Result<(), RenderError> {
    validate_tool_call_names(message)?;
    if message["role"] != "assistant" {
        return Ok(());
    }
    let calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
    for call in calls.into_iter().flatten() {
        let Some(function) = call.get_mut("function").and_then(Value::as_object_mut) else {
            continue;
        };
        if let Some(arguments) = function.get_mut("arguments")
            && let Some(text) = arguments.as_str()
        {
            let parsed = serde_json::from_str::<Value>(text).map_err(|error| {
                if error.to_string().starts_with("recursion limit exceeded") {
                    RenderError::Declined("deeply nested tool arguments".into())
                } else {
                    "Assistant tool call function.arguments must be valid JSON.".into()
                }
            })?;
            if !parsed.is_object() {
                return Err("Assistant tool call function.arguments must be a JSON object.".into());
            }
            *arguments = parsed;
        }
    }
    Ok(())
}

/// `protocol.py::Function.model_dump()`, after `Tool._propagate_defer_loading`
/// and `_validate_request`'s schema-type normalization. `Function._serialize`
/// keeps the keys in the order the client sent them, then the rest as declared,
/// and leaves out an unset `strict` or `defer_loading`.
pub(crate) fn function_dump(tool: &Value) -> Result<Map<String, Value>, String> {
    let f = &tool["function"];
    let name = f["name"].as_str().ok_or("tool function requires name")?;
    let flag = |value: Option<&Value>| {
        value
            .filter(|value| !value.is_null())
            .map(pydantic_bool)
            .transpose()
    };
    let defer = match flag(f.get("defer_loading"))? {
        Some(defer) => Some(defer),
        None => flag(tool.get("defer_loading"))?,
    };
    let mut parameters = f["parameters"].clone();
    normalize_json_schema_types(&mut parameters);
    let declared = [
        ("description", Some(f["description"].clone())),
        ("name", Some(name.into())),
        ("parameters", Some(parameters)),
        ("strict", flag(f.get("strict"))?.map(Value::from)),
        ("defer_loading", defer.map(Value::from)),
    ];
    let sent = f
        .as_object()
        .into_iter()
        .flat_map(|function| function.keys().map(String::as_str));
    let mut function = Map::new();
    for key in sent.chain(declared.iter().map(|(key, _)| *key)) {
        if let Some((_, Some(value))) = declared.iter().find(|(name, _)| *name == key) {
            function.entry(key).or_insert_with(|| value.clone());
        }
    }
    Ok(function)
}
#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use super::*;
    use crate::render::{ChatFormatter, RenderError, TemplateError};

    /// `map_deepseek_prefix_completion`: a final assistant message carrying
    /// `prefix: true` continues, whatever the role's casing, and wins over an
    /// explicit `continue_final_message: false`; elsewhere it is ignored.
    #[test]
    fn prefix_spells_continue_final_message() {
        let prefixed = |role: &str| {
            json!([
                {"role": "user", "content": "Hi"},
                {"role": role, "content": "Hel", "prefix": true},
            ])
        };
        for role in ["assistant", "Assistant"] {
            let body = json!({"messages": prefixed(role)});
            assert_eq!(continues_final_message(&body), Ok(true), "{role}");
        }
        let body = json!({"messages": prefixed("assistant"), "continue_final_message": false});
        assert_eq!(continues_final_message(&body), Ok(true));

        for messages in [
            // `prefix` false or absent leaves the default.
            json!([{"role": "assistant", "content": "Hel", "prefix": false}]),
            json!([{"role": "assistant", "content": "Hel"}]),
            // Only the final message counts, and only an assistant one.
            json!([
                {"role": "assistant", "content": "Hel", "prefix": true},
                {"role": "user", "content": "Hi"},
            ]),
            json!([{"role": "user", "content": "Hi", "prefix": true}]),
        ] {
            let body = json!({"messages": messages});
            assert_eq!(continues_final_message(&body), Ok(false), "{messages}");
        }
    }

    #[test]
    fn split_continuation_keeps_assistant_with_reasoning_content() {
        for reasoning in [json!("thought"), json!("")] {
            let mut messages = vec![
                json!({"role": "user", "content": "Hi"}),
                json!({"role": "assistant", "content": "Partial", "reasoning_content": reasoning}),
            ];
            let original = messages.clone();
            assert_eq!(split_continuation(&mut messages, false), "");
            assert_eq!(messages, original);
        }

        for reasoning in [None, Some(json!(null))] {
            let mut assistant = json!({"role": "assistant", "content": "Partial"});
            if let Some(value) = reasoning {
                assistant["reasoning_content"] = value;
            }
            let mut messages = vec![json!({"role": "user", "content": "Hi"}), assistant];
            assert_eq!(split_continuation(&mut messages, false), "");
            assert_eq!(messages[1], json!({"role": "user", "content": "Partial"}));
        }

        let mut messages = vec![
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "Partial", "reasoning_content": "thought"}),
        ];
        assert_eq!(split_continuation(&mut messages, true), "Partial");
        assert_eq!(messages.len(), 1);
    }

    #[test]
    fn engine_message_promotes_assistant_reasoning_alias() {
        for role in ["assistant", "ASSISTANT"] {
            let dumped = engine_message(json!({
                "role": role,
                "content": "Ans",
                "reasoning": "Thought",
            }));
            assert_eq!(dumped["role"], "assistant");
            assert_eq!(dumped["reasoning_content"], "Thought");
            assert!(dumped.get("reasoning").is_none());

            let dumped_null = engine_message(json!({
                "role": role,
                "content": "Ans",
                "reasoning": "Thought",
                "reasoning_content": null,
            }));
            assert_eq!(dumped_null["reasoning_content"], "Thought");
        }

        let explicit_wins = engine_message(json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": "Fallback",
            "reasoning_content": "Explicit",
        }));
        assert_eq!(explicit_wins["reasoning_content"], "Explicit");
        assert!(explicit_wins.get("reasoning").is_none());

        let empty_explicit_wins = engine_message(json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": "Fallback",
            "reasoning_content": "",
        }));
        assert_eq!(empty_explicit_wins["reasoning_content"], "");
        assert!(empty_explicit_wins.get("reasoning").is_none());

        let empty_alias_promoted = engine_message(json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": "",
        }));
        assert_eq!(empty_alias_promoted["reasoning_content"], "");
        assert!(empty_alias_promoted.get("reasoning").is_none());

        let non_string_ignored = engine_message(json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": 42,
        }));
        assert!(non_string_ignored.get("reasoning_content").is_none());

        let user_ignored = engine_message(json!({
            "role": "user",
            "content": "Hi",
            "reasoning": "Thought",
        }));
        assert_eq!(user_ignored, json!({"role": "user", "content": "Hi"}));
    }

    #[test]
    fn parse_tool_arguments_requires_function_name() {
        for name in [json!(null), json!(""), json!(123)] {
            let mut message = engine_message(json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "a", "type": "function", "function": {"name": name, "arguments": "{}"}}],
            }));
            assert!(matches!(
                parse_tool_arguments(&mut message),
                Err(RenderError::Failed(msg)) if msg == "tool_calls[0]: 'function.name' is required"
            ));
        }

        // Index formatting on subsequent tool calls.
        let mut second_bad = engine_message(json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "ok", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "", "arguments": "{}"}},
            ],
        }));
        assert!(matches!(
            parse_tool_arguments(&mut second_bad),
            Err(RenderError::Failed(msg)) if msg == "tool_calls[1]: 'function.name' is required"
        ));

        // Non-assistant roles bypass both name validation and argument JSON parsing.
        let mut tool_role = engine_message(json!({
            "role": "tool",
            "content": "ok",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "", "arguments": "not-json"}},
            ],
        }));
        validate_tool_call_names(&tool_role).unwrap();
        parse_tool_arguments(&mut tool_role).unwrap();
    }

    #[test]
    fn parse_tool_arguments_declines_deeply_nested_json() {
        let nested = format!("{{\"a\": {}{}}}", "[".repeat(200), "]".repeat(200));
        let mut message = engine_message(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": nested}},
            ],
        }));
        assert!(matches!(
            parse_tool_arguments(&mut message),
            Err(RenderError::Declined(ref msg)) if msg == "deeply nested tool arguments"
        ));

        let template = "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>";
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap();
        let body = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f", "arguments": nested}},
                ]},
                {"role": "tool", "tool_call_id": "a", "content": "r"},
            ]
        });
        assert!(matches!(
            formatter.render_request(body, &HashMap::new()),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "deeply nested tool arguments"
        ));
    }
}
