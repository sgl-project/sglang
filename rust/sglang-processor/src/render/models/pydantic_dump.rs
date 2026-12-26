//! The pydantic dumps of SGLang's `ChatCompletionRequest` that the model
//! renderers build their templates and encoders from.

use serde_json::{Map, Value, json};

use super::schema_types::normalize_json_schema_types;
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

/// `_handle_last_assistant_message`: the `continue_final_message` prefix, taken
/// off a final assistant turn with text content; without the flag that turn
/// renders as a user turn.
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
    *last = json!({"role": "user", "content": content});
    String::new()
}

/// The pydantic dump SGLang renders: roles lowercased, unknown and null fields
/// dropped, `user` reduced to role and content, null content blanked.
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

/// `_process_messages`: the request tools as `Tool.model_dump()` gives them after
/// schema-type normalization; only the named tool for a named `tool_choice`, and
/// none for `"none"`.
pub fn template_tools(request: &Value) -> Result<Option<Vec<Value>>, String> {
    let choice = &request["tool_choice"];
    let Some(tools) = request["tools"]
        .as_array()
        .filter(|tools| !tools.is_empty())
    else {
        return Ok(None);
    };
    if choice == "none" {
        return Ok(None);
    }
    let mut tools = normalize_tools(tools)?
        .into_iter()
        .zip(tools)
        .map(|(mut dump, tool)| {
            // `Tool._serialize` drops an unset `defer_loading`, null included.
            if let Some(defer) = tool.get("defer_loading").filter(|v| !v.is_null()) {
                dump["defer_loading"] = pydantic_bool(defer)?.into();
            }
            // `Tool.type` is any string, dumped as sent.
            if let Some(kind) = tool.get("type").filter(|kind| kind.is_string()) {
                dump["type"] = kind.clone();
            }
            Ok(dump)
        })
        .collect::<Result<Vec<_>, String>>()?;
    if choice.is_object() {
        tools.retain(|tool| tool["function"]["name"] == choice["function"]["name"]);
    }
    Ok((!tools.is_empty()).then_some(tools))
}

/// `normalize_assistant_tool_call_arguments(strict=True)`: string arguments must
/// parse to a JSON object. Nesting beyond serde_json's recursion limit, which
/// orjson parses, is left to the engine.
pub(super) fn parse_tool_arguments(message: &mut Value) -> Result<(), RenderError> {
    if message["role"] != "assistant" {
        return Ok(());
    }
    let calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
    for arguments in calls
        .into_iter()
        .flatten()
        .filter_map(|call| call.get_mut("function")?.get_mut("arguments"))
    {
        if let Some(text) = arguments.as_str() {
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

/// pydantic's lax `bool`: booleans, 0 and 1, and the yes/no words in any case.
pub(crate) fn pydantic_bool(value: &Value) -> Result<bool, String> {
    let parsed = match value {
        Value::Bool(value) => Some(*value),
        Value::Number(number) => match number.as_f64() {
            Some(0.0) => Some(false),
            Some(1.0) => Some(true),
            _ => None,
        },
        Value::String(text) => match text.to_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            _ => None,
        },
        _ => None,
    };
    parsed.ok_or_else(|| format!("expected a boolean, got {value}"))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{continues_final_message, template_tools};

    fn request(tools: Value) -> Value {
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": tools,
        })
    }

    fn tools(request: &Value) -> Vec<Value> {
        template_tools(request).unwrap().unwrap()
    }

    /// These fields are the differences the router used to introduce by
    /// passing tools through Dynamo's schema fixer.
    #[test]
    fn template_tools_matches_pydantic_dump() {
        assert_eq!(
            tools(&request(json!([{
                "type": "function",
                "function": {"name": "empty", "parameters": {}}
            }]))),
            vec![json!({
                "type": "function",
                "function": {"name": "empty", "parameters": {}, "description": null}
            })]
        );
        assert_eq!(
            tools(&request(json!([{
                "type": "function",
                "function": {"name": "null_description", "description": null}
            }]))),
            vec![json!({
                "type": "function",
                "function": {
                    "name": "null_description",
                    "description": null,
                    "parameters": null
                }
            })]
        );
        assert_eq!(
            tools(&request(json!([{
                "type": "function",
                "function": {
                    "name": "schema_alias",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "varchar"}}
                    }
                }
            }]))),
            vec![json!({
                "type": "function",
                "function": {
                    "name": "schema_alias",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}}
                    },
                    "description": null
                }
            })]
        );
    }

    #[test]
    fn template_tools_follows_tool_choice() {
        let mut request = request(json!([
            {"type": "function", "function": {"name": "get_time"}},
            {"type": "function", "function": {"name": "get_date"}}
        ]));
        assert_eq!(tools(&request).len(), 2);

        request["tool_choice"] = json!("none");
        assert_eq!(template_tools(&request).unwrap(), None);

        request["tool_choice"] = json!({"type": "function", "function": {"name": "get_time"}});
        assert_eq!(tools(&request)[0]["function"]["name"], "get_time");

        request["tool_choice"] = json!({"type": "function", "function": {"name": "missing"}});
        assert_eq!(template_tools(&request).unwrap(), None);
    }

    #[test]
    fn template_tools_rejects_a_function_without_a_name() {
        let request = request(json!([{
            "type": "function",
            "function": {"parameters": {}}
        }]));
        assert_eq!(
            template_tools(&request).unwrap_err(),
            "tool function requires name"
        );
    }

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
}
