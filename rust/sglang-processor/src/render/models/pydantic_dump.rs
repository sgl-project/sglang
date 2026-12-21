//! The pydantic dumps of SGLang's `ChatCompletionRequest` that the model
//! renderers build their templates and encoders from.

use serde_json::{Map, Value, json};

use super::schema_types::{needs_type_normalization, normalize_json_schema_types};
use crate::chat_protocol::{pydantic_bool, pydantic_int};
use crate::render::RenderError;
use crate::render::template::ChatInput;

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

fn allows_tool_declarations(message: &Value) -> bool {
    message["role"].as_str().is_some_and(|role| {
        matches!(
            role.to_lowercase().as_str(),
            "root" | "system" | "developer"
        )
    })
}

fn check_tool_choice<'a>(
    choice: &Value,
    tools: impl Iterator<Item = &'a Value>,
    has_message_tools: bool,
) -> Result<(), String> {
    let names: Vec<_> = tools
        .map(|tool| tool["function"]["name"].as_str())
        .collect();
    match choice {
        Value::String(choice) if choice == "required" && names.is_empty() => {
            return Err("Tools cannot be empty if tool choice is set to required.".into());
        }
        Value::Null => {}
        Value::String(choice) if matches!(choice.as_str(), "auto" | "required" | "none") => {}
        Value::Object(choice)
            if choice.get("type").is_none_or(|kind| kind == "function")
                && choice.get("function").is_some_and(Value::is_object) =>
        {
            if names.is_empty() {
                return Err(
                    "Tools cannot be empty if tool choice is set to a specific tool.".into(),
                );
            }
            let wanted = choice["function"].get("name").and_then(Value::as_str);
            if wanted.is_none() || !names.contains(&wanted) {
                return Err(format!(
                    "Tool '{}' not found in tools list.",
                    wanted.unwrap_or_default()
                ));
            }
        }
        _ => return Err("invalid tool_choice".into()),
    }
    if has_message_tools {
        let mut seen = std::collections::HashSet::new();
        if !names.into_iter().all(|name| seen.insert(name)) {
            return Err("Tool names must be unique across request and message tools.".into());
        }
    }
    Ok(())
}

/// Validate `Tool` declarations and effective parameter schemas without
/// allocating normalized tool dumps when callers only need validation.
pub(in crate::render) fn validate_tools_only(
    request: &Value,
    messages: &[Value],
    allow_unverified_schema_regex: bool,
) -> Result<(), RenderError> {
    let declarations = checked_declarations(request, messages).map_err(RenderError::Failed)?;
    let mut declined = None;
    for (index, (tool, _fields)) in declarations.into_iter().enumerate() {
        let parameters = &tool["function"]["parameters"];
        if !parameters.is_null() {
            let needs_norm = needs_type_normalization(parameters);
            let has_ids = has_schema_identifiers(parameters);
            if needs_norm || has_ids {
                let mut schema = parameters.clone();
                if needs_norm {
                    normalize_json_schema_types(&mut schema);
                }
                if has_ids {
                    strip_schema_identifiers(&mut schema);
                }
                validate_stripped_schema(index, &schema, &mut declined)?;
            } else {
                validate_stripped_schema(index, parameters, &mut declined)?;
            }
        }
    }
    decline_unverified_schema_regex(allow_unverified_schema_regex, declined)
}

/// Validate `Tool` declarations and effective parameter schemas as
/// `OpenAIServingChat._validate_request` does, returning normalized dumps.
pub(in crate::render) fn validated_tools(
    request: &Value,
    messages: &[Value],
    allow_unverified_schema_regex: bool,
) -> Result<Vec<Value>, RenderError> {
    let declarations = checked_declarations(request, messages).map_err(RenderError::Failed)?;
    let mut prepared = Vec::with_capacity(declarations.len());
    let mut declined = None;
    for (index, (tool, fields)) in declarations.into_iter().enumerate() {
        let tool_defer_loading = fields.tool_defer_loading;
        let function = dump_function(tool, fields, ChatInput::Chat);
        validate_schema_structure(index, &function["parameters"], &mut declined)?;
        prepared.push((tool, function, tool_defer_loading));
    }
    decline_unverified_schema_regex(allow_unverified_schema_regex, declined)?;
    Ok(prepared
        .into_iter()
        .map(|(tool, function, defer_loading)| build_tool_dump(tool, function, defer_loading))
        .collect())
}

fn decline_unverified_schema_regex(
    allow_unverified_schema_regex: bool,
    declined: Option<String>,
) -> Result<(), RenderError> {
    if !allow_unverified_schema_regex && let Some(reason) = declined {
        return Err(RenderError::Declined(reason));
    }
    Ok(())
}

struct FunctionFields<'a> {
    name: &'a str,
    strict: Option<bool>,
    defer_loading: Option<bool>,
    tool_defer_loading: Option<bool>,
}

fn checked_declarations<'a>(
    request: &'a Value,
    messages: &'a [Value],
) -> Result<Vec<(&'a Value, FunctionFields<'a>)>, String> {
    let top = match &request["tools"] {
        Value::Null => &[][..],
        Value::Array(tools) => tools.as_slice(),
        _ => return Err("tools must be an array".into()),
    };
    let mut effective = Vec::with_capacity(top.len());
    for tool in top {
        effective.push((tool, validate_declaration(tool)?));
    }
    for message in messages.iter().filter(|message| message["role"] != "user") {
        let tools = match message.get("tools") {
            None | Some(Value::Null) => continue,
            Some(Value::Array(tools)) => tools,
            Some(_) => return Err("message tools must be an array".into()),
        };
        let used = allows_tool_declarations(message);
        for tool in tools {
            let fields = validate_declaration(tool)?;
            if used {
                effective.push((tool, fields));
            }
        }
    }
    check_tool_choice(
        &request["tool_choice"],
        effective.iter().map(|(tool, _)| *tool),
        effective.len() > top.len(),
    )?;
    Ok(effective)
}

fn validate_declaration(tool: &Value) -> Result<FunctionFields<'_>, String> {
    if tool.get("type").is_some_and(|kind| !kind.is_string())
        || (!tool["function"]["description"].is_null()
            && !tool["function"]["description"].is_string())
    {
        return Err("invalid tool definition".into());
    }
    function_fields(tool)
}

fn validate_schema_structure(
    index: usize,
    parameters: &Value,
    declined: &mut Option<String>,
) -> Result<(), RenderError> {
    if parameters.is_null() {
        return Ok(());
    }
    if has_schema_identifiers(parameters) {
        let mut schema = parameters.clone();
        strip_schema_identifiers(&mut schema);
        validate_stripped_schema(index, &schema, declined)
    } else {
        validate_stripped_schema(index, parameters, declined)
    }
}

fn validate_stripped_schema(
    index: usize,
    schema: &Value,
    declined: &mut Option<String>,
) -> Result<(), RenderError> {
    tool_schema_validator().validate(schema).map_err(|error| {
        RenderError::Failed(format!(
            "Tool {index} function has invalid 'parameters' schema: {error}"
        ))
    })?;
    match super::schema_regex::check_schema_regexes(index, schema) {
        Ok(()) => Ok(()),
        Err(RenderError::Declined(reason)) => {
            declined.get_or_insert(reason);
            Ok(())
        }
        Err(error) => Err(error),
    }
}

/// Validate the bundled meta-schema, never compile or resolve client schemas.
fn tool_schema_validator() -> &'static jsonschema::Validator {
    static VALIDATOR: std::sync::LazyLock<jsonschema::Validator> = std::sync::LazyLock::new(|| {
        jsonschema::draft202012::options()
            .should_validate_formats(true)
            .with_format("regex", |_| true)
            .with_format("uri", |_| true)
            .with_format("uri-reference", |_| true)
            .build(&json!({"$ref":"https://json-schema.org/draft/2020-12/schema"}))
            .expect("bundled Draft 2020-12 meta-schema")
    });
    &VALIDATOR
}

/// Normalize only an effective declaration's parameters, preserving its position,
/// wrapper fields and the distinction between omitted and explicit null fields.
pub(in crate::render) fn validate_tokenize_tools(
    request: &mut Value,
    allow_unverified_schema_regex: bool,
) -> Result<(), RenderError> {
    let messages = request["messages"].as_array().expect("validated messages");
    if checked_declarations(request, messages)
        .map_err(RenderError::Failed)?
        .is_empty()
    {
        return Ok(());
    }

    let mut index = 0;
    let mut declined = None;
    let mut normalize = |tools: Option<&mut Value>| -> Result<(), RenderError> {
        for tool in tools.and_then(Value::as_array_mut).into_iter().flatten() {
            if let Some(schema) = tool
                .get_mut("function")
                .and_then(|f| f.get_mut("parameters"))
            {
                normalize_json_schema_types(schema);
                validate_schema_structure(index, schema, &mut declined)?;
            }
            index += 1;
        }
        Ok(())
    };
    normalize(request.get_mut("tools"))?;
    for message in request["messages"].as_array_mut().unwrap() {
        if message.get("tools").is_some() && allows_tool_declarations(message) {
            normalize(message.get_mut("tools"))?;
        }
    }
    decline_unverified_schema_regex(allow_unverified_schema_regex, declined)
}

fn has_schema_identifiers(value: &Value) -> bool {
    match value {
        Value::Object(fields) => {
            ["$id", "$anchor", "$dynamicAnchor"]
                .iter()
                .any(|key| fields.contains_key(*key))
                || fields.values().any(has_schema_identifiers)
        }
        Value::Array(items) => items.iter().any(has_schema_identifiers),
        _ => false,
    }
}

/// `without_schema_identifiers`: validation ignores these keywords, while
/// the normalized schema passed to the template and sampling keeps them.
fn strip_schema_identifiers(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            for key in ["$id", "$anchor", "$dynamicAnchor"] {
                fields.shift_remove(key);
            }
            fields.values_mut().for_each(strip_schema_identifiers);
        }
        Value::Array(items) => items.iter_mut().for_each(strip_schema_identifiers),
        _ => {}
    }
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

/// Explicit `/v1/tokenize` keeps the original turns unless a top-level
/// continuation was requested, as in Python's `_apply_jinja_template`.
pub(in crate::render) fn split_jinja_continuation(
    messages: &mut Vec<Value>,
    continuing: bool,
    format: Option<bool>,
) -> String {
    if format.is_none() || continuing {
        split_continuation(messages, continuing)
    } else {
        String::new()
    }
}

/// Lowercase roles, promote assistant `reasoning` (`_reasoning_alias`), drop
/// unknown/null fields, and blank null content.
pub(in crate::render) fn engine_message(message: &Value) -> Result<Value, String> {
    let empty = Map::new();
    let input = message.as_object().unwrap_or(&empty);
    let role = input
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_lowercase();
    let content = input.get("content").filter(|value| !value.is_null());
    let mut message = Map::new();
    // Pydantic's model_dump emits fields in declaration order.
    message.insert("role".into(), role.clone().into());
    message.insert(
        "content".into(),
        content.cloned().unwrap_or_else(|| "".into()),
    );
    if role != "user" {
        for key in [
            "tool_call_id",
            "name",
            "phase",
            "reasoning_content",
            "tool_calls",
            "tools",
            "prefix",
        ] {
            let value = input.get(key).filter(|value| !value.is_null()).or_else(|| {
                (key == "reasoning_content" && role == "assistant")
                    .then(|| input.get("reasoning").filter(|v| v.is_string()))
                    .flatten()
            });
            if let Some(value) = value {
                let value = if key == "prefix" {
                    Value::from(pydantic_bool(value)?)
                } else {
                    value.clone()
                };
                message.insert(key.into(), value);
            }
        }
    }
    if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
        for call in calls.iter_mut() {
            *call = tool_call_dump(call)?;
        }
    }
    Ok(message.into())
}

/// `ToolCall.model_dump()`: its declared fields only, unset ones null.
fn tool_call_dump(call: &Value) -> Result<Value, String> {
    let function = &call["function"];
    let index = match call.get("index") {
        None | Some(Value::Null) => Value::Null,
        Some(raw) => Value::from(
            pydantic_int(raw).ok_or_else(|| "tool_calls[].index must be an integer".to_owned())?,
        ),
    };
    Ok(json!({
        "id": call["id"],
        "index": index,
        "type": "function",
        "function": {"name": function["name"], "arguments": function["arguments"]},
    }))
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

/// `Tool.model_dump()`, preserving `type` and optional `defer_loading`.
pub(in crate::render) fn tool_model_dump(tool: &Value, input: ChatInput) -> Result<Value, String> {
    let fields = validate_declaration(tool)?;
    let tool_defer_loading = fields.tool_defer_loading;
    let function = dump_function(tool, fields, input);
    Ok(build_tool_dump(tool, function, tool_defer_loading))
}

fn build_tool_dump(
    tool: &Value,
    function: Map<String, Value>,
    defer_loading: Option<bool>,
) -> Value {
    let kind = tool
        .get("type")
        .cloned()
        .unwrap_or_else(|| "function".into());
    let mut dump = json!({"type": kind, "function": function});
    if let Some(defer) = defer_loading {
        dump["defer_loading"] = defer.into();
    }
    dump
}

/// `Tool.model_dump()` for each request tool; the encoder serializes it verbatim.
pub(in crate::render) fn normalize_tools(
    tools: &[Value],
    input: ChatInput,
) -> Result<Vec<Value>, String> {
    tools
        .iter()
        .map(|tool| tool_model_dump(tool, input))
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
pub(in crate::render) fn parse_tool_arguments(message: &mut Value) -> Result<(), RenderError> {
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
pub(crate) fn function_dump(tool: &Value, input: ChatInput) -> Result<Map<String, Value>, String> {
    Ok(dump_function(tool, function_fields(tool)?, input))
}

fn dump_function(tool: &Value, fields: FunctionFields<'_>, input: ChatInput) -> Map<String, Value> {
    let f = &tool["function"];
    let mut parameters = f["parameters"].clone();
    input.normalize_schema(&mut parameters);
    let declared = [
        ("description", Some(f["description"].clone())),
        ("name", Some(fields.name.into())),
        ("parameters", Some(parameters)),
        ("strict", fields.strict.map(Value::from)),
        ("defer_loading", fields.defer_loading.map(Value::from)),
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
    function
}

fn function_fields(tool: &Value) -> Result<FunctionFields<'_>, String> {
    let f = &tool["function"];
    let name = f["name"].as_str().ok_or("tool function requires name")?;
    let flag = |value: Option<&Value>| {
        value
            .filter(|value| !value.is_null())
            .map(pydantic_bool)
            .transpose()
    };
    let tool_defer_loading = flag(tool.get("defer_loading"))?;
    let defer_loading = flag(f.get("defer_loading"))?.or(tool_defer_loading);
    Ok(FunctionFields {
        name,
        strict: flag(f.get("strict"))?,
        defer_loading,
        tool_defer_loading,
    })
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
            let dumped = engine_message(&json!({
                "role": role,
                "content": "Ans",
                "reasoning": "Thought",
            }))
            .unwrap();
            assert_eq!(dumped["role"], "assistant");
            assert_eq!(dumped["reasoning_content"], "Thought");
            assert!(dumped.get("reasoning").is_none());

            let dumped_null = engine_message(&json!({
                "role": role,
                "content": "Ans",
                "reasoning": "Thought",
                "reasoning_content": null,
            }))
            .unwrap();
            assert_eq!(dumped_null["reasoning_content"], "Thought");
        }

        let explicit_wins = engine_message(&json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": "Fallback",
            "reasoning_content": "Explicit",
        }))
        .unwrap();
        assert_eq!(explicit_wins["reasoning_content"], "Explicit");
        assert!(explicit_wins.get("reasoning").is_none());

        let empty_explicit_wins = engine_message(&json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": "Fallback",
            "reasoning_content": "",
        }))
        .unwrap();
        assert_eq!(empty_explicit_wins["reasoning_content"], "");
        assert!(empty_explicit_wins.get("reasoning").is_none());

        let empty_alias_promoted = engine_message(&json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": "",
        }))
        .unwrap();
        assert_eq!(empty_alias_promoted["reasoning_content"], "");
        assert!(empty_alias_promoted.get("reasoning").is_none());

        let non_string_ignored = engine_message(&json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": 42,
        }))
        .unwrap();
        assert!(non_string_ignored.get("reasoning_content").is_none());

        let user_ignored = engine_message(&json!({
            "role": "user",
            "content": "Hi",
            "reasoning": "Thought",
        }))
        .unwrap();
        assert_eq!(user_ignored, json!({"role": "user", "content": "Hi"}));
    }

    #[test]
    fn parse_tool_arguments_requires_function_name() {
        for name in [json!(null), json!(""), json!(123)] {
            let mut message = engine_message(&json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "a", "type": "function", "function": {"name": name, "arguments": "{}"}}],
            }))
            .unwrap();
            assert!(matches!(
                parse_tool_arguments(&mut message),
                Err(RenderError::Failed(msg)) if msg == "tool_calls[0]: 'function.name' is required"
            ));
        }

        // Index formatting on subsequent tool calls.
        let mut second_bad = engine_message(&json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "ok", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "", "arguments": "{}"}},
            ],
        }))
        .unwrap();
        assert!(matches!(
            parse_tool_arguments(&mut second_bad),
            Err(RenderError::Failed(msg)) if msg == "tool_calls[1]: 'function.name' is required"
        ));

        // Non-assistant roles bypass both name validation and argument JSON parsing.
        let mut tool_role = engine_message(&json!({
            "role": "tool",
            "content": "ok",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "", "arguments": "not-json"}},
            ],
        }))
        .unwrap();
        validate_tool_call_names(&tool_role).unwrap();
        parse_tool_arguments(&mut tool_role).unwrap();
    }
    #[test]
    fn parse_tool_arguments_declines_deeply_nested_json() {
        let nested = format!("{{\"a\": {}{}}}", "[".repeat(200), "]".repeat(200));
        let mut message = engine_message(&json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": nested}},
            ],
        }))
        .unwrap();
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

    #[test]
    fn engine_message_preserves_phase_prefix_and_tool_call_index() {
        let dumped = engine_message(&json!({
            "role": "Assistant",
            "content": "Working",
            "phase": "commentary",
            "prefix": "true",
            "tool_calls": [
                {
                    "id": "call_1",
                    "index": "2",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                    "extra": "ignored",
                },
                {
                    "id": "call_2",
                    "index": 0,
                    "function": {"name": "fetch"},
                },
                {
                    "id": "call_3",
                    "function": {"name": "done", "arguments": "{}"},
                },
            ],
            "extra_field": 123,
        }))
        .unwrap();
        assert_eq!(
            dumped,
            json!({
                "role": "assistant",
                "content": "Working",
                "phase": "commentary",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "index": 2,
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                    },
                    {
                        "id": "call_2",
                        "index": 0,
                        "type": "function",
                        "function": {"name": "fetch", "arguments": null},
                    },
                    {
                        "id": "call_3",
                        "index": null,
                        "type": "function",
                        "function": {"name": "done", "arguments": "{}"},
                    },
                ],
                "prefix": true,
            })
        );

        let false_prefix = engine_message(&json!({
            "role": "assistant",
            "content": null,
            "phase": "final_answer",
            "prefix": 0,
        }))
        .unwrap();
        assert_eq!(
            false_prefix,
            json!({
                "role": "assistant",
                "content": "",
                "phase": "final_answer",
                "prefix": false,
            })
        );

        // User turns drop generic-only fields (`phase`, `prefix`, `tool_calls`).
        let user = engine_message(&json!({
            "role": "user",
            "content": "Hi",
            "phase": "commentary",
            "prefix": true,
        }))
        .unwrap();
        assert_eq!(user, json!({"role": "user", "content": "Hi"}));

        // Invalid non-null `prefix` and `tool_calls[].index` fail loudly instead of passing raw values.
        for (bad_message, expected) in [
            (
                json!({"role": "assistant", "content": "Hi", "prefix": "maybe"}),
                "expected a boolean",
            ),
            (
                json!({"role": "assistant", "content": "Hi", "prefix": 2}),
                "expected a boolean",
            ),
            (
                json!({"role": "assistant", "content": "", "tool_calls": [{"index": 1.5, "function": {"name": "f"}}]}),
                "tool_calls[].index must be an integer",
            ),
            (
                json!({"role": "assistant", "content": "", "tool_calls": [{"index": "abc", "function": {"name": "f"}}]}),
                "tool_calls[].index must be an integer",
            ),
        ] {
            let err =
                engine_message(&bad_message).expect_err("invalid message field must fail loudly");
            assert!(
                err.contains(expected),
                "expected `{expected}` for {bad_message}, got `{err}`"
            );
        }
    }

    #[test]
    fn draft202012_validates_tool_schemas_identifiers_and_regex_policy() {
        use super::{tool_schema_validator, validate_tools_only, validated_tools};

        let messages = [json!({"role": "user", "content": "hi"})];

        // Invalid Draft 2020-12 schema (`properties` must be an object).
        let bad_schema = json!({
            "tools": [{
                "type": "function",
                "function": {"name": "search", "parameters": {"type": "object", "properties": ["bad"]}}
            }]
        });
        assert!(matches!(
            validate_tools_only(&bad_schema, &messages, false),
            Err(RenderError::Failed(msg))
                if msg.contains("Tool 0 function has invalid 'parameters' schema:")
        ));

        // Draft-07 fragment `$id` fails Draft 2020-12 unless stripped, proving stripping ran.
        let fragment_id = json!({"$id": "#foo", "type": "object"});
        let fragment_id_err = tool_schema_validator()
            .validate(&fragment_id)
            .unwrap_err()
            .to_string();
        assert!(
            fragment_id_err.contains("#foo"),
            "expected Draft 2020-12 rejection for fragment $id, got: {fragment_id_err}"
        );

        // `$id: "#foo"` validates after stripping (both with and without type normalization),
        // while `validated_tools` preserves `$id` and normalizes types.
        let with_id_and_alias = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"$id": "#foo", "type": "OBJECT"}
                }
            }]
        });
        validate_tools_only(&with_id_and_alias, &messages, false).unwrap();
        let dumped = validated_tools(&with_id_and_alias, &messages, false).unwrap();
        assert_eq!(dumped[0]["function"]["parameters"]["$id"], "#foo");
        assert_eq!(dumped[0]["function"]["parameters"]["type"], "object");

        // Identifier-only (standard types), type-normalization-only (array dupes & nested),
        // and standard-only schemas all pass `validate_tools_only`.
        for params in [
            json!({"$id": "#bar", "type": "object"}),
            json!({"type": "OBJECT", "properties": {"id": {"type": "Int32"}}}),
            json!({"type": ["string", "string"]}),
            json!({"type": ["Int32", "null"]}),
            json!({"anyOf": [{"type": "Int32"}]}),
            json!({"type": "array", "items": {"type": "varchar(64)"}}),
            json!({"type": "object", "properties": {"id": {"type": "integer"}}}),
        ] {
            let req = json!({
                "tools": [{"type": "function", "function": {"name": "f", "parameters": params}}]
            });
            validate_tools_only(&req, &messages, false)
                .unwrap_or_else(|err| panic!("unexpected error for {params}: {err:?}"));
        }

        // `$anchor`, `$dynamicAnchor`, and nested `allOf[0].$id` are stripped for validation
        // and preserved in dumped tool output.
        for params in [
            json!({"$anchor": "1bad", "type": "object"}),
            json!({"$dynamicAnchor": "1bad", "type": "object"}),
            json!({"allOf": [{"$id": "#nested", "type": "object"}]}),
        ] {
            let raw_err = tool_schema_validator()
                .validate(&params)
                .expect_err("unstripped identifier must fail Draft 2020-12")
                .to_string();
            assert!(!raw_err.is_empty());
            let req = json!({
                "tools": [{"type": "function", "function": {"name": "f", "parameters": params}}]
            });
            validate_tools_only(&req, &messages, false).unwrap();
            let dumped = validated_tools(&req, &messages, false).unwrap();
            assert_eq!(dumped[0]["function"]["parameters"], params);
        }

        // Portable `pattern` and `patternProperties` pass directly without
        // needing `allow_unverified_schema_regex`, while Python-only constructs
        // decline when `false` and pass when `true`. Definite invalid regexes
        // fail even when `allow_unverified_schema_regex == true`.
        for params in [
            json!({"type": "object", "properties": {"id": {"type": "string", "pattern": "^[a-z]+$"}}}),
            json!({"type": "object", "patternProperties": {"^S_": {"type": "string"}}}),
            json!({"anyOf": [{"type": "string", "pattern": "^a$"}]}),
            json!({"$defs": {"s": {"type": "string", "pattern": "^a$"}}}),
            json!({"type": "array", "items": {"type": "string", "pattern": "^a$"}}),
            json!({"type": "object", "dependencies": {"a": {"properties": {"b": {"type": "string", "pattern": "^a$"}}}}}),
        ] {
            let portable = json!({
                "tools": [{
                    "type": "function",
                    "function": {"name": "match_id", "parameters": params}
                }]
            });
            validate_tools_only(&portable, &messages, false)
                .unwrap_or_else(|err| panic!("portable regex should pass ({params}): {err:?}"));
        }
        for params in [
            json!({"type": "object", "properties": {"id": {"type": "string", "pattern": "^(?=AB)AB"}}}),
            json!({"type": "object", "patternProperties": {"^(?=S_)S_": {"type": "string"}}}),
        ] {
            let with_regex = json!({
                "tools": [{
                    "type": "function",
                    "function": {"name": "match_id", "parameters": params}
                }]
            });
            assert!(
                matches!(
                    validate_tools_only(&with_regex, &messages, false),
                    Err(RenderError::Declined(ref msg))
                        if msg == "Tool 0 tool schema regex requires Python validation"
                ),
                "expected exact regex decline for {params}"
            );
            validate_tools_only(&with_regex, &messages, true).unwrap();
        }
        let invalid_regex = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "bad_rx",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "string", "pattern": "[unclosed"}}
                    }
                }
            }]
        });
        assert!(matches!(
            validate_tools_only(&invalid_regex, &messages, true),
            Err(RenderError::Failed(ref msg)) if msg.contains("is not a 'regex'")
        ));

        // Multi-tool: later structural or definite-regex failure takes precedence over earlier
        // Python-only regex deferral, and deferral reports the first unverified tool index.
        let regex_then_invalid = json!({
            "messages": messages,
            "tools": [
                {"type": "function", "function": {"name": "t0", "parameters": {"type": "string", "pattern": "^(?=a)a"}}},
                {"type": "function", "function": {"name": "t1", "parameters": {"type": "object", "properties": ["bad"]}}},
            ]
        });
        for result in [
            validate_tools_only(&regex_then_invalid, &messages, false),
            validated_tools(&regex_then_invalid, &messages, false).map(|_| ()),
            validate_tokenize_tools(&mut regex_then_invalid.clone(), false),
        ] {
            assert!(
                matches!(
                    result,
                    Err(RenderError::Failed(ref msg))
                        if msg.contains("Tool 1 function has invalid 'parameters' schema:")
                ),
                "expected Tool 1 structural error ahead of Tool 0 regex decline: {result:?}"
            );
        }
        let unverified_then_invalid_regex = json!({
            "messages": messages,
            "tools": [
                {"type": "function", "function": {"name": "t0", "parameters": {"type": "string", "pattern": "^(?=a)a"}}},
                {"type": "function", "function": {"name": "t1", "parameters": {"type": "string", "pattern": "[unclosed"}}},
            ]
        });
        for allow_unverified in [false, true] {
            for result in [
                validate_tools_only(&unverified_then_invalid_regex, &messages, allow_unverified),
                validated_tools(&unverified_then_invalid_regex, &messages, allow_unverified)
                    .map(|_| ()),
                validate_tokenize_tools(
                    &mut unverified_then_invalid_regex.clone(),
                    allow_unverified,
                ),
            ] {
                assert!(
                    matches!(
                        result,
                        Err(RenderError::Failed(ref msg))
                            if msg == "Tool 1 function has invalid 'parameters' schema: '[unclosed' is not a 'regex'"
                    ),
                    "allow_unverified={allow_unverified}: expected Tool 1 regex error: {result:?}"
                );
            }
        }
        let plain_then_regex = json!({
            "messages": messages,
            "tools": [
                {"type": "function", "function": {"name": "t0", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "t1", "parameters": {"type": "string", "pattern": "^(?=a)a"}}},
            ]
        });
        for result in [
            validate_tools_only(&plain_then_regex, &messages, false),
            validated_tools(&plain_then_regex, &messages, false).map(|_| ()),
            validate_tokenize_tools(&mut plain_then_regex.clone(), false),
        ] {
            assert!(
                matches!(
                    result,
                    Err(RenderError::Declined(ref msg))
                        if msg == "Tool 1 tool schema regex requires Python validation"
                ),
                "expected Tool 1 regex decline: {result:?}"
            );
        }
        validate_tokenize_tools(&mut plain_then_regex.clone(), true).unwrap();
        assert_eq!(
            validated_tools(&plain_then_regex, &messages, true)
                .unwrap()
                .len(),
            2
        );

        // Non-keyword `"pattern"`, empty `patternProperties`, `enum`, and string-array `dependencies`
        // are NOT treated as regexes.
        for params in [
            json!({"type": "object", "properties": {"pattern": {"type": "string"}}}),
            json!({"type": "object", "default": {"pattern": "^[a-z]+$"}}),
            json!({"type": "object", "patternProperties": {}}),
            json!({"enum": [{"pattern": "^[a-z]+$"}]}),
            json!({"type": "object", "dependencies": {"a": ["b"]}}),
        ] {
            let non_keyword = json!({
                "tools": [{
                    "type": "function",
                    "function": {"name": "search", "parameters": params}
                }]
            });
            validate_tools_only(&non_keyword, &messages, false).unwrap_or_else(|err| {
                panic!("non-keyword pattern should pass ({params}): {err:?}")
            });
        }
    }

    #[test]
    fn tool_choice_and_message_tools_validation_matches_python() {
        use super::{validate_tools_only, validated_tools};

        let messages = [json!({"role": "user", "content": "hi"})];
        let dup_messages = [
            json!({"role": "system", "content": "sys", "tools": [{"type": "function", "function": {"name": "ping"}}]}),
            json!({"role": "user", "content": "hi"}),
        ];

        for (req, msgs, expected) in [
            (
                json!({"tool_choice": "required"}),
                &messages[..],
                "Tools cannot be empty if tool choice is set to required.",
            ),
            (
                json!({"tools": [], "tool_choice": "required"}),
                &messages[..],
                "Tools cannot be empty if tool choice is set to required.",
            ),
            (
                json!({
                    "tools": [],
                    "tool_choice": {"type": "function", "function": {"name": "ping"}}
                }),
                &messages[..],
                "Tools cannot be empty if tool choice is set to a specific tool.",
            ),
            (
                json!({
                    "tools": [{"type": "function", "function": {"name": "ping"}}],
                    "tool_choice": {"type": "function", "function": {"name": "missing"}}
                }),
                &messages[..],
                "Tool 'missing' not found in tools list.",
            ),
            (
                json!({"tool_choice": "bogus"}),
                &messages[..],
                "invalid tool_choice",
            ),
            (
                json!({"tool_choice": "REQUIRED"}),
                &messages[..],
                "invalid tool_choice",
            ),
            (
                json!({"tools": "bad"}),
                &messages[..],
                "tools must be an array",
            ),
            (
                json!({
                    "tools": [{"type": "function", "function": {"name": "ping"}}],
                    "tool_choice": {"type": "invalid", "function": {"name": "ping"}}
                }),
                &messages[..],
                "invalid tool_choice",
            ),
            (
                json!({"tools": [{"type": "function", "function": {"name": "ping"}}]}),
                &dup_messages[..],
                "Tool names must be unique across request and message tools.",
            ),
        ] {
            assert!(
                matches!(
                    validate_tools_only(&req, msgs, false),
                    Err(RenderError::Failed(ref msg)) if msg == expected
                ),
                "{req}: expected {expected:?}"
            );
        }

        // Omitted `type` on an object `tool_choice` is accepted; duplicate request-only
        // tools without message tools are allowed, whereas duplicates across two message
        // tool arrays are rejected.
        validate_tools_only(
            &json!({
                "tools": [
                    {"type": "function", "function": {"name": "ping"}},
                    {"type": "function", "function": {"name": "ping"}},
                ],
                "tool_choice": {"function": {"name": "ping"}},
            }),
            &messages,
            false,
        )
        .unwrap();
        let dup_two_msgs = [
            json!({"role": "system", "content": "s", "tools": [{"type": "function", "function": {"name": "ping"}}]}),
            json!({"role": "developer", "content": "d", "tools": [{"type": "function", "function": {"name": "ping"}}]}),
            json!({"role": "user", "content": "hi"}),
        ];
        assert!(matches!(
            validate_tools_only(&json!({}), &dup_two_msgs, false),
            Err(RenderError::Failed(ref msg))
                if msg == "Tool names must be unique across request and message tools."
        ));

        // Tools on non-effective roles (`assistant`, `tool`) are validated for shape
        // but do not enter the effective declaration set for `tool_choice`.
        for role in ["assistant", "tool"] {
            let valid_non_effective = [
                json!({"role": role, "content": "x", "tools": [{"type": "function", "function": {"name": "ping"}}]}),
                json!({"role": "user", "content": "hi"}),
            ];
            assert!(matches!(
                validate_tools_only(&json!({"tool_choice": "required"}), &valid_non_effective, false),
                Err(RenderError::Failed(ref msg))
                    if msg == "Tools cannot be empty if tool choice is set to required."
            ));
            let invalid_non_effective = [
                json!({"role": role, "content": "x", "tools": [{"type": "function", "function": {}}]}),
                json!({"role": "user", "content": "hi"}),
            ];
            assert!(matches!(
                validate_tools_only(&json!({}), &invalid_non_effective, false),
                Err(RenderError::Failed(ref msg)) if msg == "tool function requires name"
            ));
        }

        // Non-null, non-array `message["tools"]` on non-user roles is rejected.
        for role in ["system", "developer", "assistant"] {
            for bad_tools in [json!("bad"), json!({}), json!(123), json!(true)] {
                let bad_messages = [
                    json!({"role": role, "content": "x", "tools": bad_tools}),
                    json!({"role": "user", "content": "hi"}),
                ];
                for result in [
                    validate_tools_only(&json!({}), &bad_messages, false),
                    validated_tools(&json!({}), &bad_messages, false).map(|_| ()),
                ] {
                    assert!(
                        matches!(result, Err(RenderError::Failed(ref msg)) if msg == "message tools must be an array"),
                        "expected rejection for role={role} tools={bad_tools}: {result:?}"
                    );
                }
            }
        }

        // Null `message["tools"]` on non-user roles and extra `tools` on `user` are accepted.
        let ok_messages = [
            json!({"role": "system", "content": "sys", "tools": null}),
            json!({"role": "user", "content": "hi", "tools": "ignored"}),
        ];
        validate_tools_only(&json!({}), &ok_messages, false).unwrap();
    }
}
