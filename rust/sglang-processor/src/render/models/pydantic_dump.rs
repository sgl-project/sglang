//! The pydantic dumps of SGLang's `ChatCompletionRequest` that the model
//! renderers build their templates and encoders from.

use serde_json::{Map, Value, json};

use super::schema_types::normalize_json_schema_types;
pub(crate) use crate::chat_protocol::pydantic_bool;
use crate::chat_protocol::pydantic_int;
use crate::render::RenderError;
use crate::render::template::ChatInput;

/// The request's `continue_final_message`, coerced as pydantic's `bool`.
pub fn continues_final_message(request: &Value) -> Result<bool, String> {
    request
        .get("continue_final_message")
        .map_or(Ok(false), pydantic_bool)
}

fn allows_tool_declarations(message: &Value) -> bool {
    message["role"].as_str().is_some_and(|role| {
        matches!(
            role.to_lowercase().as_str(),
            "root" | "system" | "developer"
        )
    })
}

/// `_validate_request`'s tool choice checks over `_effective_tools`.
pub(in crate::render) fn validate_tool_choice(
    request: &Value,
    messages: &[Value],
) -> Result<(), String> {
    let top = request["tools"].as_array().into_iter().flatten();
    let message_tools = messages
        .iter()
        .filter(|message| allows_tool_declarations(message))
        .filter_map(|message| message["tools"].as_array())
        .flatten();
    let has_message_tools = message_tools.clone().next().is_some();
    check_tool_choice(
        &request["tool_choice"],
        top.chain(message_tools),
        has_message_tools,
    )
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

/// Validate `Tool` declarations and the effective tools' parameter schemas as
/// `OpenAIServingChat._validate_request` does. Return the normalized effective
/// declarations for hosts that skip the template and still need sampling tools.
///
/// Structural Draft 2020-12 meta-schema validation runs across all tools first
/// so an invalid schema always fails (400) rather than being shadowed by a
/// `Declined` regex on an earlier tool.
pub(in crate::render) fn validated_tools(
    request: &Value,
    messages: &[Value],
    allow_unverified_schema_regex: bool,
) -> Result<Vec<Value>, RenderError> {
    let declarations = checked_declarations(request, messages).map_err(RenderError::Failed)?;
    let mut prepared = Vec::with_capacity(declarations.len());
    let mut stripped_schemas = Vec::with_capacity(declarations.len());
    for (index, (tool, fields)) in declarations.into_iter().enumerate() {
        let function = dump_function(tool, fields, ChatInput::Chat);
        let stripped = validate_schema_structure(index, &function["parameters"])?;
        stripped_schemas.push((index, stripped));
        prepared.push((tool, function));
    }
    if !allow_unverified_schema_regex {
        for (index, schema) in stripped_schemas {
            if let Some(schema) = schema
                && contains_schema_regex(&schema)
            {
                return Err(RenderError::Declined(format!(
                    "Tool {index} tool schema regex requires Python validation"
                )));
            }
        }
    }
    prepared
        .into_iter()
        .map(|(tool, function)| build_tool_dump(tool, function).map_err(RenderError::Failed))
        .collect()
}

struct FunctionFields<'a> {
    name: &'a str,
    strict: Option<bool>,
    defer_loading: Option<bool>,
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
    let mut effective = Vec::new();
    for (tool, used) in declarations(top, messages) {
        let fields = validate_declaration(tool)?;
        if used {
            effective.push((tool, fields));
        }
    }
    check_tool_choice(
        &request["tool_choice"],
        effective.iter().map(|(tool, _)| *tool),
        effective.len() > top.len(),
    )?;
    Ok(effective)
}

fn declarations<'a>(
    top: &'a [Value],
    messages: &'a [Value],
) -> impl Iterator<Item = (&'a Value, bool)> {
    top.iter().map(|tool| (tool, true)).chain(
        messages
            .iter()
            .filter(|message| message["role"] != "user")
            .filter_map(|message| {
                Some((
                    message["tools"].as_array()?,
                    allows_tool_declarations(message),
                ))
            })
            .flat_map(|(tools, used)| tools.iter().map(move |tool| (tool, used))),
    )
}

fn validate_declaration(tool: &Value) -> Result<FunctionFields<'_>, String> {
    if tool.get("type").is_some_and(|kind| !kind.is_string())
        || (!tool["function"]["description"].is_null()
            && !tool["function"]["description"].is_string())
    {
        return Err("invalid tool definition".into());
    }
    if let Some(flag) = tool.get("defer_loading").filter(|flag| !flag.is_null()) {
        pydantic_bool(flag)?;
    }
    function_fields(tool)
}

fn validate_schema_structure(
    index: usize,
    parameters: &Value,
) -> Result<Option<Value>, RenderError> {
    if parameters.is_null() {
        return Ok(None);
    }
    let mut schema = parameters.clone();
    strip_schema_identifiers(&mut schema);
    tool_schema_validator().validate(&schema).map_err(|error| {
        RenderError::Failed(format!(
            "Tool {index} function has invalid 'parameters' schema: {error}"
        ))
    })?;
    Ok(Some(schema))
}

/// Whether a JSON Schema uses `pattern` or `patternProperties` in actual
/// schema-keyword positions (ignoring property names under `properties` /
/// `$defs` / `definitions` and literal values under `default` / `enum` /
/// `const` / `examples`). Python validates regex syntax with `re.compile`,
/// which differs from Rust's `regex` crate.
fn contains_schema_regex(schema: &Value) -> bool {
    let Some(map) = schema.as_object() else {
        return false;
    };
    if map.get("pattern").is_some_and(Value::is_string)
        || map
            .get("patternProperties")
            .is_some_and(|v| v.as_object().is_some_and(|m| !m.is_empty()))
    {
        return true;
    }
    for key in ["properties", "$defs", "definitions", "dependentSchemas"] {
        if let Some(subschemas) = map.get(key).and_then(Value::as_object)
            && subschemas.values().any(contains_schema_regex)
        {
            return true;
        }
    }
    if let Some(deps) = map.get("dependencies").and_then(Value::as_object)
        && deps
            .values()
            .filter(|v| v.is_object() || v.is_boolean())
            .any(contains_schema_regex)
    {
        return true;
    }
    for key in [
        "additionalProperties",
        "items",
        "additionalItems",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
        "unevaluatedItems",
        "unevaluatedProperties",
        "contentSchema",
    ] {
        if let Some(sub) = map.get(key) {
            if let Some(list) = sub.as_array() {
                if list.iter().any(contains_schema_regex) {
                    return true;
                }
            } else if contains_schema_regex(sub) {
                return true;
            }
        }
    }
    for key in ["allOf", "anyOf", "oneOf", "prefixItems"] {
        if let Some(list) = map.get(key).and_then(Value::as_array)
            && list.iter().any(contains_schema_regex)
        {
            return true;
        }
    }
    false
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
    let mut stripped_schemas = Vec::new();
    let mut normalize = |tools: Option<&mut Value>| -> Result<(), RenderError> {
        for tool in tools.and_then(Value::as_array_mut).into_iter().flatten() {
            if let Some(schema) = tool
                .get_mut("function")
                .and_then(|f| f.get_mut("parameters"))
            {
                normalize_json_schema_types(schema);
                let stripped = validate_schema_structure(index, schema)?;
                stripped_schemas.push((index, stripped));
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
    if !allow_unverified_schema_regex {
        for (index, schema) in stripped_schemas {
            if let Some(schema) = schema
                && contains_schema_regex(&schema)
            {
                return Err(RenderError::Declined(format!(
                    "Tool {index} tool schema regex requires Python validation"
                )));
            }
        }
    }
    Ok(())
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

/// Explicit /tokenize keeps the original turns unless a top-level continuation
/// was requested, as in Python's _apply_jinja_template.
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

/// The pydantic dump SGLang renders: roles lowercased, unknown and null fields
/// dropped, `user` reduced to role and content, null content blanked.
pub(in crate::render) fn engine_message(message: Value) -> Value {
    let mut input = match message {
        Value::Object(message) => message,
        _ => Map::new(),
    };
    let role = input
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_lowercase();
    let content = input.remove("content").filter(|value| !value.is_null());
    let mut message = Map::new();
    // Pydantic's model_dump emits fields in declaration order.
    message.insert("role".into(), role.clone().into());
    message.insert("content".into(), content.unwrap_or_else(|| "".into()));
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
            if let Some(value) = input.remove(key).filter(|value| !value.is_null()) {
                let value = if key == "prefix" {
                    pydantic_bool(&value).map_or(value, Value::from)
                } else {
                    value
                };
                message.insert(key.into(), value);
            }
        }
    }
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
        "index": pydantic_int(&call["index"]).map_or_else(|| call["index"].clone(), Value::from),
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

/// `Tool.model_dump()`, preserving `type` and optional `defer_loading`.
pub(in crate::render) fn tool_model_dump(tool: &Value, input: ChatInput) -> Result<Value, String> {
    let function = function_dump(tool, input)?;
    build_tool_dump(tool, function)
}

fn build_tool_dump(tool: &Value, function: Map<String, Value>) -> Result<Value, String> {
    let kind = tool
        .get("type")
        .filter(|value| value.is_string())
        .cloned()
        .unwrap_or_else(|| "function".into());
    let mut dump = json!({"type": kind, "function": function});
    if let Some(defer) = tool.get("defer_loading").filter(|value| !value.is_null()) {
        dump["defer_loading"] = pydantic_bool(defer)?.into();
    }
    Ok(dump)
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

/// `normalize_assistant_tool_call_arguments(strict=True)`: string arguments must
/// parse to a JSON object. Nesting beyond serde_json's recursion limit, which
/// orjson parses, is left to the engine.
pub(in crate::render) fn parse_tool_arguments(message: &mut Value) -> Result<(), RenderError> {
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
    let defer = match flag(f.get("defer_loading"))? {
        Some(defer) => Some(defer),
        None => flag(tool.get("defer_loading"))?,
    };
    Ok(FunctionFields {
        name,
        strict: flag(f.get("strict"))?,
        defer_loading: defer,
    })
}
