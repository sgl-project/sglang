//! Kimi K3 prompts as SGLang's `serving_kimi_k3.py` builds them, on Dynamo's K3 formatter.

use std::collections::HashMap;

use dynamo_renderer::kimi_k3::KimiVersion;
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter, RenderedPrompt};
use serde_json::{Map, Value, json};

use super::pydantic_dump::{engine_message, pydantic_bool, tool_arguments};
use super::schema_types::normalize_json_schema_types;
use crate::render::RenderError;
use crate::render::reasoning::{requested_effort, requested_thinking};

const IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";
/// The checkpoint encoder's `_VALID_THINKING_EFFORTS`.
const THINKING_EFFORTS: [&str; 3] = ["low", "high", "max"];

/// `_KIMI_K3_LEVEL_BY_TIER`: OpenAI effort tiers mapped onto the nearest
/// rendered level; K3.1 adds "medium", which its checkpoint then rejects.
fn level_by_tier(version: KimiVersion, tier: &str) -> Option<&'static str> {
    match tier {
        "minimal" | "low" => Some("low"),
        "medium" => Some(if version == KimiVersion::K31 {
            "medium"
        } else {
            "high"
        }),
        "high" => Some("high"),
        "xhigh" | "ultra" | "max" => Some("max"),
        _ => None,
    }
}

const TOKENIZER_ARGS: [&str; 5] = [
    "messages",
    "padding",
    "truncation",
    "max_length",
    "return_tensors",
];

/// Render an SGLang chat request body. Returns the prompt, whose segments keep
/// the special-token boundaries, and the `continue_final_message` prefix,
/// which SGLang tokenizes separately.
pub(crate) fn render(
    mut request: Value,
    defaults: &HashMap<String, Value>,
    version: KimiVersion,
) -> Result<(RenderedPrompt, String), RenderError> {
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    let mut messages = messages
        .into_iter()
        .map(|message| prepare_message(engine_message(message)))
        .collect::<Result<Vec<_>, _>>()?;
    let request = &request;
    // `_handle_last_assistant_message`, which K3 runs only to continue the turn.
    let mut prefix = String::new();
    if request
        .get("continue_final_message")
        .map_or(Ok(false), pydantic_bool)?
        && let Some(last) = messages.last().filter(|m| m["role"] == "assistant")
        && let Some(content) = last["content"].as_str()
    {
        prefix = content.to_owned();
        messages.pop();
    }

    // The template kwargs: the request's, with `reasoning_effort` moved to the
    // request effort, then what `reasoning` implies and the server's defaults.
    let mut kwargs = request["chat_template_kwargs"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let kwargs_effort = kwargs.remove("reasoning_effort").filter(|e| !e.is_null());
    if let Some(thinking) = requested_thinking(request) {
        kwargs.entry("thinking").or_insert(thinking.into());
    }
    for (key, value) in defaults {
        kwargs.entry(key).or_insert_with(|| value.clone());
    }
    // The adapter drops the kwargs it passes the encoder itself; `conversation`
    // and `tools` it rejects. The rest reach `build_chat_segments` and fail as
    // a duplicate or unexpected argument, which Dynamo cannot reproduce.
    for arg in [
        "tokenize",
        "return_dict",
        "image_prompts",
        "add_generation_prompt",
    ] {
        kwargs.remove(arg);
    }
    for arg in ["conversation", "tools"] {
        if kwargs.contains_key(arg) {
            return Err(format!(
                "chat_template_kwargs cannot set {arg:?}; use the request fields instead"
            )
            .into());
        }
    }
    if TOKENIZER_ARGS.iter().any(|arg| kwargs.contains_key(*arg)) {
        return Err(RenderError::Declined(
            "Kimi K3 tokenizer arguments in chat_template_kwargs".into(),
        ));
    }
    let thinking = kwargs
        .get("thinking")
        .is_none_or(|thinking| minijinja::Value::from_serialize(thinking).is_true());
    // Dynamo validates active efforts. SGLang also checks explicit levels
    // with thinking disabled, when the renderer ignores them.
    if !thinking
        && let Some(level) = kwargs.get("thinking_effort").filter(|v| !v.is_null())
        && !level.as_str().is_some_and(|s| {
            THINKING_EFFORTS.contains(&s) || (version == KimiVersion::K31 && s == "medium")
        })
    {
        return Err(format!("unsupported thinking_effort {level}").into());
    }
    // `_prepare_reasoning_effort`: the kwargs effort replaces the request
    // effort; the server default fills what both left unset.
    let effort = kwargs_effort
        .as_ref()
        .or_else(|| requested_effort(request))
        .or_else(|| defaults.get("reasoning_effort").filter(|e| !e.is_null()));
    // The tokenizer's default is `max`; "none" disables thinking instead. The
    // adapter maps the tier only when the explicit kwargs (the request's, then
    // the server defaults') `thinking` is not false — not the resolved toggle.
    let kwargs_thinking = request["chat_template_kwargs"]
        .get("thinking")
        .filter(|thinking| !thinking.is_null())
        .or_else(|| defaults.get("thinking"));
    let thinking_effort = match kwargs.get("thinking_effort") {
        Some(thinking_effort) => thinking_effort.clone(),
        None if kwargs_thinking == Some(&Value::Bool(false)) => "max".into(),
        None => match effort {
            Some(effort) if effort.is_null() || *effort == "none" => "max".into(),
            Some(effort) => match effort
                .as_str()
                .and_then(|tier| level_by_tier(version, tier))
            {
                Some(level) => level.into(),
                None => {
                    return Err(
                        format!("Kimi K3 does not support reasoning_effort {effort}").into(),
                    );
                }
            },
            None => "max".into(),
        },
    };
    // A null effort would silently select Dynamo's default.
    if thinking && !thinking_effort.is_string() {
        return Err(format!("unsupported thinking_effort {thinking_effort}").into());
    }
    let tools = match request["tools"].as_array() {
        Some(tools) if !tools.is_empty() => {
            Some(tools.iter().map(tool_dump).collect::<Result<Value, _>>()?)
        }
        _ => None,
    };
    // `_effective_tools`: the request's and system turns' declarations.
    let has_tools = tools.is_some() || messages.iter().any(|m| m.get("tools").is_some());
    // `_validate_request` rejects a required choice without tools.
    if !has_tools
        && request["tool_choice"]
            .as_str()
            .is_some_and(|choice| choice.eq_ignore_ascii_case("required"))
    {
        return Err("tool_choice required needs tools".into());
    }
    // The encoder renders tool_choice="none" with or without tools, so a
    // client's explicit "none" reaches it either way. The "none" SGLang fills
    // in for a request without tools is never in the body, so it does not.
    let passes_tool_choice = match request["tool_choice"].as_str() {
        Some("required") => has_tools,
        Some("none") => true,
        _ => false,
    };
    if passes_tool_choice {
        kwargs
            .entry("tool_choice")
            .or_insert_with(|| request["tool_choice"].clone());
    }
    let request_format = response_format_dump(&request["response_format"]);
    // `_validate_request` rejects a `json_schema` format without a schema.
    if request_format
        .as_ref()
        .is_some_and(|f| f["type"] == "json_schema" && f["json_schema"]["schema"].is_null())
    {
        return Err("json_schema response format requires a schema".into());
    }
    // The encoder also takes a bare type name.
    let mut response_format = match kwargs.get("response_format") {
        Some(Value::String(kind)) => Some(json!({ "type": kind })),
        Some(format) => Some(format.clone()),
        None => request_format,
    };
    if let (Some(format), Some(schema)) = (
        response_format.as_mut().and_then(Value::as_object_mut),
        kwargs.get("response_schema"),
    ) {
        format.insert("json_schema".into(), json!({ "schema": schema }));
    }

    let encoder_input = KimiRequest {
        messages,
        tools,
        // The encoder renders only these choices; a named one stays a constraint.
        tool_choice: kwargs
            .get("tool_choice")
            .filter(|choice| matches!(choice.as_str(), Some("required" | "none")))
            .cloned(),
        response_format,
        args: HashMap::from([
            ("thinking".into(), thinking.into()),
            ("thinking_effort".into(), thinking_effort),
        ]),
    };
    if (encoder_input.messages.iter())
        .chain(&encoder_input.tools)
        .chain(&encoder_input.response_format)
        .any(prints_unlike_python)
    {
        return Err(RenderError::Declined(
            "Kimi K3 numbers serde_json prints unlike Python".into(),
        ));
    }
    // SGLang renders every declared tool, whatever the tool_choice.
    let prompt = version
        .formatter(false)
        .render_prompt(&encoder_input)
        .map_err(|error| error.to_string())?;
    Ok((prompt, prefix))
}

/// Prepare one dumped message, retaining the checkpoint's history argument semantics.
fn prepare_message(mut message: Value) -> Result<Value, RenderError> {
    if let Some(parts) = message["content"].as_array_mut() {
        // Media expands into image tokens only on the engine.
        if parts.iter().any(|part| {
            matches!(
                part["type"].as_str(),
                Some("image_url" | "video_url" | "audio_url" | "input_audio")
            )
        }) {
            return Err(RenderError::Declined("Kimi K3 media".into()));
        }
        parts.retain(|part| part["type"] == "text");
    }
    neutralize(&mut message["content"]);
    if let Some(reasoning) = message.get_mut("reasoning_content") {
        neutralize(reasoning);
    }
    for arguments in tool_arguments(&mut message) {
        if let Some(raw) = arguments.as_str()
            && let Ok(Value::Object(object)) = serde_json::from_str::<Value>(raw)
        {
            // The checkpoint preserves non-string JSON literals as sent. Dynamo
            // reprints nested containers with spaces and canonicalizes floats.
            // Compact arrays without separators can pass through unchanged.
            if object.values().any(|v| v.is_f64() || v.is_object())
                || (object.values().any(Value::is_array)
                    && (object.values().filter_map(Value::as_array).any(|items| {
                        items.len() > 1
                            || items
                                .iter()
                                .any(|v| v.is_f64() || v.is_object() || v.is_array())
                    }) || serde_json::to_string(&object).as_deref().ok() != Some(raw)))
            {
                return Err(RenderError::Declined(
                    "Kimi K3 verbatim tool arguments".into(),
                ));
            }
            *arguments = Value::Object(object);
        }
        // SGLang's encoder and Dynamo parse other text differently.
        if arguments.as_str().is_some_and(|text| !text.is_empty()) {
            return Err(RenderError::Declined("non-object tool arguments".into()));
        }
        neutralize(arguments);
    }
    if message["role"] == "developer" {
        message["role"] = "system".into();
    }
    // `_validate_kimi_k3_message_tools`: a message declares tools only as a
    // contentless system or developer turn, each an explicit `function` with
    // a valid name. A system turn with tools renders only its declaration.
    let tools = message.as_object_mut().and_then(|m| m.remove("tools"));
    if let Some(Value::Array(tools)) = tools
        && !tools.is_empty()
    {
        if message["role"] != "system" {
            return Err(format!(
                "only a system or developer message can declare tools, got role {}",
                message["role"]
            )
            .into());
        }
        let contentless = match &message["content"] {
            Value::Null => true,
            Value::String(text) => text.is_empty(),
            Value::Array(parts) => parts.is_empty(),
            _ => false,
        };
        if !contentless {
            return Err("a message that declares tools must have no content".into());
        }
        // Dynamo validates the tool names after the pydantic dump.
        if tools.iter().any(|tool| tool["type"] != "function") {
            return Err("message tool 'type' must be 'function'".into());
        }
        message["tools"] = tools.iter().map(tool_dump).collect::<Result<_, _>>()?;
        message["content"] = "".into();
    }
    Ok(message)
}

/// `neutralize_kimi_k3_image_placeholder_value`: text cannot spell the image placeholder.
fn neutralize(value: &mut Value) {
    match value {
        Value::String(text) if text.contains(IMAGE_PLACEHOLDER) => {
            *text = text.replace(IMAGE_PLACEHOLDER, "<| kimi_image_placeholder |>");
        }
        Value::Array(items) => items.iter_mut().for_each(neutralize),
        Value::Object(fields) => fields.values_mut().for_each(neutralize),
        _ => {}
    }
}

/// Whether `value` holds a number Dynamo's serde_json prints unlike Python's
/// `json.dumps`: floats in exponent notation (`1e-06`, `1e+16`), integers
/// beyond 64 bits, and negative zero, which serde_json also reads from `-0`.
fn prints_unlike_python(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().is_some_and(|f| {
            let positive_zero = f == 0.0 && f.is_sign_positive();
            number.is_f64() && !positive_zero && !(1e-4..1e16).contains(&f.abs())
        }),
        Value::Array(items) => items.iter().any(prints_unlike_python),
        Value::Object(fields) => fields.values().any(prints_unlike_python),
        _ => false,
    }
}

/// `Tool.model_dump(exclude_unset=True)`: the fields the client set, coerced,
/// after `_validate_request` normalizes the schema types. The encoder sorts the keys.
fn tool_dump(tool: &Value) -> Result<Value, String> {
    let f = &tool["function"];
    f["name"].as_str().ok_or("tool function requires name")?;
    let mut function: Map<String, Value> = ["name", "description", "parameters"]
        .into_iter()
        .filter_map(|key| Some((key.into(), f.get(key)?.clone())))
        .collect();
    if let Some(parameters) = function.get_mut("parameters") {
        normalize_json_schema_types(parameters);
    }
    // `Function._serialize` drops an unset `strict`, null included.
    if let Some(strict) = f.get("strict").filter(|strict| !strict.is_null()) {
        function.insert("strict".into(), pydantic_bool(strict)?.into());
    }
    // `Tool._propagate_defer_loading`; `Function` drops an unset flag.
    if let Some(defer) = [f.get("defer_loading"), tool.get("defer_loading")]
        .into_iter()
        .flatten()
        .find(|v| !v.is_null())
    {
        function.insert("defer_loading".into(), pydantic_bool(defer)?.into());
    }
    let mut dump = Map::new();
    if let Some(kind) = tool.get("type") {
        dump.insert("type".into(), kind.clone());
    }
    dump.insert("function".into(), function.into());
    // `Tool._serialize` drops an unset `defer_loading`, null included.
    if let Some(defer) = tool.get("defer_loading").filter(|v| !v.is_null()) {
        dump.insert("defer_loading".into(), pydantic_bool(defer)?.into());
    }
    Ok(dump.into())
}

/// `ResponseFormat.model_dump(exclude_unset=True)`, after `set_json_schema`
/// lifts a legacy top-level `schema` without its `strict` property.
fn response_format_dump(format: &Value) -> Option<Value> {
    let kind = format.get("type")?;
    let json_schema = match (format.get("json_schema"), format.get("schema")) {
        (Some(Value::Object(json_schema)), _) if !json_schema.is_empty() => Some(
            json_schema
                .iter()
                .filter(|(key, _)| {
                    ["name", "description", "schema", "strict"].contains(&key.as_str())
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<Map<_, _>>()
                .into(),
        ),
        (_, Some(Value::Object(schema))) if kind == "json_schema" && !schema.is_empty() => {
            let mut schema = schema.clone();
            if let Some(Value::Object(properties)) = schema.get_mut("properties") {
                properties.remove("strict");
            }
            Some(json!({ "schema": schema }))
        }
        _ => None,
    };
    let mut dump = json!({ "type": kind });
    if let Some(json_schema) = json_schema {
        dump["json_schema"] = json_schema;
    }
    Some(dump)
}

/// The request Dynamo's formatter sees, built the way SGLang calls its encoder.
struct KimiRequest {
    messages: Vec<Value>,
    tools: Option<Value>,
    tool_choice: Option<Value>,
    response_format: Option<Value>,
    args: HashMap<String, Value>,
}

impl OAIChatLikeRequest for KimiRequest {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from_serialize(&self.messages)
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.as_ref().map(minijinja::Value::from_serialize)
    }

    fn tool_choice(&self) -> Option<minijinja::Value> {
        self.tool_choice
            .as_ref()
            .map(minijinja::Value::from_serialize)
    }

    fn response_format(&self) -> Option<minijinja::Value> {
        self.response_format
            .as_ref()
            .map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        true
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decline_history_when_rendering_would_change_argument_bytes() {
        for raw in [r#"{"a":{"b":[1,2]}}"#, r#"{"a":1e15}"#, r#"{"a":[ "x" ]}"#] {
            let message = json!({"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":raw}}]});
            assert!(matches!(
                prepare_message(message),
                Err(RenderError::Declined(_))
            ));
        }
    }
}
