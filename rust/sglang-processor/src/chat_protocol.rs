//! Fields shared by SGLang's chat and tokenize request schemas in protocol.py.

use serde_json::{Map, Value};

/// Content part types that carry multimodal media (requiring the engine's MM processor).
pub const MEDIA_PART_TYPES: &[&str] = &[
    "image_url",
    "input_image",
    "video_url",
    "audio_url",
    "input_audio",
    "file",
];

/// Whether a content part's `type` denotes multimodal media.
pub fn is_media_part_type(kind: &str) -> bool {
    MEDIA_PART_TYPES.contains(&kind)
}

/// Whether any message in `messages` contains a multimodal media content part.
pub fn has_media_parts(messages: &Value) -> bool {
    messages
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message.get("content")?.as_array())
        .flatten()
        .any(|part| part["type"].as_str().is_some_and(is_media_part_type))
}

/// `ChatCompletionMessageParam`, allowing the content parts the caller supports.
pub(crate) fn valid_message(message: &Value, valid_part: fn(&Value) -> bool) -> bool {
    let Some(message) = message.as_object() else {
        return false;
    };
    let content = |value: &Value| match value {
        Value::String(_) => true,
        Value::Array(parts) => parts.iter().all(valid_part),
        _ => false,
    };
    let Some(role) = message.get("role").and_then(Value::as_str) else {
        return false;
    };
    // The user model has a case-sensitive role and ignores extra fields.
    if role == "user" {
        return message.get("content").is_some_and(content);
    }
    let role = role.to_lowercase();
    matches!(
        role.as_str(),
        "system" | "assistant" | "tool" | "function" | "developer" | "latest_reminder" | "root"
    ) && optional(message, "content", content)
        && ["name", "tool_call_id", "reasoning_content"]
            .iter()
            .all(|key| optional(message, key, Value::is_string))
        && optional(message, "phase", |p| {
            p == "commentary" || p == "final_answer"
        })
        && optional(message, "prefix", |value| pydantic_bool(value).is_ok())
        && optional(message, "tools", Value::is_array)
        && optional(message, "tool_calls", |calls| {
            calls.as_array().is_some_and(|calls| {
                calls
                    .iter()
                    .all(|call| valid_tool_call(call, role == "assistant"))
            })
        })
}

/// A text or `tool_reference` content part.
pub(crate) fn text_part(part: &Value) -> bool {
    match part["type"].as_str() {
        Some("text") => part["text"].is_string(),
        Some("tool_reference") => part["name"].is_string(),
        _ => false,
    }
}

/// `ToolCall` and the assistant history validator in `ChatCompletionMessageGenericParam`.
fn valid_tool_call(call: &Value, assistant: bool) -> bool {
    let Some(call) = call.as_object() else {
        return false;
    };
    optional(call, "id", Value::is_string)
        && optional(call, "index", |value| pydantic_int(value).is_some())
        && call.get("type").is_none_or(|value| value == "function")
        && call
            .get("function")
            .and_then(Value::as_object)
            .is_some_and(|function| {
                optional(function, "name", Value::is_string)
                    && (!assistant
                        || function
                            .get("name")
                            .and_then(Value::as_str)
                            .is_some_and(|name| !name.is_empty()))
                    && optional(function, "arguments", |value| {
                        value.is_string() || value.is_object()
                    })
            })
}

/// An `Optional[...]` field: absent, null, or valid.
pub(crate) fn optional(
    object: &Map<String, Value>,
    key: &str,
    valid: impl Fn(&Value) -> bool,
) -> bool {
    object
        .get(key)
        .is_none_or(|value| value.is_null() || valid(value))
}

/// `ChatCompletionRequest.input_ids`: a flat, nullable list of Pydantic ints.
#[cfg(feature = "render")]
pub fn parse_chat_input_ids(value: &Value) -> Result<Option<Vec<i64>>, String> {
    if value.is_null() {
        return Ok(None);
    }
    let ids = value
        .as_array()
        .ok_or("input_ids must be an array of integers")?;
    ids.iter()
        .enumerate()
        .map(|(index, value)| {
            pydantic_int(value).ok_or_else(|| format!("input_ids[{index}] must be an integer"))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// Validate chat options carried by `TokenizeRequest` before rendering or
/// returning supplied IDs. Keep the scalar coercions for typed legacy rendering.
#[cfg(feature = "render")]
pub fn normalize_tokenize_chat_options(body: &mut Value) -> Result<(), String> {
    if let Some(value) = body.get_mut("temperature").filter(|value| !value.is_null()) {
        let temperature = match value {
            Value::String(text) => parse_ascii_float(text.trim()),
            Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
            _ => value.as_f64(),
        }
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or("temperature must be a finite, nonnegative number")?;
        *value = temperature.into();
    }
    for field in ["max_tokens", "max_completion_tokens"] {
        if let Some(value) = body.get_mut(field).filter(|value| !value.is_null()) {
            let tokens = pydantic_int(value)
                .filter(|tokens| !value.is_boolean() && *tokens >= 0)
                .ok_or_else(|| format!("{field} must be a nonnegative integer"))?;
            *value = tokens.into();
        }
    }
    if let Some(value) = body.get_mut("stream") {
        *value = pydantic_bool(value)
            .map_err(|error| format!("stream: {error}"))?
            .into();
    }
    validate_tokenize_response_format(&body["response_format"])
}

/// The JSON schema check in `OpenAIServingChat._validate_request`, including
/// the legacy top-level schema accepted by `ChatCompletionRequest.set_json_schema`.
#[cfg(feature = "render")]
fn validate_tokenize_response_format(format: &Value) -> Result<(), String> {
    if format.is_null() {
        return Ok(());
    }
    let needs_schema = match format["type"].as_str() {
        Some("json_schema") => true,
        Some("text" | "json_object") => false,
        // Structural tags have their own request format.
        Some("structural_tag") => return Ok(()),
        _ => return Err("invalid response_format type".into()),
    };
    let schema = &format["json_schema"];
    if needs_schema
        && !crate::py::py_truthy(schema)
        && format["schema"]
            .as_object()
            .is_some_and(|schema| !schema.is_empty())
    {
        return Ok(());
    }
    if !schema.is_null()
        && !schema.as_object().is_some_and(|fields| {
            fields.get("name").is_some_and(Value::is_string)
                && optional(fields, "description", Value::is_string)
                && optional(fields, "strict", Value::is_boolean)
                && optional(fields, "schema", Value::is_object)
        })
    {
        return Err("invalid response_format.json_schema".into());
    }
    if needs_schema && schema["schema"].is_null() {
        return Err("schema is required for json_schema response format".into());
    }
    Ok(())
}

pub(crate) fn pydantic_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) if number.is_f64() => number.as_f64().and_then(|value| {
            (value.fract() == 0.0 && value >= i64::MIN as f64 && value < -(i64::MIN as f64))
                .then_some(value as i64)
        }),
        Value::Number(number) => number.as_i64(),
        Value::Bool(value) => Some(i64::from(*value)),
        Value::String(value) => {
            let text = value.trim();
            let whole = match text.split_once('.') {
                Some((whole, zeroes))
                    if !zeroes.is_empty() && zeroes.bytes().all(|byte| byte == b'0') =>
                {
                    whole
                }
                Some(_) => return None,
                None => text,
            };
            if !whole.contains('_') {
                return whole.parse().ok();
            }
            let digits = whole.strip_prefix(['+', '-']).unwrap_or(whole);
            if !digits
                .split('_')
                .all(|group| !group.is_empty() && group.bytes().all(|byte| byte.is_ascii_digit()))
            {
                return None;
            }
            whole.replace('_', "").parse().ok()
        }
        _ => None,
    }
}

/// The ASCII float syntax shared by Pydantic fields and Python float().
pub(crate) fn parse_ascii_float(text: &str) -> Option<f64> {
    if !text.contains('_') {
        return text.parse().ok();
    }
    // Python float() accepts separators only between digits.
    let bytes = text.as_bytes();
    if bytes.iter().enumerate().any(|(index, byte)| {
        *byte == b'_'
            && !(index > 0
                && bytes[index - 1].is_ascii_digit()
                && bytes.get(index + 1).is_some_and(u8::is_ascii_digit))
    }) {
        return None;
    }
    text.replace('_', "").parse().ok()
}

/// pydantic's lax `bool`: booleans, 0 and 1, and the yes/no words in any case.
pub fn pydantic_bool(value: &Value) -> Result<bool, String> {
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
