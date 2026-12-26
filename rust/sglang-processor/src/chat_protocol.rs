//! Fields shared by SGLang's chat and tokenize request schemas in `protocol.py`.

use std::borrow::Cow;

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
#[cfg(feature = "openai")]
pub(crate) fn valid_message(message: &Value, valid_part: fn(&Value) -> bool) -> bool {
    let Some(message) = message.as_object() else {
        return false;
    };
    let content = |value: &Value, allow_thinking: bool| match value {
        Value::String(_) => true,
        Value::Array(parts) => parts
            .iter()
            .all(|part| valid_part(part) || (allow_thinking && thinking_part(part))),
        _ => false,
    };
    let Some(role) = message.get("role").and_then(Value::as_str) else {
        return false;
    };
    // The user model has a case-sensitive role and ignores extra fields.
    if role == "user" {
        return message.get("content").is_some_and(|v| content(v, false));
    }
    let role = role.to_lowercase();
    let is_assistant = role == "assistant";
    matches!(
        role.as_str(),
        "system" | "assistant" | "tool" | "function" | "developer" | "latest_reminder" | "root"
    ) && optional(message, "content", |v| content(v, is_assistant))
        && ["name", "tool_call_id", "reasoning_content"]
            .iter()
            .all(|key| optional(message, key, Value::is_string))
        && optional(message, "phase", |p| {
            p == "commentary" || p == "final_answer"
        })
        && optional(message, "prefix", |value| pydantic_bool(value).is_ok())
        && optional(message, "tools", Value::is_array)
        && optional(message, "tool_calls", |calls| {
            calls
                .as_array()
                .is_some_and(|calls| calls.iter().all(|call| valid_tool_call(call, is_assistant)))
        })
}

/// A text or `tool_reference` content part.
#[cfg(feature = "openai")]
pub(crate) fn text_part(part: &Value) -> bool {
    match part["type"].as_str() {
        Some("text") => part["text"].is_string(),
        Some("tool_reference") => part["name"].is_string(),
        _ => false,
    }
}

/// Extract the text of an assistant `thinking` or `reasoning` content part
/// (`protocol.py::ChatCompletionMessageContentThinkingPart`).
#[cfg(feature = "openai")]
pub(crate) fn thinking_part_text(part: &Value) -> Option<&str> {
    if !matches!(part["type"].as_str(), Some("thinking" | "reasoning")) {
        return None;
    }
    match (part.get("thinking"), part.get("text")) {
        (Some(Value::String(text)), None | Some(Value::Null))
        | (None | Some(Value::Null), Some(Value::String(text))) => Some(text.as_str()),
        _ => None,
    }
}

/// An assistant `thinking` or `reasoning` content part
/// (`protocol.py::ChatCompletionMessageContentThinkingPart`).
#[cfg(feature = "openai")]
pub(crate) fn thinking_part(part: &Value) -> bool {
    thinking_part_text(part).is_some()
}

/// `ToolCall` and the assistant history validator in `ChatCompletionMessageGenericParam`.
#[cfg(feature = "openai")]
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
        let temperature = pydantic_float(value)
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
/// the legacy top-level schema accepted by `ChatCompletionRequest.set_json_schema`
/// and `StructuralTagResponseFormat`.
#[cfg(feature = "render")]
fn validate_tokenize_response_format(format: &Value) -> Result<(), String> {
    if format.is_null() {
        return Ok(());
    }
    let Some(fields) = format.as_object() else {
        return Err("response_format must be a JSON object".into());
    };
    let needs_schema = match fields.get("type").and_then(Value::as_str) {
        Some("json_schema") => true,
        Some("text" | "json_object") => false,
        Some("structural_tag") => return validate_structural_tag(fields),
        _ => return Err("invalid response_format type".into()),
    };
    let json_schema = fields.get("json_schema").unwrap_or(&Value::Null);
    if needs_schema
        && !crate::py::py_truthy(json_schema)
        && let Some(legacy) = fields.get("schema").filter(|v| !v.is_null())
    {
        let Some(schema) = legacy.as_object() else {
            return Err("response_format.schema must be a JSON object".into());
        };
        if schema.get("title").is_some_and(|title| !title.is_string()) {
            return Err("response_format.schema.title must be a string".into());
        }
        if schema
            .get("properties")
            .is_some_and(|properties| !properties.is_object())
        {
            return Err("response_format.schema.properties must be a JSON object".into());
        }
        return Ok(());
    }
    if !json_schema.is_null()
        && !json_schema.as_object().is_some_and(|fields| {
            fields.get("name").is_some_and(Value::is_string)
                && optional(fields, "description", Value::is_string)
                && optional(fields, "strict", Value::is_boolean)
                && optional(fields, "schema", Value::is_object)
        })
    {
        return Err("invalid response_format.json_schema".into());
    }
    if needs_schema && json_schema["schema"].is_null() {
        return Err("schema is required for json_schema response format".into());
    }
    Ok(())
}

/// `protocol.py::StructuralTagResponseFormat`: either `LegacyStructuralTagResponseFormat`
/// (`structures` + `triggers`) or `xgrammar.StructuralTag` (`format`).
#[cfg(feature = "render")]
fn validate_structural_tag(fields: &Map<String, Value>) -> Result<(), String> {
    let valid_legacy = fields
        .get("structures")
        .and_then(Value::as_array)
        .is_some_and(|structures| {
            structures.iter().all(|item| {
                item.as_object().is_some_and(|item| {
                    item.get("begin").is_some_and(Value::is_string)
                        && item.get("end").is_some_and(Value::is_string)
                        && optional(item, "schema", Value::is_object)
                })
            })
        })
        && fields
            .get("triggers")
            .and_then(Value::as_array)
            .is_some_and(|triggers| triggers.iter().all(Value::is_string))
        && fields
            .get("at_least_one")
            .is_none_or(|flag| pydantic_bool(flag).is_ok());
    let valid_xgrammar = fields
        .get("format")
        .and_then(Value::as_object)
        .is_some_and(valid_structural_tag_format);
    if valid_legacy || valid_xgrammar {
        Ok(())
    } else {
        Err("invalid structural_tag response_format".into())
    }
}

#[cfg(feature = "render")]
const MAX_STRUCTURAL_TAG_DEPTH: usize = 64;

#[cfg(feature = "render")]
fn valid_structural_tag_format(format: &Map<String, Value>) -> bool {
    valid_structural_tag_format_at(format, 0)
}

#[cfg(feature = "render")]
fn is_token_id_or_str(value: &Value) -> bool {
    value.is_string() || pydantic_int(value).is_some()
}

#[cfg(feature = "render")]
fn is_token_format(value: &Value) -> bool {
    value.as_object().is_some_and(|map| {
        map.get("type").and_then(Value::as_str) == Some("token")
            && map.get("token").is_some_and(is_token_id_or_str)
    })
}

#[cfg(feature = "render")]
fn is_string_list(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|items| items.iter().all(Value::is_string))
}

#[cfg(feature = "render")]
fn is_token_list(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|items| items.iter().all(is_token_id_or_str))
}

#[cfg(feature = "render")]
fn is_tag_format(value: &Value, depth: usize) -> bool {
    value.as_object().is_some_and(|map| {
        map.get("type").and_then(Value::as_str) == Some("tag")
            && valid_structural_tag_format_at(map, depth)
    })
}

#[cfg(feature = "render")]
fn is_nested_format(value: &Value, depth: usize) -> bool {
    value
        .as_object()
        .is_some_and(|map| valid_structural_tag_format_at(map, depth))
}

#[cfg(feature = "render")]
fn valid_structural_tag_format_at(format: &Map<String, Value>, depth: usize) -> bool {
    if depth >= MAX_STRUCTURAL_TAG_DEPTH {
        return false;
    }
    let opt_bool = |key: &str| format.get(key).is_none_or(|v| pydantic_bool(v).is_ok());
    let opt_nullable_int = |key: &str| {
        format
            .get(key)
            .is_none_or(|v| v.is_null() || pydantic_int(v).is_some())
    };
    match format.get("type").and_then(Value::as_str) {
        Some("any_text") => {
            format.get("excludes").is_none_or(is_string_list)
                && opt_nullable_int("max_tokens")
                && opt_nullable_int("max_chars")
        }
        Some("exclude_token") => format.get("exclude_tokens").is_none_or(is_token_list),
        Some("any_tokens") => {
            format.get("exclude_tokens").is_none_or(is_token_list) && opt_nullable_int("max_tokens")
        }
        Some("const_string") => format.get("value").is_some_and(Value::is_string),
        Some("json_schema") => {
            format
                .get("json_schema")
                .is_some_and(|v| v.is_boolean() || v.is_object())
                && format.get("style").is_none_or(Value::is_string)
                && opt_bool("any_order")
                && opt_nullable_int("max_whitespace_cnt")
        }
        Some("qwen_xml_parameter") => format
            .get("json_schema")
            .is_some_and(|v| v.is_boolean() || v.is_object()),
        Some("grammar") => format.get("grammar").is_some_and(Value::is_string),
        Some("regex") => format.get("pattern").is_some_and(Value::is_string),
        Some("or" | "sequence") => format
            .get("elements")
            .and_then(Value::as_array)
            .is_some_and(|elements| {
                elements
                    .iter()
                    .all(|item| is_nested_format(item, depth + 1))
            }),
        Some("tag") => {
            format
                .get("begin")
                .is_some_and(|v| v.is_string() || is_token_format(v))
                && format
                    .get("content")
                    .is_some_and(|v| is_nested_format(v, depth + 1))
                && format
                    .get("end")
                    .is_some_and(|v| v.is_string() || is_string_list(v) || is_token_format(v))
        }
        Some("triggered_tags") => {
            format.get("triggers").is_some_and(is_string_list)
                && format
                    .get("tags")
                    .and_then(Value::as_array)
                    .is_some_and(|tags| tags.iter().all(|tag| is_tag_format(tag, depth + 1)))
                && opt_bool("at_least_one")
                && opt_bool("stop_after_first")
                && format.get("excludes").is_none_or(is_string_list)
        }
        Some("token_triggered_tags") => {
            format.get("trigger_tokens").is_some_and(is_token_list)
                && format
                    .get("tags")
                    .and_then(Value::as_array)
                    .is_some_and(|tags| tags.iter().all(|tag| is_tag_format(tag, depth + 1)))
                && format.get("exclude_tokens").is_none_or(is_token_list)
                && opt_bool("at_least_one")
                && opt_bool("stop_after_first")
        }
        Some("tags_with_separator") => {
            format
                .get("tags")
                .and_then(Value::as_array)
                .is_some_and(|tags| tags.iter().all(|tag| is_tag_format(tag, depth + 1)))
                && format.get("separator").is_some_and(Value::is_string)
                && opt_bool("at_least_one")
                && opt_bool("stop_after_first")
        }
        Some("optional" | "plus" | "star") => format
            .get("content")
            .is_some_and(|v| is_nested_format(v, depth + 1)),
        Some("token") => format.get("token").is_some_and(is_token_id_or_str),
        Some("repeat") => {
            format.get("min").and_then(pydantic_int).is_some()
                && format.get("max").and_then(pydantic_int).is_some()
                && format
                    .get("content")
                    .is_some_and(|v| is_nested_format(v, depth + 1))
        }
        Some("dispatch") => {
            format
                .get("rules")
                .and_then(Value::as_array)
                .is_some_and(|rules| {
                    rules.iter().all(|rule| {
                        rule.as_array().is_some_and(|pair| {
                            pair.len() == 2
                                && pair[0].is_string()
                                && is_nested_format(&pair[1], depth + 1)
                        })
                    })
                })
                && opt_bool("loop")
                && format.get("excludes").is_none_or(is_string_list)
        }
        Some("token_dispatch") => {
            format
                .get("rules")
                .and_then(Value::as_array)
                .is_some_and(|rules| {
                    rules.iter().all(|rule| {
                        rule.as_array().is_some_and(|pair| {
                            pair.len() == 2
                                && is_token_id_or_str(&pair[0])
                                && is_nested_format(&pair[1], depth + 1)
                        })
                    })
                })
                && opt_bool("loop")
                && format.get("exclude_tokens").is_none_or(is_token_list)
        }
        _ => false,
    }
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
            strip_digit_underscores(whole)?.parse().ok()
        }
        _ => None,
    }
}

/// Pydantic's lax `float`: numbers, booleans, and ASCII float strings.
#[cfg(feature = "render")]
pub(crate) fn pydantic_float(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
        Value::String(text) => parse_ascii_float(text.trim()),
        _ => None,
    }
}

/// The ASCII float syntax shared by Pydantic fields and Python float().
pub(crate) fn parse_ascii_float(text: &str) -> Option<f64> {
    strip_digit_underscores(text)?.parse().ok()
}

/// Strip Python-style numeric `_` separators, accepting them only between ASCII digits.
fn strip_digit_underscores(text: &str) -> Option<Cow<'_, str>> {
    if !text.contains('_') {
        return Some(Cow::Borrowed(text));
    }
    let bytes = text.as_bytes();
    if bytes.iter().enumerate().any(|(index, byte)| {
        *byte == b'_'
            && !(index > 0
                && bytes[index - 1].is_ascii_digit()
                && bytes.get(index + 1).is_some_and(u8::is_ascii_digit))
    }) {
        return None;
    }
    Some(Cow::Owned(text.replace('_', "")))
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

#[cfg(all(test, feature = "render"))]
mod tests {
    use serde_json::{Value, json};

    use super::{
        normalize_tokenize_chat_options, parse_ascii_float, parse_chat_input_ids, pydantic_bool,
        pydantic_float, pydantic_int,
    };

    #[test]
    fn pydantic_int_coerces_valid_values_and_rejects_fractional_or_bad_underscores() {
        assert_eq!(pydantic_int(&json!(42)), Some(42));
        assert_eq!(pydantic_int(&json!(42.0)), Some(42));
        assert_eq!(pydantic_int(&json!(true)), Some(1));
        assert_eq!(pydantic_int(&json!(false)), Some(0));
        assert_eq!(pydantic_int(&json!(" 1_000.00 ")), Some(1000));
        assert_eq!(pydantic_int(&json!("-12")), Some(-12));
        assert_eq!(pydantic_int(&json!(i64::MIN)), Some(i64::MIN));
        assert_eq!(pydantic_int(&json!(i64::MAX)), Some(i64::MAX));
        assert_eq!(pydantic_int(&json!(i64::MIN as f64)), Some(i64::MIN));

        // Out-of-range floats and u64::MAX must not saturate to i64::MAX.
        assert_eq!(pydantic_int(&json!(9223372036854775808.0_f64)), None);
        assert_eq!(pydantic_int(&json!(1e20_f64)), None);
        assert_eq!(pydantic_int(&json!(-1e20_f64)), None);
        assert_eq!(pydantic_int(&json!(u64::MAX)), None);
        assert_eq!(pydantic_int(&json!(1.5)), None);
        assert_eq!(pydantic_int(&json!("1.5")), None);
        assert_eq!(pydantic_int(&json!("1__0")), None);
        assert_eq!(pydantic_int(&json!("_10")), None);
        assert_eq!(pydantic_int(&json!("10_")), None);
        assert_eq!(pydantic_int(&json!("1.")), None);
        assert_eq!(pydantic_int(&json!(null)), None);
    }

    #[test]
    fn parse_ascii_float_and_pydantic_float_handle_underscores_and_scalars() {
        assert_eq!(parse_ascii_float("1_000.2_5"), Some(1000.25));
        assert_eq!(parse_ascii_float("1e-3"), Some(1e-3));
        assert_eq!(parse_ascii_float("_1.0"), None);
        assert_eq!(parse_ascii_float("1_.0"), None);
        assert_eq!(parse_ascii_float("1._0"), None);
        assert_eq!(parse_ascii_float("1__0"), None);

        assert_eq!(pydantic_float(&json!(true)), Some(1.0));
        assert_eq!(pydantic_float(&json!(" 0.5_0 ")), Some(0.5));
        assert_eq!(pydantic_float(&json!([])), None);
    }

    #[test]
    fn parse_chat_input_ids_coerces_and_reports_bad_elements() {
        assert_eq!(parse_chat_input_ids(&Value::Null).unwrap(), None);
        assert_eq!(
            parse_chat_input_ids(&json!([1, "2", 3.0, true])).unwrap(),
            Some(vec![1, 2, 3, 1])
        );
        let non_array = parse_chat_input_ids(&json!("123")).unwrap_err();
        assert!(non_array.contains("array of integers"), "{non_array}");
        let bad_elem = parse_chat_input_ids(&json!([1, "1.5"])).unwrap_err();
        assert!(bad_elem.contains("input_ids[1]"), "{bad_elem}");
    }

    #[test]
    fn normalize_tokenize_chat_options_coerces_and_validates_fields() {
        let mut body = json!({
            "temperature": "0.5_0",
            "max_tokens": "16",
            "max_completion_tokens": 32.0,
            "stream": "yes",
            "response_format": {"type": "json_schema", "schema": {"type": "object"}},
        });
        normalize_tokenize_chat_options(&mut body).unwrap();
        assert_eq!(body["temperature"], json!(0.5));
        assert_eq!(body["max_tokens"], json!(16));
        assert_eq!(body["max_completion_tokens"], json!(32));
        assert_eq!(body["stream"], json!(true));

        let mut zero_bounds = json!({
            "temperature": 0.0,
            "max_tokens": 0,
            "max_completion_tokens": null,
        });
        normalize_tokenize_chat_options(&mut zero_bounds).unwrap();
        assert_eq!(zero_bounds["temperature"], json!(0.0));
        assert_eq!(zero_bounds["max_tokens"], json!(0));
        assert_eq!(zero_bounds["max_completion_tokens"], Value::Null);

        for (case, mut invalid, expected) in [
            (
                "negative temperature",
                json!({"temperature": -0.1}),
                "temperature must be a finite, nonnegative number",
            ),
            (
                "nan temperature",
                json!({"temperature": "nan"}),
                "temperature must be a finite, nonnegative number",
            ),
            (
                "inf temperature",
                json!({"temperature": "inf"}),
                "temperature must be a finite, nonnegative number",
            ),
            (
                "bool max_tokens",
                json!({"max_tokens": true}),
                "max_tokens must be a nonnegative integer",
            ),
            (
                "negative max_tokens",
                json!({"max_tokens": -1}),
                "max_tokens must be a nonnegative integer",
            ),
            (
                "negative max_completion_tokens",
                json!({"max_completion_tokens": -1}),
                "max_completion_tokens must be a nonnegative integer",
            ),
            (
                "bool max_completion_tokens",
                json!({"max_completion_tokens": false}),
                "max_completion_tokens must be a nonnegative integer",
            ),
            (
                "invalid stream string",
                json!({"stream": "maybe"}),
                "stream: expected a boolean",
            ),
            (
                "null stream",
                json!({"stream": null}),
                "stream: expected a boolean",
            ),
            (
                "missing json_schema",
                json!({"response_format": {"type": "json_schema"}}),
                "schema is required for json_schema",
            ),
        ] {
            let err = normalize_tokenize_chat_options(&mut invalid).unwrap_err();
            assert!(
                err.contains(expected),
                "{case}: expected {expected:?} in {err:?}"
            );
        }
        assert!(!pydantic_bool(&json!("OFF")).unwrap());
    }

    #[test]
    fn validate_tokenize_response_format_matches_protocol() {
        let check = |response_format: Value| {
            let mut body = json!({"response_format": response_format});
            normalize_tokenize_chat_options(&mut body)
        };

        for valid in [
            Value::Null,
            json!({"type": "text"}),
            json!({"type": "json_object"}),
            json!({"type": "text", "json_schema": {"name": "x", "strict": true}}),
            json!({"type": "json_schema", "schema": {}}),
            json!({"type": "json_schema", "schema": {"title": "T", "properties": {}}}),
            json!({"type": "json_schema", "json_schema": {}, "schema": {}}),
            json!({"type": "json_schema", "json_schema": {"name": "a", "schema": {}}, "schema": "ignored"}),
            json!({"type": "structural_tag", "format": {"type": "any_text"}}),
            json!({"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["<"], "tags": []}}),
            json!({"type": "structural_tag", "structures": [], "triggers": []}),
            json!({"type": "structural_tag", "structures": [{"begin": "<a>", "end": "</a>", "schema": {}}], "triggers": ["<"], "at_least_one": "yes"}),
        ] {
            assert_eq!(check(valid.clone()), Ok(()), "{valid}");
        }

        for (invalid, expected_substr) in [
            (json!("json"), "response_format must be a JSON object"),
            (json!({"type": "xml"}), "invalid response_format type"),
            (json!({}), "invalid response_format type"),
            (
                json!({"type": "text", "json_schema": {"name": "x", "strict": "yes"}}),
                "invalid response_format.json_schema",
            ),
            (
                json!({"type": "json_schema", "schema": "bad"}),
                "response_format.schema must be a JSON object",
            ),
            (
                json!({"type": "json_schema", "schema": {"title": 123}}),
                "response_format.schema.title must be a string",
            ),
            (
                json!({"type": "json_schema", "schema": {"title": null}}),
                "response_format.schema.title must be a string",
            ),
            (
                json!({"type": "json_schema", "schema": {"properties": null}}),
                "response_format.schema.properties must be a JSON object",
            ),
            (
                json!({"type": "json_schema", "schema": {"properties": []}}),
                "response_format.schema.properties must be a JSON object",
            ),
            (
                json!({"type": "json_schema", "json_schema": {}}),
                "invalid response_format.json_schema",
            ),
            (
                json!({"type": "json_schema", "schema": null}),
                "schema is required for json_schema",
            ),
            (
                json!({"type": "structural_tag"}),
                "invalid structural_tag response_format",
            ),
            (
                json!({"type": "structural_tag", "format": null}),
                "invalid structural_tag response_format",
            ),
            (
                json!({"type": "structural_tag", "format": {}}),
                "invalid structural_tag response_format",
            ),
            (
                json!({"type": "structural_tag", "format": {"type": "unknown"}}),
                "invalid structural_tag response_format",
            ),
            (
                json!({"type": "structural_tag", "format": {"type": "regex"}}),
                "invalid structural_tag response_format",
            ),
            (
                json!({"type": "structural_tag", "structures": [{"begin": "<a>"}], "triggers": ["<"]}),
                "invalid structural_tag response_format",
            ),
            (
                json!({"type": "structural_tag", "structures": [], "triggers": [1]}),
                "invalid structural_tag response_format",
            ),
            (
                json!({"type": "structural_tag", "structures": [], "triggers": [], "at_least_one": null}),
                "invalid structural_tag response_format",
            ),
        ] {
            let err = check(invalid.clone()).unwrap_err();
            assert!(
                err.contains(expected_substr),
                "{invalid}: expected {expected_substr:?} in {err:?}"
            );
        }
    }
}

#[cfg(test)]
mod media_tests {
    use serde_json::json;

    use super::{MEDIA_PART_TYPES, has_media_parts, is_media_part_type};

    #[test]
    fn has_media_parts_detects_every_media_part_type_and_ignores_text() {
        for kind in MEDIA_PART_TYPES {
            assert!(is_media_part_type(kind), "{kind}");
            let messages = json!([
                {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": kind}]}
            ]);
            assert!(has_media_parts(&messages), "{kind}");
        }
        assert!(!is_media_part_type("text"));
        assert!(!is_media_part_type("thinking"));
        assert!(!has_media_parts(&json!("not-an-array")));
        assert!(!has_media_parts(&json!([])));
        assert!(!has_media_parts(&json!([
            {"role": "user", "content": "plain text"},
            {"role": "assistant", "content": null},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "t"},
                {"type": "text", "text": "a"},
                {"type": "tool_reference", "name": "f"},
            ]},
        ])));
    }

    #[cfg(feature = "render")]
    #[test]
    fn structural_tag_format_validates_field_types_and_nested_formats() {
        use super::validate_tokenize_response_format;

        for valid in [
            json!({"type": "structural_tag", "format": {"type": "regex", "pattern": "[a-z]+"}}),
            json!({"type": "structural_tag", "format": {"type": "json_schema", "json_schema": true}}),
            json!({"type": "structural_tag", "format": {
                "type": "tag",
                "begin": {"type": "token", "token": 42},
                "content": {"type": "or", "elements": [
                    {"type": "const_string", "value": "ok"},
                    {"type": "repeat", "min": 1, "max": 3, "content": {"type": "any_text"}}
                ]},
                "end": ["</tag>", "</end>"]
            }}),
            json!({"type": "structural_tag", "format": {
                "type": "token_dispatch",
                "rules": [["<|call|>", {"type": "any_text"}], [7, {"type": "token", "token": 8}]]
            }}),
        ] {
            assert!(
                validate_tokenize_response_format(&valid).is_ok(),
                "expected valid structural_tag: {valid}"
            );
        }

        for invalid in [
            json!({"type": "structural_tag", "format": {"type": "regex", "pattern": 123}}),
            json!({"type": "structural_tag", "format": {"type": "or", "elements": "not-a-list"}}),
            json!({"type": "structural_tag", "format": {"type": "repeat", "min": "bad", "max": 2, "content": {"type": "any_text"}}}),
            json!({"type": "structural_tag", "format": {"type": "tag", "begin": "<a>", "content": {"type": "unknown"}, "end": "</a>"}}),
            json!({"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["<a"], "tags": [{"type": "any_text"}]}}),
            json!({"type": "structural_tag", "format": {"type": "dispatch", "rules": [["only-one"]]}}),
            json!({"type": "structural_tag", "format": {"type": "json_schema", "json_schema": "not-bool-or-object"}}),
        ] {
            assert_eq!(
                validate_tokenize_response_format(&invalid),
                Err("invalid structural_tag response_format".to_owned()),
                "expected invalid structural_tag to fail: {invalid}"
            );
        }

        // Exact recursion depth boundary (`MAX_STRUCTURAL_TAG_DEPTH = 64`):
        // 63 nested `optional` wrappers place the leaf at depth 63 (valid);
        // 64 wrappers place the leaf at depth 64 (rejected).
        let nested_optional = |wrappers: usize| {
            let mut format = json!({"type": "any_text"});
            for _ in 0..wrappers {
                format = json!({"type": "optional", "content": format});
            }
            json!({"type": "structural_tag", "format": format})
        };
        assert_eq!(
            validate_tokenize_response_format(&nested_optional(63)),
            Ok(())
        );
        assert_eq!(
            validate_tokenize_response_format(&nested_optional(64)),
            Err("invalid structural_tag response_format".to_owned())
        );
    }
}

#[cfg(all(test, feature = "openai"))]
mod message_tests {
    use serde_json::json;

    use super::{text_part, valid_message};

    #[test]
    fn valid_message_checks_prefix_tool_call_index_and_assistant_function_name() {
        for valid in [
            json!({"role": "assistant", "content": "hi", "prefix": true}),
            json!({"role": "assistant", "content": "hi", "prefix": "yes"}),
            json!({"role": "assistant", "content": "hi", "prefix": 0}),
            json!({"role": "assistant", "content": "hi", "prefix": null}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "index": " 1_0 ", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"index": 2.0, "function": {"name": "g", "arguments": {"x": 1}}},
            ]}),
            // Non-assistant messages do not require a non-empty `function.name`.
            json!({"role": "tool", "content": "ok", "tool_calls": [
                {"function": {"name": "", "arguments": null}},
                {"function": {}},
            ]}),
            json!({"role": "Assistant", "phase": "commentary", "content": [
                {"type": "thinking", "thinking": "step"},
                {"type": "text", "text": "done"},
            ]}),
        ] {
            assert!(valid_message(&valid, text_part), "{valid}");
        }

        for invalid in [
            json!({"role": "assistant", "content": "hi", "prefix": "maybe"}),
            json!({"role": "assistant", "content": "hi", "prefix": 2}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"index": 1.5, "function": {"name": "f"}}
            ]}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"index": "1__0", "function": {"name": "f"}}
            ]}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"index": "abc", "function": {"name": "f"}}
            ]}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"function": {"name": ""}}
            ]}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"function": {"name": null}}
            ]}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"function": {"arguments": "{}"}}
            ]}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"type": "other", "function": {"name": "f"}}
            ]}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"function": {"name": "f", "arguments": [1, 2]}}
            ]}),
            json!({"role": "assistant", "content": "hi", "phase": "other"}),
            json!({"role": "user", "content": [{"type": "thinking", "thinking": "t"}]}),
        ] {
            assert!(!valid_message(&invalid, text_part), "{invalid}");
        }
    }
}
