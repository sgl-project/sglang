//! Shared Jinja template context, kwargs validation, and message helpers for
//! model-specific renderers around Dynamo's formatters.

use std::collections::HashMap;

use dynamo_renderer::{OAIChatLikeRequest, PromptFormatter};
use serde_json::Value;

use super::ModelReasoningHooks;
use super::pydantic_dump::normalize_tools;
use crate::py::py_truthy;
use crate::render::RenderError;
use crate::render::template::{
    ChatInput, explicit_jinja_continuation, finish_jinja_continuation, template_reasoning_args,
};

/// `apply_chat_template` arguments SGLang passes itself: as kwargs they fail the
/// render with 400 (Python `ValueError` / `TypeError`).
const RESERVED_KWARGS: &[&str] = &[
    "add_generation_prompt",
    "conversation",
    "messages",
    "return_dict",
    "tokenize",
    "tools",
];

/// `apply_chat_template` args that trigger Python tokenization/template overrides
/// or require Python fallback when present in `kwargs`.
const TOKENIZATION_KWARGS: &[&str] = &[
    "truncation",
    "max_length",
    "padding",
    "return_tensors",
    "tokenizer_kwargs",
];

/// Dynamo's own template context, which `chat_template_kwargs` cannot override
/// as they override `apply_chat_template`'s special tokens in Python.
const CONTEXT_TOKENS: &[&str] = &["bos_token", "eos_token", "unk_token"];

/// How `validate_jinja_kwargs` handles `TOKENIZATION_KWARGS`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::render) enum TokenizationKwargMode {
    /// Generic HF templates cannot tell whether Python's tokenizer has a lossy
    /// text round-trip (`apply_chat_template(tokenize=True)`), so decline them.
    Decline,
    /// Known non-lossy Jinja checkpoints call `apply_chat_template(tokenize=False)`,
    /// which consumes these parameters without exposing them to Jinja.
    Strip,
}

/// Validate `chat_template_kwargs` against `apply_chat_template`'s reserved kwargs,
/// continuation/mask flags, `documents`, template overrides, and tokenization args.
/// Returns whether `continue_final_message` was truthy in `kwargs`.
pub(in crate::render) fn validate_jinja_kwargs(
    request: &Value,
    defaults: &HashMap<String, Value>,
    kwargs: &mut HashMap<String, Value>,
    add_generation_prompt: bool,
    tokenization_kwargs: TokenizationKwargMode,
    reject_context_tokens: bool,
) -> Result<bool, RenderError> {
    if let Some(message) = request_chat_template_error(request, Some(defaults)) {
        return Err(RenderError::Failed(message.into()));
    }
    if let Some(key) = RESERVED_KWARGS
        .iter()
        .find(|key| kwargs.contains_key(**key))
    {
        return Err(RenderError::Failed(format!("chat_template_kwargs.{key}")));
    }
    let continuation = kwargs
        .remove("continue_final_message")
        .is_some_and(|value| py_truthy(&value));
    let mask = kwargs
        .remove("return_assistant_tokens_mask")
        .is_some_and(|value| py_truthy(&value));
    if continuation && (add_generation_prompt || mask) {
        return Err(RenderError::Failed(
            "continue_final_message is incompatible with add_generation_prompt or an assistant mask"
                .into(),
        ));
    }
    if mask {
        return Err(RenderError::Failed(
            "return_assistant_tokens_mask requires return_dict=True".into(),
        ));
    }
    // `render_jinja_template` raises unless `documents` iterates as dicts.
    if !valid_documents(kwargs.get("documents").unwrap_or(&Value::Null)) {
        return Err(RenderError::Failed(
            "chat_template_kwargs.documents must iterate as objects".into(),
        ));
    }
    if kwargs.contains_key("chat_template") {
        return Err(RenderError::Declined(
            "chat_template_kwargs.chat_template".into(),
        ));
    }
    match tokenization_kwargs {
        TokenizationKwargMode::Decline => {
            if let Some(key) = TOKENIZATION_KWARGS
                .iter()
                .find(|key| kwargs.contains_key(**key))
            {
                return Err(RenderError::Declined(format!("chat_template_kwargs.{key}")));
            }
        }
        TokenizationKwargMode::Strip => {
            for key in TOKENIZATION_KWARGS {
                kwargs.remove(*key);
            }
        }
    }
    if reject_context_tokens
        && let Some(key) = CONTEXT_TOKENS.iter().find(|key| kwargs.contains_key(**key))
    {
        return Err(RenderError::Declined(format!("chat_template_kwargs.{key}")));
    }
    Ok(continuation)
}

/// `serving_base.py::request_chat_template_error`: reject request-supplied
/// `chat_template` unless it equals `defaults["chat_template"]`.
pub(in crate::render) fn request_chat_template_error(
    request: &Value,
    defaults: Option<&HashMap<String, Value>>,
) -> Option<&'static str> {
    let value = request["chat_template_kwargs"]
        .as_object()?
        .get("chat_template")?;
    if defaults.and_then(|d| d.get("chat_template")) == Some(value) {
        return None;
    }
    Some("Request-supplied chat_template is not allowed.")
}

/// The kwargs SGLang's Jinja models render with: request kwargs over request
/// effort, filled in by server defaults, validated via `validate_jinja_kwargs`.
/// Returns `(args, kwargs_continue_final_message)`.
pub(super) fn prepare_model_jinja_args(
    request: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
    hooks: ModelReasoningHooks,
    reject_context_tokens: bool,
) -> Result<(HashMap<String, Value>, bool), RenderError> {
    let (mut kwargs, effort) = template_reasoning_args(request, defaults, hooks)?;
    let continuation = validate_jinja_kwargs(
        request,
        defaults,
        &mut kwargs,
        input.format().unwrap_or(true),
        TokenizationKwargMode::Strip,
        reject_context_tokens,
    )?;
    if let Some(effort) = effort {
        kwargs.entry("reasoning_effort".into()).or_insert(effort);
    }
    Ok((kwargs, continuation))
}

/// `_process_messages`: the request tools as `Tool.model_dump()` gives them; only
/// the named tool for a named `tool_choice`, and none for `"none"`.
pub(super) fn template_tools(
    request: &Value,
    input: ChatInput,
) -> Result<Option<Vec<Value>>, String> {
    let choice = &request["tool_choice"];
    let Some(raw_tools) = request["tools"]
        .as_array()
        .filter(|tools| !tools.is_empty())
    else {
        return Ok(None);
    };
    if choice == "none" {
        return Ok(None);
    }
    let mut tools = normalize_tools(raw_tools, input)?;
    if choice.is_object() {
        tools.retain(|tool| tool["function"]["name"] == choice["function"]["name"]);
    }
    Ok((!tools.is_empty()).then_some(tools))
}

/// Concatenate all-text content part lists directly; Dynamo joins them with newlines.
pub(super) fn join_text_parts(message: &mut Value) {
    if let Some(parts) = message["content"]
        .as_array()
        .filter(|parts| !parts.is_empty() && parts.iter().all(|part| part["type"] == "text"))
    {
        message["content"] = parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<String>()
            .into();
    }
}

/// `render_jinja_template`: Python iterates `documents` and requires each item
/// to be a dict, so only an empty string or object passes besides a list of objects.
fn valid_documents(documents: &Value) -> bool {
    match documents {
        Value::Null => true,
        Value::Array(items) => items.iter().all(Value::is_object),
        Value::String(text) => text.is_empty(),
        Value::Object(fields) => fields.is_empty(),
        Value::Bool(_) | Value::Number(_) => false,
    }
}

/// Whether `value` holds a negative zero: serde_json reads JSON `-0` as `-0.0`,
/// where the engine's orjson reads the integer `0`.
pub(super) fn has_negative_zero(value: &Value) -> bool {
    match value {
        Value::Number(number) => number
            .as_f64()
            .is_some_and(|f| f == 0.0 && f.is_sign_negative()),
        Value::Array(items) => items.iter().any(has_negative_zero),
        Value::Object(fields) => fields.values().any(has_negative_zero),
        _ => false,
    }
}

/// Whether a JSON text contains an integer literal (no `.`, `e`, or `E`) outside
/// `i64::MIN..=u64::MAX`, which Python `msgspec.json.decode` keeps as an exact
/// arbitrary-precision `int` while `serde_json::Value` coerces to `f64`.
fn json_has_huge_integer_literal(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                if bytes[i] == b'-' {
                    i += 1;
                }
                let mut is_float = false;
                while i < bytes.len() {
                    match bytes[i] {
                        b'0'..=b'9' => i += 1,
                        b'.' | b'e' | b'E' => {
                            is_float = true;
                            i += 1;
                            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                                i += 1;
                            }
                        }
                        _ => break,
                    }
                }
                if !is_float {
                    let token = &text[start..i];
                    if token != "-"
                        && token.parse::<i64>().is_err()
                        && token.parse::<u64>().is_err()
                    {
                        return true;
                    }
                }
            }
            _ => i += 1,
        }
    }
    false
}

/// Whether raw messages or tools contain `-0` or `>64-bit` JSON numbers in the
/// parsed request body that `serde_json` cannot match with Python.
pub(super) fn has_unrepresentable_raw_numbers(messages: &[Value], tools: Option<&[Value]>) -> bool {
    messages
        .iter()
        .chain(tools.into_iter().flatten())
        .any(has_negative_zero_or_huge_int_float)
}

/// Whether any assistant `tool_calls[].function.arguments` JSON string contains
/// a `>64-bit` integer literal that Python preserves as arbitrary-precision `int`.
pub(super) fn has_huge_integer_tool_arguments(messages: &[Value]) -> bool {
    messages
        .iter()
        .filter(|message| {
            message["role"]
                .as_str()
                .is_some_and(|role| role.eq_ignore_ascii_case("assistant"))
        })
        .filter_map(|message| message.get("tool_calls").and_then(Value::as_array))
        .flatten()
        .filter_map(|call| call.get("function")?.get("arguments")?.as_str())
        .any(json_has_huge_integer_literal)
}

/// Decline when raw numbers or parsed tool-argument `-0` values cannot match Python.
pub(super) fn decline_unrepresentable_numbers(
    had_raw: bool,
    messages: &[Value],
) -> Result<(), RenderError> {
    if had_raw || messages.iter().any(has_negative_zero) {
        return Err(RenderError::Declined("-0 or >64-bit integer".into()));
    }
    Ok(())
}

/// Whether `value` from the raw request body holds a number `serde_json` cannot
/// match with Python's Pydantic model: `-0` (parsed as `-0.0` where Python reads
/// `0`) or an `f64` outside `i64::MIN..=u64::MAX` (where `serde_json` coerces
/// >64-bit JSON integers to floats, while Python keeps arbitrary-precision `int`).
pub(super) fn has_negative_zero_or_huge_int_float(value: &Value) -> bool {
    match value {
        Value::Number(number) => {
            number.is_f64()
                && number.as_f64().is_some_and(|f| {
                    (f == 0.0 && f.is_sign_negative())
                        || f <= -9_223_372_036_854_775_808.0
                        || f >= 18_446_744_073_709_551_616.0
                })
        }
        Value::Array(items) => items.iter().any(has_negative_zero_or_huge_int_float),
        Value::Object(fields) => fields.values().any(has_negative_zero_or_huge_int_float),
        _ => false,
    }
}

/// Whether `value` holds a number Dynamo's serde_json prints unlike Python's
/// `json.dumps`: floats in exponent notation (`1e-06`, `1e+16`), integers
/// beyond 64 bits, and negative zero, which serde_json also reads from `-0`.
pub(in crate::render) fn prints_unlike_python(value: &Value) -> bool {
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

/// Dynamo's HF formatter rewrites message contents (joining text parts or
/// wrapping strings in lists). SGLang has already normalized them, so restore
/// that context immediately before evaluating the template. Generic callers
/// without this private context keep Dynamo's normal rendering path. Returns the
/// context key: `name`, lengthened until the template does not mention it.
pub(crate) fn preserve_messages(config: &mut Value, name: &str) -> String {
    wrap_context(config, name, |key| format!("{{% set messages = {key} %}}"))
}

/// The generic checkpoint context also replaces the three token variables
/// that Dynamo defines even when the tokenizer does not have those tokens.
pub(crate) fn preserve_jinja_context(config: &mut Value) -> String {
    wrap_context(config, "__sglang_chat_context", |key| {
        ["messages", "bos_token", "eos_token", "unk_token"]
            .iter()
            .map(|field| format!("{{% set {field} = {key}.{field} %}}"))
            .collect()
    })
}

fn wrap_context(config: &mut Value, name: &str, bindings: impl FnOnce(&str) -> String) -> String {
    let source = config["chat_template"].as_str().unwrap_or_default();
    let mut context = name.to_owned();
    while source.contains(&context) {
        context.push('_');
    }
    let bindings = bindings(&context);
    if let Some(source) = config["chat_template"].as_str() {
        config["chat_template"] =
            format!("{{% if {context} is defined %}}{bindings}{{% endif +%}}{source}").into();
    }
    context
}

/// Render a model-specific Jinja prompt with optional preserved message context
/// and Transformers `continue_final_message` handling.
pub(super) fn render_model_jinja(
    formatter: &PromptFormatter,
    message_context: Option<&str>,
    mut messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    mut args: HashMap<String, Value>,
    format: Option<bool>,
    kwargs_continuation: bool,
) -> Result<String, RenderError> {
    let final_text = explicit_jinja_continuation(format, kwargs_continuation, &mut messages)?;
    let add_generation_prompt = format.unwrap_or(true);
    let PromptFormatter::OAI(formatter) = formatter;
    let mut prompt = match message_context {
        Some(context) => {
            args.insert(context.into(), Value::Array(messages));
            formatter.render(&BorrowedTemplateRequest {
                messages: &[],
                tools: tools.as_deref(),
                args: &args,
                add_generation_prompt,
            })
        }
        None => formatter.render(&BorrowedTemplateRequest {
            messages: &messages,
            tools: tools.as_deref(),
            args: &args,
            add_generation_prompt,
        }),
    }
    .map_err(|error| format!("{error:#}"))?;
    finish_jinja_continuation(&mut prompt, final_text)?;
    Ok(prompt)
}

/// Borrowed template request for Dynamo's Jinja formatter. When messages travel
/// in `args` under a [`preserve_messages`] / [`preserve_jinja_context`] key, pass `messages: &[]`.
pub(in crate::render) struct BorrowedTemplateRequest<'a> {
    pub messages: &'a [Value],
    pub tools: Option<&'a [Value]>,
    pub args: &'a HashMap<String, Value>,
    pub add_generation_prompt: bool,
}

impl OAIChatLikeRequest for BorrowedTemplateRequest<'_> {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from_serialize(self.messages)
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(self.args)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{
        has_huge_integer_tool_arguments, has_negative_zero, has_negative_zero_or_huge_int_float,
        json_has_huge_integer_literal,
    };

    #[test]
    fn huge_int_float_guard_catches_out_of_64bit_range_without_rejecting_normal_floats() {
        for declined in [
            "-0",
            "-0.0",
            r#"{"default": 18446744073709551616}"#,
            r#"{"default": -9223372036854775809}"#,
            "-9223372036854775808.0",
            "18446744073709551615.0",
            "1e20",
        ] {
            let value: Value = serde_json::from_str(declined).unwrap();
            assert!(
                has_negative_zero_or_huge_int_float(&value),
                "expected decline for {declined}"
            );
        }
        for accepted in [
            "0",
            "0.0",
            "1e-06",
            "1e+16",
            "-9223372036854775808",
            "18446744073709551615",
        ] {
            let value: Value = serde_json::from_str(accepted).unwrap();
            assert!(
                !has_negative_zero_or_huge_int_float(&value),
                "expected accept for {accepted}"
            );
            assert!(!has_negative_zero(&value));
        }

        // Stringified assistant tool arguments decline >64-bit integer literals
        // (Python `msgspec.json.decode` keeps exact `int`) while allowing float
        // literals (`1e20`) and quoted strings.
        assert!(json_has_huge_integer_literal(
            r#"{"x": 123456789012345678901234567890}"#
        ));
        assert!(json_has_huge_integer_literal(
            r#"{"x": -9223372036854775809}"#
        ));
        assert!(!json_has_huge_integer_literal(
            r#"{"x": 1e20, "y": "123456789012345678901234567890"}"#
        ));
        assert!(!json_has_huge_integer_literal(
            r#"{"x": 18446744073709551615}"#
        ));
        let huge_msg = json!({
            "role": "assistant",
            "tool_calls": [{"function": {"name": "foo", "arguments": r#"{"x": 123456789012345678901234567890}"#}}]
        });
        assert!(has_huge_integer_tool_arguments(&[huge_msg]));
        let float_msg = json!({
            "role": "assistant",
            "tool_calls": [{"function": {"name": "foo", "arguments": r#"{"x": 1e20}"#}}]
        });
        assert!(!has_huge_integer_tool_arguments(&[float_msg]));
    }
}
