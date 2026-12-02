//! Shared Jinja template context, kwargs validation, and message helpers for
//! model-specific renderers around Dynamo's formatters.

use std::collections::HashMap;

use dynamo_renderer::OAIChatLikeRequest;
use serde_json::Value;

use super::ModelReasoningHooks;
use super::pydantic_dump::normalize_tools;
use crate::py::py_truthy;
use crate::render::RenderError;
use crate::render::template::{ChatInput, template_reasoning_args};

/// `apply_chat_template` arguments SGLang passes itself: as kwargs they fail the
/// render with 400 (Python `ValueError` / `TypeError`).
const RESERVED_KWARGS: &[&str] = &[
    "add_generation_prompt",
    "continue_final_message",
    "conversation",
    "messages",
    "return_assistant_tokens_mask",
    "return_dict",
    "tokenize",
    "tools",
];

/// `apply_chat_template` flags that default to `False`: falsy, a kwarg is that
/// default, and the template never sees it.
const DEFAULT_FALSE_KWARGS: &[&str] = &["continue_final_message", "return_assistant_tokens_mask"];

/// `_validate_request`: reject a request-supplied `chat_template` override
/// before merging server defaults.
pub(super) fn reject_request_chat_template(request: &Value) -> Result<(), RenderError> {
    if request["chat_template_kwargs"]
        .get("chat_template")
        .is_some()
    {
        return Err(RenderError::Failed(
            "Request-supplied chat_template is not allowed.".into(),
        ));
    }
    Ok(())
}

/// The kwargs SGLang's Jinja models render with: request kwargs over request
/// effort, filled in by server defaults, rejecting reserved `apply_chat_template`
/// kwargs with 400 and declining server-default `chat_template` overrides.
pub(super) fn prepare_model_jinja_args(
    request: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
    hooks: ModelReasoningHooks,
) -> Result<HashMap<String, Value>, RenderError> {
    reject_request_chat_template(request)?;
    let (mut kwargs, effort) = template_reasoning_args(request, defaults, input, hooks)?;
    if input.format().is_none() {
        for key in DEFAULT_FALSE_KWARGS {
            if kwargs.get(*key).is_some_and(|value| !py_truthy(value)) {
                kwargs.remove(*key);
            }
        }
        if let Some(key) = RESERVED_KWARGS
            .iter()
            .find(|key| kwargs.contains_key(**key))
        {
            // Python's `apply_chat_template` rejects these rather than rendering a
            // different template, so this is a request error (400), not a decline.
            return Err(RenderError::Failed(format!("chat_template_kwargs.{key}")));
        }
        if kwargs.contains_key("chat_template") {
            return Err(RenderError::Declined(
                "chat_template_kwargs.chat_template".into(),
            ));
        }
    }
    // `render_jinja_template` raises unless `documents` iterates as dicts.
    if !valid_documents(kwargs.get("documents").unwrap_or(&Value::Null)) {
        return Err("chat_template_kwargs.documents must iterate as objects".into());
    }
    if let Some(effort) = effort {
        kwargs.entry("reasoning_effort".into()).or_insert(effort);
    }
    Ok(kwargs)
}

/// `_process_messages`: the request tools as `Tool.model_dump()` gives them; only
/// the named tool for a named `tool_choice`, and none for `"none"`.
pub(super) fn template_tools(
    request: &Value,
    input: ChatInput,
) -> Result<Option<Vec<Value>>, String> {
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
    let mut tools = normalize_tools(tools, input)?;
    if choice.is_object() {
        tools.retain(|tool| tool["function"]["name"] == choice["function"]["name"]);
    }
    Ok((!tools.is_empty()).then_some(tools))
}

/// Templates like GLM-5.3 and Qwen3.8 concatenate text parts directly, where
/// Dynamo joins them with newlines.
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
pub(crate) fn valid_documents(documents: &Value) -> bool {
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
pub(super) fn prints_unlike_python(value: &Value) -> bool {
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
    let source = config["chat_template"].to_string();
    let mut context = name.to_owned();
    while source.contains(&context) {
        context.push('_');
    }
    let bindings = bindings(&context);
    let wrap = |template: &mut Value| {
        if let Some(source) = template.as_str() {
            *template =
                format!("{{% if {context} is defined %}}{bindings}{{% endif +%}}{source}").into();
        }
    };
    match &mut config["chat_template"] {
        template @ Value::String(_) => wrap(template),
        Value::Array(templates) => {
            for templates in templates.iter_mut().filter_map(Value::as_object_mut) {
                templates.values_mut().for_each(wrap);
            }
        }
        _ => {}
    }
    context
}

/// The template context SGLang builds, as the request Dynamo renders.
pub(super) struct TemplateRequest {
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub args: HashMap<String, Value>,
    pub add_generation_prompt: bool,
}

impl OAIChatLikeRequest for TemplateRequest {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from_serialize(&self.messages)
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.as_ref().map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

/// The template context SGLang builds, as the request Dynamo renders: the
/// messages travel in `args` under the [`preserve_messages`] /
/// [`preserve_jinja_context`] key, so Dynamo's own `messages`, which the
/// wrapped template replaces, stay empty.
pub(crate) struct PreservedRequest {
    pub tools: Option<Vec<Value>>,
    pub args: HashMap<String, Value>,
    pub add_generation_prompt: bool,
}

impl OAIChatLikeRequest for PreservedRequest {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from(Vec::<minijinja::Value>::new())
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.as_ref().map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::{has_negative_zero, has_negative_zero_or_huge_int_float};

    #[test]
    fn huge_int_float_guard_catches_out_of_64bit_range_without_rejecting_normal_floats() {
        for declined in [
            "-0",
            "-0.0",
            r#"{"default": 123456789012345678901234567890}"#,
            r#"{"default": 18446744073709551616}"#,
            r#"{"default": -9223372036854775809}"#,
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
            r#"{"arguments": "{\"x\": 123456789012345678901234567890}"}"#,
        ] {
            let value: Value = serde_json::from_str(accepted).unwrap();
            assert!(
                !has_negative_zero_or_huge_int_float(&value),
                "expected accept for {accepted}"
            );
            assert!(!has_negative_zero(&value));
        }
    }
}
