//! Shared Jinja template context, kwargs validation, and message helpers for
//! model-specific renderers around Dynamo's `HfJinjaRenderer`.

use std::collections::HashMap;
use std::sync::Arc;

use dynamo_renderer::{ChatTemplate, ContextMixins, HfJinjaRenderer};
use serde_json::{Map, Value};

use super::ModelReasoningHooks;
use super::pydantic_dump::{normalize_tools, split_jinja_continuation};
use crate::py::py_truthy;
use crate::render::template::{ChatInput, template_reasoning_args};
use crate::render::{RenderError, TemplateError};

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

/// `tokenizer_config.json` special tokens seeded into raw Jinja contexts when
/// not explicitly overridden by `chat_template_kwargs`.
const CONFIG_SPECIAL_TOKENS: &[&str] = &[
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "cls_token",
    "sep_token",
    "mask_token",
    "additional_special_tokens",
];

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
pub(in crate::render) fn validate_jinja_kwargs(
    request: &Value,
    defaults: &HashMap<String, Value>,
    kwargs: &mut HashMap<String, Value>,
    add_generation_prompt: bool,
    tokenization_kwargs: TokenizationKwargMode,
) -> Result<(), RenderError> {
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
    if continuation {
        return Err(RenderError::Declined(
            "chat_template_kwargs.continue_final_message".into(),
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
    Ok(())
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
pub(super) fn prepare_model_jinja_args(
    request: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
    hooks: ModelReasoningHooks,
) -> Result<HashMap<String, Value>, RenderError> {
    let (mut kwargs, effort) = template_reasoning_args(request, defaults, hooks)?;
    validate_jinja_kwargs(
        request,
        defaults,
        &mut kwargs,
        input.format().unwrap_or(true),
        TokenizationKwargMode::Strip,
    )?;
    if let Some(effort) = effort {
        kwargs.entry("reasoning_effort".into()).or_insert(effort);
    }
    Ok(kwargs)
}

/// `_process_messages`: the request tools as `Tool.model_dump()` gives them; only
/// the named tool for a named `tool_choice`, and none for `"none"`.
/// Validates every tool entry before checking `tool_choice == "none"`.
pub(in crate::render) fn template_tools(
    request: &Value,
    input: ChatInput,
) -> Result<Option<Vec<Value>>, String> {
    let Some(raw_tools) = request["tools"]
        .as_array()
        .filter(|tools| !tools.is_empty())
    else {
        return Ok(None);
    };
    let mut tools = normalize_tools(raw_tools, input)?;
    let choice = &request["tool_choice"];
    if choice == "none" {
        return Ok(None);
    }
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

/// Split `continue_final_message` off `messages`, declining when images
/// accompany a continuation and rejecting conversations left empty.
pub(super) fn split_non_empty_continuation(
    messages: &mut Vec<Value>,
    continuing: bool,
    format: Option<bool>,
    rendered_images: usize,
) -> Result<String, RenderError> {
    let prefix = split_jinja_continuation(messages, continuing, format);
    if rendered_images > 0 && !prefix.is_empty() {
        return Err(RenderError::Declined(
            "images with continue_final_message".into(),
        ));
    }
    // `apply_chat_template` fails on an empty conversation.
    if messages.is_empty() {
        return Err("no messages to render".into());
    }
    Ok(prefix)
}

/// Optional multimodal placeholder check for `RawJinja::render_checked`.
#[derive(Clone, Copy)]
pub(super) struct ImagePlaceholderCheck {
    pub(super) placeholder: &'static str,
    pub(super) expected: usize,
}

fn contains_placeholder(value: &Value, placeholder: &str) -> bool {
    match value {
        Value::String(text) => text.contains(placeholder),
        Value::Array(items) => items
            .iter()
            .any(|item| contains_placeholder(item, placeholder)),
        Value::Object(fields) => fields.iter().any(|(key, value)| {
            key.contains(placeholder) || contains_placeholder(value, placeholder)
        }),
        _ => false,
    }
}

/// Decline when normalized `messages`, `tools`, or `args` contain `-0` or a
/// number outside 64-bit integer range (`serde_json` coerces >64-bit JSON
/// integers to floats without `arbitrary_precision`, and `HfJinjaRenderer`
/// rejects >128-bit integers or non-finite floats). Run after message
/// normalization and continuation splitting so stripped fields never trigger
/// false declines.
fn decline_unrepresentable_numbers(
    messages: &[Value],
    tools: Option<&[Value]>,
    args: &HashMap<String, Value>,
) -> Result<(), RenderError> {
    if messages
        .iter()
        .chain(tools.into_iter().flatten())
        .chain(args.values())
        .any(has_negative_zero_or_huge_int_float)
    {
        return Err(RenderError::Declined("-0 or >64-bit integer".into()));
    }
    Ok(())
}

/// Whether `value` from the raw request body holds a number `serde_json` cannot
/// match with Python's Pydantic model: `-0` (parsed as `-0.0` where Python reads
/// `0`), an integer or non-finite float outside 64-bit range (including under
/// `serde_json/arbitrary_precision`), or an `f64` outside `i64::MIN..=u64::MAX`.
fn has_negative_zero_or_huge_int_float(value: &Value) -> bool {
    match value {
        Value::Number(number) => {
            (!number.is_i64() && !number.is_u64() && !number.is_f64())
                || number.as_f64().is_some_and(|f| {
                    (f == 0.0 && f.is_sign_negative())
                        || (number.is_f64()
                            && (f <= -9_223_372_036_854_775_808.0
                                || f >= 18_446_744_073_709_551_616.0))
                })
        }
        Value::Array(items) => items.iter().any(has_negative_zero_or_huge_int_float),
        Value::Object(fields) => fields.values().any(has_negative_zero_or_huge_int_float),
        _ => false,
    }
}

/// Whether `value` holds a number Dynamo's serde_json prints unlike Python's
/// `json.dumps`: floats in exponent notation (`1e-06`, `1e+16`), integers
/// beyond 64 bits (including under `serde_json/arbitrary_precision`), and
/// negative zero, which serde_json also reads from `-0`.
pub(in crate::render) fn prints_unlike_python(value: &Value) -> bool {
    match value {
        Value::Number(number) => {
            (!number.is_i64() && !number.is_u64() && !number.is_f64())
                || number.as_f64().is_some_and(|f| {
                    (f == 0.0 && f.is_sign_negative())
                        || (number.is_f64() && f != 0.0 && !(1e-4..1e16).contains(&f.abs()))
                })
        }
        Value::Array(items) => items.iter().any(prints_unlike_python),
        Value::Object(fields) => fields.values().any(prints_unlike_python),
        _ => false,
    }
}

/// Compiled HF Jinja renderer paired with the checkpoint's default special
/// tokens, rendering caller-owned JSON contexts without Dynamo's OpenAI
/// request rewrites.
#[derive(Clone)]
pub struct RawJinja {
    renderer: Arc<HfJinjaRenderer>,
    special_tokens: Arc<HashMap<String, Value>>,
}

impl RawJinja {
    pub(in crate::render) fn new(
        template: &ChatTemplate,
        config: &Value,
    ) -> Result<Self, TemplateError> {
        let renderer =
            HfJinjaRenderer::new(template, ContextMixins::default()).map_err(|error| {
                TemplateError::Renderer {
                    message: error.to_string(),
                }
            })?;
        let special_tokens = CONFIG_SPECIAL_TOKENS
            .iter()
            .filter_map(|key| {
                config
                    .get(*key)
                    .filter(|value| !value.is_null())
                    .map(|value| ((*key).to_owned(), value.clone()))
            })
            .collect();
        Ok(Self {
            renderer: Arc::new(renderer),
            special_tokens: Arc::new(special_tokens),
        })
    }

    pub(in crate::render) fn build_context(
        &self,
        messages: Vec<Value>,
        tools: Option<Vec<Value>>,
        args: HashMap<String, Value>,
        add_generation_prompt: bool,
    ) -> Value {
        let mut context: Map<String, Value> = args.into_iter().collect();
        for (key, value) in self.special_tokens.as_ref() {
            context.entry(key.clone()).or_insert_with(|| value.clone());
        }
        context.insert("messages".into(), Value::Array(messages));
        context.insert("tools".into(), tools.map_or(Value::Null, Value::Array));
        context.insert(
            "add_generation_prompt".into(),
            Value::Bool(add_generation_prompt),
        );
        Value::Object(context)
    }

    pub(in crate::render) fn render_context(&self, context: &Value) -> Result<String, RenderError> {
        self.renderer
            .render_raw_context("default", context)
            .map_err(|error| RenderError::Failed(format!("{error:#}")))
    }

    /// Render a model Jinja request after declining unrepresentable numbers
    /// and verifying optional multimodal image placeholders against spoofed
    /// inputs and mismatched rendered counts.
    pub(super) fn render_checked(
        &self,
        messages: Vec<Value>,
        tools: Option<Vec<Value>>,
        args: HashMap<String, Value>,
        add_generation_prompt: bool,
        image_check: Option<ImagePlaceholderCheck>,
    ) -> Result<String, RenderError> {
        decline_unrepresentable_numbers(&messages, tools.as_deref(), &args)?;
        if let Some(check) = image_check
            && (messages
                .iter()
                .chain(tools.iter().flatten())
                .any(|value| contains_placeholder(value, check.placeholder))
                || args.iter().any(|(key, value)| {
                    key.contains(check.placeholder)
                        || contains_placeholder(value, check.placeholder)
                }))
        {
            return Err(RenderError::Declined(
                "text that spells the image placeholder".into(),
            ));
        }
        let context = self.build_context(messages, tools, args, add_generation_prompt);
        let prompt = self.render_context(&context)?;
        if let Some(check) = image_check
            && prompt.matches(check.placeholder).count() != check.expected
        {
            return Err(RenderError::Declined(
                "image placeholders that do not match the images".into(),
            ));
        }
        Ok(prompt)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::has_negative_zero_or_huge_int_float;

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
        }
    }
}
