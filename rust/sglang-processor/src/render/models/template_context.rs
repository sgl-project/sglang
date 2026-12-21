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
    use std::collections::HashMap;

    use serde_json::{Value, json};

    use super::{
        has_negative_zero, has_negative_zero_or_huge_int_float, prints_unlike_python,
        template_tools, valid_documents,
    };
    use crate::render::{ChatFormatter, TemplateError};

    #[test]
    fn template_tools_respects_tool_fields_flag_and_tool_choice() {
        let req = json!({
            "tools": [
                {
                    "type": "custom",
                    "defer_loading": "true",
                    "function": {"name": "a", "parameters": {"type": "object"}}
                },
                {
                    "type": "function",
                    "function": {"name": "b", "parameters": {"type": "object"}}
                }
            ]
        });
        let dumped = template_tools(&req, super::ChatInput::Chat)
            .unwrap()
            .unwrap();
        assert_eq!(dumped.len(), 2);
        assert_eq!(dumped[0]["type"], "custom");
        assert_eq!(dumped[0]["defer_loading"], true);

        let mut none_choice = req.clone();
        none_choice["tool_choice"] = json!("none");
        assert_eq!(
            template_tools(&none_choice, super::ChatInput::Chat).unwrap(),
            None
        );

        let mut named_choice = req;
        named_choice["tool_choice"] = json!({"type": "function", "function": {"name": "b"}});
        let narrowed = template_tools(&named_choice, super::ChatInput::Chat)
            .unwrap()
            .unwrap();
        assert_eq!(narrowed.len(), 1);
        assert_eq!(narrowed[0]["function"]["name"], "b");
    }

    #[test]
    fn valid_documents_and_numeric_guards_match_python_boundaries() {
        for valid in [
            json!(null),
            json!([]),
            json!([{"title": "a"}]),
            json!(""),
            json!({}),
        ] {
            assert!(valid_documents(&valid), "expected valid documents: {valid}");
        }
        for invalid in [
            json!("x"),
            json!({"a": 1}),
            json!(1),
            json!(true),
            json!(["x"]),
        ] {
            assert!(
                !valid_documents(&invalid),
                "expected invalid documents: {invalid}"
            );
        }

        for neg_zero in [json!(-0.0), json!([-0.0]), json!({"k": -0.0})] {
            assert!(has_negative_zero(&neg_zero), "expected -0.0: {neg_zero}");
        }
        for not_neg_zero in [json!(0), json!(0.0), json!(1.5), json!("0")] {
            assert!(
                !has_negative_zero(&not_neg_zero),
                "unexpected -0.0: {not_neg_zero}"
            );
        }

        for prints_same in [json!(0), json!(0.0), json!(1e-4), json!(9.99e15)] {
            assert!(
                !prints_unlike_python(&prints_same),
                "expected Python-identical formatting: {prints_same}"
            );
        }
        for prints_diff in [json!(-0.0), json!(9.9e-5), json!(1e16), json!([1e16])] {
            assert!(
                prints_unlike_python(&prints_diff),
                "expected Python-divergent formatting: {prints_diff}"
            );
        }
    }

    #[test]
    fn huge_int_float_guard_catches_out_of_64bit_range_without_rejecting_normal_floats() {
        for declined in [
            "-0",
            "-0.0",
            r#"{"default": 123456789012345678901234567890}"#,
            r#"{"default": 18446744073709551616}"#,
            r#"{"default": -9223372036854775809}"#,
            "[18446744073709551616]",
            "[1, [-9223372036854775809]]",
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
            "1e+18",
            "-9223372036854774784.0",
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

    #[test]
    fn all_four_model_renderers_decline_over_64bit_integers_and_accept_u64_max() {
        let formatters = [
            (
                "glm53",
                ChatFormatter::from_tokenizer_config(&json!({
                    "chat_template": "{# [gMASK]<sop> Reasoning Effort: <tool_call> <arg_key> <arg_value> #}{{ messages[0].content }}"
                }))
                .unwrap(),
            ),
            (
                "minimax_m3",
                ChatFormatter::from_tokenizer_config_with_type(
                    &json!({"chat_template": "{{ messages[0].content }}"}),
                    Some("minimax_m3_vl"),
                )
                .unwrap(),
            ),
            (
                "qwen38",
                ChatFormatter::from_tokenizer_config(&json!({
                    "chat_template": "{# <|im_start|> <function= <parameter= preserve_thinking Reasoning effort is set to #}{{ messages[0].content }}"
                }))
                .unwrap(),
            ),
            (
                "step3p5",
                ChatFormatter::from_tokenizer_config(&json!({
                    "chat_template": "{# <|im_start|>tool_response <im_patch> <function= <parameter= image #}{{ messages[0].content }}"
                }))
                .unwrap(),
            ),
        ];
        assert!(matches!(formatters[0].1, ChatFormatter::Glm53 { .. }));
        assert!(matches!(formatters[1].1, ChatFormatter::MiniMaxM3 { .. }));
        assert!(matches!(formatters[2].1, ChatFormatter::Qwen38 { .. }));
        assert!(matches!(formatters[3].1, ChatFormatter::Step3p5 { .. }));

        let defaults = HashMap::new();
        for (name, formatter) in &formatters {
            for huge in ["18446744073709551616", "-9223372036854775809"] {
                let req: Value = serde_json::from_str(&format!(
                    r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","properties":{{"n":{{"type":"integer","default":{huge}}}}}}}}}}}]}}"#
                ))
                .unwrap();
                assert!(
                    matches!(
                        formatter.render_request(req, &defaults),
                        Err(TemplateError::NeedsRenderFallback { ref message })
                            if message == "-0 or >64-bit integer"
                    ),
                    "{name} must decline >64-bit integer {huge}"
                );
            }

            let u64_max: Value = serde_json::from_str(
                r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"n":{"type":"integer","default":18446744073709551615}}}}}]}"#,
            )
            .unwrap();
            let (prompt, _) = formatter.render_request(u64_max, &defaults).unwrap();
            assert_eq!(prompt.into_text(), "hi", "{name} should accept u64::MAX");
        }
    }
}
