//! Shared Jinja template context, kwargs validation, and message helpers for
//! model-specific renderers around Dynamo's formatters.

use std::collections::HashMap;

use dynamo_renderer::{OAIChatLikeRequest, PromptFormatter};
use serde_json::Value;

use super::pydantic_dump::normalize_tools;
use crate::chat_protocol::pydantic_bool;
use crate::reasoning::{normalized_request_effort, requested_thinking};
use crate::render::RenderError;

/// `apply_chat_template` arguments SGLang passes itself.
pub(super) const RESERVED_KWARGS: &[&str] = &[
    "add_generation_prompt",
    "chat_template",
    "continue_final_message",
    "conversation",
    "messages",
    "return_assistant_tokens_mask",
    "return_dict",
    "tokenize",
    "tools",
];

/// `apply_chat_template` flags that default to `False`.
pub(super) const DEFAULT_FALSE_KWARGS: &[&str] =
    &["continue_final_message", "return_assistant_tokens_mask"];

/// Dynamo's own template context, which `chat_template_kwargs` cannot override
/// as they override `apply_chat_template`'s special tokens in Python.
pub(super) const CONTEXT_TOKENS: &[&str] = &["bos_token", "eos_token", "unk_token"];

pub(super) fn decline_reserved_kwargs(
    kwargs: &mut HashMap<String, Value>,
) -> Result<(), RenderError> {
    if let Some(key) = RESERVED_KWARGS
        .iter()
        .find(|key| kwargs.contains_key(**key))
    {
        return Err(RenderError::Declined(format!("chat_template_kwargs.{key}")));
    }
    Ok(())
}

/// The kwargs SGLang's Jinja models render with: the request's, over its
/// effort, filled in by the server's defaults.
pub(super) fn prepare_model_jinja_args(
    request: &Value,
    defaults: &HashMap<String, Value>,
    validate_kwargs: impl FnOnce(&mut HashMap<String, Value>) -> Result<(), RenderError>,
) -> Result<HashMap<String, Value>, RenderError> {
    prepare_model_jinja_args_with_normalizer(request, defaults, |_, _| {}, validate_kwargs)
}

/// Like [`prepare_model_jinja_args`], with a model-specific normalizer run on
/// the request's own kwargs and again after non-empty server defaults fill in.
pub(super) fn prepare_model_jinja_args_with_normalizer(
    request: &Value,
    defaults: &HashMap<String, Value>,
    mut normalize_kwargs: impl FnMut(&mut HashMap<String, Value>, &mut Option<Value>),
    validate_kwargs: impl FnOnce(&mut HashMap<String, Value>) -> Result<(), RenderError>,
) -> Result<HashMap<String, Value>, RenderError> {
    let mut kwargs: HashMap<String, Value> = match &request["chat_template_kwargs"] {
        Value::Null => HashMap::new(),
        Value::Object(kwargs) => kwargs.clone().into_iter().collect(),
        _ => return Err("chat_template_kwargs must be an object".into()),
    };
    // `normalize_reasoning_inputs`.
    if let Some(thinking) = requested_thinking(request) {
        kwargs.entry("thinking".into()).or_insert(thinking.into());
        kwargs
            .entry("enable_thinking".into())
            .or_insert(thinking.into());
    }
    let request_effort = normalized_request_effort(request)?;
    // `_convert_to_internal_request`: the kwargs effort replaces the request's.
    let mut effort = kwargs
        .remove("reasoning_effort")
        .filter(|effort| !effort.is_null())
        .or(request_effort);
    normalize_kwargs(&mut kwargs, &mut effort);
    if !defaults.is_empty() {
        // `_process_messages`: the defaults fill in the kwargs, and a default effort
        // stands in for a missing one.
        for (key, value) in defaults {
            kwargs.entry(key.clone()).or_insert_with(|| value.clone());
        }
        if effort.is_none() {
            effort = kwargs
                .get("reasoning_effort")
                .filter(|effort| !effort.is_null())
                .cloned();
        }
        normalize_kwargs(&mut kwargs, &mut effort);
    }
    validate_kwargs(&mut kwargs)?;
    // `render_jinja_template` raises unless `documents` iterates as dicts.
    if !valid_documents(kwargs.get("documents").unwrap_or(&Value::Null)) {
        return Err("chat_template_kwargs.documents must iterate as objects".into());
    }
    // `_apply_jinja_template`: the kwargs override the effort, a default one included.
    let mut args: HashMap<String, Value> = effort
        .map(|effort| ("reasoning_effort".to_owned(), effort))
        .into_iter()
        .collect();
    args.extend(kwargs);
    Ok(args)
}

/// `_process_messages`: the request tools as `Tool.model_dump()` gives them; only
/// the named tool for a named `tool_choice`, and none for `"none"`.
pub(super) fn template_tools(
    request: &Value,
    include_tool_fields: bool,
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
    let mut tools = normalize_tools(raw_tools)?;
    if include_tool_fields {
        for (dump, tool) in tools.iter_mut().zip(raw_tools) {
            // `Tool._serialize` drops an unset `defer_loading`, null included.
            if let Some(defer) = tool.get("defer_loading").filter(|v| !v.is_null()) {
                dump["defer_loading"] = pydantic_bool(defer)?.into();
            }
            // `Tool.type` is any string, dumped as sent.
            if let Some(kind) = tool.get("type").filter(|kind| kind.is_string()) {
                dump["type"] = kind.clone();
            }
        }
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

pub(super) fn render_model_jinja(
    formatter: &PromptFormatter,
    message_context: Option<&str>,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    mut args: HashMap<String, Value>,
) -> Result<String, RenderError> {
    let PromptFormatter::OAI(formatter) = formatter;
    let messages = match message_context {
        Some(context) => {
            args.insert(context.into(), Value::Array(messages));
            Vec::new()
        }
        None => messages,
    };
    formatter
        .render(&TemplateRequest {
            messages,
            tools,
            args,
        })
        .map_err(|error| RenderError::Failed(format!("{error:#}")))
}

/// Dynamo's HF formatter rewrites message contents (joining text parts or
/// wrapping strings in lists). SGLang has already normalized them, so restore
/// that context immediately before evaluating the template. Generic callers
/// without this private context keep Dynamo's normal rendering path. Returns the
/// context key: `name`, lengthened until the template does not mention it.
pub(crate) fn preserve_messages(config: &mut Value, name: &str) -> String {
    let source = config["chat_template"].to_string();
    let mut context = name.to_owned();
    while source.contains(&context) {
        context.push('_');
    }
    let wrap = |template: &mut Value| {
        if let Some(source) = template.as_str() {
            *template = format!(
                "{{% if {context} is defined %}}{{% set messages = {context} %}}{{% endif +%}}{source}"
            )
            .into();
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
struct TemplateRequest {
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    args: HashMap<String, Value>,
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
        true
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{has_negative_zero, prints_unlike_python, template_tools, valid_documents};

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
        let stripped = template_tools(&req, false).unwrap().unwrap();
        assert_eq!(stripped.len(), 2);
        assert_eq!(stripped[0]["type"], "function");
        assert!(stripped[0].get("defer_loading").is_none());

        let preserved = template_tools(&req, true).unwrap().unwrap();
        assert_eq!(preserved[0]["type"], "custom");
        assert_eq!(preserved[0]["defer_loading"], true);

        let mut none_choice = req.clone();
        none_choice["tool_choice"] = json!("none");
        assert_eq!(template_tools(&none_choice, true).unwrap(), None);

        let mut named_choice = req;
        named_choice["tool_choice"] = json!({"type": "function", "function": {"name": "b"}});
        let narrowed = template_tools(&named_choice, true).unwrap().unwrap();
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
}
