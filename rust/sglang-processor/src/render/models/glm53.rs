//! GLM-5.3 prompts as SGLang's `serving_chat.py` renders them with the
//! checkpoint's Jinja template, on Dynamo's template formatter.

use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::{Value, json};

use super::pydantic_dump::{
    continues_final_message, engine_message, parse_tool_arguments, split_continuation,
};
use super::template_context::{
    ChatTemplateKwargMode, DefaultFalseKwargMode, KwargsPolicy, has_negative_zero, join_text_parts,
    prepare_model_jinja_args, render_model_jinja, template_tools,
};
use crate::render::RenderError;

const KWARGS_POLICY: KwargsPolicy = KwargsPolicy {
    chat_template: ChatTemplateKwargMode::DeclineAny,
    default_false: DefaultFalseKwargMode::AsReserved,
    fail_reserved: false,
    reject_context_tokens: false,
};

/// `template_detection._is_glm53`: GLM-4.5's prompt and tool-call format, with a
/// `Reasoning Effort:` header in place of the `enable_thinking` toggle.
pub(crate) fn is_glm53(template: &str) -> bool {
    [
        "[gMASK]<sop>",
        "Reasoning Effort:",
        "<tool_call>",
        "<arg_key>",
        "<arg_value>",
    ]
    .iter()
    .all(|text| template.contains(text))
        && !template.contains("enable_thinking")
}

/// Render an SGLang chat request body. Returns the prompt and the
/// `continue_final_message` prefix, which SGLang tokenizes separately.
pub(crate) fn render(
    formatter: &PromptFormatter,
    mut request: Value,
    defaults: &HashMap<String, Value>,
) -> Result<(String, String), RenderError> {
    let args = prepare_model_jinja_args(&request, defaults, KWARGS_POLICY, None)?;
    let tools = template_tools(&request, false)?;
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    let mut messages = messages
        .into_iter()
        .map(template_message)
        .collect::<Result<Vec<_>, _>>()?;
    let prefix = split_continuation(&mut messages, continues_final_message(&request)?);
    // `apply_chat_template` fails on an empty conversation.
    if messages.is_empty() {
        return Err("no messages to render".into());
    }
    messages.iter_mut().for_each(join_text_parts);
    if messages
        .iter()
        .chain(tools.iter().flatten())
        .any(has_negative_zero)
    {
        return Err(RenderError::Declined("-0".into()));
    }
    // The template strips assistant content, and Python also strips U+001C..U+001F;
    // drop once dynamo-renderer includes ai-dynamo/frontend-crates#395.
    if messages
        .iter()
        .any(|m| m["role"] == "assistant" && has_python_only_space(&m["content"]))
    {
        return Err(RenderError::Declined(
            "U+001C..U+001F in assistant content".into(),
        ));
    }
    let prompt = render_model_jinja(formatter, None, messages, tools, args)?;
    Ok((prompt, prefix))
}

/// The message SGLang's Jinja path hands the template: the pydantic dump without
/// null fields, string tool arguments parsed, and the content parts
/// `process_content_for_template_format` keeps.
fn template_message(message: Value) -> Result<Value, RenderError> {
    let mut message = engine_message(message);
    if let Some(fields) = message.as_object_mut() {
        // Only request tools reach the template; Dynamo rejects message-level ones.
        fields.remove("tools");
    }
    parse_tool_arguments(&mut message)?;
    if let Some(parts) = message["content"].as_array() {
        let parts = parts
            .iter()
            .map(|part| match part["type"].as_str() {
                Some("text") => Ok(json!({"type": "text", "text": part["text"]})),
                Some("tool_reference") => {
                    Ok(json!({"type": "tool_reference", "name": part["name"]}))
                }
                Some("thinking" | "reasoning") => {
                    Err(RenderError::Declined("thinking content parts".into()))
                }
                _ => Err(RenderError::Declined("GLM-5.3 media".into())),
            })
            .collect::<Result<Vec<_>, _>>()?;
        // `normalize_tool_content`: a tool result's text parts join with spaces.
        message["content"] =
            if message["role"] == "tool" && parts.iter().all(|p| p["type"] == "text") {
                let texts: Vec<_> = parts
                    .iter()
                    .filter_map(|part| part["text"].as_str())
                    .collect();
                texts.join(" ").into()
            } else {
                parts.into()
            };
    }
    Ok(message)
}

/// Whether `value` holds a character Python counts as whitespace and Rust does not.
fn has_python_only_space(value: &Value) -> bool {
    match value {
        Value::String(text) => text.chars().any(|c| ('\u{1c}'..='\u{1f}').contains(&c)),
        Value::Array(items) => items.iter().any(has_python_only_space),
        Value::Object(fields) => fields.values().any(has_python_only_space),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use crate::render::{ChatFormatter, TemplateError};

    /// GLM-5.3 is known by its template and always thinks; GLM-4.5's toggle is not GLM-5.3.
    #[test]
    fn template_selects_glm53() {
        let template = "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>";
        let formatter = ChatFormatter::from_tokenizer_config(&json!({"chat_template": template}));
        let formatter = formatter.unwrap();
        assert!(matches!(formatter, ChatFormatter::Glm53(_)));
        assert_eq!(
            formatter.resolve_thinking(&mut None, false, false),
            Some(true)
        );
        let glm45 = format!("{template}{{{{ enable_thinking }}}}");
        let formatter = ChatFormatter::from_tokenizer_config(&json!({"chat_template": glm45}));
        assert!(matches!(
            formatter.unwrap(),
            ChatFormatter::HuggingFace { .. }
        ));
    }

    #[test]
    fn deeply_nested_tool_arguments_fall_back() {
        let template = "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>";
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap();
        let nested = format!("{{\"a\": {}{}}}", "[".repeat(200), "]".repeat(200));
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
    fn off_effort_normalizes_to_none_in_model_jinja_context() {
        let template = "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>\
            {{ reasoning_effort }}|{{ thinking }}";
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap();
        let request = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "off",
        });
        let (prompt, _) = formatter
            .render_request(request, &HashMap::new())
            .unwrap();
        assert_eq!(
            prompt.into_text(),
            "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>none|False"
        );
    }
}
