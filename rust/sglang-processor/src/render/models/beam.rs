use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::Value;

use super::pydantic_dump::{continues_final_message, engine_message, parse_tool_arguments};
use super::template_context::{
    ChatTemplateKwargMode, DefaultFalseKwargMode, KwargsPolicy, has_negative_zero,
    prepare_model_jinja_args, render_model_jinja, template_tools,
};
use crate::render::RenderError;
use crate::render::media::is_media_part_type;

const KWARGS_POLICY: KwargsPolicy = KwargsPolicy {
    chat_template: ChatTemplateKwargMode::RejectRequestDeclineDefault,
    default_false: DefaultFalseKwargMode::AsReserved,
    fail_reserved: false,
    reject_context_tokens: true,
};

pub(crate) fn is_beam(template: &str) -> bool {
    template.contains("<|channel|>") && template.contains("<rfl:parameter")
}

pub(crate) fn render(
    formatter: &PromptFormatter,
    message_context: &str,
    mut request: Value,
    defaults: &HashMap<String, Value>,
) -> Result<(String, String), RenderError> {
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    if messages.is_empty() {
        return Err("Messages cannot be empty.".into());
    }
    let continuing = continues_final_message(&request)?;
    let args = prepare_model_jinja_args(&request, defaults, KWARGS_POLICY, None)?;
    let tools = template_tools(&request, true)?;
    let mut messages = prepare_messages(messages)?;
    let prefix = split_beam_continuation(&mut messages, continuing);
    if messages.is_empty() {
        return Err("no messages to render".into());
    }
    if messages
        .iter()
        .chain(tools.iter().flatten())
        .any(has_negative_zero)
    {
        return Err(RenderError::Declined("-0".into()));
    }
    let prompt = render_model_jinja(formatter, Some(message_context), messages, tools, args)?;
    Ok((prompt, prefix))
}

fn prepare_messages(messages: Vec<Value>) -> Result<Vec<Value>, RenderError> {
    let mut messages: Vec<Value> = messages.into_iter().map(engine_message).collect();
    for message in &mut messages {
        parse_tool_arguments(message)?;
    }
    messages.into_iter().map(template_message).collect()
}

fn split_beam_continuation(messages: &mut Vec<Value>, continuing: bool) -> String {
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
    if last["reasoning_content"].is_null() {
        *last = serde_json::json!({"role": "user", "content": content});
    }
    String::new()
}

fn template_message(mut message: Value) -> Result<Value, RenderError> {
    let keep_tools = message["role"].as_str().is_some_and(|role| {
        role.eq_ignore_ascii_case("root")
            || role.eq_ignore_ascii_case("system")
            || role.eq_ignore_ascii_case("developer")
    });
    if !(keep_tools && message.get("tools").is_some_and(Value::is_array))
        && let Some(fields) = message.as_object_mut()
    {
        fields.remove("tools");
    }
    let Some(parts) = message["content"].as_array() else {
        return Ok(message);
    };
    let mut texts = Vec::new();
    for part in parts {
        match part["type"].as_str() {
            Some("text" | "input_text") => {
                if let Some(text) = part["text"].as_str() {
                    texts.push(text);
                }
            }
            Some(kind) if is_media_part_type(kind) => {
                return Err(RenderError::Declined("Beam media".into()));
            }
            Some("thinking" | "reasoning") => {
                return Err(RenderError::Declined("thinking content parts".into()));
            }
            _ => {}
        }
    }
    message["content"] = texts.join(" ").into();
    Ok(message)
}
