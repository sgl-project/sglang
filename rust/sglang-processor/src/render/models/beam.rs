use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::Value;

use super::pydantic_dump::{
    continues_final_message, engine_message, parse_tool_arguments, split_jinja_continuation,
    tool_model_dump,
};
use super::template_context::{
    decline_unrepresentable_numbers, prepare_model_jinja_args, render_model_jinja, template_tools,
};
use crate::chat_protocol::is_media_part_type;
use crate::render::RenderError;
use crate::render::template::ChatInput;

pub(crate) fn is_beam(template: &str) -> bool {
    template.contains("<|channel|>") && template.contains("<rfl:parameter")
}

pub(crate) fn render(
    formatter: &PromptFormatter,
    message_context: &str,
    request: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
) -> Result<(String, String), RenderError> {
    let format = input.format();
    let Some(messages) = request["messages"].as_array() else {
        return Err("messages must be an array".into());
    };
    if messages.is_empty() {
        return Err("Messages cannot be empty.".into());
    }
    let continuing = continues_final_message(request)?;
    let args = prepare_model_jinja_args(request, defaults, input, Default::default(), true)?;
    let tools = template_tools(request, input)?;
    let mut messages = prepare_messages(messages, input)?;
    let prefix = split_jinja_continuation(&mut messages, continuing, format);
    if messages.is_empty() {
        return Err("no messages to render".into());
    }
    decline_unrepresentable_numbers(&messages, tools.as_deref())?;
    let prompt = render_model_jinja(
        formatter,
        Some(message_context),
        messages,
        tools,
        args,
        format,
    )?;
    Ok((prompt, prefix))
}

fn prepare_messages(messages: &[Value], input: ChatInput) -> Result<Vec<Value>, RenderError> {
    let mut messages: Vec<Value> = messages
        .iter()
        .map(engine_message)
        .collect::<Result<_, _>>()?;
    for message in &mut messages {
        parse_tool_arguments(message)?;
    }
    messages
        .into_iter()
        .map(|message| template_message(message, input))
        .collect()
}

fn template_message(mut message: Value, input: ChatInput) -> Result<Value, RenderError> {
    let keep_tools = message["role"].as_str().is_some_and(|role| {
        role.eq_ignore_ascii_case("root")
            || role.eq_ignore_ascii_case("system")
            || role.eq_ignore_ascii_case("developer")
    });
    if keep_tools {
        if let Some(tools) = message.get_mut("tools").and_then(Value::as_array_mut) {
            for tool in tools.iter_mut() {
                *tool = tool_model_dump(tool, input)?;
            }
        } else if let Some(fields) = message.as_object_mut() {
            fields.remove("tools");
        }
    } else if let Some(fields) = message.as_object_mut() {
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
