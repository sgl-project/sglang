//! Beam prompts as SGLang's `serving_chat.py` renders them with the
//! checkpoint's Jinja template, on Dynamo's template formatter.

use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::Value;

use super::glm53::has_negative_zero;
use super::pydantic_dump::{continues_final_message, engine_message, parse_tool_arguments};
use super::qwen38::{template_args, template_tools};
use super::step3p5::{coerce_effort, failing_kwargs, validate_tool_choice};
use super::template_context::PreservedRequest;
use crate::render::RenderError;

/// Dynamo's own template context, which `chat_template_kwargs` cannot override
/// as they override `apply_chat_template`'s special tokens in Python.
const CONTEXT_TOKENS: &[&str] = &["bos_token", "eos_token", "unk_token"];

const MEDIA_PARTS: &[&str] = &[
    "image_url",
    "input_image",
    "video_url",
    "audio_url",
    "input_audio",
];

/// `template_detection._is_beam`: Harmony channels with Reflection XML tool bodies.
pub(crate) fn is_beam(template: &str) -> bool {
    template.contains("<|channel|>") && template.contains("<rfl:parameter")
}

/// Render an SGLang chat request body for Beam. Returns the prompt and the
/// `continue_final_message` prefix, which SGLang tokenizes separately.
pub(crate) fn render(
    formatter: &PromptFormatter,
    message_context: &str,
    mut request: Value,
    defaults: &HashMap<String, Value>,
    add_generation_prompt: Option<bool>,
) -> Result<(String, String), RenderError> {
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    if messages.is_empty() {
        return Err("Messages cannot be empty.".into());
    }
    let continuing = continues_final_message(&request)?;
    if continuing && add_generation_prompt == Some(false) {
        return Err(
            "continue_final_message cannot be combined with add_generation_prompt=False".into(),
        );
    }
    validate_tool_choice(&request, &messages)?;
    coerce_effort(&mut request)?;
    failing_kwargs(&request, defaults)?;
    let mut args = template_args(&request, defaults)?;
    if let Some(key) = CONTEXT_TOKENS.iter().find(|key| args.contains_key(**key)) {
        return Err(RenderError::Declined(format!("chat_template_kwargs.{key}")));
    }
    let tools = template_tools(&request)?;
    let mut messages: Vec<Value> = messages.into_iter().map(engine_message).collect();
    for message in &mut messages {
        parse_tool_arguments(message)?;
    }
    let mut messages = messages
        .into_iter()
        .map(template_message)
        .collect::<Result<Vec<_>, _>>()?;
    let prefix = if add_generation_prompt.is_some() && !continuing {
        String::new()
    } else {
        split_beam_continuation(&mut messages, continuing)
    };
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
    let PromptFormatter::OAI(formatter) = formatter;
    args.insert(message_context.into(), Value::Array(messages));
    let prompt = formatter
        .render(&PreservedRequest {
            tools,
            args,
            add_generation_prompt: add_generation_prompt.unwrap_or(true),
        })
        .map_err(|error| format!("{error:#}"))?;
    Ok((prompt, prefix))
}

/// `_handle_last_assistant_message` (`serving_chat.py`): preserve a trailing
/// assistant turn that carries `reasoning_content` when not continuing.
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

/// Flatten string-format content part lists with spaces (`process_content_for_template_format`).
fn template_message(mut message: Value) -> Result<Value, RenderError> {
    if let Some(fields) = message.as_object_mut() {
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
            Some(kind) if MEDIA_PARTS.contains(&kind) => {
                return Err(RenderError::Declined("Beam media".into()));
            }
            _ => {}
        }
    }
    message["content"] = texts.join(" ").into();
    Ok(message)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use crate::render::ChatFormatter;

    /// Beam is selected by `<|channel|>` plus `<rfl:parameter` and always thinks.
    #[test]
    fn template_selects_beam() {
        let template = "{# <|channel|> <rfl:parameter #}{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}";
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap();
        assert!(matches!(formatter, ChatFormatter::Beam { .. }));
        assert!(formatter.always_thinks());
        assert_eq!(
            formatter.resolve_thinking(&mut None, false, false),
            Some(true)
        );
        let gpt_oss = template.replace("<rfl:parameter", "");
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": gpt_oss})).unwrap();
        assert!(matches!(formatter, ChatFormatter::HuggingFace { .. }));
    }

    /// Name-only tool results and `add_generation_prompt=false` render cleanly.
    #[test]
    fn name_only_tool_result_and_generation_prompt_flag() {
        let template = "{# <|channel|> <rfl:parameter #}{% for m in messages %}[{{ m.role }}{% if m.name is defined %}:{{ m.name }}{% endif %}:{{ m.content }}]{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}";
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap();
        let body = json!({
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": "there"}]},
                {"role": "tool", "name": "weather", "content": "sunny"},
                {"role": "assistant", "content": "Done."}
            ]
        });
        let (prompt, prefix) = formatter
            .render_request_with_generation_prompt(body, &HashMap::new(), Some(false))
            .unwrap();
        assert_eq!(
            prompt.into_text(),
            "[user:Hi there][tool:weather:sunny][assistant:Done.]"
        );
        assert!(prefix.is_empty());
    }

    /// `thinking.effort` outranks `reasoning.effort` and `reasoning_effort`, while
    /// `chat_template_kwargs.reasoning_effort` still wins (`protocol.py:1165`).
    #[test]
    fn thinking_effort_precedence_and_non_jinja_add_generation_prompt() {
        let template = "{# <|channel|> <rfl:parameter #}effort={{ reasoning_effort }}";
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap();
        let body = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "low",
            "reasoning": {"effort": "medium"},
            "thinking": {"effort": "high"}
        });
        let (prompt, _) = formatter.render_request(body, &HashMap::new()).unwrap();
        assert_eq!(prompt.into_text(), "effort=high");

        let kwarg_wins = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"effort": "high"},
            "chat_template_kwargs": {"reasoning_effort": "low"}
        });
        let (prompt, _) = formatter
            .render_request(kwarg_wins, &HashMap::new())
            .unwrap();
        assert_eq!(prompt.into_text(), "effort=low");

        // Non-Jinja formatters reject explicit `add_generation_prompt`.
        let err = ChatFormatter::KimiK3
            .render_request_with_generation_prompt(
                json!({"messages": [{"role": "user", "content": "Hi"}]}),
                &HashMap::new(),
                Some(false),
            )
            .unwrap_err();
        assert!(matches!(err, crate::render::TemplateError::Renderer { .. }));
    }
}
