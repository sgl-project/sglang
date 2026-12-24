use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::Value;

use super::pydantic_dump::{
    continues_final_message, engine_message, parse_tool_arguments, split_continuation,
};
use super::template_context::{
    CONTEXT_TOKENS, decline_reserved_kwargs, has_negative_zero, prepare_model_jinja_args,
    render_model_jinja, template_tools,
};
use crate::chat_protocol::is_media_part_type;
use crate::render::RenderError;

pub(crate) fn is_beam(template: &str) -> bool {
    template.contains("<|channel|>") && template.contains("<rfl:parameter")
}

pub(crate) fn render(
    formatter: &PromptFormatter,
    message_context: &str,
    mut request: Value,
    defaults: &HashMap<String, Value>,
) -> Result<(String, String), RenderError> {
    // Read before `messages` is taken out of the request.
    let continuing = continues_final_message(&request)?;
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    if messages.is_empty() {
        return Err("Messages cannot be empty.".into());
    }
    let args = prepare_model_jinja_args(&request, defaults, |kwargs| {
        if request["chat_template_kwargs"]
            .as_object()
            .is_some_and(|own| own.contains_key("chat_template"))
        {
            return Err("Request-supplied chat_template is not allowed.".into());
        }
        decline_reserved_kwargs(kwargs)
    })?;
    if let Some(key) = CONTEXT_TOKENS.iter().find(|key| args.contains_key(**key)) {
        return Err(RenderError::Declined(format!("chat_template_kwargs.{key}")));
    }
    let tools = template_tools(&request, true)?;
    let mut messages = prepare_messages(messages)?;
    let prefix = split_continuation(&mut messages, continuing);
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use crate::render::{ChatFormatter, TemplateError};

    fn beam_formatter(body: &str) -> ChatFormatter {
        let template = format!("{{#- <|channel|> <rfl:parameter -#}}{body}");
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap();
        assert!(matches!(formatter, ChatFormatter::Beam { .. }));
        formatter
    }

    #[test]
    fn render_handles_effort_kwargs_media_and_negative_zero() {
        let formatter = beam_formatter(
            "{{ reasoning_effort | default('unset') }}:{% for m in messages %}{{ m.role }}={{ m.content }}|{% endfor %}",
        );
        let none = HashMap::new();

        // `thinking.effort` populates `reasoning_effort`, overridden by `chat_template_kwargs.reasoning_effort`.
        let (prompt, cont) = formatter
            .render_request(
                json!({
                    "messages": [{"role": "user", "content": "Hi"}],
                    "thinking": {"effort": "low"},
                }),
                &none,
            )
            .unwrap();
        assert_eq!(prompt.into_text(), "low:user=Hi|");
        assert!(cont.is_empty());

        let (prompt, _) = formatter
            .render_request(
                json!({
                    "messages": [{"role": "user", "content": "Hi"}],
                    "thinking": {"effort": "low"},
                    "chat_template_kwargs": {"reasoning_effort": "high"},
                }),
                &none,
            )
            .unwrap();
        assert_eq!(prompt.into_text(), "high:user=Hi|");

        // Request-supplied `chat_template` fails with 400; server default `chat_template`
        // and context tokens (`bos_token`) decline to fallback.
        assert!(matches!(
            formatter.render_request(
                json!({
                    "messages": [{"role": "user", "content": "Hi"}],
                    "chat_template_kwargs": {"chat_template": "X"},
                }),
                &none,
            ),
            Err(TemplateError::Renderer { ref message })
                if message == "Request-supplied chat_template is not allowed."
        ));
        let default_tpl = HashMap::from([("chat_template".to_owned(), json!("X"))]);
        assert!(matches!(
            formatter.render_request(
                json!({"messages": [{"role": "user", "content": "Hi"}]}),
                &default_tpl,
            ),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "chat_template_kwargs.chat_template"
        ));
        assert!(matches!(
            formatter.render_request(
                json!({
                    "messages": [{"role": "user", "content": "Hi"}],
                    "chat_template_kwargs": {"bos_token": "<s>"},
                }),
                &none,
            ),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "chat_template_kwargs.bos_token"
        ));

        // Media parts and `-0.0` in tool arguments decline cleanly.
        assert!(matches!(
            formatter.render_request(
                json!({"messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                ]}]}),
                &none,
            ),
            Err(TemplateError::NeedsRenderFallback { ref message }) if message == "Beam media"
        ));
        assert!(matches!(
            formatter.render_request(
                json!({"messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": -0.0}"}}
                    ]},
                    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                ]}),
                &none,
            ),
            Err(TemplateError::NeedsRenderFallback { ref message }) if message == "-0"
        ));
    }

    #[test]
    fn trailing_assistant_reasoning_and_alias_match_python() {
        let template = concat!(
            "{#- <|channel|> <rfl:parameter -#}",
            "{% for m in messages %}<{{ m.role }}>",
            "{% if m.reasoning_content is defined %}[think]{{ m.reasoning_content }}[/think]{% endif %}",
            "{{ m.content }}{% endfor %}",
            "{% if add_generation_prompt %}<assistant>{% endif %}"
        );
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap();

        let no_reasoning = json!({"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Partial"},
        ]});
        assert_eq!(
            formatter
                .render_request(no_reasoning, &HashMap::new())
                .unwrap()
                .0
                .into_text(),
            "<user>Hi<user>Partial<assistant>"
        );

        let with_reasoning_explicit_false = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Partial", "reasoning_content": "Thought"},
            ],
            "continue_final_message": false,
        });
        assert_eq!(
            formatter
                .render_request(with_reasoning_explicit_false, &HashMap::new())
                .unwrap()
                .0
                .into_text(),
            "<user>Hi<assistant>[think]Thought[/think]Partial<assistant>"
        );

        let with_alias = json!({"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Partial", "reasoning": "R"},
        ]});
        assert_eq!(
            formatter
                .render_request(with_alias, &HashMap::new())
                .unwrap()
                .0
                .into_text(),
            "<user>Hi<assistant>[think]R[/think]Partial<assistant>"
        );

        let missing_fn_name = json!({"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "", "arguments": "{}"}},
            ]},
        ]});
        assert!(matches!(
            formatter.render_request(missing_fn_name, &HashMap::new()),
            Err(TemplateError::Renderer { ref message })
                if message.contains("'function.name' is required")
        ));
    }
}
