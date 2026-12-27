//! Qwen3.8 prompts as SGLang's `serving_chat.py` renders them with the
//! checkpoint's Jinja template, on Dynamo's template formatter.

use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::{Value, json};

use super::pydantic_dump::{
    continues_final_message, engine_message, parse_tool_arguments, split_jinja_continuation,
};
use super::template_context::{
    decline_unrepresentable_numbers, join_text_parts, prepare_model_jinja_args, render_model_jinja,
    template_tools,
};
use crate::chat_protocol::is_media_part_type;
use crate::render::RenderError;
use crate::render::template::ChatInput;
/// What the template raises on a developer turn, which Dynamo would fold into
/// the system turn.
pub(crate) const DEVELOPER_ERROR: &str = "Unexpected message role.";

/// Qwen3.8's templates (Max, 27B, Flash-Next): Qwen3-Coder's tool-call format,
/// with a `reasoning_effort` instruction and `preserve_thinking`.
pub(crate) fn is_qwen38(template: &str) -> bool {
    [
        "<|im_start|>",
        "<function=",
        "<parameter=",
        "preserve_thinking",
        "Reasoning effort is set to",
    ]
    .iter()
    .all(|text| template.contains(text))
}

/// `detect_jinja_template_content_format`: the vision template (27B, Flash-Next)
/// takes content parts lists; Max's text-only template takes strings.
pub(crate) fn takes_content_parts(template: &str) -> bool {
    ["image", "audio", "video", "vision"]
        .iter()
        .any(|keyword| template.contains(keyword))
}

/// Render an SGLang chat request body. Returns the prompt and the
/// `continue_final_message` prefix, which SGLang tokenizes separately.
pub(crate) fn render(
    formatter: &PromptFormatter,
    content_parts: bool,
    request: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
) -> Result<(String, String), RenderError> {
    let format = input.format();
    let args = prepare_model_jinja_args(request, defaults, input, Default::default(), false)?;
    let tools = template_tools(request, input)?;
    let Some(messages) = request["messages"].as_array() else {
        return Err("messages must be an array".into());
    };
    let mut messages = messages
        .iter()
        .map(|message| template_message(message, content_parts))
        .collect::<Result<Vec<_>, _>>()?;
    let continuing = continues_final_message(request)?;
    let prefix = split_jinja_continuation(&mut messages, continuing, format);
    // The template raises on a later system turn, which Dynamo would demote to a user turn.
    if messages.iter().skip(1).any(|m| m["role"] == "system") {
        return Err("System message must be at the beginning.".into());
    }
    if messages.iter().any(|m| m["role"] == "developer") {
        return Err(DEVELOPER_ERROR.into());
    }
    messages.iter_mut().for_each(join_text_parts);
    decline_unrepresentable_numbers(&messages, tools.as_deref())?;
    let prompt = render_model_jinja(formatter, None, messages, tools, args, format)?;
    Ok((prompt, prefix))
}

/// The message SGLang's Jinja path hands the template: the pydantic dump without
/// null fields, tool calls dumped, and content as
/// `process_content_for_template_format` and `normalize_tool_content` leave it.
fn template_message(message: &Value, content_parts: bool) -> Result<Value, RenderError> {
    let mut message = engine_message(message)?;
    if let Some(fields) = message.as_object_mut() {
        // Only request tools reach the template; Dynamo rejects message-level ones.
        fields.remove("tools");
    }
    parse_tool_arguments(&mut message)?;
    let Some(parts) = message["content"].as_array() else {
        return Ok(message);
    };
    if parts
        .iter()
        .any(|part| part["type"].as_str().is_some_and(is_media_part_type))
    {
        return Err(RenderError::Declined("Qwen3.8 media".into()));
    }
    if parts
        .iter()
        .any(|part| matches!(part["type"].as_str(), Some("thinking" | "reasoning")))
    {
        return Err(RenderError::Declined("thinking content parts".into()));
    }
    // Strings keep only text parts, parts lists also tool references; strings and a
    // tool result's text parts join with spaces.
    let kept: Vec<_> = parts
        .iter()
        .filter_map(|part| match part["type"].as_str() {
            Some("text") => Some(json!({"type": "text", "text": part["text"]})),
            Some("tool_reference") if content_parts => {
                Some(json!({"type": "tool_reference", "name": part["name"]}))
            }
            _ => None,
        })
        .collect();
    let all_text = kept.iter().all(|part| part["type"] == "text");
    message["content"] = if !content_parts || (message["role"] == "tool" && all_text) {
        let texts: Vec<_> = kept
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect();
        texts.join(" ").into()
    } else {
        kept.into()
    };
    Ok(message)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use crate::render::{ChatFormatter, TemplateArgs, TemplateError};

    /// Qwen3.8 is known by its template, which takes content parts lists only when it
    /// renders media; Qwen3's template is not Qwen3.8.
    #[test]
    fn template_selects_qwen38() {
        let template =
            "<|im_start|><function=<parameter=preserve_thinkingReasoning effort is set to";
        let formatter = |template: String| {
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap()
        };
        assert!(matches!(
            formatter(template.into()),
            ChatFormatter::Qwen38 {
                content_parts: false,
                ..
            }
        ));
        assert!(matches!(
            formatter(format!("{template}<|vision_start|>")),
            ChatFormatter::Qwen38 {
                content_parts: true,
                ..
            }
        ));
        assert!(matches!(
            formatter(template.replace("preserve_thinking", "")),
            ChatFormatter::HuggingFace { .. }
        ));
    }

    /// A developer turn fails as in Python on the fallback path too, which media
    /// requests take, rather than rendering as the system turn Dynamo folds it into.
    #[test]
    fn developer_turn_fails_on_the_fallback_path() {
        let formatter = ChatFormatter::from_tokenizer_config(&json!({"chat_template": concat!(
            "{#- <function= <parameter= preserve_thinking Reasoning effort is set to -#}",
            "{%- for m in messages -%}<|im_start|>{{ m.role }}\n",
            "{%- if m.content is string %}{{ m.content }}{% else %}",
            "{%- for part in m.content %}{% if part.type == 'image_url' %}",
            "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}",
            "{%- endfor %}{% endif %}<|im_end|>\n{% endfor -%}"
        )}))
        .unwrap();
        let body = json!({
            "model": "test",
            "messages": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    {"type": "text", "text": "What is this?"}
                ]}
            ]
        });
        assert!(matches!(
            formatter.render_request(body.clone(), &HashMap::new()),
            Err(TemplateError::NeedsRenderFallback { ref message }) if message == "Qwen3.8 media"
        ));
        let request = serde_json::from_value(body.clone()).unwrap();
        let args = TemplateArgs::new(&body, &HashMap::new());
        match formatter.render_template(&request, &args) {
            Err(TemplateError::Renderer { message }) => {
                assert_eq!(message, super::DEVELOPER_ERROR)
            }
            other => panic!("{:?}", other.map(|(prompt, _)| prompt.into_text())),
        }
    }

    #[test]
    fn ignored_extra_fields_with_unrepresentable_numbers_do_not_decline() {
        let formatter = ChatFormatter::from_tokenizer_config(&json!({"chat_template": concat!(
            "{#- <|im_start|> <function= <parameter= preserve_thinking Reasoning effort is set to -#}",
            "{%- for m in messages -%}{{ m.role }}:{{ m.content }};{% endfor -%}"
        )}))
        .unwrap();
        assert!(matches!(formatter, ChatFormatter::Qwen38 { .. }));
        let body = json!({
            "model": "test",
            "messages": [
                {"role": "user", "content": "Hi", "extra_neg_zero": -0.0, "extra_huge": 1e20}
            ]
        });
        let (prompt, prefix) = formatter.render_request(body, &HashMap::new()).unwrap();
        assert_eq!(prompt.into_text(), "user:Hi;");
        assert!(prefix.is_empty());
    }
}
