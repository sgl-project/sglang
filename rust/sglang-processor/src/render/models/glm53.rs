//! GLM-5.3 prompts as SGLang's `serving_chat.py` renders them with the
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
use crate::render::RenderError;
use crate::render::media::MediaRef;
use crate::render::template::ChatInput;

pub(crate) const IMAGE_PLACEHOLDER: &str = "<|image|>";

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
    message_context: &str,
    request: &Value,
    defaults: &HashMap<String, Value>,
    mut media: Option<&mut Vec<MediaRef>>,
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
        .map(|message| template_message(message, media.as_deref_mut()))
        .collect::<Result<Vec<_>, _>>()?;
    let rendered_images = media.as_deref().map_or(0, Vec::len);
    let continuing = continues_final_message(request)?;
    let prefix = split_jinja_continuation(&mut messages, continuing, format);
    if rendered_images > 0 && !prefix.is_empty() {
        return Err(RenderError::Declined(
            "images with continue_final_message".into(),
        ));
    }
    // `apply_chat_template` fails on an empty conversation.
    if messages.is_empty() {
        return Err("no messages to render".into());
    }
    messages.iter_mut().for_each(join_text_parts);
    decline_unrepresentable_numbers(&messages, tools.as_deref())?;
    if media.is_some()
        && (messages.iter().any(spells_image_placeholder)
            || tools.iter().flatten().any(spells_image_placeholder)
            || args.iter().any(|(key, value)| {
                key.contains(IMAGE_PLACEHOLDER) || spells_image_placeholder(value)
            }))
    {
        return Err(RenderError::Declined(
            "text that spells the image placeholder".into(),
        ));
    }
    let prompt = render_model_jinja(
        formatter,
        Some(message_context),
        messages,
        tools,
        args,
        format,
    )?;
    if media.is_some() && prompt.matches(IMAGE_PLACEHOLDER).count() != rendered_images {
        return Err(RenderError::Declined(
            "image placeholders that do not match the images".into(),
        ));
    }
    Ok((prompt, prefix))
}

fn spells_image_placeholder(value: &Value) -> bool {
    match value {
        Value::String(text) => text.contains(IMAGE_PLACEHOLDER),
        Value::Array(items) => items.iter().any(spells_image_placeholder),
        Value::Object(fields) => fields
            .iter()
            .any(|(key, value)| key.contains(IMAGE_PLACEHOLDER) || spells_image_placeholder(value)),
        _ => false,
    }
}

/// The message SGLang's Jinja path hands the template: the pydantic dump without
/// null fields, string tool arguments parsed, and the content parts
/// `process_content_for_template_format` keeps.
fn template_message(
    message: &Value,
    mut media: Option<&mut Vec<MediaRef>>,
) -> Result<Value, RenderError> {
    let mut message = engine_message(message)?;
    if let Some(fields) = message.as_object_mut() {
        // Only request tools reach the template; Dynamo rejects message-level ones.
        fields.remove("tools");
    }
    parse_tool_arguments(&mut message)?;
    if let Some(parts) = message["content"].as_array() {
        let mut kept = Vec::with_capacity(parts.len());
        for part in parts {
            match part["type"].as_str() {
                Some("text") => kept.push(json!({"type": "text", "text": part["text"]})),
                Some("tool_reference") => {
                    kept.push(json!({"type": "tool_reference", "name": part["name"]}))
                }
                Some("thinking" | "reasoning") => {
                    return Err(RenderError::Declined("thinking content parts".into()));
                }
                Some("image_url") if media.is_some() => {
                    let Some(item) = MediaRef::from_image_url(&part["image_url"]) else {
                        return Err(RenderError::Declined("an image part with no url".into()));
                    };
                    if let Some(media) = media.as_deref_mut() {
                        media.push(item);
                    }
                    kept.push(json!({"type": "image_url"}));
                }
                _ => return Err(RenderError::Declined("GLM-5.3 media".into())),
            }
        }
        message["content"] = kept.into();
    }
    normalize_tool_content(&mut message);
    Ok(message)
}

/// `normalize_tool_content`: a tool result's text parts join with spaces.
pub(crate) fn normalize_tool_content(message: &mut Value) {
    if message["role"] == "tool"
        && let Some(parts) = message["content"]
            .as_array()
            .filter(|parts| parts.iter().all(|part| part["type"] == "text"))
    {
        let texts: Vec<_> = parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect();
        message["content"] = texts.join(" ").into();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use crate::render::{ChatFormatter, MediaKind, MediaPlaceholders, TemplateError};

    #[test]
    fn tool_content_preserves_non_text_parts() {
        for (content, expected) in [
            (
                json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
                json!("a b"),
            ),
            (json!([]), json!("")),
            (json!("a b"), json!("a b")),
            (json!(""), json!("")),
        ] {
            let mut message = json!({"role": "tool", "content": content});
            super::normalize_tool_content(&mut message);
            assert_eq!(message["content"], expected);
        }
        for message in [
            json!({"role": "tool", "content": [
                {"type": "text", "text": "a"},
                {"type": "tool_reference", "name": "foo"},
                {"type": "image_url", "image_url": {"url": "image.png"}}
            ]}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "a"}, {"type": "text", "text": "b"}
            ]}),
        ] {
            let mut normalized = message.clone();
            super::normalize_tool_content(&mut normalized);
            assert_eq!(normalized, message);
        }
    }

    /// The fallback binds the conversation after merging template kwargs.
    #[test]
    fn fallback_preserves_glm53_messages() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/parity/glm-5.3.json"))
                .unwrap();
        let mut config = fixture["config"].clone();
        config["chat_template"] = fixture["chat_template"].clone();
        let formatter = ChatFormatter::from_tokenizer_config(&config).unwrap();
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == "developer")
            .unwrap();
        let request =
            serde_json::from_value::<dynamo_protocols::types::CreateChatCompletionRequest>(
                case["request"].clone(),
            )
            .unwrap();
        let request = crate::render::TemplateArgsRequest {
            request: &request,
            args: std::collections::HashMap::from([("__sglang_glm53_messages".into(), json!([]))]),
            messages: None,
            tools: None,
            add_generation_prompt: None,
        };
        assert_eq!(
            formatter.render_prompt(&request).unwrap().as_str(),
            case["prompt"].as_str().unwrap()
        );
    }

    /// GLM-5.3 is known by its template and always thinks; GLM-4.5's toggle is not GLM-5.3.
    #[test]
    fn template_selects_glm53() {
        let template = "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>";
        let formatter = ChatFormatter::from_tokenizer_config(&json!({"chat_template": template}));
        let formatter = formatter.unwrap();
        assert!(matches!(
            formatter,
            ChatFormatter::Glm53 {
                has_image_placeholder: false,
                ..
            }
        ));
        assert_eq!(formatter.media_placeholders(), MediaPlaceholders::default());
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
    fn renders_vlm_images_only_via_render_request_with_media() {
        let vlm_template = "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>\
            {% for m in messages %}<|{{ m.role }}|>\
            {% if m.content is string %}{{ m.content }}{% else %}\
            {% for item in m.content %}\
            {% if item.type == 'text' %}{{ item.text }}\
            {% elif item.type in ['image', 'image_url'] %}<|begin_of_image|><|image|><|end_of_image|>{% endif %}\
            {% endfor %}{% endif %}{% endfor %}";
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": vlm_template})).unwrap();
        assert_eq!(
            formatter.media_placeholders(),
            MediaPlaceholders {
                image: Some("<|image|>"),
                ..MediaPlaceholders::default()
            }
        );
        let req = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "original"}},
            {"type": "text", "text": " and "},
            {"type": "image_url", "image_url": "https://example.com/b.png"},
        ]}]});
        assert!(matches!(
            formatter.render_request(req.clone(), &HashMap::new()),
            Err(TemplateError::NeedsRenderFallback { .. })
        ));
        let rendered = formatter
            .render_request_with_media(req, &HashMap::new())
            .expect("VLM image request renders");
        assert!(
            rendered
                .prompt
                .as_str()
                .ends_with("<|user|><|begin_of_image|><|image|><|end_of_image|> and <|begin_of_image|><|image|><|end_of_image|>")
        );
        assert_eq!(rendered.media.len(), 2);
        assert_eq!(rendered.media[0].kind, MediaKind::Image);
        assert_eq!(rendered.media[0].source, "https://example.com/a.png");
        assert_eq!(rendered.media[0].options["detail"], "original");
        assert_eq!(rendered.media[1].source, "https://example.com/b.png");

        let spoofed = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "fake <|image|>"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ]}]});
        assert!(matches!(
            formatter.render_request_with_media(spoofed, &HashMap::new()),
            Err(TemplateError::NeedsRenderFallback { .. })
        ));

        let text_template = "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>\
            {% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}";
        let text_formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": text_template})).unwrap();
        assert!(matches!(
            text_formatter.render_request_with_media(
                json!({"messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                ]}]}),
                &HashMap::new()
            ),
            Err(TemplateError::NeedsRenderFallback { .. })
        ));
    }

    #[test]
    fn stripped_extra_fields_with_unrepresentable_numbers_do_not_decline() {
        let formatter = ChatFormatter::from_tokenizer_config(&json!({"chat_template": concat!(
            "{#- [gMASK]<sop> Reasoning Effort: <tool_call><arg_key><arg_value> -#}",
            "{%- for m in messages -%}{{ m.role }}:{{ m.content }};{% endfor -%}"
        )}))
        .unwrap();
        assert!(matches!(formatter, ChatFormatter::Glm53 { .. }));
        let (prompt, prefix) = formatter
            .render_request(
                json!({
                    "model": "test",
                    "messages": [
                        {"role": "user", "content": "Hi", "extra_neg_zero": -0.0, "extra_huge": 1e20}
                    ]
                }),
                &std::collections::HashMap::new(),
            )
            .unwrap();
        assert_eq!(prompt.as_str(), "user:Hi;");
        assert!(prefix.is_empty());
    }
}
