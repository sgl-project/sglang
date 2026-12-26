//! GLM-5.3 prompts as SGLang's `serving_chat.py` renders them with the
//! checkpoint's Jinja template, on Dynamo's template formatter.

use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::{Value, json};

use super::pydantic_dump::{
    continues_final_message, engine_message, normalize_tools, split_continuation,
};
use super::template_context::PreservedRequest;
use crate::render::RenderError;
use crate::render::media::{
    MediaRef, check_media_continuation, check_media_inputs, check_rendered_placeholders,
};
use crate::render::reasoning::{requested_effort, requested_thinking};

/// `apply_chat_template` arguments SGLang passes itself: as kwargs they fail the
/// render, or `chat_template` renders another template.
const RESERVED_KWARGS: &[&str] = &[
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

/// Whether this GLM-5.3 template renders image placeholders (GLM-5.3-Flash).
pub(crate) fn supports_images(template: &str) -> bool {
    template.contains(IMAGE_PLACEHOLDER)
}

/// Render an SGLang chat request body. Returns the prompt and the
/// `continue_final_message` prefix, which SGLang tokenizes separately.
pub(crate) fn render(
    formatter: &PromptFormatter,
    message_context: &str,
    mut request: Value,
    defaults: &HashMap<String, Value>,
    mut media: Option<&mut Vec<MediaRef>>,
) -> Result<(String, String), RenderError> {
    let mut args = template_args(&request, defaults)?;
    let tools = template_tools(&request)?;
    // Read before `messages` is taken out of the request.
    let continuing = continues_final_message(&request)?;
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    let mut messages = messages
        .into_iter()
        .map(|message| template_message(message, media.as_deref_mut()))
        .collect::<Result<Vec<_>, _>>()?;
    let rendered_images = media.as_deref().map_or(0, Vec::len);
    let prefix = split_continuation(&mut messages, continuing);
    check_media_continuation(rendered_images, &prefix)?;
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
    if media.is_some() {
        check_media_inputs(IMAGE_PLACEHOLDER, &messages, tools.as_deref(), &args)?;
    }
    let PromptFormatter::OAI(formatter) = formatter;
    args.insert(message_context.into(), Value::Array(messages));
    let prompt = formatter
        .render(&PreservedRequest { tools, args })
        .map_err(|error| format!("{error:#}"))?;
    if media.is_some() {
        check_rendered_placeholders(&prompt, IMAGE_PLACEHOLDER, rendered_images)?;
    }
    Ok((prompt, prefix))
}

/// The kwargs SGLang renders with: the request's, over its effort, filled in by
/// the server's defaults.
fn template_args(
    request: &Value,
    defaults: &HashMap<String, Value>,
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
    // `_convert_to_internal_request`: the kwargs effort replaces the request's.
    let effort = kwargs
        .remove("reasoning_effort")
        .filter(|effort| !effort.is_null())
        .or_else(|| requested_effort(request).cloned());
    // `_process_messages`: the defaults fill in the kwargs, and a default effort
    // stands in for a missing one.
    for (key, value) in defaults {
        kwargs.entry(key.clone()).or_insert_with(|| value.clone());
    }
    if let Some(key) = RESERVED_KWARGS
        .iter()
        .find(|key| kwargs.contains_key(**key))
    {
        return Err(RenderError::Declined(format!("chat_template_kwargs.{key}")));
    }
    if !valid_documents(kwargs.get("documents").unwrap_or(&Value::Null)) {
        return Err("chat_template_kwargs.documents must iterate as objects".into());
    }
    let effort = effort.or_else(|| {
        kwargs
            .get("reasoning_effort")
            .filter(|effort| !effort.is_null())
            .cloned()
    });
    // `_apply_jinja_template`: the kwargs override the effort, a default one included.
    let mut args: HashMap<String, Value> = effort
        .map(|effort| ("reasoning_effort".to_owned(), effort))
        .into_iter()
        .collect();
    args.extend(kwargs);
    Ok(args)
}

/// `_process_messages`: the request tools, pydantic-dumped; only the named tool
/// for a named `tool_choice`, and none for `"none"`.
fn template_tools(request: &Value) -> Result<Option<Vec<Value>>, String> {
    let choice = &request["tool_choice"];
    let Some(tools) = request["tools"]
        .as_array()
        .filter(|tools| !tools.is_empty())
    else {
        return Ok(None);
    };
    if choice == "none" {
        return Ok(None);
    }
    let mut tools = normalize_tools(tools)?;
    if choice.is_object() {
        tools.retain(|tool| tool["function"]["name"] == choice["function"]["name"]);
    }
    Ok((!tools.is_empty()).then_some(tools))
}

/// The message SGLang's Jinja path hands the template: the pydantic dump without
/// null fields, string tool arguments parsed, and the content parts
/// `process_content_for_template_format` keeps.
fn template_message(
    message: Value,
    mut media: Option<&mut Vec<MediaRef>>,
) -> Result<Value, RenderError> {
    let mut message = engine_message(message);
    if let Some(fields) = message.as_object_mut() {
        // Only request tools reach the template; Dynamo rejects message-level ones.
        fields.remove("tools");
    }
    if message["role"] == "assistant" {
        parse_tool_arguments(&mut message)?;
    }
    let is_tool = message["role"] == "tool";
    if let Some(parts) = message["content"].as_array() {
        let mut kept = Vec::with_capacity(parts.len());
        let mut joined_text = String::new();
        for part in parts {
            match part["type"].as_str() {
                Some("thinking" | "reasoning") => {}
                Some("text") => {
                    if let Some(text) = part["text"].as_str() {
                        joined_text.push_str(text);
                    }
                    kept.push(json!({"type": "text", "text": part["text"]}));
                }
                Some("tool_reference") => {
                    kept.push(json!({"type": "tool_reference", "name": part["name"]}));
                }
                Some("image_url") if media.is_some() => {
                    // The template may reorder tool results by tool_call_id; decline
                    // images in tool messages until tool-result sorting is ported here.
                    if is_tool {
                        return Err(RenderError::Declined("GLM-5.3 tool media".into()));
                    }
                    let Some(item) = MediaRef::from_image_url(&part["image_url"]) else {
                        return Err(RenderError::Declined("an image part with no url".into()));
                    };
                    if let Some(media) = media.as_deref_mut() {
                        media.push(item);
                    }
                    kept.push(json!({"type": "image"}));
                }
                _ => return Err(RenderError::Declined("GLM-5.3 media".into())),
            }
        }
        if media.is_some() && joined_text.contains(IMAGE_PLACEHOLDER) {
            return Err(RenderError::Declined(
                "text that spells the image placeholder".into(),
            ));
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

/// `normalize_assistant_tool_call_arguments(strict=True)`: string arguments must
/// parse to a JSON object.
fn parse_tool_arguments(message: &mut Value) -> Result<(), String> {
    let calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
    for arguments in calls
        .into_iter()
        .flatten()
        .filter_map(|call| call.get_mut("function")?.get_mut("arguments"))
    {
        if let Some(text) = arguments.as_str() {
            *arguments = serde_json::from_str::<Value>(text)
                .ok()
                .filter(Value::is_object)
                .ok_or("assistant tool arguments must be a JSON object")?;
        }
    }
    Ok(())
}

/// GLM-5.3's template concatenates text parts, where Dynamo joins them with newlines.
fn join_text_parts(message: &mut Value) {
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
pub(super) fn valid_documents(documents: &Value) -> bool {
    match documents {
        Value::Null => true,
        Value::Array(items) => items.iter().all(Value::is_object),
        Value::String(text) => text.is_empty(),
        Value::Object(fields) => fields.is_empty(),
        Value::Bool(_) | Value::Number(_) => false,
    }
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::{Value, json};

    use super::IMAGE_PLACEHOLDER;
    use crate::render::{ChatFormatter, MediaKind, MediaPlaceholders, MediaRef, TemplateError};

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
                supports_images: false,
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

    const GLM53_IMAGE_TEMPLATE: &str = "[gMASK]<sop>{# Reasoning Effort: <tool_call><arg_key><arg_value> #}\
        {% for m in messages %}<|{{ m.role }}|>{% if m.content is string %}{{ m.content }}\
        {% else %}{% for p in m.content %}{% if p.type == 'image' %}<|begin_of_image|><|image|><|end_of_image|>\
        {% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}";

    fn image(url: &str) -> Value {
        json!({"type": "image_url", "image_url": {"url": url}})
    }

    fn image_ref(url: &str) -> MediaRef {
        MediaRef {
            kind: MediaKind::Image,
            source: url.to_owned(),
            options: serde_json::Map::new(),
        }
    }

    #[test]
    fn glm53_flash_images_render_in_placeholder_order() {
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": GLM53_IMAGE_TEMPLATE}))
                .unwrap();
        assert_eq!(
            formatter.media_placeholders(),
            MediaPlaceholders {
                image: Some(IMAGE_PLACEHOLDER),
                video: None,
                audio: None,
            }
        );
        let capped = json!({"url": "a", "detail": "high"});
        let request = json!({"messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": capped},
                {"type": "text", "text": "x"},
                image("b"),
            ]},
            {"role": "assistant", "content": "y"},
            {"role": "user", "content": [{"type": "text", "text": "z"}, {"type": "image_url", "image_url": "c"}]},
        ]});
        let rendered = formatter
            .render_request_with_media(request.clone(), &HashMap::new())
            .unwrap();
        assert_eq!(
            rendered.prompt.into_text(),
            "[gMASK]<sop><|user|><|begin_of_image|><|image|><|end_of_image|>x<|begin_of_image|><|image|><|end_of_image|><|assistant|>y<|user|>z<|begin_of_image|><|image|><|end_of_image|>"
        );
        assert!(rendered.prefix.is_empty());
        assert_eq!(rendered.placeholders.image, Some(IMAGE_PLACEHOLDER));
        assert_eq!(
            rendered.media,
            vec![
                MediaRef {
                    kind: MediaKind::Image,
                    source: "a".to_owned(),
                    options: json!({"detail": "high"}).as_object().unwrap().clone(),
                },
                image_ref("b"),
                image_ref("c"),
            ]
        );
        assert!(matches!(
            formatter.render_request(request, &HashMap::new()),
            Err(TemplateError::NeedsRenderFallback { .. })
        ));
    }

    #[test]
    fn glm53_unrenderable_media_falls_back() {
        let formatter =
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": GLM53_IMAGE_TEMPLATE}))
                .unwrap();
        let user = |content: Value| json!({"messages": [{"role": "user", "content": content}]});
        for request in [
            user(json!([image("a"), {"type": "video_url", "video_url": {"url": "v"}}])),
            user(json!([{"type": "input_image", "image_url": "a"}])),
            user(json!([{"type": "image_url", "image_url": {}}])),
            user(json!([image("a"), {"type": "text", "text": "<|image|>"}])),
            user(json!([
                image("a"),
                {"type": "text", "text": "<|ima"},
                {"type": "text", "text": "ge|>"}
            ])),
            json!({"messages": [{"role": "tool", "content": [image("a")]}]}),
            json!({
                "messages": [
                    {"role": "user", "content": [image("a")]},
                    {"role": "assistant", "content": "partial"},
                ],
                "continue_final_message": true,
            }),
        ] {
            assert!(
                matches!(
                    formatter.render_request_with_media(request.clone(), &HashMap::new()),
                    Err(TemplateError::NeedsRenderFallback { .. })
                ),
                "{request}"
            );
        }
        let text_only = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "[gMASK]<sop>Reasoning Effort: <tool_call><arg_key><arg_value>"
        }))
        .unwrap();
        assert!(matches!(
            text_only.render_request_with_media(user(json!([image("a")])), &HashMap::new()),
            Err(TemplateError::NeedsRenderFallback { .. })
        ));
    }
}
