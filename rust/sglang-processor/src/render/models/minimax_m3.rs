//! MiniMax-M3 and M3.1 prompts as SGLang's `serving_chat.py` renders them with
//! the checkpoint's Jinja template, on Dynamo's template formatter.

use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::{Value, json};

use super::ModelReasoningHooks;
use super::pydantic_dump::{
    continues_final_message, engine_message, parse_tool_arguments, split_jinja_continuation,
};
use super::template_context::{
    has_negative_zero, has_negative_zero_or_huge_int_float, prepare_model_jinja_args,
    render_model_jinja, template_tools,
};
use crate::chat_protocol::is_media_part_type;
use crate::py::python_json_compact;
use crate::reasoning::normalized_request_effort;
use crate::render::RenderError;
use crate::render::media::MediaRef;
use crate::render::template::ChatInput;

/// `serving_chat._M3_THINKING_TYPES`.
const THINKING_TYPES: &[&str] = &["adaptive", "enabled", "disabled"];

/// `serving_chat._M3_REASONING_EFFORTS`.
const REASONING_EFFORTS: &[&str] = &["low", "medium", "high", "xhigh", "max"];

pub(crate) const IMAGE_PLACEHOLDER: &str = "]<]image[>[";

/// `template_detection._is_minimax_m3`: M3's think tags or its tool-call namespace token.
pub(crate) fn is_minimax_m3(template: &str) -> bool {
    template.contains("<mm:think>") || template.contains("]<]minimax[>[")
}

pub(crate) struct RenderTarget<'a> {
    pub formatter: &'a PromptFormatter,
    pub content_parts: Option<bool>,
    pub message_context: &'a str,
}

/// Render an SGLang chat request body. Returns the prompt and the
/// `continue_final_message` prefix, which SGLang tokenizes separately.
pub(crate) fn render(
    target: RenderTarget<'_>,
    request: &Value,
    defaults: &HashMap<String, Value>,
    mut media: Option<&mut Vec<MediaRef>>,
    input: ChatInput,
) -> Result<(String, String), RenderError> {
    let RenderTarget {
        formatter,
        content_parts,
        message_context,
    } = target;
    let format = input.format();
    let Some(messages) = request["messages"].as_array() else {
        return Err("messages must be an array".into());
    };
    let mut messages: Vec<Value> = messages
        .iter()
        .map(engine_message)
        .collect::<Result<_, _>>()?;
    validate(request, &messages).map_err(RenderError::Failed)?;
    let (args, kwargs_continuation) = prepare_model_jinja_args(
        request,
        defaults,
        input,
        ModelReasoningHooks {
            minimax_m3: true,
            ..Default::default()
        },
        false,
    )?;
    let tools = template_tools(request, input)?;
    let has_unrepresentable_number = messages
        .iter()
        .chain(tools.iter().flatten())
        .any(has_negative_zero_or_huge_int_float);
    for message in &mut messages {
        parse_tool_arguments(message)?;
    }
    // The template renders tool results by position, not by `tool_call_id`.
    let mut messages = canonical_tool_order(messages)
        .into_iter()
        .map(|message| template_message(message, content_parts, media.as_deref_mut()))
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
    // Keep the existing fallback for non-empty lists containing only empty
    // text. In particular, the system/root fixtures still differ on whether
    // such a turn renders the default prompt or an empty block.
    if messages.iter().any(|message| {
        message["content"].as_array().is_some_and(|parts| {
            !parts.is_empty()
                && parts.iter().all(|part| {
                    part["type"] != "image"
                        && part["type"] != "tool_reference"
                        && part["text"].as_str().is_none_or(str::is_empty)
                })
        })
    }) {
        return Err(RenderError::Declined("content parts with no text".into()));
    }
    if has_unrepresentable_number || messages.iter().any(has_negative_zero) {
        return Err(RenderError::Declined("-0 or >64-bit integer".into()));
    }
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
        kwargs_continuation,
    )?;
    if media.is_some() && prompt.matches(IMAGE_PLACEHOLDER).count() != rendered_images {
        return Err(RenderError::Declined(
            "image placeholders that do not match the images".into(),
        ));
    }
    Ok((prompt, prefix))
}

pub(in crate::render) fn validate_request(request: &Value) -> Result<(), String> {
    let messages = request["messages"]
        .as_array()
        .ok_or("messages must be an array")?;
    validate(request, messages)
}

pub(super) fn validate_thinking(request: &Value) -> Result<(), String> {
    let thinking = &request["thinking"];
    if !thinking.is_null() {
        let kind = &thinking["type"];
        if !kind
            .as_str()
            .is_some_and(|kind| THINKING_TYPES.contains(&kind))
        {
            return Err(format!(
                "thinking.type must be 'adaptive', 'enabled' or 'disabled', got {kind}."
            ));
        }
    }
    Ok(())
}

/// `_validate_minimax_m3_request`: the thinking type, the effort within the
/// enum, a lone leading `root` message, and every tool call answered.
fn validate(request: &Value, messages: &[Value]) -> Result<(), String> {
    validate_thinking(request)?;
    // The request's own effort (`reasoning_effort`, or the kwargs one when that is
    // unset) must be in the enum; a server default outside it is dropped instead.
    let own_effort = normalized_request_effort(request)?;
    let effort = own_effort
        .as_ref()
        .or_else(|| request["chat_template_kwargs"].get("reasoning_effort"))
        .filter(|effort| !effort.is_null());
    if let Some(effort) = effort.filter(|effort| {
        !effort
            .as_str()
            .is_some_and(|effort| REASONING_EFFORTS.contains(&effort))
    }) {
        let shown = match effort.as_str() {
            Some(effort) => format!("'{effort}'"),
            None => python_json_compact(effort),
        };
        return Err(format!(
            "reasoning_effort must be one of {}, got {shown}.",
            REASONING_EFFORTS.join(", ")
        ));
    }
    let roots: Vec<usize> = (0..messages.len())
        .filter(|&i| has_role(&messages[i], "root"))
        .collect();
    if !matches!(roots.as_slice(), [] | [0]) {
        return Err("A root message must be the first message, and at most one is allowed.".into());
    }
    tool_call_pairing(messages)
}

fn has_role(message: &Value, name: &str) -> bool {
    message["role"]
        .as_str()
        .is_some_and(|role| role.eq_ignore_ascii_case(name))
}

/// `_tool_call_pairing_error`: every assistant tool call is answered by exactly one
/// following tool message, unless that assistant message is the last one.
fn tool_call_pairing(messages: &[Value]) -> Result<(), String> {
    let mut pending: Option<Vec<&Value>> = None;
    let mut unpaired_ids = false;
    for message in messages {
        if has_role(message, "tool") {
            if unpaired_ids {
                continue;
            }
            let Some(pending) = pending.as_mut() else {
                return Err(
                    "A tool message must follow an assistant message with tool_calls.".into(),
                );
            };
            let id = message.get("tool_call_id").unwrap_or(&Value::Null);
            let Some(index) = pending.iter().position(|call_id| *call_id == id) else {
                return Err(format!(
                    "tool_call_id {id} does not match an unanswered tool call."
                ));
            };
            pending.remove(index);
            continue;
        }
        if pending.as_ref().is_some_and(|pending| !pending.is_empty()) {
            return Err("Tool calls have no tool message answering them.".into());
        }
        pending = None;
        unpaired_ids = false;
        let calls = message["tool_calls"]
            .as_array()
            .filter(|calls| !calls.is_empty());
        if let Some(calls) = calls.filter(|_| has_role(message, "assistant")) {
            // A set in Python: a repeated id is answered once.
            let mut ids: Vec<&Value> = Vec::new();
            for id in calls.iter().map(|call| &call["id"]) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            // Calls without ids cannot be paired; leave their results unchecked.
            unpaired_ids = ids.iter().any(|id| id.is_null());
            pending = (!unpaired_ids).then_some(ids);
        }
    }
    if pending.is_some_and(|pending| !pending.is_empty())
        && messages.last().is_some_and(|m| has_role(m, "tool"))
    {
        return Err("Tool calls have no tool message answering them.".into());
    }
    Ok(())
}

/// `_normalize_minimax_m3_request`: the thinking config mapped onto the template's
/// `thinking_mode`, and the effort kept only while it is in the enum and thinking
/// is on. An effort never changes the thinking mode.
pub(in crate::render) fn normalize(
    kwargs: &mut HashMap<String, Value>,
    effort: &mut Option<Value>,
    thinking: &Value,
) {
    let kwargs_effort = kwargs.remove("reasoning_effort").filter(|e| !e.is_null());
    let mut current = effort.take().or(kwargs_effort);
    if !thinking.is_null() {
        kwargs
            .entry("thinking_mode".into())
            .or_insert_with(|| thinking["type"].clone());
    }
    if kwargs
        .get("thinking_mode")
        .is_some_and(|mode| mode == "disabled")
    {
        // An effort means nothing once thinking is off.
        current = None;
    }
    *effort = current.filter(|e| e.as_str().is_some_and(|e| REASONING_EFFORTS.contains(&e)));
}

/// `_canonicalize_tool_message_order(sort_text_runs=True)`: each run of tool results
/// after an assistant's tool calls, sorted into call order when the ids pair one to one.
pub(super) fn canonical_tool_order(messages: Vec<Value>) -> Vec<Value> {
    let mut canonical = Vec::with_capacity(messages.len());
    let mut messages = messages.into_iter().peekable();
    while let Some(message) = messages.next() {
        let call_ids: Vec<Value> = message["tool_calls"]
            .as_array()
            .filter(|_| message["role"] == "assistant")
            .into_iter()
            .flatten()
            .map(|call| call["id"].clone())
            .collect();
        canonical.push(message);
        if call_ids.is_empty() {
            continue;
        }
        let mut run = Vec::new();
        while let Some(result) =
            messages.next_if(|m| m["role"] == "tool" || m["role"] == "function")
        {
            run.push(result);
        }
        let position = |message: &Value| {
            let id = message.get("tool_call_id").unwrap_or(&Value::Null);
            call_ids.iter().position(|call_id| call_id == id)
        };
        let unique = |ids: &[&Value]| (1..ids.len()).all(|i| !ids[..i].contains(&ids[i]));
        let result_ids: Vec<&Value> = run
            .iter()
            .map(|m| m.get("tool_call_id").unwrap_or(&Value::Null))
            .collect();
        let sortable = run.len() >= 2
            && call_ids.iter().all(|id| !id.is_null())
            && unique(&call_ids.iter().collect::<Vec<_>>())
            && run.iter().all(|m| position(m).is_some())
            && unique(&result_ids);
        if sortable {
            run.sort_by_key(|m| position(m));
        }
        canonical.extend(run);
    }
    canonical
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

fn template_message(
    mut message: Value,
    content_parts: Option<bool>,
    mut media: Option<&mut Vec<MediaRef>>,
) -> Result<Value, RenderError> {
    if let Some(fields) = message.as_object_mut() {
        // M3's templates read only the request's tools.
        fields.remove("tools");
    }
    let Some(parts) = message["content"].as_array() else {
        return Ok(message);
    };
    let content_parts = content_parts.ok_or_else(|| {
        RenderError::Declined("cannot determine the template's content format".into())
    })?;
    let mut texts = Vec::new();
    let mut kept = Vec::new();
    let mut has_images = false;
    let mut references = false;
    for part in parts {
        match part["type"].as_str() {
            Some("text" | "input_text") => {
                texts.push(part["text"].clone());
                kept.push(json!({"type": "text", "text": part["text"]}));
            }
            Some("image_url") if media.is_some() => {
                let Some(item) = MediaRef::from_image_url(&part["image_url"]) else {
                    return Err(RenderError::Declined("an image part with no url".into()));
                };
                if let Some(media) = media.as_deref_mut() {
                    media.push(item);
                }
                has_images = true;
                kept.push(json!({"type": "image"}));
            }
            Some(kind) if is_media_part_type(kind) => {
                return Err(RenderError::Declined("MiniMax-M3 media".into()));
            }
            Some("thinking" | "reasoning") => {
                return Err(RenderError::Declined("thinking content parts".into()));
            }
            Some("tool_reference") => {
                let Some(name) = part["name"].as_str() else {
                    return Err(RenderError::Failed(
                        "tool_reference content part requires a string name".into(),
                    ));
                };
                references = true;
                kept.push(json!({"type": "tool_reference", "name": name}));
            }
            _ => {}
        }
    }
    let joined: String = texts.iter().filter_map(Value::as_str).collect();
    if media.is_some() && joined.contains(IMAGE_PLACEHOLDER) {
        return Err(RenderError::Declined(
            "text that spells the image placeholder".into(),
        ));
    }
    if has_images {
        if !content_parts || references {
            return Err(RenderError::Declined(
                "image parts under the string content format or with tool_reference".into(),
            ));
        }
        message["content"] = Value::Array(kept);
        return Ok(message);
    }
    // Non-tool turns with only `tool_reference` parts still count as content in
    // Python while `visible_text` skips them. Tool results print `tool_reference`
    // dicts directly via Python `repr`, which dynamo-renderer reproduces natively.
    if content_parts && references && message["role"] != "tool" && texts.is_empty() {
        return Err(RenderError::Declined("tool_reference parts".into()));
    }
    message["content"] = if !content_parts || (message["role"] == "tool" && !references) {
        let texts: Vec<_> = texts.iter().filter_map(Value::as_str).collect();
        texts.join(" ").into()
    } else if message["role"] == "tool" {
        Value::Array(kept)
    } else {
        texts
            .into_iter()
            .map(|text| json!({"type": "text", "text": text}))
            .collect()
    };
    Ok(message)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::{Value, json};

    use super::IMAGE_PLACEHOLDER;
    use crate::render::{ChatFormatter, MediaKind, MediaPlaceholders, MediaRef, TemplateError};

    /// MiniMax-M3 is known by its think tags or its tool-call namespace token.
    #[test]
    fn template_selects_minimax_m3() {
        let formatter = |template: &str| {
            ChatFormatter::from_tokenizer_config(&json!({"chat_template": template})).unwrap()
        };
        assert!(matches!(
            formatter("{# <mm:think> #}"),
            ChatFormatter::MiniMaxM3 { .. }
        ));
        assert!(matches!(
            formatter("{# ]<]minimax[>[ #}"),
            ChatFormatter::MiniMaxM3 { .. }
        ));
        assert!(matches!(
            formatter("{# <think> #}"),
            ChatFormatter::HuggingFace { .. }
        ));
    }

    /// A `minimax_m3_vl` checkpoint served with `template`.
    fn checkpoint(template: &str) -> ChatFormatter {
        ChatFormatter::from_tokenizer_config_with_type(
            &json!({"chat_template": template}),
            Some("minimax_m3_vl"),
        )
        .unwrap()
    }

    fn render(formatter: &ChatFormatter, request: Value) -> Result<String, TemplateError> {
        formatter
            .render_request(request, &HashMap::new())
            .map(|(prompt, _)| prompt.into_text())
    }

    /// History arguments `{"x": <x>}`, answered by a tool result.
    fn tool_history(x: &str) -> Value {
        json!({"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "a",
                "type": "function",
                "function": {"name": "f", "arguments": format!("{{\"x\":{x}}}")},
            }]},
            {"role": "tool", "tool_call_id": "a", "content": "done"},
        ]})
    }

    /// A custom template that prints arguments with `tojson` renders Python
    /// float formatting natively and still declines `-0` (which serde_json
    /// cannot distinguish from `-0.0`).
    #[test]
    fn custom_template_keeps_float_arguments() {
        let formatter = checkpoint("{{ messages[1].tool_calls[0].function.arguments | tojson }}");
        assert_eq!(
            render(&formatter, tool_history("1.5")).unwrap(),
            r#"{"x": 1.5}"#
        );
        assert_eq!(
            render(&formatter, tool_history("1e20")).unwrap(),
            r#"{"x": 1e+20}"#
        );
        assert!(matches!(
            render(&formatter, tool_history("-0")),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "-0 or >64-bit integer"
        ));
    }

    /// A falsy `continue_final_message` or `return_assistant_tokens_mask` kwarg is
    /// `apply_chat_template`'s default and never reaches the template; a truthy
    /// one still fails the request.
    #[test]
    fn falsy_default_false_kwargs_render() {
        let formatter = checkpoint(
            "{{ messages[0].content }}|{{ continue_final_message is defined }}\
             |{{ return_assistant_tokens_mask is defined }}",
        );
        let request = |kwargs: Value| {
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": kwargs,
            })
        };
        for falsy in [json!(false), json!(null), json!(0), json!("")] {
            let kwargs = json!({
                "continue_final_message": falsy,
                "return_assistant_tokens_mask": falsy,
            });
            assert_eq!(
                render(&formatter, request(kwargs)).unwrap(),
                "Hi|False|False",
                "{falsy}"
            );
        }
        for (key, expected) in [
            (
                "continue_final_message",
                "continue_final_message is incompatible with add_generation_prompt or an assistant mask",
            ),
            (
                "return_assistant_tokens_mask",
                "return_assistant_tokens_mask requires return_dict=True",
            ),
        ] {
            assert!(
                matches!(
                    render(&formatter, request(json!({key: true}))),
                    Err(TemplateError::Renderer { ref message }) if message == expected
                ),
                "{key}"
            );
        }
    }

    const IMAGE_TEMPLATE: &str = "{% for m in messages %}{% if m.content is string %}{{ m.content }}\
        {% else %}{% for p in m.content %}{% if p.type == 'image' %}]<]image[>[\
        {% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}|{% endfor %}";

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

    fn render_images(
        formatter: &ChatFormatter,
        request: Value,
    ) -> Result<(String, Vec<MediaRef>), TemplateError> {
        formatter
            .render_request_with_media(request, &HashMap::new())
            .map(|rendered| {
                assert_eq!(rendered.placeholders.image, Some(IMAGE_PLACEHOLDER));
                assert_eq!(rendered.placeholders.video, None);
                assert_eq!(rendered.placeholders.audio, None);
                (rendered.prompt.into_text(), rendered.media)
            })
    }

    #[test]
    fn images_render_in_placeholder_order() {
        let formatter = checkpoint(IMAGE_TEMPLATE);
        assert_eq!(
            formatter.media_placeholders(),
            MediaPlaceholders {
                image: Some(IMAGE_PLACEHOLDER),
                video: None,
                audio: None,
            }
        );
        let request = json!({"messages": [
            {"role": "user", "content": [image("a"), {"type": "text", "text": "x"}, image("b")]},
            {"role": "assistant", "content": "y"},
            {"role": "user", "content": [{"type": "text", "text": "z"}, image("c")]},
        ]});
        assert_eq!(
            render_images(&formatter, request.clone()).unwrap(),
            (
                "]<]image[>[x]<]image[>[|y|z]<]image[>[|".to_owned(),
                vec![image_ref("a"), image_ref("b"), image_ref("c")]
            )
        );
        assert!(matches!(
            render(&formatter, request),
            Err(TemplateError::NeedsRenderFallback { ref message }) if message == "MiniMax-M3 media"
        ));
    }

    #[test]
    fn unrenderable_images_fall_back() {
        let formatter = checkpoint(IMAGE_TEMPLATE);
        let user = |content: Value| json!({"messages": [{"role": "user", "content": content}]});
        let text = |text: &str| json!({"type": "text", "text": text});
        let requests = [
            (
                user(json!([image("a"), {"type": "video_url", "video_url": {"url": "v"}}])),
                "MiniMax-M3 media",
            ),
            (
                user(json!([{"type": "input_image", "image_url": "a"}])),
                "MiniMax-M3 media",
            ),
            (
                user(json!([{"type": "image_url", "image_url": {}}])),
                "an image part with no url",
            ),
            (
                user(json!([image("a"), text("]<]image[>[")])),
                "text that spells the image placeholder",
            ),
            (
                user(json!([text("]<]image[>[")])),
                "text that spells the image placeholder",
            ),
            (
                user(json!([image("a"), {"type": "tool_reference", "name": "f"}])),
                "image parts under the string content format or with tool_reference",
            ),
            (
                user(json!([
                    image("a"),
                    {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
                ])),
                "MiniMax-M3 media",
            ),
            (
                user(json!([image("a"), text("]<]ima"), text("ge[>[")])),
                "text that spells the image placeholder",
            ),
            (
                json!({
                    "messages": [
                        {"role": "user", "content": [image("a")]},
                        {"role": "assistant", "content": "partial"},
                    ],
                    "continue_final_message": true,
                }),
                "images with continue_final_message",
            ),
        ];
        for (request, expected) in requests {
            assert!(
                matches!(
                    render_images(&formatter, request.clone()),
                    Err(TemplateError::NeedsRenderFallback { ref message }) if message == expected
                ),
                "{request}: expected decline `{expected}`"
            );
        }
        let string_format = checkpoint("{% for m in messages %}{{ m.content }}|{% endfor %}");
        assert_eq!(
            string_format.media_placeholders(),
            MediaPlaceholders::default()
        );
        assert!(matches!(
            render_images(&string_format, user(json!([image("a")]))),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "image parts under the string content format or with tool_reference"
        ));
        let other = ChatFormatter::from_tokenizer_config(&json!({"chat_template": IMAGE_TEMPLATE}))
            .unwrap();
        assert_eq!(other.media_placeholders(), MediaPlaceholders::default());
        assert!(matches!(
            render_images(&other, user(json!([image("a")]))),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "this formatter's media"
        ));
    }

    #[test]
    fn images_come_back_with_their_options() {
        let formatter = checkpoint(IMAGE_TEMPLATE);
        let capped = json!({"url": "a", "max_long_side_pixel": 448, "detail": "high"});
        let request = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": capped},
            image("b"),
            {"type": "image_url", "image_url": "c"},
        ]}]});
        let expected_options = json!({"max_long_side_pixel": 448, "detail": "high"})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            render_images(&formatter, request).unwrap().1,
            vec![
                MediaRef {
                    kind: MediaKind::Image,
                    source: "a".to_owned(),
                    options: expected_options,
                },
                image_ref("b"),
                image_ref("c"),
            ]
        );
    }

    #[test]
    fn typed_placeholder_falls_back_when_the_template_drops_an_image() {
        let skips_later_system_turns = "{% for m in messages %}\
            {% if m.role != 'system' or loop.first %}\
            {% if m.content is string %}{{ m.content }}\
            {% else %}{% for p in m.content %}{% if p.type == 'image' %}]<]image[>[\
            {% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}|{% endif %}{% endfor %}";
        let formatter = checkpoint(skips_later_system_turns);
        let dropped = json!({"messages": [
            {"role": "user", "content": "x"},
            {"role": "system", "content": [image("a")]},
        ]});
        assert!(matches!(
            render_images(&formatter, dropped),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "image placeholders that do not match the images"
        ));
        for quote in [
            json!("the token ]<]image[>[ is text"),
            json!([{"type": "text", "text": "the token ]<]image[>[ is text"}]),
        ] {
            let request = json!({"messages": [
                {"role": "user", "content": quote},
                {"role": "system", "content": [image("a")]},
            ]});
            assert!(
                matches!(
                    render_images(&formatter, request.clone()),
                    Err(TemplateError::NeedsRenderFallback { ref message })
                        if message == "text that spells the image placeholder"
                ),
                "{request}"
            );
        }
        let in_a_tool = json!({
            "messages": [{"role": "user", "content": [image("a")]}],
            "tools": [{"type": "function", "function": {
                "name": "f", "description": "prints ]<]image[>[", "parameters": {"type": "object"}
            }}],
        });
        assert!(matches!(
            render_images(&formatter, in_a_tool),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "text that spells the image placeholder"
        ));
    }

    #[test]
    fn off_effort_normalizes_to_none_before_validation() {
        let formatter = checkpoint("{{ messages[0].content }}");
        for request in [
            json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "off"}),
            json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning": {"effort": "off"}}),
            json!({"messages": [{"role": "user", "content": "Hi"}], "thinking": {"type": "enabled", "effort": "off"}}),
        ] {
            match render(&formatter, request.clone()) {
                Err(TemplateError::Renderer { message }) => {
                    assert!(
                        message.contains("got 'none'."),
                        "{request}: expected normalized 'none' in error, got: {message}"
                    );
                }
                other => panic!("{request}: expected Renderer error, got {other:?}"),
            }
        }
        let numeric =
            json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "0.5"});
        match render(&formatter, numeric) {
            Err(TemplateError::Renderer { message }) => {
                assert!(message.contains("got 0.5."), "{message}");
            }
            other => panic!("expected numeric effort error, got {other:?}"),
        }
        let bogus =
            json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "bogus"});
        match render(&formatter, bogus) {
            Err(TemplateError::Renderer { message }) => {
                assert!(message.contains("invalid reasoning effort"), "{message}");
            }
            other => panic!("expected invalid effort error, got {other:?}"),
        }
    }

    #[test]
    fn tool_reference_requires_string_name() {
        let formatter = checkpoint(IMAGE_TEMPLATE);
        for bad_part in [
            json!({"type": "tool_reference"}),
            json!({"type": "tool_reference", "name": null}),
            json!({"type": "tool_reference", "name": 123}),
        ] {
            let request = json!({
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": [bad_part.clone()]},
                ]
            });
            assert!(
                matches!(
                    render(&formatter, request),
                    Err(TemplateError::Renderer { ref message })
                        if message.contains("tool_reference content part requires a string name")
                ),
                "{bad_part}"
            );
        }
    }

    #[test]
    fn tool_reference_only_turn_handles_parts_and_string_templates() {
        let parts_fmt = checkpoint(concat!(
            "{%- for m in messages -%}[{{ m.role }}:",
            "{% if m.content is string %}{{ m.content }}{% else %}",
            "{% for p in m.content %}{{ p.type }}={{ p.name | default(p.text | default('')) }},{% endfor %}",
            "{% endif %}]{%- endfor -%}",
            "{# image #}",
        ));
        assert!(matches!(
            parts_fmt,
            ChatFormatter::MiniMaxM3 {
                content_parts: Some(true),
                ..
            }
        ));
        let tool_ref_only = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content": [{"type": "tool_reference", "name": "weather"}],
                },
            ]
        });
        assert_eq!(
            render(&parts_fmt, tool_ref_only.clone()).unwrap(),
            "[user:Hi][assistant:][tool:tool_reference=weather,]"
        );

        // Non-tool turn with only `tool_reference` parts still declines on `content_parts: true`.
        let user_ref_only = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "tool_reference", "name": "weather"}],
            }]
        });
        assert!(matches!(
            render(&parts_fmt, user_ref_only),
            Err(TemplateError::NeedsRenderFallback { ref message }) if message == "tool_reference parts"
        ));

        // String-format template (`content_parts: Some(false)`) flattens tool-turn content to text.
        let string_fmt =
            checkpoint("{%- for m in messages -%}[{{ m.role }}:{{ m.content }}]{%- endfor -%}");
        assert!(matches!(
            string_fmt,
            ChatFormatter::MiniMaxM3 {
                content_parts: Some(false),
                ..
            }
        ));
        assert_eq!(
            render(&string_fmt, tool_ref_only).unwrap(),
            "[user:Hi][assistant:][tool:]"
        );
        let string_with_text = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content": [
                        {"type": "text", "text": "ok"},
                        {"type": "tool_reference", "name": "weather"},
                    ],
                },
            ]
        });
        assert_eq!(
            render(&string_fmt, string_with_text).unwrap(),
            "[user:Hi][assistant:][tool:ok]"
        );
    }
}
