//! MiniMax-M3 and M3.1 prompts as SGLang's `serving_chat.py` renders them with
//! the checkpoint's Jinja template, on Dynamo's template formatter.

use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::{Value, json};

use super::ModelReasoningHooks;
use super::pydantic_dump::{
    continues_final_message, engine_message, parse_tool_arguments, split_jinja_continuation,
    tool_arguments,
};
use super::template_context::{
    prepare_model_jinja_args, prints_unlike_python, render_model_jinja, template_tools,
};
use crate::chat_protocol::is_media_part_type;
use crate::py::{python_float, python_json_compact};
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

/// The checkpoint template prints tool-call argument scalars through its `to_xml`
/// macro; a custom template may print them otherwise, `tojson` among them.
pub(crate) fn prints_arguments_as_xml(template: &str) -> bool {
    template.contains("macro to_xml(val, ns)") && template.contains("to_xml(v, ns_token)")
}

pub(crate) struct RenderTarget<'a> {
    pub formatter: &'a PromptFormatter,
    pub xml_arguments: bool,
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
        xml_arguments,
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
    for message in &mut messages {
        parse_tool_arguments(message)?;
    }
    // Other templates get numbers, and the check below declines the floats
    // minijinja prints unlike Python.
    if xml_arguments {
        for arguments in messages.iter_mut().flat_map(tool_arguments) {
            python_floats(arguments)?;
        }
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
                    part["type"] != "image" && part["text"].as_str().is_none_or(str::is_empty)
                })
        })
    }) {
        return Err(RenderError::Declined("content parts with no text".into()));
    }
    if messages
        .iter()
        .chain(tools.iter().flatten())
        .any(prints_unlike_python)
    {
        return Err(RenderError::Declined(
            "numbers serde_json prints unlike Python".into(),
        ));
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

/// The template prints argument scalars with `{{ val }}`, so floats (orjson reads
/// integers beyond 64 bits as floats too) reach it as Python's `repr` of them.
/// serde_json reads JSON `-0` as `-0.0` where orjson reads the integer `0`.
fn python_floats(value: &mut Value) -> Result<(), RenderError> {
    match value {
        Value::Number(number) if number.is_f64() => {
            let float = number.as_f64().unwrap_or_default();
            if float == 0.0 && float.is_sign_negative() {
                return Err(RenderError::Declined("-0".into()));
            }
            *value = python_float(float).into();
        }
        Value::Array(items) => items.iter_mut().try_for_each(python_floats)?,
        Value::Object(fields) => fields.values_mut().try_for_each(python_floats)?,
        _ => {}
    }
    Ok(())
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
                kept.push(json!({"type": "image"}));
            }
            Some(kind) if is_media_part_type(kind) => {
                return Err(RenderError::Declined("MiniMax-M3 media".into()));
            }
            Some("thinking" | "reasoning") => {
                return Err(RenderError::Declined("thinking content parts".into()));
            }
            Some("tool_reference") => references = true,
            _ => {}
        }
    }
    let joined: String = texts.iter().filter_map(Value::as_str).collect();
    if media.is_some() && joined.contains(IMAGE_PLACEHOLDER) {
        return Err(RenderError::Declined(
            "text that spells the image placeholder".into(),
        ));
    }
    let has_images = kept.len() > texts.len();
    if has_images {
        if !content_parts || references {
            return Err(RenderError::Declined(
                "image parts under the string content format or with tool_reference".into(),
            ));
        }
        message["content"] = Value::Array(kept);
        return Ok(message);
    }
    // The template skips a `tool_reference` part, but prints one in a tool result as
    // a Python dict, and a turn of only references still counts as content.
    if content_parts && references && (message["role"] == "tool" || texts.is_empty()) {
        return Err(RenderError::Declined("tool_reference parts".into()));
    }
    message["content"] = if !content_parts || message["role"] == "tool" {
        let texts: Vec<_> = texts.iter().filter_map(Value::as_str).collect();
        texts.join(" ").into()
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

    /// Only the checkpoint templates print argument scalars through `to_xml`.
    #[test]
    fn checkpoint_templates_print_arguments_as_xml() {
        for name in ["minimax-m3", "minimax-m3.1-flash"] {
            let path = format!(
                "{}/tests/fixtures/parity/{name}.json",
                env!("CARGO_MANIFEST_DIR")
            );
            let fixture: Value =
                serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            let formatter = checkpoint(fixture["chat_template"].as_str().unwrap());
            assert!(
                matches!(
                    formatter,
                    ChatFormatter::MiniMaxM3 {
                        xml_arguments: true,
                        ..
                    }
                ),
                "{name}"
            );
        }
        assert!(matches!(
            checkpoint("{{ messages | tojson }}"),
            ChatFormatter::MiniMaxM3 {
                xml_arguments: false,
                ..
            }
        ));
    }

    /// A custom template that prints arguments with `tojson` keeps their floats
    /// numbers, as Python does, rather than M3's `repr` strings.
    #[test]
    fn custom_template_keeps_float_arguments() {
        let formatter = checkpoint("{{ messages[1].tool_calls[0].function.arguments | tojson }}");
        assert_eq!(
            render(&formatter, tool_history("1.5")).unwrap(),
            r#"{"x": 1.5}"#
        );
        // A float minijinja prints unlike Python is left to the template path.
        assert!(matches!(
            render(&formatter, tool_history("1e20")),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "numbers serde_json prints unlike Python"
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
                user(json!([image("a"), {"type": "tool_reference", "tool_name": "f"}])),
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
}
