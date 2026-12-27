//! StepFun's Step-3.5-Flash, Step-3.7-Flash and Step-5-Preview prompts as
//! SGLang's `serving_chat.py` renders them with the checkpoint's Jinja template,
//! on Dynamo's template formatter.

use std::collections::HashMap;

use dynamo_renderer::PromptFormatter;
use serde_json::{Value, json};

use super::pydantic_dump::{
    continues_final_message, engine_message, parse_tool_arguments, split_jinja_continuation,
};
use super::template_context::{
    has_negative_zero, has_negative_zero_or_huge_int_float, prepare_model_jinja_args,
    render_model_jinja, template_tools,
};
use crate::chat_protocol::is_media_part_type;
use crate::render::RenderError;
use crate::render::template::ChatInput;

/// StepFun's templates (Step-3.5-Flash, Step-3.7-Flash, Step-5-Preview):
/// Qwen3-Coder's tool-call format, tool results in a `tool_response` turn, and
/// `<im_patch>` for images.
pub(crate) fn is_step3p5(template: &str) -> bool {
    [
        "<|im_start|>tool_response",
        "<im_patch>",
        "<function=",
        "<parameter=",
    ]
    .iter()
    .all(|text| template.contains(text))
}

/// Render an SGLang chat request body. Returns the prompt and the
/// `continue_final_message` prefix, which SGLang tokenizes separately.
pub(crate) fn render(
    formatter: &PromptFormatter,
    content_parts: Option<bool>,
    message_context: &str,
    request: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
) -> Result<(String, String), RenderError> {
    let format = input.format();
    let Some(messages) = request["messages"].as_array() else {
        return Err("messages must be an array".into());
    };
    // `_validate_request`.
    if messages.is_empty() {
        return Err("Messages cannot be empty.".into());
    }
    let (args, kwargs_continuation) =
        prepare_model_jinja_args(request, defaults, input, Default::default(), true)?;
    let tools = template_tools(request, input)?;
    let mut messages: Vec<Value> = messages
        .iter()
        .map(engine_message)
        .collect::<Result<_, _>>()?;
    let has_unrepresentable_number = messages
        .iter()
        .chain(tools.iter().flatten())
        .any(has_negative_zero_or_huge_int_float);
    for message in &mut messages {
        parse_tool_arguments(message)?;
    }
    let mut messages = messages
        .into_iter()
        .map(|message| template_message(message, content_parts))
        .collect::<Result<Vec<_>, _>>()?;
    let continuing = continues_final_message(request)?;
    let prefix = split_jinja_continuation(&mut messages, continuing, format);
    // `apply_chat_template` fails on an empty conversation.
    if messages.is_empty() {
        return Err("no messages to render".into());
    }
    if has_unrepresentable_number || messages.iter().any(has_negative_zero) {
        return Err(RenderError::Declined("-0 or >64-bit integer".into()));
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
    Ok((prompt, prefix))
}

/// The message SGLang's Jinja path hands the template: content as
/// `process_content_for_template_format` (the template's content format) and
/// `normalize_tool_content` leave it.
fn template_message(mut message: Value, content_parts: Option<bool>) -> Result<Value, RenderError> {
    if let Some(fields) = message.as_object_mut() {
        // StepFun's templates read only the request's tools.
        fields.remove("tools");
    }
    let Some(parts) = message["content"].as_array() else {
        return Ok(message);
    };
    let content_parts = content_parts.ok_or_else(|| {
        RenderError::Declined("cannot determine the template's content format".into())
    })?;
    let mut kept = Vec::new();
    for part in parts {
        match part["type"].as_str() {
            Some("text" | "input_text") => kept.push(json!({"type": "text", "text": part["text"]})),
            Some(kind) if is_media_part_type(kind) => {
                return Err(RenderError::Declined("StepFun media".into()));
            }
            Some("thinking" | "reasoning") => {
                return Err(RenderError::Declined("thinking content parts".into()));
            }
            // The template skips every part but text and images.
            Some("tool_reference") if content_parts => {
                kept.push(json!({"type": "tool_reference", "name": part["name"]}));
            }
            _ => {}
        }
    }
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

    use serde_json::{Value, json};

    use crate::render::{ChatFormatter, TemplateError};

    /// StepFun's markers, and the keyword that selects content parts lists.
    const MARKERS: &str = "{# <|im_start|>tool_response <im_patch> <function= <parameter= image #}";

    fn formatter(template: &str) -> ChatFormatter {
        ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": template,
            "bos_token": "<s>",
        }))
        .unwrap()
    }

    fn render(formatter: &ChatFormatter, request: Value) -> Result<String, TemplateError> {
        formatter
            .render_request(request, &HashMap::new())
            .map(|(prompt, prefix)| prompt.into_text() + &prefix)
    }

    /// StepFun is known by its tool-response turn, image patch and Qwen3-Coder
    /// tool-call tags; the checkpoint templates take content parts lists.
    #[test]
    fn template_selects_step3p5() {
        assert!(matches!(
            formatter(MARKERS),
            ChatFormatter::Step3p5 {
                content_parts: Some(true),
                ..
            }
        ));
        assert!(matches!(
            formatter(&MARKERS.replace("<im_patch>", "")),
            ChatFormatter::HuggingFace { .. }
        ));
        for name in ["step-5-preview", "step-3.7-flash", "step-3.5-flash"] {
            let path = format!(
                "{}/tests/fixtures/parity/{name}.json",
                env!("CARGO_MANIFEST_DIR")
            );
            let fixture: Value =
                serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            assert!(
                matches!(
                    formatter(fixture["chat_template"].as_str().unwrap()),
                    ChatFormatter::Step3p5 {
                        content_parts: Some(true),
                        ..
                    }
                ),
                "{name}"
            );
        }
    }

    /// The template sees SGLang's messages, not Dynamo's rewrite of them: parts
    /// lists stay lists, and a later system turn keeps its role and name.
    #[test]
    fn template_sees_sglang_messages() {
        let formatter = formatter(&format!(
            "{MARKERS}{{{{ bos_token }}}}{{% for m in messages %}}[{{{{ m.role }}}}\
             {{% if m.name is defined %}}:{{{{ m.name }}}}{{% endif %}}|\
             {{% if m.content is string %}}{{{{ m.content }}}}\
             {{% else %}}{{% for p in m.content %}}<{{{{ p.text }}}}>{{% endfor %}}{{% endif %}}]\
             {{% endfor %}}"
        ));
        let prompt = render(
            &formatter,
            json!({"messages": [
                {"role": "user", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]},
                {"role": "system", "name": "observation", "content": "O"},
            ]}),
        )
        .unwrap();
        assert_eq!(prompt, "<s>[user|<A><B>][system:observation|O]");
    }

    /// A template whose content format cannot be told leaves parts lists to the
    /// engine; Dynamo's special tokens would win over kwargs, so those decline too.
    #[test]
    fn declines_what_it_cannot_render_as_sglang() {
        let assert_declined = |result: Result<String, TemplateError>, expected: &str| {
            assert!(
                matches!(
                    result,
                    Err(TemplateError::NeedsRenderFallback { ref message }) if message == expected
                ),
                "expected decline `{expected}`, got {result:?}"
            );
        };
        // HF `generation` blocks are preprocessed so the AST still resolves
        // `content_parts: Some(false)`; an unknown format (`None`) declines parts.
        let parsed_generation = formatter(&format!(
            "{}{{% generation %}}{{% endgeneration %}}",
            MARKERS.replace("image", "")
        ));
        assert!(matches!(
            parsed_generation,
            ChatFormatter::Step3p5 {
                content_parts: Some(false),
                ..
            }
        ));
        let ChatFormatter::Step3p5 {
            formatter: inner,
            thinking,
            message_context,
            response_template_parser,
            ..
        } = parsed_generation
        else {
            unreachable!()
        };
        let unknown_format = ChatFormatter::Step3p5 {
            formatter: inner,
            thinking,
            content_parts: None,
            message_context,
            response_template_parser,
        };
        let parts =
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "A"}]}]});
        assert_declined(
            render(&unknown_format, parts),
            "cannot determine the template's content format",
        );
        let checkpoint = formatter(&format!("{MARKERS}{{{{ bos_token }}}}"));
        let kwargs = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"bos_token": "X"},
        });
        assert_declined(
            render(&checkpoint, kwargs),
            "chat_template_kwargs.bos_token",
        );
        let media = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]}]});
        assert_declined(render(&checkpoint, media), "StepFun media");
        // orjson parses nesting serde_json's recursion limit rejects.
        let nested = format!("{{\"a\": {}{}}}", "[".repeat(200), "]".repeat(200));
        let deep = json!({"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": nested}},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "r"},
        ]});
        assert_declined(render(&checkpoint, deep), "deeply nested tool arguments");
    }

    /// Kwargs that fail Python's `apply_chat_template` fail here too, rather than
    /// falling back to a template render a host could serve.
    #[test]
    fn apply_chat_template_kwargs_fail() {
        let checkpoint = formatter(&format!("{MARKERS}{{{{ messages[0].content }}}}"));
        let request = |kwargs: Value| {
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": kwargs,
            })
        };
        for (kwargs, expected) in [
            (json!({"tokenize": false}), "chat_template_kwargs.tokenize"),
            (json!({"tools": []}), "chat_template_kwargs.tools"),
            (
                json!({"continue_final_message": true}),
                "continue_final_message is incompatible with add_generation_prompt or an assistant mask",
            ),
        ] {
            assert!(
                matches!(
                    render(&checkpoint, request(kwargs.clone())),
                    Err(TemplateError::Renderer { ref message }) if message == expected
                ),
                "{kwargs}: expected Renderer `{expected}`"
            );
        }
        let defaults = HashMap::from([("return_dict".to_owned(), json!(false))]);
        assert!(matches!(
            checkpoint.render_request(request(json!({})), &defaults),
            Err(TemplateError::Renderer { ref message })
                if message == "chat_template_kwargs.return_dict"
        ));
        // The request's own template is a 400 (`_validate_request`); a server
        // default renders another template, on the engine.
        assert!(matches!(
            render(&checkpoint, request(json!({"chat_template": "X"}))),
            Err(TemplateError::Renderer { ref message })
                if message == "Request-supplied chat_template is not allowed."
        ));
        let defaults = HashMap::from([("chat_template".to_owned(), json!("X"))]);
        assert!(matches!(
            checkpoint.render_request(request(json!({})), &defaults),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message == "chat_template_kwargs.chat_template"
        ));
        // A falsy flag is `apply_chat_template`'s default and renders identically.
        assert_eq!(
            render(
                &checkpoint,
                request(json!({"continue_final_message": false}))
            )
            .unwrap(),
            render(&checkpoint, request(json!({}))).unwrap(),
        );
        // A failing reserved kwarg must still surface as 400 even when paired
        // with an earlier declining kwarg (`bos_token`) or server-default `chat_template`.
        assert!(matches!(
            render(
                &checkpoint,
                request(json!({"bos_token": "<s>", "tokenize": false}))
            ),
            Err(TemplateError::Renderer { ref message })
                if message == "chat_template_kwargs.tokenize"
        ));
        assert!(matches!(
            checkpoint.render_request(request(json!({"tokenize": false})), &defaults),
            Err(TemplateError::Renderer { ref message })
                if message == "chat_template_kwargs.tokenize"
        ));
    }

    /// pydantic reads a numeric-string effort as a float, which a kwargs effort can
    /// still replace; an effort outside the tiers and [0, 0.99] is rejected.
    #[test]
    fn request_effort_follows_pydantic() {
        let formatter = formatter(&format!("{MARKERS}{{{{ reasoning_effort }}}}"));
        let request = |effort: Value, kwargs: Value| {
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": effort,
                "chat_template_kwargs": kwargs,
            })
        };
        assert_eq!(
            render(&formatter, request(json!("0.5"), json!({}))).unwrap(),
            "0.5"
        );
        assert_eq!(
            render(
                &formatter,
                request(json!("0.5"), json!({"reasoning_effort": "low"}))
            )
            .unwrap(),
            "low"
        );
        for invalid in [json!("bogus"), json!(5), json!(true), json!("nan")] {
            match render(&formatter, request(invalid.clone(), json!({}))) {
                Err(TemplateError::Renderer { message }) => {
                    assert!(
                        message.contains("invalid reasoning effort")
                            || message.contains("[0, 0.99]"),
                        "{invalid}: {message}"
                    );
                }
                other => panic!("{invalid}: expected Renderer error, got {other:?}"),
            }
        }
    }

    /// `thinking.effort` outranks `reasoning_effort` and is normalized like it
    /// (`"off"` -> `"none"`, numeric strings -> float) so
    /// `template_reasoning_args` does not leave the raw `thinking.effort` value
    /// shadowing the coerced field.
    #[test]
    fn thinking_effort_is_normalized_and_coerced() {
        let formatter = formatter(&format!(
            "{MARKERS}{{{{ reasoning_effort | tojson }}}}|\
             {{{{ reasoning_effort is number }}}}|\
             {{{{ enable_thinking }}}}"
        ));
        let off = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"effort": "off"},
        });
        assert_eq!(render(&formatter, off).unwrap(), "\"none\"|False|False");

        let numeric = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"effort": "0.5"},
        });
        assert_eq!(render(&formatter, numeric).unwrap(), "0.5|True|True");

        let overridden = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"effort": "0.5"},
            "chat_template_kwargs": {"reasoning_effort": "low"},
        });
        assert_eq!(
            render(&formatter, overridden).unwrap(),
            "\"low\"|False|True"
        );

        let bogus = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"effort": "bogus"},
        });
        match render(&formatter, bogus) {
            Err(TemplateError::Renderer { message }) => {
                assert!(message.contains("invalid reasoning effort"), "{message}");
            }
            other => panic!("expected invalid effort error, got {other:?}"),
        }

        let required_without_tools = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tool_choice": "required",
        });
        match render(&formatter, required_without_tools) {
            Err(TemplateError::Renderer { message }) => {
                assert_eq!(
                    message,
                    "Tools cannot be empty if tool choice is set to required."
                );
            }
            other => panic!("expected required-without-tools error, got {other:?}"),
        }
    }
}
