//! Chat prompt rendering: adapts the server's wire request to the
//! `sglang-processor` formatters.

use std::collections::HashMap;

use serde_json::Value;
use sglang_processor::dynamo_protocols::types::{
    ChatCompletionRequestMessage, ChatCompletionRequestMessageContentPartText,
    ChatCompletionRequestUserMessageContent, ChatCompletionRequestUserMessageContentPart,
    CreateChatCompletionRequest,
};
use sglang_processor::dynamo_renderer::{RenderedPrompt, RenderedSegment};

pub use sglang_processor::ChatFormatter;
use sglang_processor::{TemplateArgs, TemplateError};

use crate::message::config::ServerArgs;
pub(super) use crate::message::request::RenderedChat;

/// Extra variables for the chat template (`chat_template_kwargs`).
pub type ChatTemplateKwargs = HashMap<String, serde_json::Value>;

/// Render a chat request for the tokenizer pool: the raw `body` through the
/// SGLang request path, or `request` through the template when that declines it;
/// either way the `continue_final_message` text stays apart from the prompt.
pub(super) fn render_chat(
    formatter: &ChatFormatter,
    body: Value,
    request: &CreateChatCompletionRequest,
    defaults: &ChatTemplateKwargs,
) -> Result<RenderedChat, TemplateError> {
    let args = TemplateArgs::new(&body, defaults);
    let ids = formatter.encode_request(&body, defaults).transpose()?;
    let (rendered, ids) = match formatter.render_request(body, defaults) {
        Err(TemplateError::NeedsRenderFallback { .. }) => {
            (formatter.render_template(request, &args), None)
        }
        rendered => (rendered, ids),
    };
    rendered.map(|(prompt, continuation)| RenderedChat {
        prompt,
        continuation,
        ids,
        image_placeholder: None,
    })
}

/// [`render_chat`] on a multimodal server, where DeepSeek renders the images
/// too: their sources in its placeholder order, `None` for other formatters.
pub(super) fn render_multimodal_chat(
    formatter: &ChatFormatter,
    body: Value,
    request: &CreateChatCompletionRequest,
    server_args: &ServerArgs,
) -> Result<(RenderedChat, Option<Vec<String>>), TemplateError> {
    let defaults = &server_args.default_chat_template_kwargs;
    if let ChatFormatter::DeepSeekV4(Some(_)) | ChatFormatter::DeepSeekV41(Some(_)) = formatter {
        let encoded = (formatter.encode_multimodal_request(body, defaults))
            .expect("DeepSeek encodes with its tokenizer")?;
        let chat = RenderedChat {
            prompt: RenderedPrompt::text(encoded.text),
            continuation: String::new(),
            ids: Some(encoded.ids),
            image_placeholder: None,
        };
        return Ok((chat, Some(encoded.images)));
    }
    let inkling = (server_args.model_config.model_type.as_deref())
        .is_some_and(|model_type| model_type.eq_ignore_ascii_case("inkling_mm_model"));
    // `select_chat_formatter` picks Inkling's own renderer on this condition.
    let chat = if inkling && server_args.chat_template.is_none() {
        render_inkling_chat(formatter, body, request, defaults)?
    } else {
        render_chat(formatter, body, request, defaults)?
    };
    Ok((chat, None))
}

/// Inkling's chat split after each image's `<|content_image|>`, where Python writes -101.
/// An image renders as a text part holding a random per-request marker would, as in
/// `render_inkling_messages`, so the marker's block locates it.
fn render_inkling_chat(
    formatter: &ChatFormatter,
    body: Value,
    request: &CreateChatCompletionRequest,
    defaults: &ChatTemplateKwargs,
) -> Result<RenderedChat, TemplateError> {
    let marker = format!("sglang-inkling-image-{}", uuid::Uuid::new_v4().simple());
    let mut marked = request.clone();
    let mut images = 0;
    for message in &mut marked.messages {
        if let ChatCompletionRequestMessage::User(user) = message
            && let ChatCompletionRequestUserMessageContent::Array(parts) = &mut user.content
        {
            for part in parts {
                if let ChatCompletionRequestUserMessageContentPart::ImageUrl(_) = part {
                    *part =
                        ChatCompletionRequestMessageContentPartText::from(marker.as_str()).into();
                    images += 1;
                }
            }
        }
    }
    let chat = render_chat(formatter, body, &marked, defaults)?;
    let pieces: Vec<&str> = (chat.prompt.as_str())
        .split(&format!("<|content_text|>{marker}<|end_message|>"))
        .collect();
    if pieces.len() != images + 1 {
        return Err(TemplateError::Renderer {
            message: "a message spells the Inkling image marker".into(),
        });
    }
    let segments = (pieces.iter().enumerate())
        .map(|(index, piece)| {
            let open = if index == 0 { "" } else { "<|end_message|>" };
            let close = if index == images {
                ""
            } else {
                "<|content_image|>"
            };
            RenderedSegment::new(format!("{open}{piece}{close}"), true)
        })
        .collect();
    Ok(RenderedChat {
        prompt: RenderedPrompt::segmented(segments),
        image_placeholder: Some(-101),
        ..chat
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_utils::checkpoint_formatter;
    use super::*;

    /// Negative-zero tool history takes the GLM fallback with real messages.
    #[test]
    fn glm53_fallback_preserves_messages_and_continuation() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../../sglang-processor/tests/fixtures/parity/glm-5.3.json"
        ))
        .unwrap();
        let formatter = checkpoint_formatter(
            &fixture["config"],
            fixture["chat_template"].as_str().unwrap(),
        );
        assert!(matches!(formatter, ChatFormatter::Glm53 { .. }));
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == "negative_zero_arguments")
            .unwrap();
        for continuing in [false, true] {
            let mut body = case["request"].clone();
            body["chat_template_kwargs"] = serde_json::json!({"__sglang_glm53_messages": []});
            let tool_result = body["messages"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|message| message["role"] == "tool")
                .unwrap();
            tool_result["content"] = serde_json::json!([
                {"type": "text", "text": "a"},
                {"type": "text", "text": "b"}
            ]);
            if continuing {
                body["continue_final_message"] = true.into();
                body["messages"]
                    .as_array_mut()
                    .unwrap()
                    .push(serde_json::json!({
                        "role": "assistant", "content": "Partial answer"
                    }));
            }
            assert!(matches!(
                formatter.render_request(body.clone(), &HashMap::new()),
                Err(TemplateError::NeedsRenderFallback { .. })
            ));
            let request = serde_json::from_value(body.clone()).unwrap();
            let rendered = render_chat(&formatter, body, &request, &HashMap::new()).unwrap();
            let prompt = rendered.prompt.as_str();
            assert!(prompt.contains("<|user|>Hi"), "{prompt}");
            assert!(
                prompt.contains("<tool_call>foo<arg_key>x</arg_key>"),
                "{prompt}"
            );
            assert!(
                prompt.contains("<arg_key>y</arg_key><arg_value>-0.0</arg_value>"),
                "{prompt}"
            );
            assert!(
                prompt.contains("<|observation|><tool_response>a b</tool_response>"),
                "{prompt}"
            );
            assert!(
                !prompt.contains("<tool_response>ab</tool_response>"),
                "{prompt}"
            );
            assert!(
                prompt.ends_with("<|user|>More<|assistant|><think>"),
                "{prompt}"
            );
            assert_eq!(
                rendered.continuation,
                if continuing { "Partial answer" } else { "" }
            );
        }
    }

    /// Negative-zero inputs Qwen3.8's renderer declines render through the
    /// template instead of failing the request.
    #[test]
    fn declined_requests_render_through_the_template() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../sglang-processor/tests/fixtures/parity/qwen3.8-27b.json"
        );
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let template = fixture["chat_template"].as_str().unwrap();
        let formatter = checkpoint_formatter(&fixture["config"], template);
        assert!(matches!(formatter, ChatFormatter::Qwen38 { .. }));

        let cases = [
            (
                "history_negative_zero_arguments",
                serde_json::json!({
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": null, "tool_calls": [{
                            "id": "a",
                            "type": "function",
                            "function": {"name": "foo", "arguments": "{\"x\": -0.0}"}
                        }]},
                        {"role": "tool", "tool_call_id": "a", "content": "r"},
                        {"role": "user", "content": "More"}
                    ]
                }),
            ),
            (
                "tool_negative_zero_default",
                serde_json::json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "foo",
                            "parameters": {
                                "type": "object",
                                "properties": {"x": {"type": "number", "default": -0.0}}
                            }
                        }
                    }]
                }),
            ),
        ];

        for (name, body) in cases {
            assert!(
                matches!(
                    formatter.render_request(body.clone(), &HashMap::new()),
                    Err(TemplateError::NeedsRenderFallback { ref message })
                        if message == "-0 or >64-bit integer"
                ),
                "{name}: expected -0 or >64-bit integer render fallback"
            );
            let request: CreateChatCompletionRequest =
                serde_json::from_value(body.clone()).unwrap();
            let rendered = render_chat(&formatter, body, &request, &HashMap::new())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let prompt = rendered.prompt.as_str();
            assert!(
                prompt.contains("foo") && prompt.contains("<|im_start|>assistant\n<think>"),
                "{name}: {prompt}"
            );
        }
    }

    /// MiniMax-M3's request validation is a hard error, not a decline: Python
    /// rejects these with 400 (`_validate_minimax_m3_request`), and sglang-server
    /// has no engine to fall back to — so they must not reach the generic
    /// template, which would serve a late `root` or an unanswered tool call.
    #[test]
    fn minimax_m3_validation_errors_do_not_fall_back() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json"
        );
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let template = fixture["chat_template"].as_str().unwrap();
        let formatter = checkpoint_formatter(&fixture["config"], template);
        assert!(matches!(formatter, ChatFormatter::MiniMaxM3 { .. }));

        // An assistant tool call answered by a *second*, unpaired tool message:
        // `_validate_minimax_m3_request` rejects it (tool calls and results must
        // pair up), so rendering must fail rather than fall back to the template.
        let body = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "foo", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "a", "content": "r"},
                {"role": "tool", "tool_call_id": "b", "content": "extra"},
            ],
        });
        let request: CreateChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        match render_chat(&formatter, body, &request, &HashMap::new()) {
            Err(TemplateError::Renderer { .. }) => {}
            Err(other) => panic!("expected a Renderer error, got {other:?}"),
            Ok(_) => panic!("an unpaired tool message must not render"),
        }
    }
}
