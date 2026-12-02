//! Chat prompt rendering: adapts the server's wire request to the
//! `sglang-processor` formatters.

use std::collections::HashMap;

use serde_json::Value;
use sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest;

pub use sglang_processor::ChatFormatter;
use sglang_processor::{ChatPrepareOptions, TemplateError, ValidatedChat};

pub(super) use crate::message::request::RenderedChat;

/// Extra variables for the chat template (`chat_template_kwargs`).
pub type ChatTemplateKwargs = HashMap<String, serde_json::Value>;

/// Standalone server validation options: run full Draft 2020-12 structural
/// schema validation while allowing `pattern` / `patternProperties` regexes
/// without a Python fallback engine.
pub(super) const STANDALONE_PREPARE_OPTIONS: ChatPrepareOptions = ChatPrepareOptions {
    allow_unverified_schema_regex: true,
};

/// Render a chat request for the tokenizer pool: the raw `body` through the
/// SGLang request path, or `request` through the template when that declines it;
/// either way the `continue_final_message` text stays apart from the prompt.
pub(super) fn render_chat(
    formatter: &ChatFormatter,
    body: Value,
    request: &CreateChatCompletionRequest,
    defaults: &ChatTemplateKwargs,
) -> Result<RenderedChat, TemplateError> {
    render_or_compat(
        formatter,
        || formatter.prepare_chat_with(&body, defaults, STANDALONE_PREPARE_OPTIONS),
        || formatter.prepare_chat_compat(request, &body, defaults),
        |error| error,
    )
}

/// Skip the strict renderer when lowering already observed `NeedsRenderFallback`.
pub(super) fn render_chat_compat(
    formatter: &ChatFormatter,
    body: Value,
    request: &CreateChatCompletionRequest,
    defaults: &ChatTemplateKwargs,
) -> Result<RenderedChat, TemplateError> {
    if formatter.allows_compat_fallback() {
        formatter.prepare_chat_compat(request, &body, defaults)
    } else {
        formatter.prepare_chat_with(&body, defaults, STANDALONE_PREPARE_OPTIONS)
    }
}

pub(super) fn render_validated_chat(
    formatter: &ChatFormatter,
    chat: ValidatedChat,
    defaults: &ChatTemplateKwargs,
) -> Result<RenderedChat, TemplateError> {
    render_or_compat(
        formatter,
        || chat.prepare(formatter, defaults),
        || {
            // Compatibility rendering needs the original history, including its roles.
            // Note: in the rare intersection where a `developer` message carries
            // message-level `tools` and the strict renderer declines, Dynamo's typed
            // `ChatCompletionRequestDeveloperMessage` drops message-level `tools`.
            let body = chat.body();
            let typed = super::chat::ChatRequest::from_fields(body, body)
                .map_err(|source| TemplateError::Config { source })?;
            formatter.prepare_chat_compat(&typed.request, body, defaults)
        },
        |error| error,
    )
}

pub(super) fn render_or_compat<E>(
    formatter: &ChatFormatter,
    prepare: impl FnOnce() -> Result<RenderedChat, TemplateError>,
    compat: impl FnOnce() -> Result<RenderedChat, E>,
    map_err: impl FnOnce(TemplateError) -> E,
) -> Result<RenderedChat, E> {
    match prepare() {
        Ok(rendered) => Ok(rendered),
        Err(TemplateError::NeedsRenderFallback { .. }) if formatter.allows_compat_fallback() => {
            compat()
        }
        Err(error) => Err(map_err(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_utils::checkpoint_formatter;
    use super::*;

    #[test]
    fn legacy_prepare_chat_prompt_merges_template_and_request_stops() {
        let formatter =
            sglang_processor::load_chat_formatter(None, None, None, Some("llama-2")).unwrap();
        let body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "red"}],
            "stop": "end",
        });
        let mut request = super::super::chat::ChatRequest::from_fields(&body, &body)
            .unwrap()
            .request;
        super::super::chat::prepare_chat_prompt(&formatter, body, &mut request, &HashMap::new())
            .unwrap();
        assert_eq!(
            request.stop.unwrap().strings().unwrap(),
            ["[INST]", "[/INST]", "<<SYS>>", "<</SYS>>", "end"]
        );
    }

    /// Negative-zero floats Qwen3.8's strict renderer declines (serde_json
    /// cannot distinguish `-0` from `-0.0`) still render through the template
    /// instead of failing the request.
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
            assert!(matches!(
                formatter.render_request(body.clone(), &HashMap::new()),
                Err(TemplateError::NeedsRenderFallback { .. })
            ));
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
