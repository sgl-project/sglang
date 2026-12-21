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
/// SGLang request path, or `request` through the template when that declines it
/// (or directly when `prefer_compat` is set because lowering already observed
/// `NeedsRenderFallback`); either way the `continue_final_message` text stays
/// apart from the prompt.
pub(super) fn render_chat(
    formatter: &ChatFormatter,
    body: &Value,
    request: &CreateChatCompletionRequest,
    defaults: &ChatTemplateKwargs,
    prefer_compat: bool,
) -> Result<RenderedChat, TemplateError> {
    render_or_compat(
        formatter,
        prefer_compat,
        || formatter.prepare_chat_with(body, defaults, STANDALONE_PREPARE_OPTIONS),
        || {
            reject_compat_non_system_message_tools(body)?;
            formatter.prepare_chat_compat(request, body, defaults)
        },
        |error| error,
    )
}

pub(super) fn render_validated_chat(
    formatter: &ChatFormatter,
    chat: &ValidatedChat,
    defaults: &ChatTemplateKwargs,
    prefer_compat: bool,
) -> Result<RenderedChat, TemplateError> {
    render_or_compat(
        formatter,
        prefer_compat,
        || chat.prepare(formatter, defaults),
        || prepare_validated_chat_compat(formatter, chat, defaults),
        |error| error,
    )
}

/// Dynamo's typed non-system messages (e.g. `developer`) drop message-level
/// `tools`, so compatibility rendering must reject them rather than silently
/// omitting declarations that `ValidatedChat` accepted and enforces.
pub(super) fn reject_compat_non_system_message_tools(body: &Value) -> Result<(), TemplateError> {
    let has_non_system_tools = body["messages"].as_array().is_some_and(|messages| {
        messages.iter().any(|message| {
            let is_system = message["role"]
                .as_str()
                .is_some_and(|role| role.eq_ignore_ascii_case("system"));
            !is_system
                && message["tools"]
                    .as_array()
                    .is_some_and(|tools| !tools.is_empty())
        })
    });
    if has_non_system_tools {
        return Err(TemplateError::Renderer {
            message: "non-system message-level tools require strict template rendering".into(),
        });
    }
    Ok(())
}

fn prepare_validated_chat_compat(
    formatter: &ChatFormatter,
    chat: &ValidatedChat,
    defaults: &ChatTemplateKwargs,
) -> Result<RenderedChat, TemplateError> {
    reject_compat_non_system_message_tools(chat.body())?;
    // Re-deserialize the original history for compat rendering; Dynamo's
    // typed developer message omits message-level `tools`.
    let typed = super::chat::ChatRequest::from_fields(chat.body())
        .map_err(|source| TemplateError::Config { source })?;
    formatter.prepare_chat_compat(&typed.request, chat.body(), defaults)
}

pub(super) fn render_or_compat<E>(
    formatter: &ChatFormatter,
    prefer_compat: bool,
    prepare: impl FnOnce() -> Result<RenderedChat, TemplateError>,
    compat: impl FnOnce() -> Result<RenderedChat, E>,
    map_err: impl FnOnce(TemplateError) -> E,
) -> Result<RenderedChat, E> {
    if prefer_compat && formatter.allows_compat_fallback() {
        return compat();
    }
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
            let rendered =
                render_chat(&formatter, &body, &request, &HashMap::new(), false).unwrap();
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

    #[test]
    fn legacy_prepare_chat_prompt_merges_template_and_request_stops() {
        let formatter =
            sglang_processor::load_chat_formatter(None, None, None, Some("llama-2")).unwrap();
        let body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "red"}],
            "stop": "end",
        });
        let mut request = super::super::chat::ChatRequest::from_fields(&body)
            .unwrap()
            .request;
        super::super::chat::prepare_chat_prompt(&formatter, &body, &mut request, &HashMap::new())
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
            let rendered = render_chat(&formatter, &body, &request, &HashMap::new(), false)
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
        match render_chat(&formatter, &body, &request, &HashMap::new(), false) {
            Err(TemplateError::Renderer { .. }) => {}
            Err(other) => panic!("expected a Renderer error, got {other:?}"),
            Ok(_) => panic!("an unpaired tool message must not render"),
        }
    }

    #[test]
    fn validated_chat_compat_honors_fallback_policy() {
        let empty = ChatTemplateKwargs::new();
        let formatter = checkpoint_formatter(
            &serde_json::json!({"model_type": "llama"}),
            "{{ messages[0].content }}",
        );
        let body = serde_json::json!({
            "model": "model",
            "messages": [
                {"role": "user", "content": "red"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": {"x": 1}}}
                ]},
            ],
        });
        let chat = ValidatedChat::new(body.clone(), &empty, STANDALONE_PREPARE_OPTIONS).unwrap();
        let rendered = render_validated_chat(&formatter, &chat, &empty, true).unwrap();
        assert_eq!(rendered.prompt.as_str(), "red");

        // Server-default `chat_template` overrides cannot be applied by the
        // compiled checkpoint formatter, so compat rendering must decline
        // rather than silently rendering the wrong template.
        let template_defaults: ChatTemplateKwargs = [(
            "chat_template".into(),
            Value::String("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
        )]
        .into();
        let template_chat =
            ValidatedChat::new(body, &template_defaults, STANDALONE_PREPARE_OPTIONS).unwrap();
        match render_validated_chat(&formatter, &template_chat, &template_defaults, true) {
            Err(TemplateError::NeedsRenderFallback { message }) => {
                assert_eq!(message, "chat_template_kwargs.chat_template");
            }
            other => panic!("expected chat_template NeedsRenderFallback, got {other:?}"),
        }

        // Developer message-level tools are dropped by Dynamo's typed message
        // schema, so compat rendering must reject them rather than omitting them.
        let dev_tools_body = serde_json::json!({
            "model": "model",
            "messages": [
                {
                    "role": "developer",
                    "content": "be helpful",
                    "tools": [{"type": "function", "function": {"name": "ping"}}],
                },
                {"role": "user", "content": "red"},
            ],
        });
        let dev_chat =
            ValidatedChat::new(dev_tools_body, &empty, STANDALONE_PREPARE_OPTIONS).unwrap();
        match render_validated_chat(&formatter, &dev_chat, &empty, true) {
            Err(TemplateError::Renderer { message }) => {
                assert!(
                    message.contains("non-system message-level tools"),
                    "{message}"
                );
            }
            other => panic!("expected Renderer error for developer tools, got {other:?}"),
        }

        // Formatters that forbid compat fallback (Kimi-K3) must still surface
        // the strict renderer decline rather than falling back to Dynamo.
        let kimi_defaults: ChatTemplateKwargs = [("padding".into(), Value::Bool(true))].into();
        let kimi_body = serde_json::json!({
            "model": "model",
            "messages": [{"role": "user", "content": "red"}],
        });
        let kimi_chat =
            ValidatedChat::new(kimi_body, &kimi_defaults, STANDALONE_PREPARE_OPTIONS).unwrap();
        match render_validated_chat(&ChatFormatter::KimiK3, &kimi_chat, &kimi_defaults, true) {
            Err(TemplateError::NeedsRenderFallback { message }) => {
                assert!(message.contains("Kimi K3 tokenizer arguments"), "{message}");
            }
            other => panic!("expected Kimi-K3 NeedsRenderFallback, got {other:?}"),
        }
    }
}
