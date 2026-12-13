//! Chat prompt rendering: adapts the server's wire request to the
//! `sglang-processor` formatters (`entrypoints/openai/protocol.py`,
//! `entrypoints/openai/serving_chat.py`).

use std::borrow::Cow;
use std::collections::HashMap;

use serde_json::Value;
use sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest;

pub use sglang_processor::ChatFormatter;
use sglang_processor::{TemplateArgs, TemplateError};

pub(super) use crate::message::request::RenderedChat;

/// Extra variables for the chat template (`chat_template_kwargs`).
pub type ChatTemplateKwargs = HashMap<String, serde_json::Value>;

fn tool_needs_adaptation(tool: &Value) -> bool {
    let needs = |v: Option<&Value>| {
        v.is_some_and(|v| !v.is_boolean() && sglang_processor::parse_pydantic_bool(v).is_some())
    };
    let func = tool.get("function").and_then(Value::as_object);
    let missing_type = func.is_some() && !tool.as_object().is_some_and(|m| m.contains_key("type"));
    missing_type
        || needs(tool.get("defer_loading"))
        || func.is_some_and(|f| needs(f.get("strict")) || needs(f.get("defer_loading")))
}

fn adapt_tool_for_dynamo(tool: &mut Value) {
    let coerce_field = |map: &mut serde_json::Map<String, Value>, key: &str| {
        if let Some(val) = map.get(key)
            && !val.is_boolean()
            && let Some(parsed) = sglang_processor::parse_pydantic_bool(val)
        {
            map.insert(key.into(), Value::Bool(parsed));
        }
    };
    if let Some(map) = tool.as_object_mut() {
        if map.get("function").is_some_and(Value::is_object) && !map.contains_key("type") {
            map.insert("type".into(), Value::String("function".into()));
        }
        coerce_field(map, "defer_loading");
    }
    if let Some(func) = tool.get_mut("function").and_then(Value::as_object_mut) {
        coerce_field(func, "strict");
        coerce_field(func, "defer_loading");
    }
}

fn needs_dynamo_adaptation(raw: &Value) -> bool {
    let Some(obj) = raw.as_object() else {
        return false;
    };
    if obj
        .get("parallel_tool_calls")
        .is_some_and(|v| !v.is_boolean() && sglang_processor::parse_pydantic_bool(v).is_some())
    {
        return true;
    }
    if obj
        .get("tool_choice")
        .and_then(Value::as_object)
        .is_some_and(|tc| tc.contains_key("function") && !tc.contains_key("type"))
    {
        return true;
    }
    if obj
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| tools.iter().any(tool_needs_adaptation))
    {
        return true;
    }
    obj.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|messages| {
            messages.iter().any(|msg| {
                let Some(role) = msg.get("role").and_then(Value::as_str) else {
                    return false;
                };
                role.eq_ignore_ascii_case("root")
                    || (role.eq_ignore_ascii_case("developer")
                        && (role != "developer"
                            || matches!(msg.get("tools"), Some(Value::Null | Value::Array(_)))
                            || msg.get("content").is_none_or(Value::is_null)))
                    || (role.eq_ignore_ascii_case("system")
                        && (role != "system"
                            || msg.get("content").is_none_or(Value::is_null)
                            || msg
                                .get("tools")
                                .and_then(Value::as_array)
                                .is_some_and(|tools| tools.iter().any(tool_needs_adaptation))))
            })
        })
}

/// Adapt SGLang-only chat fields (`root` role, `developer`/`root` `tools`,
/// Pydantic bools, default `tool_choice.type`) on a cloned wire payload before
/// Dynamo's stricter typed deserialization.
pub(super) fn prepare_body_for_dynamo(raw: &Value) -> Cow<'_, Value> {
    if !needs_dynamo_adaptation(raw) {
        return Cow::Borrowed(raw);
    }
    let mut adapted = raw.clone();
    if let Some(obj) = adapted.as_object_mut() {
        if let Some(val) = obj.get("parallel_tool_calls")
            && !val.is_boolean()
            && let Some(parsed) = sglang_processor::parse_pydantic_bool(val)
        {
            obj.insert("parallel_tool_calls".into(), Value::Bool(parsed));
        }
        if let Some(tc) = obj.get_mut("tool_choice").and_then(Value::as_object_mut)
            && tc.contains_key("function")
            && !tc.contains_key("type")
        {
            tc.insert("type".into(), Value::String("function".into()));
        }
        if let Some(tools) = obj.get_mut("tools").and_then(Value::as_array_mut) {
            for tool in tools {
                adapt_tool_for_dynamo(tool);
            }
        }
        if let Some(messages) = obj.get_mut("messages").and_then(Value::as_array_mut) {
            for msg in messages {
                let Some(map) = msg.as_object_mut() else {
                    continue;
                };
                let Some(role) = map.get("role").and_then(Value::as_str) else {
                    continue;
                };
                let is_root = role.eq_ignore_ascii_case("root");
                let is_dev = role.eq_ignore_ascii_case("developer");
                let is_sys = role.eq_ignore_ascii_case("system");
                let role_needs_lower =
                    (is_sys && role != "system") || (is_dev && role != "developer");
                if is_sys {
                    if role_needs_lower {
                        map.insert("role".into(), Value::String("system".into()));
                    }
                    if map.get("content").is_none_or(Value::is_null) {
                        map.insert("content".into(), Value::String(String::new()));
                    }
                    if let Some(tools) = map.get_mut("tools").and_then(Value::as_array_mut) {
                        for tool in tools {
                            adapt_tool_for_dynamo(tool);
                        }
                    }
                    continue;
                }
                if !is_root && !is_dev {
                    continue;
                }
                if is_root {
                    map.insert("role".into(), Value::String("system".into()));
                } else if role_needs_lower {
                    map.insert("role".into(), Value::String("developer".into()));
                }
                if matches!(map.get("tools"), Some(Value::Null | Value::Array(_))) {
                    map.remove("tools");
                }
                if map.get("content").is_none_or(Value::is_null) {
                    map.insert("content".into(), Value::String(String::new()));
                }
            }
        }
    }
    Cow::Owned(adapted)
}

/// Render a chat request for the tokenizer pool: the raw `body` through the
/// SGLang request path, or `request` through the template when that declines it;
/// either way the `continue_final_message` text stays apart from the prompt.
pub(super) fn render_chat(
    formatter: &ChatFormatter,
    body: Value,
    request: &CreateChatCompletionRequest,
    defaults: &ChatTemplateKwargs,
) -> Result<RenderedChat, TemplateError> {
    render_chat_with_generation_prompt(formatter, body, request, defaults, None)
}

pub(super) fn render_chat_with_generation_prompt(
    formatter: &ChatFormatter,
    body: Value,
    request: &CreateChatCompletionRequest,
    defaults: &ChatTemplateKwargs,
    add_generation_prompt: Option<bool>,
) -> Result<RenderedChat, TemplateError> {
    let args = TemplateArgs::new(&body, defaults);
    let ids = if add_generation_prompt.is_none() {
        formatter
            .encode_request(body.clone(), defaults)
            .transpose()?
    } else {
        None
    };
    let (rendered, ids) = match formatter.render_request_with_generation_prompt(
        body,
        defaults,
        add_generation_prompt,
    ) {
        Err(TemplateError::NeedsRenderFallback { .. }) => (
            formatter.render_template_with_generation_prompt(request, &args, add_generation_prompt),
            None,
        ),
        rendered => (rendered, ids),
    };
    rendered.map(|(prompt, continuation)| RenderedChat {
        prompt,
        continuation,
        ids,
        add_special_tokens: false,
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_utils::checkpoint_formatter;
    use super::*;

    /// Floats Qwen3.8's renderer declines (serde_json prints them unlike Python)
    /// render through the template instead of failing the request.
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

        for name in ["history_float_arguments", "tool_float_values"] {
            let case = fixture["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|case| case["name"] == name)
                .unwrap();
            let body = case["request"].clone();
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
