// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Buffered chat completion → Anthropic Message.

use serde_json::{json, Value};

use super::{stop_reason, tool_input, usage_from_chat, EchoContext};
use crate::protocol::new_id;

pub fn chat_to_message(chat: &Value, echo: &EchoContext) -> Result<Value, String> {
    let choice = chat.pointer("/choices/0");
    let message = choice.and_then(|c| c.get("message"));
    let str_field = |k: &str| {
        message
            .and_then(|m| m.get(k))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    };
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str);
    let truncated_by_length = finish_reason == Some("length");
    let mut content = Vec::new();
    if let Some(r) = str_field("reasoning_content") {
        // An empty signature fails Anthropic signature verifiers; absent means unsigned.
        content.push(json!({"type": "thinking", "thinking": r}));
    }
    if let Some(t) = str_field("content") {
        content.push(json!({"type": "text", "text": t}));
    }
    for tc in message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let raw_args = tc
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .unwrap_or("");
        let input = match tool_input(raw_args) {
            Ok(input) => input,
            Err(_) if truncated_by_length => continue,
            Err(err) => return Err(err),
        };
        content.push(json!({
            "type": "tool_use",
            "id": tc.get("id").and_then(Value::as_str).map(str::to_owned)
                .unwrap_or_else(|| new_id("toolu")),
            "name": tc.pointer("/function/name").and_then(Value::as_str).unwrap_or(""),
            "input": input,
        }));
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    let (reason, sequence) = stop_reason(
        finish_reason,
        choice.and_then(|c| c.get("matched_stop")),
        echo,
    );
    Ok(json!({
        "id": new_id("msg"),
        "type": "message",
        "role": "assistant",
        "model": chat.get("model").and_then(Value::as_str).unwrap_or(echo.model.as_str()),
        "content": content,
        "stop_reason": reason,
        "stop_sequence": sequence,
        "usage": usage_from_chat(chat.get("usage")),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn echo() -> EchoContext {
        EchoContext {
            model: "m".into(),
            stop_sequences: vec![],
        }
    }

    #[test]
    fn thinking_text_and_usage() {
        let m = chat_to_message(
            &json!({"model": "served", "choices": [{"finish_reason": "stop",
                    "message": {"role": "assistant", "content": "OK", "reasoning_content": "hm"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2}}),
            &echo(),
        )
        .unwrap();
        assert!(m["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(m["type"], "message");
        assert_eq!(m["role"], "assistant");
        assert_eq!(m["model"], "served");
        assert_eq!(
            m["content"],
            json!([{"type": "thinking", "thinking": "hm"},
                   {"type": "text", "text": "OK"}])
        );
        assert_eq!(m["stop_reason"], "end_turn");
        assert_eq!(m["stop_sequence"], Value::Null);
        assert_eq!(m["usage"]["input_tokens"], 5);
        assert_eq!(m["usage"]["output_tokens"], 2);
    }

    #[test]
    fn tool_use_and_truncation() {
        let m = chat_to_message(
            &json!({"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant",
                    "content": null, "tool_calls": [{"id": "call_1", "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"bj\"}"}}]}}]}),
            &echo(),
        )
        .unwrap();
        assert_eq!(m["stop_reason"], "tool_use");
        assert_eq!(
            m["content"],
            json!([{"type": "tool_use", "id": "call_1", "name": "get_weather",
                    "input": {"city": "bj"}}])
        );
        let m = chat_to_message(
            &json!({"choices": [{"finish_reason": "length", "message": {"role": "assistant",
                    "content": null, "reasoning_content": "long"}}]}),
            &echo(),
        )
        .unwrap();
        assert_eq!(m["stop_reason"], "max_tokens");
        assert_eq!(m["content"].as_array().unwrap().len(), 1);
        assert_eq!(m["content"][0]["type"], "thinking");
    }

    #[test]
    fn rejects_malformed_and_non_object_tool_arguments() {
        for bad_args in [r#"{"text": "alpha "#, "[1, 2]", r#""scalar""#] {
            let err = chat_to_message(
                &json!({"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant",
                        "content": null, "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {"name": "write_note", "arguments": bad_args}}]}}]}),
                &echo(),
            )
            .unwrap_err();
            assert!(
                err.contains("tool_call_parse_error"),
                "expected tool_call_parse_error for {bad_args}, got {err}"
            );
        }
        // Empty arguments remain valid for zero-argument tools.
        let m = chat_to_message(
            &json!({"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant",
                    "content": null, "tool_calls": [{"id": "call_1", "type": "function",
                    "function": {"name": "ping", "arguments": ""}}]}}]}),
            &echo(),
        )
        .unwrap();
        assert_eq!(m["content"][0]["input"], json!({}));
    }

    #[test]
    fn length_truncation_drops_unfinished_tool_block_and_maps_max_tokens() {
        // Mixed thinking + text + complete call + cut call on finish_reason="length":
        // omits the unfinished call, keeps earlier content and complete calls, maps max_tokens.
        let m = chat_to_message(
            &json!({"choices": [{"finish_reason": "length", "message": {"role": "assistant",
            "reasoning_content": "thinking first",
            "content": "partial reply",
            "tool_calls": [
                {"id": "call_ok", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\":\"bj\"}"}},
                {"id": "call_cut", "type": "function",
                 "function": {"name": "write_note", "arguments": "{\"text\": \"alpha "}}
            ]}}]}),
            &echo(),
        )
        .unwrap();
        assert_eq!(m["stop_reason"], "max_tokens");
        assert_eq!(
            m["content"],
            json!([
                {"type": "thinking", "thinking": "thinking first"},
                {"type": "text", "text": "partial reply"},
                {"type": "tool_use", "id": "call_ok", "name": "get_weather", "input": {"city": "bj"}}
            ])
        );

        // Unfinished tool call alone on finish_reason="length" falls back to empty text block.
        let m = chat_to_message(
            &json!({"choices": [{"finish_reason": "length", "message": {"role": "assistant",
            "content": null,
            "tool_calls": [
                {"id": "call_cut", "type": "function",
                 "function": {"name": "write_note", "arguments": "{\"text\": \"alpha "}}
            ]}}]}),
            &echo(),
        )
        .unwrap();
        assert_eq!(m["stop_reason"], "max_tokens");
        assert_eq!(m["content"], json!([{"type": "text", "text": ""}]));
    }
}
