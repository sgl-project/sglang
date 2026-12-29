// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::{adapter, ChatTokenOutcome, TokenizerRegistry};
use crate::discovery::ModelId;

/// Tokens produced at ingress for routing and optional engine forwarding.
pub struct RequestTokens {
    /// The prompt token ids.
    pub ids: Vec<u32>,
    /// Untagged prompt token count before routing-only media identity tags.
    pub untagged_len: usize,
    /// Whether the IDs came from rendered chat messages.
    /// Forwarding also requires the request safety guard.
    pub rendered_from_chat: bool,
}

/// Whether the caller pre-tokenized the prompt (`input_ids` present and not
/// null). Such a request is never re-rendered: its ids drive routing and the
/// body is forwarded untouched, malformed values included, for the engine to
/// validate.
pub fn has_caller_input_ids(value: &serde_json::Value) -> bool {
    value.get("input_ids").is_some_and(|v| !v.is_null())
}

/// Tokenizes a request for routing. Caller `input_ids` win; chat-rendered
/// tokens may also be forwarded to the engine (the chat route decides); raw
/// prompt tokens are routing-only.
pub fn request_tokens_for(
    tokenizers: &TokenizerRegistry,
    model_id: &ModelId,
    value: &serde_json::Value,
) -> Option<RequestTokens> {
    request_tokens_outcome_for_worker(tokenizers, model_id, value, false).0
}

pub(crate) fn request_tokens_outcome_for_worker(
    tokenizers: &TokenizerRegistry,
    model_id: &ModelId,
    value: &serde_json::Value,
    mistral_common: bool,
) -> (Option<RequestTokens>, bool) {
    if has_caller_input_ids(value) {
        return (supplied_tokens(&value["input_ids"]), false);
    }
    if value["messages"].is_array() {
        return match tokenizers.chat_tokens_outcome(&model_id.0, value, true, mistral_common) {
            ChatTokenOutcome::Encoded(tokens) => (Some(tokens), false),
            ChatTokenOutcome::Fallback => (None, true),
            ChatTokenOutcome::Failed => (None, false),
        };
    }
    (routing_text_tokens(tokenizers, model_id, value), false)
}

/// Only a flat u32 array supplies one routing prefix. The engine validates malformed IDs.
pub(crate) fn supplied_tokens(value: &serde_json::Value) -> Option<RequestTokens> {
    let ids: Vec<u32> = serde::Deserialize::deserialize(value).ok()?;
    Some(RequestTokens {
        untagged_len: ids.len(),
        ids,
        rendered_from_chat: false,
    })
}

/// Tokenize a non-chat prompt for routing.
fn routing_text_tokens(
    tokenizers: &TokenizerRegistry,
    model_id: &ModelId,
    value: &serde_json::Value,
) -> Option<RequestTokens> {
    let text = extract_prompt_text_from_value(value)?;
    let ids = tokenize_text(tokenizers, model_id, &text)?;
    let untagged_len = ids.len();
    Some(RequestTokens {
        ids,
        untagged_len,
        rendered_from_chat: false,
    })
}

/// Estimate declined tool history without supplying IDs for prefix matching.
pub(crate) fn tool_history_length(
    tokenizers: &TokenizerRegistry,
    model_id: &ModelId,
    value: &serde_json::Value,
) -> Option<usize> {
    let history = match sglang_processor::template_tools(value).ok()? {
        Some(tools) => serde_json::to_string(&(&value["messages"], tools)),
        None => serde_json::to_string(&value["messages"]),
    }
    .ok()?;
    tokenize_text(tokenizers, model_id, &history).map(|ids| ids.len())
}

/// Tokenizes text with the model tokenizer.
fn tokenize_text(
    tokenizers: &TokenizerRegistry,
    model_id: &ModelId,
    text: &str,
) -> Option<Vec<u32>> {
    let tokenizer = tokenizers.get(&model_id.0)?;
    match crate::off_worker::run(|| adapter::encode(&tokenizer, text)) {
        Ok(ids) if !ids.is_empty() => Some(ids),
        Ok(_) => None,
        Err(e) => {
            tracing::warn!(
                model = %model_id,
                error = %e,
                "ingress tokenize failed; routing/forwarding skips this prompt",
            );
            None
        }
    }
}

/// Extracts raw prompt text from a parsed non-chat request body.
///
/// Supported shapes (in priority order):
///   1. `"prompt": "..."` -- `/v1/completions`-style.
///   2. `"prompt": ["...", "..."]` -- `/v1/completions` array form;
///      concatenated with `"\n"`.
///   3. `"text": "..."` -- SGLang `/generate` native form.
pub(crate) fn extract_prompt_text_from_value(v: &serde_json::Value) -> Option<String> {
    if let Some(s) = v.get("prompt").and_then(|p| p.as_str()) {
        return Some(s.to_string());
    }
    if let Some(arr) = v.get("prompt").and_then(|p| p.as_array()) {
        let parts: Vec<&str> = arr.iter().filter_map(|x| x.as_str()).collect();
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }
    if let Some(s) = v.get("text").and_then(|t| t.as_str()) {
        return Some(s.to_string());
    }
    None
}
