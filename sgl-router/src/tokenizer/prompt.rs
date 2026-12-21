// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::{adapter, TokenizerRegistry};
use crate::discovery::ModelId;

/// Origin of [`RequestTokens::ids`], distinguishing caller-supplied token IDs,
/// full chat-template renders, and raw-text fallback extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenSource {
    /// Caller supplied `input_ids` directly. `unexpanded_image_placeholders`
    /// is non-zero when `ids` contains isolated single image placeholder tokens
    /// (not yet expanded into contiguous runs of visual tokens).
    CallerInputIds { unexpanded_image_placeholders: usize },
    /// Router rendered the full chat template (with `image_placeholders` media
    /// placeholder tokens; 0 for text-only chats).
    RenderedChat { image_placeholders: usize },
    /// Raw text extracted from messages without applying the chat template
    /// (missing template framing tokens; never an exact prompt upper bound).
    ExtractedTextFallback,
}

/// Tokens produced at ingress for routing and optional engine forwarding.
pub struct RequestTokens {
    /// The prompt token ids (may include routing image identity tags when
    /// rendered with images).
    pub ids: Vec<u32>,
    /// Untagged prompt token length (`ids.len()` without routing image tags),
    /// used for exact prompt token accounting.
    pub prompt_token_count: usize,
    /// Whether the IDs came from rendered text-only chat messages.
    /// Forwarding also requires the request safety guard.
    pub rendered_from_chat: bool,
    /// Origin of `ids` for request-level token accounting.
    pub source: TokenSource,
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
    request_tokens_for_worker(tokenizers, model_id, value, false)
}

pub(crate) fn request_tokens_for_worker(
    tokenizers: &TokenizerRegistry,
    model_id: &ModelId,
    value: &serde_json::Value,
    mistral_common: bool,
) -> Option<RequestTokens> {
    if has_caller_input_ids(value) {
        // A flat u32 array (empty included) supplies routing tokens; anything
        // else yields none, leaving validation to the engine.
        let ids: Vec<u32> = serde::Deserialize::deserialize(&value["input_ids"]).ok()?;
        let prompt_token_count = ids.len();
        let unexpanded_image_placeholders =
            count_unexpanded_placeholders(&ids, tokenizers.media_token_ids());
        return Some(RequestTokens {
            ids,
            prompt_token_count,
            rendered_from_chat: false,
            source: TokenSource::CallerInputIds {
                unexpanded_image_placeholders,
            },
        });
    }
    if tokenizers.has_chat_formatter(&model_id.0)
        && value.get("messages").is_some_and(|m| m.is_array())
    {
        if let Some(encoded) =
            tokenizers.encode_chat_for_worker_with_media(&model_id.0, value, true, mistral_common)
        {
            return Some(RequestTokens {
                ids: encoded.ids,
                prompt_token_count: encoded.prompt_token_count,
                rendered_from_chat: encoded.image_placeholders == 0,
                source: TokenSource::RenderedChat {
                    image_placeholders: encoded.image_placeholders,
                },
            });
        }
    }
    let text = extract_prompt_text_from_value(value)?;
    let ids = tokenize_text(tokenizers, model_id, &text)?;
    let prompt_token_count = ids.len();
    Some(RequestTokens {
        ids,
        prompt_token_count,
        rendered_from_chat: false,
        source: TokenSource::ExtractedTextFallback,
    })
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

/// Extracts raw prompt text from a parsed request body.
///
/// Supported shapes (in priority order):
///   1. `"prompt": "..."` — `/v1/completions`-style.
///   2. `"prompt": ["...", "..."]` — `/v1/completions` array form;
///      concatenated with `"\n"`.
///   3. `"messages": [{"content": "..."}]` — `/v1/chat/completions`
///      with string content; concatenated with `"\n"`.
///   4. `"messages": [{"content": [{"text": "..."}]}]` — chat with
///      multimodal content blocks; text-only blocks concatenated.
///   5. `"text": "..."` — SGLang `/generate` native form.
///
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
    if let Some(msgs) = v.get("messages").and_then(|m| m.as_array()) {
        let mut buf = String::new();
        for m in msgs {
            match m.get("content") {
                Some(serde_json::Value::String(s)) => {
                    if !buf.is_empty() {
                        buf.push('\n');
                    }
                    buf.push_str(s);
                }
                Some(serde_json::Value::Array(parts)) => {
                    for part in parts {
                        if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                            if !buf.is_empty() {
                                buf.push('\n');
                            }
                            buf.push_str(t);
                        }
                    }
                }
                _ => {}
            }
        }
        if !buf.is_empty() {
            return Some(buf);
        }
    }
    if let Some(s) = v.get("text").and_then(|t| t.as_str()) {
        return Some(s.to_string());
    }
    None
}

/// Count isolated single image placeholder tokens in caller-supplied `ids`.
///
/// Returns `0` when `media_token_ids` is empty, when no placeholder appears, or
/// when any placeholder appears in a contiguous run of length > 1 (indicating
/// the caller already expanded the visual token sequence).
pub(crate) fn count_unexpanded_placeholders(ids: &[u32], media_token_ids: &[u32]) -> usize {
    if media_token_ids.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let mut run = 0usize;
    for &id in ids {
        if media_token_ids.contains(&id) {
            run += 1;
            if run > 1 {
                return 0;
            }
            count += 1;
        } else {
            run = 0;
        }
    }
    count
}
