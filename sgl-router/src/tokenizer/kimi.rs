// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Kimi-K3's tokenization: `sglang_processor` renders its prompts, and the
//! checkpoint's `tokenization_kimi.py` encodes them in chunks.

use crate::state::kv_events::CacheNamespace;
use anyhow::Result;
use dynamo_tokenizers::{EncodeSegment, Tokenizer};
use serde_json::{json, Value};
use sglang_processor::ChatFormatter;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// `tokenization_kimi.py` encodes 400k-char windows, each split after 25k
/// consecutive (non-)whitespace chars, and BPE is not chunk-invariant.
pub(super) fn encode(tokenizer: &Tokenizer, segments: &[EncodeSegment<'_>]) -> Result<Vec<u32>> {
    let mut chunks = Vec::new();
    for segment in segments {
        let (mut start, mut run, mut was_space) = (0, 0, false);
        for (count, (offset, ch)) in segment.text.char_indices().enumerate() {
            // Python's `str.isspace` also covers U+001C..U+001F.
            let space = ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch);
            run = if space == was_space { run + 1 } else { 1 };
            if (count > 0 && count % 400_000 == 0) || run > 25_000 {
                chunks.push(EncodeSegment::new(
                    &segment.text[start..offset],
                    segment.allow_special,
                ));
                (start, run) = (offset, 1);
            }
            was_space = space;
        }
        chunks.push(EncodeSegment::new(
            &segment.text[start..],
            segment.allow_special,
        ));
    }
    Ok(tokenizer.encode_segments(&chunks)?.token_ids().to_vec())
}

/// An exact placement key through the last image, not a cache-block hash.
/// A continuation with the same image prefix can reuse the hint. New or changed
/// images do not inherit credit for any part of that request.
pub(super) fn image_key(
    formatter: &ChatFormatter,
    defaults: &HashMap<String, Value>,
    model: &str,
    request: &Value,
    namespace: &CacheNamespace,
) -> Option<i64> {
    if namespace.ambiguous
        || [
            "input_ids",
            "tools",
            "tool_choice",
            "response_format",
            "reasoning",
            "thinking",
            "continue_final_message",
            "chat_template",
        ]
        .iter()
        .any(|field| !request[*field].is_null())
    {
        // The worker handles these, but this placement path does not attest
        // to the renderer's parity for tool history or alternate templates.
        return None;
    }
    let mut images = Vec::new();
    let mut messages = Vec::new();
    for message in request["messages"].as_array()? {
        let role = message["role"].as_str()?;
        if !matches!(role, "system" | "developer" | "user" | "assistant")
            || ["tool_calls", "tools", "reasoning"]
                .iter()
                .any(|field| !message[*field].is_null())
        {
            return None;
        }
        let mut clean = json!({"role": role});
        for field in ["name", "reasoning_content"] {
            if let Some(value) = message.get(field).filter(|value| !value.is_null()) {
                clean[field] = Value::String(value.as_str()?.to_string());
            }
        }
        clean["content"] = match &message["content"] {
            Value::String(text) => Value::String(text.clone()),
            Value::Array(parts) => {
                let mut clean_parts = Vec::with_capacity(parts.len());
                for part in parts {
                    match part["type"].as_str()? {
                        "text" => clean_parts
                            .push(json!({"type": "text", "text": part["text"].as_str()?})),
                        "image_url" if role == "user" => {
                            let image = &part["image_url"];
                            let source = image["url"].as_str()?;
                            if source.trim().is_empty() {
                                return None;
                            }
                            images.push(image);
                            // The renderer only needs the part type. Do not copy the URL.
                            clean_parts.push(json!({"type": "image_url"}));
                        }
                        _ => return None,
                    }
                }
                Value::Array(clean_parts)
            }
            _ => return None,
        };
        messages.push(clean);
    }
    if images.is_empty() {
        return None;
    }
    let mut clean = json!({"messages": messages});
    for field in ["reasoning_effort", "chat_template_kwargs"] {
        if let Some(value) = request.get(field) {
            clean[field] = value.clone();
        }
    }
    let prompt = formatter.render_kimi_chat_for_placement(clean, defaults)?;
    let segments = prompt.encode_segments()?;
    let is_image =
        |segment: &EncodeSegment<'_>| segment.allow_special && segment.text == "<|media_pad|>";
    let mut digest = Sha256::new();
    digest.update(b"sgl-router-kimi-placement-v2\0");
    field(&mut digest, model);
    for value in [&namespace.cache_salt, &namespace.lora_name] {
        digest.update([u8::from(value.is_some())]);
        if let Some(value) = value {
            field(&mut digest, value);
        }
    }
    let end = segments.iter().rposition(is_image)?;
    let mut images = images.into_iter();
    for segment in &segments[..=end] {
        digest.update([u8::from(segment.allow_special)]);
        field(&mut digest, segment.text);
        if is_image(segment) {
            let image = images.next()?;
            field(&mut digest, image["url"].as_str()?);
            let hash = &image["content_hash"];
            if hash.is_null() {
                field(&mut digest, "");
            } else {
                let hex = hash.as_str()?.strip_prefix("sha256:")?;
                if hex.len() != 64 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    return None;
                }
                field(&mut digest, &hex.to_ascii_lowercase());
            }
            for option in ["detail", "max_dynamic_patch", "max_long_side_pixel"] {
                let value = &image[option];
                if !(value.is_null() || value.is_string() || value.is_i64() || value.is_u64()) {
                    return None;
                }
                field(&mut digest, &value.to_string());
            }
        }
    }
    if images.next().is_some() {
        return None;
    }
    Some(i64::from_be_bytes(digest.finalize()[..8].try_into().ok()?))
}

fn field(digest: &mut Sha256, value: &str) {
    digest.update((value.len() as u64).to_le_bytes());
    digest.update(value.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_key_declines_conflicting_reasoning_efforts() {
        let key = |body: &Value| {
            image_key(
                &ChatFormatter::KimiK3,
                &HashMap::new(),
                "kimi",
                body,
                CacheNamespace::NONE,
            )
        };
        let mut chat = json!({"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"https://example.com/a"}}
        ]}], "reasoning_effort":"low"});
        let low = key(&chat).expect("low effort is supported");
        chat["chat_template_kwargs"] = json!({"reasoning_effort":"high"});
        assert_eq!(key(&chat), None);
        chat["reasoning_effort"] = json!("high");
        assert_ne!(key(&chat).expect("matching efforts are supported"), low);
    }
}
