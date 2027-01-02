// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! OpenAI Responses API (`/v1/responses`) over chat completions.

pub mod request;
pub mod response;
pub mod stream;

use serde_json::{json, Map, Value};

pub(crate) use request::{to_chat, EchoContext, ToolMap};

pub(crate) use crate::protocol::new_id;
use crate::protocol::{openai_error_type, scrub_message};

pub(crate) fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Chat `usage` → Responses `usage`; detail fields are always present.
pub(crate) fn usage_from_chat(usage: Option<&Value>) -> Value {
    let int = |v: Option<&Value>| v.and_then(Value::as_u64).unwrap_or(0);
    let u = usage.filter(|u| u.is_object());
    let input = int(u.and_then(|u| u.get("prompt_tokens")));
    let output = int(u.and_then(|u| u.get("completion_tokens")));
    let cached = int(u.and_then(|u| u.pointer("/prompt_tokens_details/cached_tokens")));
    // sglang reports `reasoning_tokens` at the top level; OpenAI nests it.
    let reasoning = u
        .and_then(|u| {
            u.get("reasoning_tokens")
                .filter(|v| !v.is_null())
                .or_else(|| u.pointer("/completion_tokens_details/reasoning_tokens"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(0);
    json!({
        "input_tokens": input,
        // Required by the OpenAI SDK; the engine does not report it.
        "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
        "output_tokens": output,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": input + output,
    })
}

/// How a finished generation ends the Response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Finish {
    Completed,
    Incomplete(&'static str),
    /// The engine aborted the request (`finish_reason: "abort"`).
    Aborted,
}

impl Finish {
    pub(crate) fn from_chat(finish_reason: Option<&str>) -> Self {
        match finish_reason {
            Some("length") => Finish::Incomplete("max_output_tokens"),
            Some("content_filter") => Finish::Incomplete("content_filter"),
            Some("abort") => Finish::Aborted,
            _ => Finish::Completed,
        }
    }

    pub(crate) fn status(self) -> &'static str {
        match self {
            Finish::Completed => "completed",
            Finish::Incomplete(_) => "incomplete",
            Finish::Aborted => "failed",
        }
    }

    pub(crate) fn item_status(self) -> &'static str {
        match self {
            Finish::Completed => "completed",
            _ => "incomplete",
        }
    }

    /// The terminal stream event.
    pub(crate) fn event(self) -> &'static str {
        match self {
            Finish::Completed => "response.completed",
            Finish::Incomplete(_) => "response.incomplete",
            Finish::Aborted => "response.failed",
        }
    }

    /// Sets `incomplete_details` or `error` on a finished Response.
    pub(crate) fn annotate(self, resp: &mut Value) {
        match self {
            Finish::Completed => {}
            Finish::Incomplete(reason) => resp["incomplete_details"] = json!({ "reason": reason }),
            Finish::Aborted => resp["error"] = failed_error("generation was aborted"),
        }
    }
}

pub(crate) fn failed_error(message: &str) -> Value {
    json!({"code": "server_error", "message": message})
}

pub(crate) fn response_object(
    echo: &EchoContext,
    id: &str,
    created_at: u64,
    status: &str,
    output: Vec<Value>,
    usage: Value,
) -> Value {
    let mut m = Map::new();
    m.insert("id".into(), id.into());
    m.insert("object".into(), "response".into());
    m.insert("created_at".into(), created_at.into());
    m.insert(
        "completed_at".into(),
        if status == "completed" {
            now_secs().max(created_at).into()
        } else {
            Value::Null
        },
    );
    m.insert("status".into(), status.into());
    m.insert("error".into(), Value::Null);
    m.insert("incomplete_details".into(), Value::Null);
    m.insert("model".into(), echo.model.clone().into());
    m.insert("output".into(), Value::Array(output));
    m.insert("usage".into(), usage);
    for (k, v) in &echo.fields {
        m.insert(k.clone(), v.clone());
    }
    Value::Object(m)
}

/// The trace goes in `content`; `reasoning.summary` mirrors it into
/// `summary`, and `include: ["reasoning.encrypted_content"]` packs it into
/// `encrypted_content`, both as the engine's own `/v1/responses` does.
pub(crate) fn reasoning_item(id: &str, text: &str, status: &str, echo: &EchoContext) -> Value {
    let summary = if echo.reasoning_summary {
        json!([{"type": "summary_text", "text": text}])
    } else {
        json!([])
    };
    let encrypted = if echo.encrypted_reasoning {
        Value::String(encode_reasoning_state(text))
    } else {
        Value::Null
    };
    json!({
        "id": id,
        "type": "reasoning",
        "summary": summary,
        "content": [{"type": "reasoning_text", "text": text}],
        "encrypted_content": encrypted,
        "status": status,
    })
}

/// The engine's `reasoning.encrypted_content` blob: a prefix plus the
/// zlib-compressed, URL-safe base64 trace. Encoded, not encrypted: it lets a
/// `store: false` client replay reasoning without server-side state, and it
/// is interchangeable with the engine's own.
const REASONING_STATE_PREFIX: &str = "sglang-reasoning-v1.";

/// Maximum decoded UTF-8 byte length of a single `reasoning.encrypted_content`
/// blob (4 MiB).
pub(crate) const MAX_REASONING_STATE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum base64 payload length (after [`REASONING_STATE_PREFIX`]) accepted
/// before base64 decoding (8 MiB). Leaves ample headroom above the ~5.33 MiB
/// worst-case base64 length of an incompressible 4 MiB zlib stream while
/// bounding pre-inflate allocations.
pub(crate) const MAX_REASONING_STATE_B64_CHARS: usize = 8 * 1024 * 1024;

/// Maximum cumulative bytes inflated across all `reasoning.encrypted_content`
/// blobs in a single `/v1/responses` request (16 MiB). Prevents multi-item
/// memory and CPU amplification across repeated reasoning items.
pub(crate) const MAX_TOTAL_REASONING_STATE_BYTES: usize = 16 * 1024 * 1024;

/// Limit failure returned when decoding a `sglang-reasoning-v1.` blob exceeds
/// the encoded, per-item, or per-request byte ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReasoningStateLimitError {
    Encoded,
    Item,
    Total,
}

pub(crate) fn encode_reasoning_state(text: &str) -> String {
    use base64::Engine;
    use std::io::Write;
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    let _ = z.write_all(text.as_bytes());
    let packed = z.finish().unwrap_or_default();
    format!(
        "{REASONING_STATE_PREFIX}{}",
        base64::engine::general_purpose::URL_SAFE.encode(packed)
    )
}

/// Decode a `sglang-reasoning-v1.` blob within both a per-item ceiling and a
/// caller-tracked request-wide byte budget (`remaining_budget`).
///
/// Returns `Ok(None)` for blobs this engine family did not produce (missing
/// prefix) or damaged payloads (invalid base64, corrupt/truncated zlib, or
/// non-UTF-8). Returns `Err` when the encoded input or inflated output exceeds
/// the configured limits.
///
/// Bytes inflated before a corrupt-stream error are still charged against
/// `remaining_budget` so repeated corrupt-trailer payloads cannot amplify CPU
/// work past the request ceiling.
pub(crate) fn decode_reasoning_state_with_budget(
    blob: &str,
    max_item_bytes: usize,
    remaining_budget: &mut usize,
) -> Result<Option<String>, ReasoningStateLimitError> {
    use base64::Engine;
    use std::io::Read;

    let Some(encoded) = blob.strip_prefix(REASONING_STATE_PREFIX) else {
        return Ok(None);
    };
    if encoded.len() > MAX_REASONING_STATE_B64_CHARS {
        return Err(ReasoningStateLimitError::Encoded);
    }

    let item_limit = max_item_bytes.min(*remaining_budget);
    let read_limit = u64::try_from(item_limit)
        .unwrap_or(u64::MAX)
        .saturating_add(1);

    // Offload base64 + zlib inflate off the async worker even for small HTTP
    // bodies (< `MIN_OFFLOAD_BODY_BYTES`), where a high-compression payload
    // would otherwise inflate synchronously on the Tokio I/O thread.
    let (result, inflated_bytes) = crate::off_worker::run(|| {
        let Ok(packed) = base64::engine::general_purpose::URL_SAFE.decode(encoded) else {
            return (Ok(None), 0usize);
        };
        let mut decoder = flate2::read::ZlibDecoder::new(&packed[..]);
        // `read_to_end` grows by doubling, keeping peak transient capacity bounded
        // to ~2x `item_limit` without over-allocating for typical small traces.
        let mut buf = Vec::new();
        let read_res = (&mut decoder).take(read_limit).read_to_end(&mut buf);
        let inflated = buf.len();
        // `decoder.total_out()` counts bytes inflated even if the final `read`
        // returned an error (e.g., bad Adler-32 checksum) before `buf` grew.
        let charged = usize::try_from(decoder.total_out())
            .unwrap_or(usize::MAX)
            .max(inflated);
        if read_res.is_err() {
            return (Ok(None), charged);
        }
        if inflated > item_limit {
            let err = if item_limit < max_item_bytes {
                ReasoningStateLimitError::Total
            } else {
                ReasoningStateLimitError::Item
            };
            return (Err(err), charged);
        }
        match String::from_utf8(buf) {
            Ok(text) => (Ok(Some(text)), charged),
            Err(_) => (Ok(None), charged),
        }
    });

    *remaining_budget = remaining_budget.saturating_sub(inflated_bytes);
    result
}

/// `None` for a blob this engine family did not produce, a damaged one, or one
/// exceeding [`MAX_REASONING_STATE_BYTES`].
#[cfg(test)]
pub(crate) fn decode_reasoning_state(blob: &str) -> Option<String> {
    let mut budget = MAX_REASONING_STATE_BYTES;
    decode_reasoning_state_with_budget(blob, MAX_REASONING_STATE_BYTES, &mut budget)
        .ok()
        .flatten()
}

pub(crate) fn output_text_part(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
}

pub(crate) fn message_item(id: &str, text: &str, status: &str) -> Value {
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [output_text_part(text)],
    })
}

/// Item id prefix for a call to chat function `name`: `tsc` for the client
/// `tool_search` tool, as the engine's own `/v1/responses` mints it.
pub(crate) fn call_id_prefix(name: &str, tools: &ToolMap) -> &'static str {
    if tools.get(name).is_some_and(|t| t.search) {
        "tsc"
    } else {
        "fc"
    }
}

/// A tool call output item; `name` is the chat function name, mapped back to
/// the declared tool.
pub(crate) fn call_item(
    id: &str,
    call_id: &str,
    name: &str,
    arguments: &str,
    status: &str,
    tools: &ToolMap,
) -> Value {
    let Some(t) = tools.get(name) else {
        return json!({"id": id, "type": "function_call", "call_id": call_id, "name": name,
                      "arguments": arguments, "status": status});
    };
    if t.search {
        return tool_search_call_item(id, call_id, arguments, status);
    }
    let mut item = if t.custom {
        json!({"id": id, "type": "custom_tool_call", "call_id": call_id, "name": t.name,
               "input": custom_input(arguments), "status": status})
    } else {
        json!({"id": id, "type": "function_call", "call_id": call_id, "name": t.name,
               "arguments": arguments, "status": status})
    };
    if let Some(ns) = &t.namespace {
        item["namespace"] = Value::String(ns.clone());
    }
    item
}

/// A client tool search call. `arguments` is reported as the object it is,
/// as the engine does: `{}` while the call streams, and `{}` with status
/// `incomplete` when the finished arguments are not a JSON object.
fn tool_search_call_item(id: &str, call_id: &str, arguments: &str, status: &str) -> Value {
    let parsed = serde_json::from_str::<Value>(arguments)
        .ok()
        .filter(Value::is_object);
    let status = match (&parsed, status) {
        (None, "completed") => "incomplete",
        _ => status,
    };
    json!({"id": id, "type": "tool_search_call", "call_id": call_id, "execution": "client",
           "arguments": parsed.unwrap_or_else(|| json!({})), "status": status})
}

/// A custom tool's raw input, unwrapped from `{"input": ...}`.
pub(crate) fn custom_input(arguments: &str) -> String {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|v| v.get("input").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| arguments.to_owned())
}

pub(crate) fn error_body(status: u16, message: &str) -> Vec<u8> {
    let error = json!({"message": message, "type": openai_error_type(status),
                       "param": null, "code": status});
    serde_json::to_vec(&json!({ "error": error })).expect("serialize error")
}

/// Any non-2xx body in the `{"error": {...}}` envelope. `from_router` (the
/// reply carries `x-router-error-code`, which only the router's own errors
/// do) keeps the router's envelope as is. Anything else is the engine's,
/// whatever its shape, nested `{"error": {...}}` included: its message is
/// scrubbed by status, and only its scalar `param` and `code` are kept.
pub(crate) fn wrap_error_body(body: &[u8], status: u16, from_router: bool) -> Vec<u8> {
    let v: Option<Value> = serde_json::from_slice(body).ok();
    let nested = v
        .as_ref()
        .and_then(|v| v.get("error"))
        .filter(|e| e.is_object());
    if from_router && nested.is_some() {
        return body.to_vec();
    }
    let source = nested.or(v.as_ref());
    let field = |k: &str| {
        source
            .and_then(|v| v.get(k))
            .filter(|f| f.is_string() || f.is_number())
    };
    let message = field("message")
        .and_then(Value::as_str)
        .map_or_else(|| String::from_utf8_lossy(body).into_owned(), str::to_owned);
    let error = json!({
        "message": scrub_message(&message, status),
        // The engine's own `/v1/responses` reports the OpenAI type, not the
        // chat route's `BadRequestError`.
        "type": openai_error_type(status),
        "param": field("param").cloned().unwrap_or(Value::Null),
        "code": field("code").cloned().unwrap_or_else(|| status.into()),
    });
    serde_json::to_vec(&json!({ "error": error })).expect("serialize error")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_state_round_trips_and_rejects_foreign_blobs() {
        let blob = encode_reasoning_state("why: 42 ✓");
        assert!(blob.starts_with("sglang-reasoning-v1."));
        assert_eq!(decode_reasoning_state(&blob).as_deref(), Some("why: 42 ✓"));
        assert_eq!(decode_reasoning_state("gAAAAA"), None);
        assert_eq!(decode_reasoning_state("sglang-reasoning-v1.@@"), None);
        // The engine's own encoding (Python zlib.compress + urlsafe_b64encode).
        assert_eq!(
            decode_reasoning_state("sglang-reasoning-v1.eJzLyAQAATsA0g==").as_deref(),
            Some("hi")
        );
        assert_eq!(
            encode_reasoning_state("why: 42 ✓"),
            "sglang-reasoning-v1.eJwrz6i0UjAxUng0ZzIAF0wESg=="
        );
    }

    fn zlib_blob(raw: &[u8], level: flate2::Compression) -> String {
        use base64::Engine;
        use std::io::Write;
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), level);
        z.write_all(raw).unwrap();
        let packed = z.finish().unwrap();
        format!(
            "{REASONING_STATE_PREFIX}{}",
            base64::engine::general_purpose::URL_SAFE.encode(packed)
        )
    }

    #[test]
    fn reasoning_state_accepts_exact_limit_and_rejects_oversized_blobs() {
        let exact = "a".repeat(1024);
        let blob = encode_reasoning_state(&exact);
        let mut budget = 2048;
        assert_eq!(
            decode_reasoning_state_with_budget(&blob, 1024, &mut budget),
            Ok(Some(exact))
        );
        assert_eq!(budget, 1024);

        let over = encode_reasoning_state(&"a".repeat(1025));
        let mut budget = 2048;
        assert_eq!(
            decode_reasoning_state_with_budget(&over, 1024, &mut budget),
            Err(ReasoningStateLimitError::Item)
        );
        // Stopped at limit + 1 bytes rather than inflating further.
        assert_eq!(budget, 2048 - 1025);

        // Multi-byte UTF-8 cut at the byte limit must still report LimitExceeded
        // rather than a UTF-8 error (`Ok(None)`).
        let utf8_over = encode_reasoning_state(&"✓".repeat(342)); // 1026 bytes
        let mut budget = 2048;
        assert_eq!(
            decode_reasoning_state_with_budget(&utf8_over, 1024, &mut budget),
            Err(ReasoningStateLimitError::Item)
        );
    }

    #[test]
    fn reasoning_state_rejects_zlib_bomb_without_full_allocation() {
        // 16 MiB of repeated ASCII compresses to ~22 KiB (< MIN_OFFLOAD_BODY_BYTES).
        let bomb = zlib_blob(&vec![b'a'; 16 * 1024 * 1024], flate2::Compression::best());
        assert!(
            bomb.len() < 64 * 1024,
            "expected high-ratio bomb, got {} bytes",
            bomb.len()
        );

        let mut budget = MAX_TOTAL_REASONING_STATE_BYTES;
        assert_eq!(
            decode_reasoning_state_with_budget(&bomb, MAX_REASONING_STATE_BYTES, &mut budget),
            Err(ReasoningStateLimitError::Item)
        );
        // Proves decompression stopped at `MAX_REASONING_STATE_BYTES + 1` bytes
        // instead of allocating all 16 MiB.
        assert_eq!(
            budget,
            MAX_TOTAL_REASONING_STATE_BYTES - (MAX_REASONING_STATE_BYTES + 1)
        );
        assert_eq!(decode_reasoning_state(&bomb), None);
    }

    #[test]
    fn reasoning_state_rejects_oversized_base64_input_before_decoding() {
        let huge = format!(
            "{REASONING_STATE_PREFIX}{}",
            "A".repeat(MAX_REASONING_STATE_B64_CHARS + 1)
        );
        let mut budget = MAX_TOTAL_REASONING_STATE_BYTES;
        assert_eq!(
            decode_reasoning_state_with_budget(&huge, MAX_REASONING_STATE_BYTES, &mut budget),
            Err(ReasoningStateLimitError::Encoded)
        );
        assert_eq!(budget, MAX_TOTAL_REASONING_STATE_BYTES);
    }

    #[test]
    fn reasoning_state_rejects_truncated_and_corrupt_streams() {
        use base64::Engine;
        use std::io::Write;

        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(b"hello world").unwrap();
        let valid_zlib = z.finish().unwrap();

        // Truncated zlib stream (missing Adler-32 trailer).
        let truncated = format!(
            "{REASONING_STATE_PREFIX}{}",
            base64::engine::general_purpose::URL_SAFE.encode(&valid_zlib[..valid_zlib.len() - 4])
        );
        assert_eq!(decode_reasoning_state(&truncated), None);

        // Corrupt Adler-32 trailer still charges inflated bytes against the
        // request budget so repeated corrupt blobs cannot amplify CPU work.
        let mut bad_trailer = valid_zlib;
        let last = bad_trailer.len() - 1;
        bad_trailer[last] ^= 0xff;
        let corrupt = format!(
            "{REASONING_STATE_PREFIX}{}",
            base64::engine::general_purpose::URL_SAFE.encode(&bad_trailer)
        );
        let mut budget = 100;
        assert_eq!(
            decode_reasoning_state_with_budget(&corrupt, 100, &mut budget),
            Ok(None)
        );
        assert!(
            budget < 100,
            "corrupt-trailer inflation must charge the remaining budget"
        );
    }

    #[test]
    fn reasoning_item_honours_summary_and_encrypted_flags() {
        let mut echo = to_chat(json!({"model": "m", "input": "x"}), false)
            .unwrap()
            .echo;
        let plain = reasoning_item("rs_1", "t", "completed", &echo);
        assert_eq!(plain["summary"], json!([]));
        assert_eq!(plain["encrypted_content"], Value::Null);
        echo.reasoning_summary = true;
        echo.encrypted_reasoning = true;
        let full = reasoning_item("rs_1", "t", "completed", &echo);
        assert_eq!(
            full["summary"],
            json!([{"type": "summary_text", "text": "t"}])
        );
        assert_eq!(
            decode_reasoning_state(full["encrypted_content"].as_str().unwrap()).as_deref(),
            Some("t")
        );
    }

    #[test]
    fn usage_maps_and_defaults_details() {
        let u = usage_from_chat(Some(&json!({
            "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 4}, "reasoning_tokens": 3,
        })));
        assert_eq!(
            u,
            json!({"input_tokens": 10,
                   "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 0},
                   "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 3},
                   "total_tokens": 15})
        );
        let u = usage_from_chat(Some(&json!({"prompt_tokens": 2, "completion_tokens": 1})));
        assert_eq!(u["input_tokens_details"]["cached_tokens"], 0);
        assert_eq!(u["output_tokens_details"]["reasoning_tokens"], 0);
        assert_eq!(u["total_tokens"], 3);
    }

    #[test]
    fn wraps_worker_errors_and_preserves_router_errors() {
        let flat = br#"{"object":"error","message":"bad schema","type":"BadRequestError","param":null,"code":400}"#;
        let w: Value = serde_json::from_slice(&wrap_error_body(flat, 400, false)).unwrap();
        assert_eq!(w["error"]["message"], "bad schema");
        assert_eq!(w["error"]["code"], 400);
        assert_eq!(w["error"]["type"], "invalid_request_error");
        let own = br#"{"error":{"message":"x"}}"#;
        assert_eq!(wrap_error_body(own, 503, true), own);
        // The engine can answer in the same nested shape: that is no proof
        // the router wrote it, so its 5xx text is scrubbed, while a scalar
        // code survives.
        let engine =
            br#"{"error":{"message":"worker diagnostic","type":"x","param":{"a":1},"code":"oom"}}"#;
        let w: Value = serde_json::from_slice(&wrap_error_body(engine, 503, false)).unwrap();
        assert_eq!(w["error"]["message"], "Internal server error");
        assert_eq!(w["error"]["type"], "server_error");
        assert_eq!(w["error"]["code"], "oom");
        assert_eq!(w["error"]["param"], Value::Null, "only scalars are kept");
        let engine_4xx = br#"{"error":{"message":"bad tool","code":400}}"#;
        let w: Value = serde_json::from_slice(&wrap_error_body(engine_4xx, 400, false)).unwrap();
        assert_eq!(w["error"]["message"], "bad tool");
        assert_eq!(w["error"]["code"], 400);
        // Non-JSON bodies are wrapped too; 5xx text never reaches the client.
        let w: Value =
            serde_json::from_slice(&wrap_error_body(b"Traceback: /srv", 500, false)).unwrap();
        assert_eq!(w["error"]["message"], "Internal server error");
        assert_eq!(w["error"]["type"], "server_error");
    }
}
