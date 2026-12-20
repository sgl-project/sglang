//! The terminal finish reason: Python's `FinishReasonDict` — what
//! `BaseFinishReason.to_json()` (schedule_batch.py) puts on the response, and
//! what the API echoes back as `meta_info.finish_reason`.

use serde::{Deserialize, Serialize};

/// The stop that ended a request — Python's `matched` key, typed
/// `Union[str, int, List[int]]`: a stop token id, a stop string
/// (`FINISH_MATCHED_STR` / `FINISHED_MATCHED_REGEX`), or a multi-token stop
/// sequence. Untagged because the three wire shapes are disjoint, so the shape
/// alone picks the arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Matched {
    Token(i64),
    Str(String),
    Tokens(Vec<i64>),
}

/// The `FINISH_MATCHED_*` payload. `trim_str`/`trim_suffix_len` are internal
/// scheduler-to-detokenizer anchors (exact regex match text and trailing char
/// count inside the final token) and are never echoed in `meta_info.finish_reason`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StopReason {
    #[serde(default)]
    pub matched: Option<Matched>,
    #[serde(default, rename = "_trim_str", skip_serializing)]
    pub trim_str: Option<String>,
    #[serde(default, rename = "_trim_suffix_len", skip_serializing)]
    pub trim_suffix_len: Option<usize>,
}

/// The finish reasons this build knows, keyed by the `type` tag Python writes.
/// Every field is optional so a reason missing one still classifies (and keeps its
/// tag) instead of falling through to [`FinishReason::Unknown`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum FinishKind {
    /// `FINISH_MATCHED_TOKEN` / `FINISH_MATCHED_STR` / `FINISHED_MATCHED_REGEX` —
    /// all three report `type: "stop"`, to match the OpenAI API's value. Boxed so
    /// internal trim-anchor fields never grow [`ChunkEvent`].
    Stop(Box<StopReason>),
    /// `FINISH_LENGTH` — hit `max_new_tokens` (or the context limit).
    Length {
        #[serde(default)]
        length: Option<u64>,
        /// Null when unset, as Python writes it; boxed so every [`ChunkEvent`] stays small.
        #[serde(default)]
        ignored_stop: Option<Box<IgnoredStop>>,
    },
    /// `FINISH_ABORT` — a scheduler-side termination. Boxed because it is by far
    /// the widest variant and the rarest: unboxed it would set the size of every
    /// [`ChunkEvent`], including the plain stop/length ones (see
    /// `chunk_event_frame_stays_small`).
    Abort(Box<AbortReason>),
}

/// A length finish's `ignored_stop`: with `ignore_eos`, the output length at
/// which the first stop token would have ended the request.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IgnoredStop {
    pub position: u64,
}

/// The `FINISH_ABORT` payload. `status_code`/`err_type` are `None` for a plain
/// abort and set for a request error (e.g. over-context → 400); Python emits all
/// three keys, nulls included, so none of them is skipped on the way out.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbortReason {
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub status_code: Option<u16>,
    #[serde(default)]
    pub err_type: Option<String>,
    /// The `error` object a native stream ends on instead of its terminal
    /// frame; never echoed in `finish_reason`. A value that is not an object
    /// is dropped, so it cannot change how the abort is classified.
    #[serde(default, deserialize_with = "error_frame", skip_serializing)]
    pub error_frame: Option<serde_json::Map<String, serde_json::Value>>,
    /// Any other keys the scheduler wrote, echoed after the ones above.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl AbortReason {
    /// The message a client reads for this abort.
    pub fn client_message(&self) -> &str {
        self.message.as_deref().unwrap_or("request aborted")
    }

    /// The HTTP status a client reads for this abort: its `status_code`,
    /// else 500.
    pub(crate) fn http_status(&self) -> http::StatusCode {
        self.status_code
            .and_then(|code| http::StatusCode::from_u16(code).ok())
            .unwrap_or(http::StatusCode::INTERNAL_SERVER_ERROR)
    }
}

fn error_frame<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<serde_json::Map<String, serde_json::Value>>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ErrorFrameField {
        Object(serde_json::Map<String, serde_json::Value>),
        Other(serde::de::IgnoredAny),
    }
    Ok(
        match Option::<ErrorFrameField>::deserialize(deserializer)? {
            Some(ErrorFrameField::Object(frame)) => Some(frame),
            Some(ErrorFrameField::Other(_)) => {
                tracing::warn!("ignoring non-object finish_reason.error_frame");
                None
            }
            None => None,
        },
    )
}

/// A terminal finish reason exactly as `BaseFinishReason.to_json()`
/// (schedule_batch.py) puts it on the wire — Python's `FinishReasonDict`. It
/// round-trips: the API echoes it verbatim as `meta_info.finish_reason`, so the
/// serialized form must stay key-for-key what Python would have sent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FinishReason {
    Known(FinishKind),
    /// A `type` this build doesn't know, kept as its raw map and echoed unchanged.
    /// This arm is why the outer enum is untagged: a finish reason added Python-side
    /// must not fail the header decode, which rejects the whole frame — every
    /// request in the batch, not just the one that carried it.
    // Keep the scheduler response compact even when HTTP/rendering dependencies
    // turn on serde_json's large `preserve_order` map representation.
    Unknown(Box<serde_json::Map<String, serde_json::Value>>),
}

#[cfg(test)]
impl FinishKind {
    pub fn stop(matched: Option<Matched>) -> Self {
        FinishKind::Stop(Box::new(StopReason {
            matched,
            ..Default::default()
        }))
    }
}

impl From<FinishKind> for FinishReason {
    fn from(kind: FinishKind) -> Self {
        FinishReason::Known(kind)
    }
}

impl FinishReason {
    /// Returns the wire type without reserializing the finish reason.
    pub fn kind_name(&self) -> Option<&str> {
        match self {
            FinishReason::Known(FinishKind::Stop(_)) => Some("stop"),
            FinishReason::Known(FinishKind::Length { .. }) => Some("length"),
            FinishReason::Known(FinishKind::Abort(_)) => Some("abort"),
            FinishReason::Unknown(fields) => fields.get("type").and_then(|value| value.as_str()),
        }
    }

    /// The stop this request matched, if it stopped on one. `None` for
    /// length/abort and for an unknown type.
    pub fn matched(&self) -> Option<&Matched> {
        match self {
            FinishReason::Known(FinishKind::Stop(stop)) => stop.matched.as_ref(),
            _ => None,
        }
    }

    /// The exact text and optional tail-character offset to trim from the final
    /// decoded chunk when a string or regex stop matched.
    pub fn stop_trim(&self) -> Option<(&str, Option<usize>)> {
        match self {
            FinishReason::Known(FinishKind::Stop(stop)) => {
                let text = stop.trim_str.as_deref().or(match &stop.matched {
                    Some(Matched::Str(s)) => Some(s.as_str()),
                    _ => None,
                })?;
                Some((text, stop.trim_suffix_len))
            }
            _ => None,
        }
    }

    /// `Some((status, message))` when this is an abort carrying the scheduler's
    /// legacy HTTP status — a request failure the core boundary converts
    /// into a semantic error event. A plain abort (no code) reads as `None`.
    pub fn abort_status(&self) -> Option<(u16, &str)> {
        match self {
            FinishReason::Known(FinishKind::Abort(a)) => Some((a.status_code?, a.client_message())),
            _ => None,
        }
    }

    /// Rewrite each `from` in an abort's message to `to`; any other reason is
    /// left alone.
    pub fn replace_in_abort_message(&mut self, from: &str, to: &str) {
        if let FinishReason::Known(FinishKind::Abort(abort)) = self
            && let Some(message) = &mut abort.message
            && message.contains(from)
        {
            *message = message.replace(from, to);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse a finish reason from the map Python puts on the wire, so these tests
    /// exercise the real deserialization and not just the classifier.
    fn fr(v: serde_json::Value) -> Option<FinishReason> {
        Some(serde_json::from_value(v).expect("finish reason must parse"))
    }

    /// Classify through an `Option`, the shape both API paths actually hold.
    /// Owned message so a caller can classify a temporary inline.
    fn abort_status(f: &Option<FinishReason>) -> Option<(u16, String)> {
        let (code, message) = f.as_ref()?.abort_status()?;
        Some((code, message.to_string()))
    }

    /// The classifier the core boundary uses: a validation abort yields its
    /// `(code, message)` so it can become a semantic failure event; anything
    /// else yields `None`.
    #[test]
    fn abort_status_extracts_code_and_message() {
        let (code, msg) = abort_status(&fr(serde_json::json!({
            "type": "abort", "message": "over the limit", "status_code": 400
        })))
        .expect("validation abort → (code, message)");
        assert_eq!(code, 400);
        assert_eq!(msg, "over the limit");
        // Normal finish, bare abort (no status), and no finish → not an error.
        assert!(abort_status(&fr(serde_json::json!({"type": "stop"}))).is_none());
        assert!(abort_status(&fr(serde_json::json!({"type": "abort"}))).is_none());
        assert!(abort_status(&None).is_none());
    }

    /// A normal finish, a bare abort (no status), and no finish are not errors
    /// (the unary path returns them as a 200 result frame).
    #[test]
    fn non_error_finishes_stay_ok() {
        assert!(abort_status(&fr(serde_json::json!({"type": "stop", "matched": 5}))).is_none());
        assert!(abort_status(&fr(serde_json::json!({"type": "length", "length": 8}))).is_none());
        assert!(
            abort_status(&fr(
                serde_json::json!({"type": "abort", "message": "Aborted"})
            ))
            .is_none()
        );
        assert!(abort_status(&None).is_none());
    }

    /// The `matched` accessor reads only a stop, and reads every shape of one.
    #[test]
    fn matched_reads_stops_only() {
        let m = |v| fr(v).unwrap().matched().cloned();
        assert_eq!(
            m(serde_json::json!({"type": "stop", "matched": 9})),
            Some(Matched::Token(9))
        );
        assert_eq!(
            m(serde_json::json!({"type": "stop", "matched": "</s>"})),
            Some(Matched::Str("</s>".into()))
        );
        assert_eq!(
            m(serde_json::json!({"type": "stop", "matched": [9, 10]})),
            Some(Matched::Tokens(vec![9, 10]))
        );
        // A stop with no `matched`, and the non-stop reasons.
        assert_eq!(m(serde_json::json!({"type": "stop"})), None);
        assert_eq!(m(serde_json::json!({"type": "length", "length": 8})), None);
        assert_eq!(m(serde_json::json!({"type": "abort"})), None);
    }

    /// Python's abort dict always carries `status_code`/`err_type`, null included,
    /// and the reason is echoed verbatim into `meta_info.finish_reason` — so the
    /// typed form must serialize back key-for-key, nulls and all. A dropped null
    /// key is a silently changed response body.
    #[test]
    fn finish_reason_round_trips_python_shapes() {
        for wire in [
            serde_json::json!({"type": "stop", "matched": 9}),
            serde_json::json!({"type": "stop", "matched": "</s>"}),
            serde_json::json!({"type": "stop", "matched": [9, 10]}),
            serde_json::json!({"type": "length", "length": 8, "ignored_stop": null}),
            serde_json::json!({"type": "length", "length": 8, "ignored_stop": {"position": 2}}),
            serde_json::json!({
                "type": "abort", "message": "Aborted",
                "status_code": null, "err_type": null
            }),
            serde_json::json!({
                "type": "abort", "message": "over the limit",
                "status_code": 400, "err_type": "BadRequestError"
            }),
        ] {
            let parsed: FinishReason = serde_json::from_value(wire.clone()).unwrap();
            assert!(
                matches!(parsed, FinishReason::Known(_)),
                "must classify, not fall back to Unknown: {wire}"
            );
            assert_eq!(serde_json::to_value(&parsed).unwrap(), wire);
        }
    }

    /// An abort's other keys, as the scheduler's msgpack carries them, are
    /// kept and echoed after its own; its `error_frame` is read but never
    /// echoed.
    #[test]
    fn abort_extra_keys_round_trip_without_the_error_frame() {
        let echoed = serde_json::json!({
            "type": "abort", "message": "lost", "status_code": 503,
            "err_type": "media", "origin": "backend-1",
        });
        let mut wire = echoed.clone();
        wire["error_frame"] = serde_json::json!({"code": 503});
        let packed = rmp_serde::to_vec_named(&wire).unwrap();
        let parsed: FinishReason = rmp_serde::from_slice(&packed).unwrap();
        let FinishReason::Known(FinishKind::Abort(abort)) = &parsed else {
            panic!("must classify as an abort: {parsed:?}");
        };
        assert_eq!(
            abort.error_frame.clone().map(serde_json::Value::from),
            Some(serde_json::json!({"code": 503}))
        );
        assert_eq!(
            serde_json::Value::from(abort.extra.clone()),
            serde_json::json!({"origin": "backend-1"})
        );
        assert_eq!(serde_json::to_value(&parsed).unwrap(), echoed);

        // One that is not an object, a msgpack binary included, is dropped:
        // the abort keeps its status.
        let mut text = wire.clone();
        text["error_frame"] = serde_json::json!("unavailable");
        let mut binary: Vec<(rmpv::Value, rmpv::Value)> = echoed
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.as_str().into(), rmpv::ext::to_value(value).unwrap()))
            .collect();
        binary.push(("error_frame".into(), rmpv::Value::Binary(vec![0xff, 0x00])));
        let mut packed_binary = Vec::new();
        rmpv::encode::write_value(&mut packed_binary, &rmpv::Value::Map(binary)).unwrap();
        for packed in [rmp_serde::to_vec_named(&text).unwrap(), packed_binary] {
            let parsed: FinishReason = rmp_serde::from_slice(&packed).unwrap();
            let FinishReason::Known(FinishKind::Abort(abort)) = &parsed else {
                panic!("must classify as an abort: {parsed:?}");
            };
            assert_eq!(abort.error_frame, None);
            assert_eq!(parsed.abort_status(), Some((503, "lost")));
        }
    }

    /// A `type` this build doesn't know must not fail the decode — the header holds
    /// the whole batch, so a rejected frame drops every request in it, not just the
    /// one carrying the new reason. It is kept verbatim and echoed unchanged.
    #[test]
    fn unknown_finish_type_is_preserved_not_rejected() {
        let wire = serde_json::json!({"type": "tool_calls", "name": "search"});
        let parsed: FinishReason = serde_json::from_value(wire.clone()).unwrap();
        assert!(matches!(parsed, FinishReason::Unknown(_)));
        assert_eq!(serde_json::to_value(&parsed).unwrap(), wire);
        // Unknown reasons classify as neither an abort nor a matched stop.
        assert!(parsed.abort_status().is_none());
        assert!(parsed.matched().is_none());
    }

    /// Internal `_trim_str` / `_trim_suffix_len` anchors ride msgpack into the
    /// detokenizer (`stop_trim()`) but are never echoed into `meta_info.finish_reason`.
    #[test]
    fn stop_trim_anchors_deserialize_without_leaking_to_json() {
        let echoed = serde_json::json!({"type": "stop", "matched": "^E[0-9]"});
        let mut wire = echoed.clone();
        wire["_trim_str"] = serde_json::json!("E7");
        wire["_trim_suffix_len"] = serde_json::json!(0);
        let packed = rmp_serde::to_vec_named(&wire).unwrap();
        let parsed: FinishReason = rmp_serde::from_slice(&packed).unwrap();
        assert_eq!(parsed.stop_trim(), Some(("E7", Some(0))));
        assert_eq!(serde_json::to_value(&parsed).unwrap(), echoed);
    }
}
