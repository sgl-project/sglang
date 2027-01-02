//! Core events to `api.v1` stream items and statuses.

use std::time::{Duration, Instant};

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use sglang_api_types::api::v1 as api;
use tonic::{Code, Status};

use super::service::ResponseStream;
use crate::api_server::core::{CoreError, CoreErrorKind, CoreEvent, CoreOutput};
use crate::api_server::handlers::{CoreCall, recv_indexed};
use crate::message::response::{HIDDEN_ROW_MATRIX_FIRST, HIDDEN_ROW_MATRIX_NEXT};
use crate::message::wire::from_legacy_return_hidden_states;

pub(super) struct StreamOptions {
    /// `stream` as sent: false folds each item to its one terminal frame.
    pub stream: bool,
    /// Streamed frames are deltas (true) or cumulative (false, the default).
    pub incremental: bool,
    /// Batch form: every item carries its position.
    pub with_index: bool,
    pub response_timeout: Duration,
    pub created_at: Instant,
    /// The request set `legacy_return_hidden_states`, so its answer goes on field 11.
    pub legacy_hidden_states: bool,
}

/// Moves `legacy_return_hidden_states` into `return_hidden_states`;
/// true when the request set it.
pub(super) fn take_legacy_return_hidden_states(
    request: &mut api::GenerateRequest,
) -> Result<bool, Status> {
    let Some(legacy) = request.legacy_return_hidden_states.take() else {
        return Ok(false);
    };
    if request.return_hidden_states.is_some() {
        return Err(Status::invalid_argument(
            "set return_hidden_states or legacy_return_hidden_states, not both",
        ));
    }
    request.return_hidden_states = Some(from_legacy_return_hidden_states(legacy));
    Ok(true)
}

/// Field 11's rows for an old client: one row per item,
/// with a prefill matrix's rows joined into one.
fn legacy_hidden_state_rows(
    values: &[f32],
    lengths: &[u32],
    kinds: &[u32],
) -> Vec<api::HiddenStateRow> {
    let count = lengths.len().min(kinds.len());
    let mut rows = Vec::with_capacity(count);
    let (mut offset, mut start) = (0usize, 0usize);
    while start < count {
        let mut end = start + 1;
        if kinds[start] == HIDDEN_ROW_MATRIX_FIRST {
            while end < count && kinds[end] == HIDDEN_ROW_MATRIX_NEXT {
                end += 1;
            }
        }
        let length: usize = lengths[start..end].iter().map(|&n| n as usize).sum();
        let item = values.get(offset..offset + length).unwrap_or(&[]);
        rows.push(api::HiddenStateRow {
            values: item.iter().copied().map(f64::from).collect(),
        });
        offset += length;
        start = end;
    }
    rows
}

/// Multiplex the admitted calls into one `GenerateStreamItem` stream, the
/// gRPC twin of the native SSE multiplexer. Each call aborts itself if the
/// stream is dropped while it is unfinished.
pub(super) fn generate_stream(
    calls: Vec<CoreCall>,
    options: StreamOptions,
) -> ResponseStream<api::GenerateStreamItem> {
    let stream = async_stream::stream! {
        let public_ids: Vec<String> = calls
            .iter()
            .map(|call| call.public_id().to_owned())
            .collect();
        let mut cumulative: Vec<CoreOutput> =
            calls.iter().map(|_| CoreOutput::default()).collect();
        let index = |i: usize| options.with_index.then_some(i as u32);

        // Poll all receivers concurrently; re-arm a receiver's future after each
        // non-terminal event so its stream keeps flowing.
        let mut pending = FuturesUnordered::new();
        for (i, call) in calls.into_iter().enumerate() {
            pending.push(recv_indexed(i, call));
        }

        loop {
            let next = tokio::time::timeout(options.response_timeout, pending.next()).await;
            let (i, call, events) = match next {
                Ok(Some(next)) => next,
                // Every call has reached its terminal event.
                Ok(None) => break,
                Err(_) => {
                    yield Err(Status::deadline_exceeded("Stream chunk timed out"));
                    break;
                }
            };
            if events.is_empty() {
                // Defensive fallback: CoreCall normally turns a premature
                // runtime close into a Failed event.
                yield Ok(error_item(&CoreError::ResponseTruncated, index(i)));
                continue;
            }

            let acc = &mut cumulative[i];
            // Cumulative frames supersede one another, so a drained backlog
            // collapses to its last (Python's `out_list[-1]`); deltas can't be
            // dropped.
            let mut coalesced = false;
            let mut terminal = None;
            let mut failed = None;
            for event in events {
                match event {
                    CoreEvent::Delta(delta) => {
                        acc.append_delta(&delta);
                        if !options.stream {
                            continue;
                        }
                        if options.incremental {
                            let delta = delta.with_cumulative_counts(acc);
                            yield Ok(frame_item(delta, &public_ids[i], index(i), None, options.legacy_hidden_states));
                        } else {
                            coalesced = true;
                        }
                    }
                    CoreEvent::Finished(delta) => {
                        acc.append_delta(&delta);
                        terminal = Some(delta);
                    }
                    CoreEvent::PrefillStarted if !options.with_index => {
                        yield Ok(api::GenerateStreamItem {
                            item: Some(api::generate_stream_item::Item::PrefillStarted(
                                api::PrefillStarted {},
                            )),
                        });
                    }
                    CoreEvent::PrefillStarted => {}
                    CoreEvent::Failed(error) => failed = Some(error),
                }
            }

            if let Some(error) = failed {
                yield Ok(error_item(&error, index(i)));
            } else if let Some(delta) = terminal {
                let e2e_latency = Some(options.created_at.elapsed().as_secs_f64());
                // A unary reply is the cumulative result whatever the stream
                // policy. The terminal frame is the accumulated output's last
                // use, so it moves out instead of cloning.
                let output = if options.stream && options.incremental {
                    delta.with_cumulative_counts(acc)
                } else {
                    std::mem::take(acc)
                };
                yield Ok(frame_item(output, &public_ids[i], index(i), e2e_latency, options.legacy_hidden_states));
            } else {
                if coalesced {
                    // An intermediate cumulative frame has to clone: the
                    // accumulated output stays behind for the next one.
                    yield Ok(frame_item(acc.clone(), &public_ids[i], index(i), None, options.legacy_hidden_states));
                }
                pending.push(recv_indexed(i, call));
            }
        }
        // Unfinished calls are still owned by `pending`: dropping the stream
        // drops them and uses the core abort lane; a terminal event has
        // already disarmed its call.
    };
    Box::pin(stream)
}

fn frame_item(
    mut output: CoreOutput,
    public_id: &str,
    index: Option<u32>,
    e2e_latency: Option<f64>,
    legacy_hidden_states: bool,
) -> api::GenerateStreamItem {
    // A field-10 request gets field 11 only: with `hidden_lens` empty,
    // `frame` leaves field 23 empty.
    let legacy_rows = match output.extras.as_deref_mut() {
        Some(extras) if legacy_hidden_states => {
            let rows = legacy_hidden_state_rows(
                &extras.hidden_val,
                &extras.hidden_lens,
                &extras.hidden_kinds,
            );
            extras.hidden_lens.clear();
            Some(rows)
        }
        _ => None,
    };
    let mut frame = output.frame(public_id, index, e2e_latency);
    if let Some(rows) = legacy_rows
        && let Some(meta) = frame.meta_info.as_mut()
    {
        meta.legacy_hidden_states = rows;
    }
    api::GenerateStreamItem {
        item: Some(api::generate_stream_item::Item::Frame(frame)),
    }
}

/// One item's failure inside the stream. `code` is the native error body's
/// HTTP status, as on the SSE error frame.
fn error_item(error: &CoreError, index: Option<u32>) -> api::GenerateStreamItem {
    api::GenerateStreamItem {
        item: Some(api::generate_stream_item::Item::Error(
            error.stream_error(index),
        )),
    }
}

pub(super) fn status(error: CoreError) -> Status {
    let code = match error.kind() {
        CoreErrorKind::InvalidArgument => Code::InvalidArgument,
        CoreErrorKind::NotFound => Code::NotFound,
        CoreErrorKind::FailedPrecondition => Code::FailedPrecondition,
        CoreErrorKind::ResourceExhausted => Code::ResourceExhausted,
        CoreErrorKind::Cancelled => Code::Cancelled,
        CoreErrorKind::DeadlineExceeded => Code::DeadlineExceeded,
        CoreErrorKind::Unavailable => Code::Unavailable,
        CoreErrorKind::Internal => Code::Internal,
    };
    Status::new(code, error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_errors_map_to_canonical_grpc_codes() {
        let cases = [
            (
                CoreError::InvalidArgument("bad".into()),
                Code::InvalidArgument,
            ),
            (
                CoreError::RuntimeRejected {
                    kind: CoreErrorKind::NotFound,
                    message: "missing".into(),
                    legacy_http_status: 404,
                    output: Box::default(),
                },
                Code::NotFound,
            ),
            (
                CoreError::RuntimeRejected {
                    kind: CoreErrorKind::FailedPrecondition,
                    message: "not ready".into(),
                    legacy_http_status: 412,
                    output: Box::default(),
                },
                Code::FailedPrecondition,
            ),
            (
                CoreError::Overloaded("full".into()),
                Code::ResourceExhausted,
            ),
            (CoreError::Cancelled("gone".into()), Code::Cancelled),
            (
                CoreError::RuntimeRejected {
                    kind: CoreErrorKind::DeadlineExceeded,
                    message: "late".into(),
                    legacy_http_status: 504,
                    output: Box::default(),
                },
                Code::DeadlineExceeded,
            ),
            (CoreError::Unavailable, Code::Unavailable),
            (CoreError::Internal("bug".into()), Code::Internal),
        ];

        for (error, expected) in cases {
            assert_eq!(status(error).code(), expected);
        }
    }

    /// Field 10 is read as `return_hidden_states`;
    /// a request that sets both fields is refused.
    #[test]
    fn legacy_return_hidden_states_is_taken_into_the_new_field() {
        use crate::message::config::HiddenStatesMode::{Full, Null};
        use crate::message::request::{GenerationPolicy, into_requests};
        let parse = |body: &str| serde_json::from_str::<api::GenerateRequest>(body).unwrap();
        let modes = |body: &str| {
            let mut request = parse(body);
            assert!(take_legacy_return_hidden_states(&mut request).unwrap());
            let (requests, _) = into_requests(request, &GenerationPolicy::default()).unwrap();
            requests
                .iter()
                .map(|r| r.return_hidden_states)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            modes(r#"{"text": "hi", "legacy_return_hidden_states": false}"#),
            [Null]
        );
        assert_eq!(
            modes(r#"{"text": "hi", "legacy_return_hidden_states": true}"#),
            [Full]
        );
        assert_eq!(
            modes(r#"{"text": ["a", "b"], "legacy_return_hidden_states": [false, true]}"#),
            [Null, Full]
        );
        let mut both = parse(
            r#"{"text": "hi", "legacy_return_hidden_states": true, "return_hidden_states": "last"}"#,
        );
        assert_eq!(
            take_legacy_return_hidden_states(&mut both)
                .unwrap_err()
                .code(),
            Code::InvalidArgument
        );
        let mut neither = parse(r#"{"text": "hi", "return_hidden_states": true}"#);
        assert!(!take_legacy_return_hidden_states(&mut neither).unwrap());
    }

    /// The answer to a field-10 request is one row per item on field 11,
    /// with a prefill matrix flattened into one row.
    #[test]
    fn legacy_hidden_states_flatten_each_item_to_one_row() {
        use crate::message::response::{ChunkExtras, HIDDEN_ROW_VECTOR};
        let row = |values: &[f64]| api::HiddenStateRow {
            values: values.to_vec(),
        };
        // Two prefill tokens, one decode step, then a one-row matrix.
        let meta = |legacy| {
            let output = CoreOutput {
                extras: Some(Box::new(ChunkExtras {
                    hidden_val: vec![0.5, 0.25, -1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
                    hidden_lens: vec![2, 2, 2, 2],
                    hidden_kinds: vec![
                        HIDDEN_ROW_MATRIX_FIRST,
                        HIDDEN_ROW_MATRIX_NEXT,
                        HIDDEN_ROW_VECTOR,
                        HIDDEN_ROW_MATRIX_FIRST,
                    ],
                    ..Default::default()
                })),
                ..Default::default()
            };
            match frame_item(output, "rid", None, None, legacy).item {
                Some(api::generate_stream_item::Item::Frame(frame)) => frame.meta_info.unwrap(),
                other => panic!("not a frame: {other:?}"),
            }
        };
        let legacy = meta(true);
        assert_eq!(legacy.hidden_states, None);
        assert_eq!(
            legacy.legacy_hidden_states,
            [
                row(&[0.5, 0.25, -1.0, 2.0]),
                row(&[4.0, 8.0]),
                row(&[16.0, 32.0])
            ]
        );
        let current = meta(false);
        assert!(current.hidden_states.is_some());
        assert!(current.legacy_hidden_states.is_empty());
    }
}
