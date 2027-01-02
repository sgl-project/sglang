// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The OpenAI response to a request served through the engine's `/generate`.

use crate::proxy::grpc::GrpcResponse;
use crate::server::error::ApiError;
use axum::body::Body;
use axum::http::response::Parts;
use axum::http::{header, HeaderValue, Response, StatusCode};
use axum::response::IntoResponse;
use bytes::{Bytes, BytesMut};
use futures::stream::BoxStream;
use futures::{stream, Stream, StreamExt};
use serde_json::Value;
use sglang_api_types::api::v1::{generate_stream_item, GenerateResponse, GenerateStreamError};
use sglang_processor::openai::{Reply, Responder};

type Output = Result<GenerateResponse, GenerateStreamError>;

/// One item of a streamed `/generate` reply, as its transport decoded it.
// Nearly every frame is an output, so boxing it would cost each one an allocation.
#[allow(clippy::large_enum_variant)]
pub(super) enum Frame {
    Output(Output),
    /// The engine's `[DONE]`, or the end of a gRPC reply.
    Done,
    /// An item the OpenAI layer does not read.
    Skip,
}

/// An engine's `/generate` reply, decoded by the transport that carried it.
pub(super) enum EngineReply {
    /// A reply the client gets whole.
    Buffered {
        /// The engine rejected this attempt, so the responder is kept for a retry.
        rejected: bool,
        /// The outputs, or the decoder's own answer; `None` when it read neither.
        outputs: Option<Result<Vec<Output>, Reply>>,
        /// The response when the OpenAI layer makes none of its own.
        unanswered: Response<Body>,
    },
    /// A 200 stream, under the head of the client's response.
    Streamed {
        head: Parts,
        frames: BoxStream<'static, Result<Frame, axum::Error>>,
    },
    /// A reply that ended before anything of it could be decoded.
    Failed(Response<Body>),
}

pub(super) async fn respond(
    responder: &mut Option<Responder>,
    reply: EngineReply,
) -> Response<Body> {
    let (head, frames) = match reply {
        EngineReply::Failed(response) => return response,
        EngineReply::Buffered {
            rejected,
            outputs,
            unanswered,
        } => {
            let reply = match outputs {
                None => None,
                Some(Err(reply)) => Some(reply),
                Some(Ok(outputs)) if rejected => outputs.into_iter().find_map(Responder::rejection),
                Some(Ok(outputs)) => responder.take().expect("OpenAI responder").unary(outputs),
            };
            return reply.map_or(unanswered, json_response);
        }
        EngineReply::Streamed { head, frames } => (head, frames),
    };

    let mut responder = responder.take().expect("OpenAI responder");
    // Python answers only once the first OpenAI chunk exists, so an early
    // error is still an error status.
    let mut frames = frames.fuse();
    let mut first = Vec::new();
    let mut failed = None;
    let mut done = false;
    while first.is_empty() && failed.is_none() {
        match frames.next().await {
            None => break,
            Some(Err(error)) => failed = Some(error),
            Some(Ok(frame)) => {
                done = matches!(frame, Frame::Done);
                match stream_frame(&mut responder, frame) {
                    Ok(events) => first = events,
                    Err(reply) => return json_response(reply),
                }
            }
        }
    }
    // The pump's terminal error still ends the converted stream as an error.
    let pending = after(frames, responder, done);
    let rest = stream::unfold(pending, |pending| async move {
        let (mut frames, responder) = pending?;
        let Some(mut responder) = responder else {
            while frames.next().await.is_some() {}
            return None;
        };
        let (events, done) = match frames.next().await? {
            Ok(frame) => {
                let done = matches!(frame, Frame::Done);
                let events = stream_frame(&mut responder, frame).unwrap_or_default();
                let events = events.into_iter().map(|e| Ok(Bytes::from(e)));
                (events.collect(), done)
            }
            Err(error) => (vec![Err(error)], false),
        };
        Some((stream::iter(events), after(frames, responder, done)))
    })
    .flatten();
    let events = stream::iter(first.into_iter().map(|e| Ok(Bytes::from(e))))
        .chain(stream::iter(failed.map(Err)))
        .chain(rest);
    Response::from_parts(head, Body::from_stream(events))
}

impl EngineReply {
    /// The reply to HTTP `/generate`.
    pub(super) async fn http(response: Response<Body>, streaming: bool) -> Self {
        let (mut parts, body) = response.into_parts();
        let rejected = parts.status != StatusCode::OK;
        if streaming && !rejected {
            parts.headers.remove(header::CONTENT_LENGTH);
            let frames = sse_data(body).map(|data| data.map(|data| sse_frame(&data)));
            return Self::Streamed {
                head: parts,
                frames: frames.boxed(),
            };
        }
        let Ok(bytes) = axum::body::to_bytes(body, usize::MAX).await else {
            return Self::Failed(empty_response(StatusCode::BAD_GATEWAY));
        };
        let outputs = if rejected {
            let error = serde_json::from_slice(&bytes).and_then(generate_result);
            error
                .ok()
                .and_then(Result::err)
                .map(|error| Ok(vec![Err(error)]))
        } else {
            unary_outputs(&bytes)
        };
        Self::Buffered {
            rejected,
            outputs,
            // A reply the OpenAI layer would not have made passes through as the engine sent it.
            unanswered: Response::from_parts(parts, Body::from(bytes)),
        }
    }

    /// The reply to gRPC `Generate`.
    pub(super) async fn grpc(reply: GrpcResponse, streaming: bool) -> Self {
        let GrpcResponse { status, replies } = reply;
        let failed = |status| Self::Failed(ApiError::UpstreamGrpc(status).into_response());
        let outputs = replies.filter_map(|reply| async {
            let output = |item| match item {
                generate_stream_item::Item::Frame(frame) => Some(Ok(frame)),
                generate_stream_item::Item::Error(error) => Some(Err(error)),
                // A notice for routers that dispatch decode; not output.
                generate_stream_item::Item::PrefillStarted(_) => None,
            };
            reply.map(|item| item.item.and_then(output)).transpose()
        });
        let mut outputs = outputs.boxed();
        let rejected = status != StatusCode::OK;
        if streaming && !rejected {
            // Nothing was sent yet, so a failure is still the response's status.
            let first = match outputs.next().await {
                Some(Err(status)) => return failed(status),
                first => first,
            };
            let outputs = stream::iter(first).chain(outputs).boxed();
            let frames = stream::unfold(Some(outputs), |outputs| async {
                let mut outputs = outputs?;
                Some(match outputs.next().await {
                    Some(Ok(output)) => (Ok(Frame::Output(output)), Some(outputs)),
                    Some(Err(status)) => (Err(axum::Error::new(status)), None),
                    None => (Ok(Frame::Done), None),
                })
            });
            let mut head = Response::new(());
            let sse = HeaderValue::from_static("text/event-stream; charset=utf-8");
            head.headers_mut().insert(header::CONTENT_TYPE, sse);
            return Self::Streamed {
                head: head.into_parts().0,
                frames: frames.boxed(),
            };
        }
        let mut buffered = Vec::new();
        while let Some(output) = outputs.next().await {
            match output {
                Ok(output) => buffered.push(output),
                Err(status) => return failed(status),
            }
        }
        // The engine replies in completion order; the response lists choices by index.
        buffered.sort_by_key(|output| match output {
            Ok(frame) => frame.index,
            Err(error) => error.index,
        });
        let unanswered = match rejected {
            true => empty_response(status),
            false => ApiError::UpstreamStatus { status }.into_response(),
        };
        Self::Buffered {
            rejected,
            outputs: Some(Ok(buffered)),
            unanswered,
        }
    }
}

fn generate_result(value: Value) -> serde_json::Result<Output> {
    if value.get("error").is_some() {
        serde_json::from_value(value).map(Err)
    } else {
        serde_json::from_value(value).map(Ok)
    }
}

fn unary_outputs(bytes: &[u8]) -> Option<Result<Vec<Output>, Reply>> {
    let items = match serde_json::from_slice(bytes).ok()? {
        Value::Array(items) => items,
        item => vec![item],
    };
    if items.iter().any(|item| {
        item.get("error").is_none() && item.get("text").and_then(Value::as_str).is_none()
    }) {
        return Some(Err(Responder::malformed_output("text")));
    }
    let outputs = items.into_iter().map(generate_result);
    Some(Ok(outputs.collect::<Result<Vec<_>, _>>().ok()?))
}

fn sse_frame(data: &[u8]) -> Frame {
    if data == b"[DONE]" {
        return Frame::Done;
    }
    match serde_json::from_slice(data).and_then(generate_result) {
        Ok(output) => Frame::Output(output),
        Err(_) => Frame::Skip,
    }
}

fn stream_frame(responder: &mut Responder, frame: Frame) -> Result<Vec<String>, Reply> {
    match frame {
        Frame::Output(output) => responder.stream_data(output),
        Frame::Done => Ok(responder.stream_end()),
        Frame::Skip => Ok(Vec::new()),
    }
}

/// What is left to read after a frame: more frames, the rest of a finished
/// stream (no responder), or nothing. Dropping the upstream aborts the engine
/// request, which Python does at an abort or error but not after `[DONE]`.
fn after<F>(frames: F, responder: Responder, done: bool) -> Option<(F, Option<Responder>)> {
    if !responder.done() {
        Some((frames, Some(responder)))
    } else if done {
        Some((frames, None))
    } else {
        None
    }
}

fn json_response(reply: Reply) -> Response<Body> {
    let mut response = Response::new(Body::from(reply.body));
    *response.status_mut() = reply.status.try_into().unwrap_or_default();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

fn empty_response(status: StatusCode) -> Response<Body> {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = status;
    response
}

/// The `data:` payloads of an SSE body, then its error if it broke.
fn sse_data(body: Body) -> impl Stream<Item = Result<Bytes, axum::Error>> {
    let chunks = body.into_data_stream();
    stream::unfold(
        (chunks, BytesMut::new(), 0),
        |(mut chunks, mut buffer, mut scanned)| async move {
            loop {
                if let Some(end) = buffer[scanned..].windows(2).position(|w| w == b"\n\n") {
                    let event = buffer.split_to(scanned + end + 2).freeze();
                    scanned = 0;
                    if let Some(data) = event.strip_prefix(b"data: ") {
                        let data = event.slice_ref(data.trim_ascii_end());
                        return Some((Ok(data), (chunks, buffer, scanned)));
                    }
                    continue;
                }
                // A delimiter may straddle the chunk boundary.
                scanned = buffer.len().saturating_sub(1);
                match chunks.next().await? {
                    Ok(chunk) => buffer.extend_from_slice(&chunk),
                    Err(error) => return Some((Err(error), (chunks, BytesMut::new(), 0))),
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use sglang_processor::openai::{lower_completion, OpenAiHeaders, OpenAiSettings};

    fn responder() -> Responder {
        let (_, responder) = lower_completion(
            br#"{"model":"m","prompt":"hi"}"#,
            &OpenAiHeaders::default(),
            &OpenAiSettings::default(),
            None,
        )
        .unwrap();
        Responder::Completion(Box::new(responder))
    }

    #[test]
    fn unary_decoding_preserves_engine_errors_and_malformed_text() {
        for (body, status, message) in [
            (r#"{"error":{"message":"busy"}}"#, 400, "busy"),
            (
                r#"[{"text":"ok"},{"error":{"message":"busy"},"index":1}]"#,
                400,
                "busy",
            ),
            (r#"{}"#, 500, "Internal server error: 'text'"),
            (r#"{"text":7}"#, 500, "Internal server error: 'text'"),
        ] {
            let reply = match unary_outputs(body.as_bytes()).unwrap() {
                Ok(outputs) => responder().unary(outputs).unwrap(),
                Err(reply) => reply,
            };
            assert_eq!(reply.status, status);
            let body: Value = serde_json::from_str(&reply.body).unwrap();
            assert_eq!(body["message"], message);
        }
    }

    #[test]
    fn streaming_errors_keep_their_timing_and_end_once() {
        let stream_data =
            |responder: &mut Responder, data: &[u8]| stream_frame(responder, sse_frame(data));
        let error = br#"{"error":{"message":"busy"}}"#;
        assert_eq!(
            stream_data(&mut responder(), error).unwrap_err().status,
            400
        );

        let mut responder = responder();
        let events =
            stream_data(&mut responder, br#"{"text":"hi","meta_info":{"id":"r"}}"#).unwrap();
        assert!(events[0].contains("hi"));
        let events = stream_data(&mut responder, error).unwrap();
        assert!(events[0].contains("busy"));
        assert_eq!(events[1], "data: [DONE]\n\n");
        assert!(stream_data(&mut responder, b"[DONE]").unwrap().is_empty());
    }
}
