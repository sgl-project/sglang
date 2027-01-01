// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/responses`: converted to chat and routed by [`chat_completions`];
//! the reply is converted on the outer body.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, Response, StatusCode};
use axum::middleware::Next;
use bytes::Bytes;

use crate::off_worker;
use crate::protocol::responses::{
    self, response::chat_to_response, stream::ResponsesStream, EchoContext,
};
use crate::protocol::sse::transduce_body;
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::server::routes::chat::chat_completions;
use crate::server::routes::reply::{
    is_sse, model_supports_inline_system, rebuild, MAX_REPLY_BYTES,
};
use crate::server::spans::{self, CHAT_COMPLETIONS, OPENAI_RESPONSES as FROM};

pub(crate) async fn responses(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    let inline_system = model_supports_inline_system(&ctx);
    // Input items carry base64 images: parse and rebuild off the async worker.
    let (converted, chat_body) = off_worker::run_for_body(body.len(), || {
        let span = spans::convert_span(FROM, CHAT_COMPLETIONS);
        let _entered = span.enter();
        let converted = (|| {
            let req: serde_json::Value = serde_json::from_slice(&body).map_err(|e| {
                ApiError::BadRequest(format!("request body is not valid JSON: {e}"))
            })?;
            let converted = responses::to_chat(req, inline_system).map_err(ApiError::BadRequest)?;
            let chat_body =
                Bytes::from(serde_json::to_vec(&converted.chat).map_err(|e| {
                    ApiError::Internal(anyhow::anyhow!("serialize chat request: {e}"))
                })?);
            Ok::<_, ApiError>((converted, chat_body))
        })();
        spans::set_stage_error(&span, converted.as_ref().err());
        converted
    })?;
    let resp = chat_completions(State(ctx), headers, chat_body).await?;
    Ok(adapt(resp, converted.echo, converted.stream).await)
}

/// Keeps status, headers and extensions (access log); replaces the body.
async fn adapt(resp: Response<Body>, echo: EchoContext, streaming: bool) -> Response<Body> {
    let (mut parts, body) = resp.into_parts();
    if parts.status.is_success() && streaming && is_sse(&parts) {
        parts.headers.remove(header::CONTENT_LENGTH);
        // Every chunk is converted as it passes; the span lasts as long as the stream.
        let span = spans::convert_span(CHAT_COMPLETIONS, FROM);
        let stream = transduce_body(body, ResponsesStream::new(echo));
        return Response::from_parts(parts, spans::trace_body(stream, span));
    }

    let status = parts.status.as_u16();
    let bytes = match axum::body::to_bytes(body, MAX_REPLY_BYTES).await {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(error = %e, "responses: failed to read upstream reply");
            parts.status = StatusCode::BAD_GATEWAY;
            return rebuild(
                parts,
                responses::error_body(502, "failed to read the upstream reply"),
            );
        }
    };
    if !parts.status.is_success() {
        return rebuild(parts, responses::wrap_error_body(&bytes, status));
    }
    // A non-streaming reply can be as large as a request body.
    off_worker::run_for_body(bytes.len(), || {
        let span = spans::convert_span(CHAT_COMPLETIONS, FROM);
        let _entered = span.enter();
        match serde_json::from_slice::<serde_json::Value>(&bytes) {
            Ok(chat) => {
                let body = serde_json::to_vec(&chat_to_response(&chat, &echo)).expect("serialize");
                rebuild(parts, body)
            }
            Err(e) => {
                tracing::warn!(error = %e, "responses: upstream reply is not JSON");
                spans::set_response_status(&span, 502);
                parts.status = StatusCode::BAD_GATEWAY;
                rebuild(
                    parts,
                    responses::error_body(502, "upstream reply is not a valid chat completion"),
                )
            }
        }
    })
}

/// `/v1/responses`'s body-limit rejection, in its JSON error envelope rather
/// than the extractor's plain text, so a client decodes every error alike.
pub(crate) async fn envelope_413(req: Request, next: Next) -> Response<Body> {
    let resp = next.run(req).await;
    let is_json = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|ct| ct.as_bytes().starts_with(b"application/json"));
    if resp.status() != StatusCode::PAYLOAD_TOO_LARGE || is_json {
        return resp;
    }
    let (parts, _) = resp.into_parts();
    rebuild(
        parts,
        responses::error_body(413, "request body is too large"),
    )
}
