// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/messages` and `/v1/messages/count_tokens`: converted to chat and
//! routed by the chat route; the reply is converted on the outer body.
//! Every non-2xx body gets the Anthropic error envelope.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Response, StatusCode};
use axum::middleware::Next;
use axum::response::IntoResponse;
use bytes::Bytes;

use crate::discovery::ModelId;
use crate::off_worker;
use crate::protocol::anthropic::{
    self, response::chat_to_message, stream::MessagesStream, EchoContext,
};
use crate::protocol::sse::transduce_body;
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::server::routes::chat::{
    enforce_minimax_m31_thinking, serve_http, Endpoint, MESSAGES_STREAM_HEADER,
};
use crate::server::routes::reply::{is_sse, rebuild, MAX_REPLY_BYTES};
use crate::server::routes::tokenize::served_tokenizer;
use crate::server::spans::{self, ANTHROPIC_MESSAGES as FROM, CHAT_COMPLETIONS};
use crate::workers::Worker;

pub(crate) async fn messages(
    State(ctx): State<Arc<AppContext>>,
    mut headers: HeaderMap,
    body: Bytes,
) -> Response<Body> {
    let prepared = off_worker::run_for_body(body.len(), || {
        let (converted, _) = convert(&ctx, &body, false)?;
        let chat_body = Bytes::from(serde_json::to_vec(&converted.chat).expect("serialize chat"));
        Ok::<_, ApiError>((converted, chat_body))
    });
    let (converted, chat_body) = match prepared {
        Ok(c) => c,
        Err(e) => return adapt(e.into_response(), None).await,
    };
    if converted.stream {
        headers.insert(MESSAGES_STREAM_HEADER, HeaderValue::from_static("1"));
    } else {
        headers.remove(MESSAGES_STREAM_HEADER);
    }
    let resp = match serve_http(ctx, Endpoint::Chat, headers, chat_body).await {
        Ok(r) => r,
        Err(e) => e.into_response(),
    };
    adapt(resp, Some((converted.echo, converted.stream))).await
}

/// Counted with the model's chat encoder; image tokens are not included.
pub(crate) async fn count_tokens(
    State(ctx): State<Arc<AppContext>>,
    body: Bytes,
) -> Response<Body> {
    let (mut converted, mistral_common) =
        match off_worker::run_for_body(body.len(), || convert(&ctx, &body, true)) {
            Ok(c) => c,
            Err(e) => return adapt(e.into_response(), None).await,
        };
    let model = ctx.config.model.id.as_str();
    if let Err(e) = served_tokenizer(&ctx) {
        return adapt(e.into_response(), None).await;
    }
    if ctx.preprocessor.tokenizers().is_minimax_m31(model) {
        if let Err(e) = enforce_minimax_m31_thinking(&mut converted.chat) {
            return adapt(e.into_response(), None).await;
        }
    }
    // No raw-text fallback: a count without template and tool overhead is wrong.
    match ctx.preprocessor.tokenizers().encode_chat_for_count_tokens(
        model,
        &converted.chat,
        mistral_common,
    ) {
        Some(ids) => axum::Json(serde_json::json!({"input_tokens": ids.len()})).into_response(),
        None => (
            StatusCode::INTERNAL_SERVER_ERROR,
            [(header::CONTENT_TYPE, "application/json")],
            anthropic::error_body(
                500,
                "could not render the request with the model's chat template",
            ),
        )
            .into_response(),
    }
}

fn convert(
    ctx: &AppContext,
    body: &Bytes,
    count_only: bool,
) -> Result<(anthropic::Converted, bool), ApiError> {
    let span = spans::convert_span(FROM, CHAT_COMPLETIONS);
    let _entered = span.enter();
    let converted = parse(ctx, body, count_only);
    spans::set_stage_error(&span, converted.as_ref().err());
    converted
}

fn parse(
    ctx: &AppContext,
    body: &Bytes,
    count_only: bool,
) -> Result<(anthropic::Converted, bool), ApiError> {
    let req: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::BadRequest(format!("request body is not valid JSON: {e}")))?;
    let workers = ctx
        .registry
        .workers_for(&ModelId(ctx.config.model.id.clone()));
    let mistral_common = Worker::all_support_mistral_common_thinking(&workers);
    let inline_system = !workers.is_empty() && workers.iter().all(|w| w.supports_inline_system());
    let mut converted = anthropic::to_chat(req, count_only, inline_system, mistral_common)
        .map_err(ApiError::BadRequest)?;
    let tokenizers = ctx.preprocessor.tokenizers();
    let model = ctx.config.model.id.as_str();
    let uses_deepseek_recipe = tokenizers.uses_deepseek_v4_recipe(model)
        || (!tokenizers.has_chat_formatter(model)
            && Worker::all_report_deepseek_v4_recipe(&workers));
    apply_deepseek_messages_effort(&mut converted.chat, uses_deepseek_recipe);
    Ok((converted, mistral_common))
}

fn apply_deepseek_messages_effort(chat: &mut serde_json::Value, uses_deepseek_recipe: bool) {
    if uses_deepseek_recipe && chat["reasoning_effort"].as_str() == Some("xhigh") {
        chat["reasoning_effort"] = "max".into();
    }
}

/// `echo` is `Some((echo, streaming))`, `None` on the error paths.
async fn adapt(resp: Response<Body>, echo: Option<(EchoContext, bool)>) -> Response<Body> {
    let (mut parts, body) = resp.into_parts();
    if let Some((echo, true)) = &echo {
        if parts.status.is_success() && is_sse(&parts) {
            parts.headers.remove(header::CONTENT_LENGTH);
            // Every chunk is converted as it passes; the span lasts as long as the stream.
            let span = spans::convert_span(CHAT_COMPLETIONS, FROM);
            let stream = transduce_body(body, MessagesStream::new(echo.clone()));
            return Response::from_parts(parts, spans::trace_body(stream, span));
        }
    }

    let status = parts.status.as_u16();
    let bytes = match axum::body::to_bytes(body, MAX_REPLY_BYTES).await {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(error = %e, "messages: failed to read upstream reply");
            parts.status = StatusCode::BAD_GATEWAY;
            return rebuild(
                parts,
                anthropic::error_body(502, "failed to read the upstream reply"),
            );
        }
    };
    if !parts.status.is_success() {
        return rebuild(parts, anthropic::wrap_error_body(&bytes, status));
    }
    let Some((echo, _)) = echo else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    // A non-streaming reply can be as large as a request body.
    off_worker::run_for_body(bytes.len(), || {
        let span = spans::convert_span(CHAT_COMPLETIONS, FROM);
        let _entered = span.enter();
        match serde_json::from_slice::<serde_json::Value>(&bytes) {
            Ok(chat) => {
                let body = serde_json::to_vec(&chat_to_message(&chat, &echo)).expect("serialize");
                rebuild(parts, body)
            }
            Err(e) => {
                tracing::warn!(error = %e, "messages: upstream reply is not JSON");
                spans::set_response_status(&span, 502);
                parts.status = StatusCode::BAD_GATEWAY;
                rebuild(
                    parts,
                    anthropic::error_body(502, "upstream reply is not a valid chat completion"),
                )
            }
        }
    })
}

/// The body limit rejects oversized requests before the handler runs; give
/// that plain-text 413 the Anthropic envelope too.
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
        anthropic::error_body(413, "request body is too large"),
    )
}

#[cfg(test)]
mod tests {
    use super::apply_deepseek_messages_effort;
    use serde_json::json;

    #[test]
    fn applies_xhigh_alias_only_for_deepseek_messages() {
        let mut request = json!({"reasoning_effort": "xhigh"});
        apply_deepseek_messages_effort(&mut request, false);
        assert_eq!(request["reasoning_effort"], "xhigh");
        apply_deepseek_messages_effort(&mut request, true);
        assert_eq!(request["reasoning_effort"], "max");

        let mut low = json!({"reasoning_effort": "low"});
        apply_deepseek_messages_effort(&mut low, true);
        assert_eq!(low["reasoning_effort"], "low");
    }
}
