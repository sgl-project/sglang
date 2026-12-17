//! Anthropic Messages routes (`/v1/messages`, `/v1/messages/count_tokens`)
//! over the shared `api_server::anthropic` adapter: JSON bodies in, the
//! Anthropic error envelope out, and SSE events named by their type.

use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::post,
};
use futures::StreamExt;
use sglang_api_types::api::v1 as api;

use super::app::AppState;
use crate::api_server::anthropic::{Anthropic, AnthropicFailure, event_name};
use crate::api_server::http::auth::DeclaredRoute;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .declared_route("/v1/messages", post(messages))
        .declared_route("/v1/messages/count_tokens", post(count_tokens))
}

fn adapter(state: &AppState) -> Anthropic<'_> {
    Anthropic {
        core: &state.core,
        chat_formatter: state.chat_formatter.as_ref(),
        server_args: &state.server_args,
    }
}

fn failure(failure: &AnthropicFailure) -> Response {
    (failure.status, Json(failure.envelope())).into_response()
}

/// A body that does not decode is Python's 400 `invalid_request_error`.
fn rejected(rejection: JsonRejection) -> Response {
    failure(&AnthropicFailure::from_status(
        StatusCode::BAD_REQUEST,
        rejection.body_text(),
    ))
}

async fn messages(
    State(state): State<Arc<AppState>>,
    body: Result<Json<api::AnthropicMessagesRequest>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(request)) => request,
        Err(rejection) => return rejected(rejection),
    };
    if !request.stream_or_default() {
        return match adapter(&state).messages(request).await {
            Ok(response) => Json(response).into_response(),
            Err(error) => failure(&error),
        };
    }
    match adapter(&state).messages_stream(request).await {
        Ok(events) => Sse::new(events.map(|event| {
            Ok::<_, Infallible>(
                Event::default()
                    .event(event_name(&event))
                    .data(serde_json::to_string(&event).expect("api event serializes")),
            )
        }))
        .into_response(),
        Err(error) => failure(&error),
    }
}

async fn count_tokens(
    State(state): State<Arc<AppState>>,
    body: Result<Json<api::AnthropicCountTokensRequest>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(request)) => request,
        Err(rejection) => return rejected(rejection),
    };
    match adapter(&state).count_tokens(request).await {
        Ok(response) => Json(response).into_response(),
        Err(error) => failure(&error),
    }
}

#[cfg(test)]
mod tests {
    use axum::{
        body::{Body, to_bytes},
        http::{Request as HttpRequest, header::CONTENT_TYPE},
    };
    use tower::ServiceExt;

    use super::*;
    use crate::api_server::http::openai::test_utils::answering_app_state;

    async fn post(state: Arc<AppState>, uri: &str, body: &str) -> (StatusCode, String) {
        let response = routes()
            .with_state(state)
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri(uri)
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_owned()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1 << 16).await.unwrap();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    /// A unary call answers Python's `AnthropicMessagesResponse` shape with
    /// the usage split, and a malformed body gets the Anthropic envelope.
    #[tokio::test]
    async fn messages_answers_anthropic_shapes_and_errors() {
        let state = answering_app_state();
        let (status, body) = post(
            state.clone(),
            "/v1/messages",
            r#"{"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(json["type"], "message");
        assert_eq!(json["role"], "assistant");
        assert!(json["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(
            json["content"],
            serde_json::json!([{"type": "text", "text": "ok"}])
        );
        assert_eq!(json["stop_reason"], "end_turn");
        assert_eq!(
            json["usage"],
            serde_json::json!({"input_tokens": 5, "output_tokens": 1})
        );
        assert!(json.get("stop_sequence").is_none());

        let (status, body) = post(state.clone(), "/v1/messages", r#"{"model": "m"}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(json["type"], "error");
        assert_eq!(json["error"]["type"], "invalid_request_error");
        assert_eq!(json["error"]["message"], "max_tokens must be positive");

        let (status, body) = post(state, "/v1/messages", r#"{"model": 1}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(json["error"]["type"], "invalid_request_error");
    }

    /// `/v1/messages` decodes on its own, so Gemma 4's markers must survive
    /// for its reasoning parser to split the thinking block from the text.
    #[tokio::test]
    async fn gemma4_messages_keep_reasoning_markers() {
        use crate::api_server::http::openai::test_utils::{GEMMA4_STRIPPED, gemma4_marker_state};

        for (model_type, expected) in [
            (
                "gemma4",
                serde_json::json!([
                    {"type": "thinking", "thinking": "Check the calculation."},
                    {"type": "text", "text": "The answer is 4."},
                ]),
            ),
            (
                "llama",
                serde_json::json!([{"type": "text", "text": GEMMA4_STRIPPED}]),
            ),
        ] {
            let state = gemma4_marker_state(model_type, Some("gemma4"), |_| {});
            let (status, body) = post(
                state,
                "/v1/messages",
                r#"{"model": "model", "max_tokens": 8, "messages": [{"role": "user", "content": "What is 2 + 2?"}]}"#,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let json: serde_json::Value = serde_json::from_str(&body).unwrap();
            let content: Vec<serde_json::Value> = json["content"]
                .as_array()
                .unwrap()
                .iter()
                .map(|block| {
                    let mut block = block.clone();
                    block.as_object_mut().unwrap().remove("signature");
                    block
                })
                .collect();
            assert_eq!(
                serde_json::Value::from(content),
                expected,
                "{model_type}: {body}"
            );
        }
    }

    /// After a `tool_result`, a Gemma 4 template can leave the thought channel
    /// open in the prompt; the streamed thinking block must still split off,
    /// and a forced tool call must wait for the channel to close.
    #[tokio::test]
    async fn gemma4_stream_separates_thinking_after_tool_result() {
        use crate::api_server::http::openai::test_utils::gemma4_tool_reply_state;

        let call = r#"[{"name": "lookup", "parameters": {}}]"#;
        // (tool_choice, generated, text, tool_use, stop_reason)
        for (tool_choice, generated, text, tool_use, stop_reason) in [
            (
                None,
                "Check the result.<channel|>Done.",
                "Done.",
                None,
                "end_turn",
            ),
            (
                Some(serde_json::json!({"type": "any"})),
                &*format!("Check the result.<channel|>{call}"),
                "",
                Some("lookup"),
                "tool_use",
            ),
        ] {
            let (state, submitted) = gemma4_tool_reply_state(generated);
            let mut body = serde_json::json!({
                "model": "model", "max_tokens": 8, "stream": true,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "messages": [
                    {"role": "user", "content": "Check my booking."},
                    {"role": "assistant", "content": [
                        {"type": "tool_use", "id": "call_1", "name": "lookup", "input": {}}
                    ]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "call_1", "content": "Confirmed."}
                    ]},
                ],
            });
            if let Some(tool_choice) = &tool_choice {
                body["tools"] = serde_json::json!([{
                    "name": "lookup",
                    "input_schema": {"type": "object", "properties": {}},
                }]);
                body["tool_choice"] = tool_choice.clone();
            }
            let (status, body) = post(state, "/v1/messages", &body.to_string()).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let events: Vec<serde_json::Value> = body
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .collect();
            let delta_text = |kind: &str, key: &str| -> String {
                events
                    .iter()
                    .filter(|event| event["delta"]["type"] == kind)
                    .filter_map(|event| event["delta"][key].as_str())
                    .collect()
            };
            let case = format!("tool_choice={tool_choice:?}: {body}");
            assert_eq!(
                delta_text("thinking_delta", "thinking"),
                "Check the result.",
                "{case}"
            );
            assert_eq!(delta_text("text_delta", "text"), text, "{case}");
            let tool_name = events.iter().find_map(|event| {
                (event["content_block"]["type"] == "tool_use")
                    .then(|| event["content_block"]["name"].as_str())
                    .flatten()
            });
            assert_eq!(tool_name, tool_use, "{case}");
            let stop = events
                .iter()
                .find_map(|event| event["delta"]["stop_reason"].as_str());
            assert_eq!(stop, Some(stop_reason), "{case}");
            // Python's thinking mode: the grammar waits for the channel to close.
            assert_eq!(*submitted.lock().unwrap(), [true], "{case}");
        }
    }

    /// The streamed form is SSE with the event name on each frame, in the
    /// Anthropic order.
    #[tokio::test]
    async fn messages_streams_named_sse_events() {
        let state = answering_app_state();
        let (status, body) = post(
            state,
            "/v1/messages",
            r#"{"model": "m", "max_tokens": 8, "stream": true, "messages": [{"role": "user", "content": "hi"}]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let names: Vec<&str> = body
            .lines()
            .filter_map(|line| line.strip_prefix("event: "))
            .collect();
        assert_eq!(
            names,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ],
            "{body}"
        );
        let data: Vec<serde_json::Value> = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            data[2]["delta"],
            serde_json::json!({"type": "text_delta", "text": "ok"})
        );
        assert_eq!(data[4]["delta"]["stop_reason"], "end_turn");
        assert_eq!(data[4]["usage"]["output_tokens"], 1);
    }

    #[tokio::test]
    async fn messages_resolves_qwen4_and_minimax_m3_reasoning_state_end_to_end() {
        use crate::api_server::http::openai::test_utils::{
            MINIMAX_M3_THINK_TEMPLATE, QWEN4_THINK_TEMPLATE, answering_app_state_with_request,
            checkpoint_formatter_with_reasoning, chunk,
        };
        use crate::message::config::ServerArgs;
        use crate::message::request::RequestKind;

        struct MessagesReasoningModel {
            parser: &'static str,
            formatter: sglang_processor::ChatFormatter,
            open_reply: &'static str,
            expected_skip_special: bool,
        }

        let cases = [
            MessagesReasoningModel {
                parser: "qwen4",
                formatter: checkpoint_formatter_with_reasoning(
                    &serde_json::json!({"model_type": "qwen3"}),
                    QWEN4_THINK_TEMPLATE,
                    Some("qwen4"),
                ),
                open_reply: "Check.</think>Done.",
                expected_skip_special: false,
            },
            MessagesReasoningModel {
                parser: "minimax-m3",
                formatter: checkpoint_formatter_with_reasoning(
                    &serde_json::json!({"model_type": "minimax_m2"}),
                    MINIMAX_M3_THINK_TEMPLATE,
                    Some("minimax-m3"),
                ),
                open_reply: "Check.</mm:think>Done.",
                expected_skip_special: true,
            },
            MessagesReasoningModel {
                parser: "kimi_k3",
                formatter: sglang_processor::ChatFormatter::KimiK3,
                open_reply: "Check.<|close|>think<|sep|>Done.",
                expected_skip_special: false,
            },
        ];

        for model in cases {
            let parser = model.parser;
            let open_reply = model.open_reply;
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let log = seen.clone();
            let args = Arc::new(ServerArgs {
                served_model_name: "model".into(),
                reasoning_parser: Some(parser.into()),
                ..Default::default()
            });
            let state =
                answering_app_state_with_request(args, model.formatter, None, move |request| {
                    let RequestKind::Generate(generate) = &request.kind else {
                        panic!("expected generation");
                    };
                    log.lock().unwrap().push((
                        generate.require_reasoning,
                        generate.sampling_params.skip_special_tokens,
                    ));
                    let text = if generate.require_reasoning {
                        open_reply
                    } else {
                        "Done."
                    };
                    chunk(request.rid.as_str(), text, true)
                });

            for stream in [false, true] {
                for (thinking, expected_require, expected_blocks) in [
                    (
                        None,
                        true,
                        serde_json::json!([
                            {"type": "thinking", "thinking": "Check."},
                            {"type": "text", "text": "Done."},
                        ]),
                    ),
                    (
                        Some(serde_json::json!({"type": "disabled"})),
                        false,
                        serde_json::json!([{"type": "text", "text": "Done."}]),
                    ),
                ] {
                    let mut payload = serde_json::json!({
                        "model": "model",
                        "max_tokens": 8,
                        "stream": stream,
                        "messages": [{"role": "user", "content": "hi"}],
                    });
                    if let Some(thinking) = thinking {
                        payload["thinking"] = thinking;
                    }
                    let (status, body) =
                        post(state.clone(), "/v1/messages", &payload.to_string()).await;
                    assert_eq!(status, StatusCode::OK, "{parser} stream={stream}: {body}");
                    if !stream {
                        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
                        let content: Vec<serde_json::Value> = json["content"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|block| {
                                let mut block = block.clone();
                                block.as_object_mut().unwrap().remove("signature");
                                block
                            })
                            .collect();
                        assert_eq!(
                            serde_json::Value::from(content),
                            expected_blocks,
                            "{parser}: {body}"
                        );
                    } else {
                        let mut thinking_text = String::new();
                        let mut output_text = String::new();
                        for line in body.lines() {
                            let Some(data) = line.strip_prefix("data: ") else {
                                continue;
                            };
                            let frame: serde_json::Value = serde_json::from_str(data).unwrap();
                            if frame["type"] == "content_block_delta" {
                                match frame["delta"]["type"].as_str() {
                                    Some("thinking_delta") => {
                                        thinking_text.push_str(
                                            frame["delta"]["thinking"].as_str().unwrap_or(""),
                                        );
                                    }
                                    Some("text_delta") => {
                                        output_text.push_str(
                                            frame["delta"]["text"].as_str().unwrap_or(""),
                                        );
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if expected_require {
                            assert_eq!(thinking_text, "Check.", "{parser} stream: {body}");
                        } else {
                            assert!(thinking_text.is_empty(), "{parser} stream: {body}");
                        }
                        assert_eq!(output_text, "Done.", "{parser} stream: {body}");
                    }
                    let last = seen.lock().unwrap().pop().unwrap();
                    assert_eq!(
                        last,
                        (expected_require, model.expected_skip_special),
                        "{parser} stream={stream}"
                    );
                }
            }
        }

        // Server-level `default_chat_template_kwargs` forwards into `/v1/messages` reasoning resolution
        // for request-driven `think_config` parsers (`kimi_k3`, where `prompt_starts_in_reasoning` is false).
        let mut default_args = ServerArgs {
            served_model_name: "model".into(),
            reasoning_parser: Some("kimi_k3".into()),
            ..Default::default()
        };
        default_args
            .default_chat_template_kwargs
            .insert("thinking".into(), serde_json::json!(false));
        let seen_state = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen_state.clone();
        let state = answering_app_state_with_request(
            Arc::new(default_args),
            sglang_processor::ChatFormatter::KimiK3,
            None,
            move |request| {
                let RequestKind::Generate(generate) = &request.kind else {
                    panic!("expected generation");
                };
                log.lock().unwrap().push((
                    generate.require_reasoning,
                    generate.sampling_params.skip_special_tokens,
                ));
                chunk(request.rid.as_str(), "Done.", true)
            },
        );
        let (status, body) = post(
            state,
            "/v1/messages",
            &serde_json::json!({
                "model": "model",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            })
            .to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            json["content"],
            serde_json::json!([{"type": "text", "text": "Done."}])
        );
        assert_eq!(*seen_state.lock().unwrap(), vec![(false, false)]);
    }
}
