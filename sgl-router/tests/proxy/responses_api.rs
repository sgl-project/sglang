// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/responses` end to end.

use axum::body::Body;
use axum::http::{Request, Response, StatusCode};
use bytes::Bytes;
use serde_json::{json, Value};
use sgl_router::config::{Cli, Config};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

use crate::common::mock_worker::MockWorker;
use crate::common::streaming::collect_body;

const MODEL: &str = "tiny";

fn config() -> Config {
    <Cli as clap::Parser>::parse_from([
        "sgl-router",
        "--model-id",
        MODEL,
        "--tokenizer-path",
        "tests/fixtures/tiny_tokenizer.json",
        "--worker-urls",
        "http://placeholder:0",
    ])
    .into_config()
    .expect("flags must parse")
}

fn build_ctx(url: String) -> Arc<AppContext> {
    let cfg = config();
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    let _ = registry.add(WorkerSpec {
        id: WorkerId(url.clone()),
        url,
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId(MODEL.into())],
        ..Default::default()
    });
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies))
}

async fn send(ctx: Arc<AppContext>, path: &str, body: Value) -> Response<Bytes> {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    let (parts, body) = build_router(ctx).oneshot(req).await.unwrap().into_parts();
    Response::from_parts(parts, collect_body(body).await)
}

async fn post(ctx: Arc<AppContext>, path: &str, body: Value) -> (StatusCode, String, Vec<u8>) {
    let res = send(ctx, path, body).await;
    let status = res.status();
    let ct = res
        .headers()
        .get("content-type")
        .map(|v| v.to_str().unwrap().to_owned())
        .unwrap_or_default();
    (status, ct, res.into_body().to_vec())
}

fn captured(mock: &MockWorker) -> Value {
    let b = mock.captured.lock().unwrap().last_body.clone().unwrap();
    serde_json::from_slice(&b).unwrap()
}

#[tokio::test]
async fn buffered_response_object() {
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx(mock.url.clone());
    let (status, ct, body) = post(
        ctx,
        "/v1/responses",
        json!({"model": MODEL, "input": "reply OK", "instructions": "be brief",
               "max_output_tokens": 512}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(ct.starts_with("application/json"));
    let r: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(r["object"], "response");
    assert!(r["id"].as_str().unwrap().starts_with("resp_"));
    assert_eq!(r["model"], MODEL);
    assert_eq!(r["status"], "completed");
    assert_eq!(r["instructions"], "be brief");
    assert_eq!(r["max_output_tokens"], 512);
    assert_eq!(r["output"][0]["type"], "message");
    assert_eq!(r["output"][0]["content"][0]["text"], "ok");
    assert!(r["usage"].is_object());

    let sent = captured(&mock);
    assert_eq!(
        sent["messages"],
        json!([{"role": "system", "content": "be brief"},
               {"role": "user", "content": "reply OK"}])
    );
    assert_eq!(sent["max_completion_tokens"], 512);
    assert!(sent.get("input").is_none());
    assert!(sent.get("instructions").is_none());
}

#[tokio::test]
async fn streaming_event_sequence() {
    let mock = MockWorker::start(vec![
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"hm\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"O\"},\"finish_reason\":null}]}\n\ndata: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"con",
        "tent\":\"K\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}\n\n",
        "data: [DONE]\n\n",
    ])
    .await;
    let ctx = build_ctx(mock.url.clone());
    let (status, ct, body) = post(
        ctx,
        "/v1/responses",
        json!({"model": MODEL, "input": "reply OK", "stream": true}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("text/event-stream"), "{ct}");

    let text = String::from_utf8(body).unwrap();
    let events: Vec<(String, Value)> = text
        .split("\n\n")
        .filter(|b| !b.is_empty())
        .map(|b| {
            let mut l = b.lines();
            let ev = l
                .next()
                .unwrap()
                .strip_prefix("event: ")
                .unwrap()
                .to_owned();
            let data =
                serde_json::from_str(l.next().unwrap().strip_prefix("data: ").unwrap()).unwrap();
            (ev, data)
        })
        .collect();
    for (i, (ev, data)) in events.iter().enumerate() {
        assert_eq!(data["type"], ev.as_str());
        assert_eq!(data["sequence_number"], i as u64);
    }
    assert_eq!(events[0].0, "response.created");
    assert_eq!(events[1].0, "response.in_progress");
    let deltas: String = events
        .iter()
        .filter(|(e, _)| e == "response.output_text.delta")
        .map(|(_, d)| d["delta"].as_str().unwrap())
        .collect();
    assert_eq!(deltas, "OK");
    let (last, done) = events.last().unwrap();
    assert_eq!(last, "response.completed");
    assert_eq!(done["response"]["output"][0]["type"], "reasoning");
    assert_eq!(done["response"]["output"][1]["content"][0]["text"], "OK");
    assert_eq!(done["response"]["usage"]["total_tokens"], 8);
    assert!(!text.contains("[DONE]"));

    assert_eq!(captured(&mock)["stream_options"]["include_usage"], true);
}

#[tokio::test]
async fn engine_error_is_rewrapped() {
    let mock = MockWorker::start_returning_error(
        StatusCode::BAD_REQUEST,
        json!({"object": "error", "message": "invalid json_schema", "type": "BadRequestError",
               "param": null, "code": 400}),
    )
    .await;
    let ctx = build_ctx(mock.url.clone());
    let (status, _, body) = post(
        ctx,
        "/v1/responses",
        json!({"model": MODEL, "input": "x",
               "text": {"format": {"type": "json_schema", "name": "s", "schema": "nope"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["message"], "invalid json_schema");
}

fn chunked_error(status: StatusCode, size: usize, retry: &'static str, hold: bool) -> axum::Router {
    use axum::http::header;
    use futures::{stream, StreamExt};

    let handler = axum::routing::post(move || async move {
        let mut data = if size < 65536 {
            b"marker".to_vec()
        } else {
            br#"{"error":{"message":"marker","code":"bad_value","param":"messages[0].content"}}"#
                .to_vec()
        };
        data.resize(size, b' ');
        let chunks = stream::iter([Ok::<_, std::io::Error>(Bytes::from(data))]);
        let body = if hold {
            Body::from_stream(chunks.chain(stream::pending()))
        } else {
            Body::from_stream(chunks)
        };
        let headers = [
            (header::RETRY_AFTER, retry),
            (header::CONTENT_TYPE, "text/plain"),
        ];
        (status, headers, body)
    });
    axum::Router::new().route("/v1/chat/completions", handler)
}

#[tokio::test]
async fn bounded_worker_errors_keep_status_and_retry_after() {
    let chat =
        json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8});
    for (status, size, retry) in [
        (429, 32, "5"),
        (400, 65536, "invalid"),
        (400, 65537, "3"),
        (413, 65537, "3"),
        (429, 65537, "Wed, 21 Oct 2015 07:28:00 GMT"),
        (503, 65537, "3"),
    ] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ctx = build_ctx(format!("http://{}", listener.local_addr().unwrap()));
        let status = StatusCode::from_u16(status).unwrap();
        // Leave oversized bodies open so the test fails if the proxy waits for EOF.
        let worker = chunked_error(status, size, retry, size > 65536);
        let task = tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });
        for (path, mut req) in [
            ("/v1/responses", json!({"model": MODEL, "input": "hi"})),
            ("/v1/messages", chat.clone()),
            ("/v1/chat/completions", chat.clone()),
        ] {
            let buffered = send(ctx.clone(), path, req.clone());
            req["stream"] = json!(true);
            let streaming = send(ctx.clone(), path, req);
            let pair = tokio::time::timeout(Duration::from_secs(3), async {
                tokio::join!(buffered, streaming)
            })
            .await
            .expect("router waited for the oversized error to finish");
            for response in [pair.0, pair.1] {
                assert_eq!(response.status(), status);
                let header = response.headers().get("retry-after");
                assert_eq!(
                    header.map(|v| v.to_str().unwrap()),
                    (retry != "invalid").then_some(retry)
                );
                assert_eq!(response.headers()["content-type"], "application/json");
                let bytes = response.into_body();
                let v: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(v["type"] == "error", path == "/v1/messages");
                assert!(v["error"]["message"].is_string());
                if size > 65536 {
                    assert!(bytes.len() < 512);
                    assert!(!v.to_string().contains("marker"));
                } else {
                    assert_eq!(v["error"]["message"], "marker");
                    if size == 65536 && path != "/v1/messages" {
                        assert_eq!(v["error"]["code"], "bad_value");
                        assert_eq!(v["error"]["param"], "messages[0].content");
                    }
                }
            }
        }
        task.abort();
    }
}

#[tokio::test]
async fn oversized_worker_reply_limit_only_changes_errors() {
    for (status, expected) in [
        (StatusCode::BAD_REQUEST, StatusCode::BAD_REQUEST),
        (StatusCode::OK, StatusCode::BAD_GATEWAY),
    ] {
        let body = json!({"message": "x".repeat(32 << 20)});
        let worker = MockWorker::start_returning_error(status, body).await;
        let (status, _, bytes) = post(
            build_ctx(worker.url.clone()),
            "/v1/responses",
            json!({"model": MODEL, "input":"hi"}),
        )
        .await;
        assert_eq!(status, expected);
        assert!(bytes.len() < 512);
    }
}

#[tokio::test]
async fn a_stalled_worker_error_obeys_the_stream_idle_timeout() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut ctx = build_ctx(format!("http://{}", listener.local_addr().unwrap()));
    let proxy = Proxy::new(Duration::from_secs(5))
        .unwrap()
        .with_stream_idle_timeout(Duration::from_millis(100));
    Arc::get_mut(&mut ctx).unwrap().proxy = Arc::new(proxy);
    let worker = chunked_error(StatusCode::SERVICE_UNAVAILABLE, 32, "7", true);
    let task = tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });
    let req = json!({"model": MODEL, "input": "hi", "stream": true});
    let res = tokio::time::timeout(Duration::from_secs(2), send(ctx, "/v1/responses", req))
        .await
        .expect("stalled error body never timed out");
    assert_eq!(res.status(), StatusCode::BAD_GATEWAY);
    assert!(!res.headers().contains_key("retry-after"));
    task.abort();
}

#[tokio::test]
async fn incomplete_worker_error_is_still_a_transport_failure() {
    for stream in [false, true] {
        let worker = MockWorker::start_returning_partial_body(StatusCode::BAD_REQUEST, b"{").await;
        let res = send(
            build_ctx(worker.url.clone()),
            "/v1/responses",
            json!({"model": MODEL, "input": "hi", "stream": stream}),
        )
        .await;
        assert_eq!(res.status(), StatusCode::BAD_GATEWAY);
        assert!(!res.headers().contains_key("retry-after"));
        let error: Value = serde_json::from_slice(res.body()).unwrap();
        assert_eq!(error["error"]["type"], "server_error");
        if !stream {
            assert_eq!(
                res.headers()["x-router-error-code"],
                "upstream_body_incomplete"
            );
            assert_eq!(res.headers()["x-router-upstream-status"], "400");
            assert_eq!(
                error["error"]["message"],
                "upstream response was incomplete"
            );
        }
    }
}

#[tokio::test]
async fn router_side_rejections_are_structured() {
    use base64::Engine;
    use std::io::Write;

    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    z.write_all(&vec![b'a'; 8 * 1024 * 1024]).unwrap();
    let bomb = format!(
        "sglang-reasoning-v1.{}",
        base64::engine::general_purpose::URL_SAFE.encode(z.finish().unwrap())
    );

    let mock = MockWorker::start(vec![]).await;
    for (req, want) in [
        (
            json!({"model": MODEL, "input": "x", "previous_response_id": "resp_1"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"model": MODEL, "input": []}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"model": MODEL, "input": "x", "include": ["message.output_text.logprobs"]}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({
                "model": MODEL,
                "input": [
                    {"role": "user", "content": "q"},
                    {"type": "reasoning", "summary": [], "content": [], "encrypted_content": bomb},
                ]
            }),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let (status, _, body) =
            post(build_ctx(mock.url.clone()), "/v1/responses", req.clone()).await;
        assert_eq!(status, want, "{req}");
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(!v["error"]["message"].as_str().unwrap().is_empty(), "{req}");
    }
    assert!(
        mock.captured.lock().unwrap().last_body.is_none(),
        "rejected requests must not reach the engine"
    );
}

#[tokio::test]
async fn truncated_upstream_reply_is_502() {
    let mock = MockWorker::start_returning_partial_body(
        StatusCode::OK,
        br#"{"choices": [{"message": {"content": "cut"#,
    )
    .await;
    let (status, _, body) = post(
        build_ctx(mock.url.clone()),
        "/v1/responses",
        json!({"model": MODEL, "input": "x"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], "server_error");
}
