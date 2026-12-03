// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Native `/generate`: the engine's schema, with `text` forwarded as router tokens.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::response::Response;
use axum::Router;
use base64::prelude::{Engine as _, BASE64_STANDARD};
use serde_json::{json, Value};
use sgl_router::discovery::WorkerMode;
use sgl_router::state::kv_events::{compute_block_hashes, HashTree, KvWorkerId};
use sgl_router::tokenizer::TokenizerRegistry;
use tower::ServiceExt;

use crate::common::cache_aware_fixture::{config, radix_router, MODEL};
use crate::common::mock_worker::MockWorker;
use crate::common::streaming::{collect_body, parse_sse_data};

async fn send(app: &Router, method: &str, body: &Value) -> Response {
    let request = Request::builder()
        .method(method)
        .uri("/generate")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(body).unwrap()))
        .unwrap();
    app.clone().oneshot(request).await.unwrap()
}

fn prompt_ids(text: &str) -> Vec<u32> {
    let tokenizers = TokenizerRegistry::load_from_config(&config()).unwrap();
    tokenizers.encode_prompt(MODEL, text).unwrap()
}

#[tokio::test]
async fn generate_forwards_text_as_input_ids_and_the_engine_response() {
    let engine = MockWorker::start(vec![]).await;
    let app = radix_router(&[(&engine, WorkerMode::Plain)], HashTree::new());
    let sent = json!({"text": "hi", "sampling_params": {"max_new_tokens": 8}});

    let res = send(&app, "POST", &sent).await;
    assert_eq!(res.status(), StatusCode::OK);
    let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();

    // `text` becomes `input_ids`, and an rid is added for abort-on-disconnect.
    let mut forwarded = engine.captured_json().await;
    let rid = forwarded.as_object_mut().unwrap().remove("rid").unwrap();
    assert!(rid
        .as_str()
        .is_some_and(crate::common::is_engine_shaped_rid));
    let expected = json!({"input_ids": prompt_ids("hi"), "sampling_params": {"max_new_tokens": 8}});
    assert_eq!(forwarded, expected);
    assert_eq!(response["meta_info"]["id"], rid);
}

#[tokio::test]
async fn generate_accepts_put_and_keeps_caller_inputs() {
    let engine = MockWorker::start(vec![]).await;
    let app = radix_router(&[(&engine, WorkerMode::Plain)], HashTree::new());
    let sent = json!({"input_ids": [[1], [2]], "rid": ["r0", "r1"]});

    assert_eq!(send(&app, "PUT", &sent).await.status(), StatusCode::OK);
    assert_eq!(engine.captured_json().await, sent);
}

#[tokio::test]
async fn generate_streams_engine_events_through() {
    let engine = MockWorker::start(vec!["data: {\"text\":\"ok\"}\n\n", "data: [DONE]\n\n"]).await;
    let app = radix_router(&[(&engine, WorkerMode::Plain)], HashTree::new());

    let res = send(&app, "POST", &json!({"text": "hi", "stream": true})).await;
    assert_eq!(
        res.headers()["content-type"],
        "text/event-stream; charset=utf-8"
    );
    let events = parse_sse_data(&collect_body(res.into_body()).await);
    assert_eq!(events, ["{\"text\":\"ok\"}", "[DONE]"]);
}

#[tokio::test]
async fn pd_generate_sends_one_bootstrap_room_to_both_workers() {
    let (prefill, decode) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let workers = [
        (&prefill, WorkerMode::Prefill),
        (&decode, WorkerMode::Decode),
    ];
    let app = radix_router(&workers, HashTree::new());

    let res = send(&app, "POST", &json!({"text": "hi"})).await;
    assert_eq!(res.status(), StatusCode::OK);
    let (p, d) = (prefill.captured_json().await, decode.captured_json().await);
    assert_eq!(p, d);
    assert_eq!(p["bootstrap_port"], 8997);
}

/// Under PD only prefill computes the prompt, so a non-streaming `/generate`
/// asking for logprobs gets prefill's input logprobs before decode's.
#[tokio::test]
async fn pd_generate_merges_prefill_input_logprobs() {
    let answer =
        |logprobs: Value| json!({"text": "ok", "meta_info": {"input_token_logprobs": logprobs}});
    let prefill = MockWorker::start_returning_error(
        StatusCode::OK,
        answer(json!([[null, 1, null], [-0.5, 2, null]])),
    )
    .await;
    let decode =
        MockWorker::start_returning_error(StatusCode::OK, answer(json!([[-0.25, 3, null]]))).await;
    let workers = [
        (&prefill, WorkerMode::Prefill),
        (&decode, WorkerMode::Decode),
    ];
    let app = radix_router(&workers, HashTree::new());

    for (return_logprob, expected) in [
        (
            true,
            json!([[null, 1, null], [-0.5, 2, null], [-0.25, 3, null]]),
        ),
        (false, json!([[-0.25, 3, null]])),
    ] {
        let body = json!({"input_ids": [1, 2, 3], "return_logprob": return_logprob});
        let res = send(&app, "POST", &body).await;
        assert_eq!(res.status(), StatusCode::OK);
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        assert_eq!(
            response["meta_info"]["input_token_logprobs"], expected,
            "return_logprob={return_logprob}"
        );
    }
}

#[tokio::test]
async fn pd_generate_prepends_prompt_routed_experts() {
    // Each row contains two int32 expert IDs. Five prompt rows and three
    // decode rows exercise base64 padding at the boundary between workers.
    let prompt_rows: Vec<u8> = (0_i32..10).flat_map(i32::to_le_bytes).collect();
    let decode_rows: Vec<u8> = (10_i32..16).flat_map(i32::to_le_bytes).collect();
    let answer = |rows: &[u8]| json!({"text": "ok", "meta_info": {"routed_experts": BASE64_STANDARD.encode(rows)}});
    let prefill = MockWorker::start_returning_error(StatusCode::OK, answer(&prompt_rows)).await;
    let decode = MockWorker::start_returning_error(StatusCode::OK, answer(&decode_rows)).await;
    let app = radix_router(
        &[
            (&prefill, WorkerMode::Prefill),
            (&decode, WorkerMode::Decode),
        ],
        HashTree::new(),
    );

    for (return_routed_experts, expected) in [
        (true, [&prompt_rows[..], &decode_rows[..]].concat()),
        (false, decode_rows.clone()),
    ] {
        let body = json!({
            "input_ids": [1, 2, 3, 4, 5],
            "sampling_params": {"max_new_tokens": 4},
            "return_routed_experts": return_routed_experts,
            "routed_experts_start_len": 0,
        });
        let res = send(&app, "POST", &body).await;
        assert_eq!(res.status(), StatusCode::OK);
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        let encoded = response["meta_info"]["routed_experts"].as_str().unwrap();
        assert_eq!(BASE64_STANDARD.decode(encoded).unwrap(), expected);
    }
}

#[tokio::test]
async fn pd_generate_routed_experts_follow_final_output() {
    let prompt_rows: Vec<u8> = (0_i32..10).flat_map(i32::to_le_bytes).collect();
    let prefill = MockWorker::start_returning_error(
        StatusCode::OK,
        json!({"meta_info": {
            "prompt_tokens": 5, "completion_tokens": 1,
            "routed_experts": BASE64_STANDARD.encode(&prompt_rows)
        }}),
    )
    .await;
    for (reason, completion, output_ids, generated) in [
        ("abort", 3, vec![6, 7, 8], vec![10_i32, 11, 12, 13]),
        ("abort", 0, vec![], vec![]),
        ("length", 0, vec![], vec![]),
    ] {
        let decode_rows: Vec<u8> = generated.into_iter().flat_map(i32::to_le_bytes).collect();
        let decode = MockWorker::start_returning_error(
            StatusCode::OK,
            json!({
                "output_ids": output_ids, "meta_info": {
                    "prompt_tokens": 5, "completion_tokens": completion,
                    "finish_reason": {"type": reason},
                    "routed_experts": BASE64_STANDARD.encode(&decode_rows)
                }
            }),
        )
        .await;
        let app = radix_router(
            &[
                (&prefill, WorkerMode::Prefill),
                (&decode, WorkerMode::Decode),
            ],
            HashTree::new(),
        );
        let res = send(
            &app,
            "POST",
            &json!({"input_ids": [1, 2, 3, 4, 5],
                "sampling_params": {"max_new_tokens": completion}, "return_routed_experts": true
            }),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        let rows = BASE64_STANDARD
            .decode(response["meta_info"]["routed_experts"].as_str().unwrap())
            .unwrap();
        let expected = if reason == "abort" && completion == 0 {
            vec![]
        } else if completion == 0 {
            prompt_rows[..32].to_vec()
        } else {
            [&prompt_rows[..], &decode_rows[..]].concat()
        };
        assert_eq!(rows, expected);
        if reason != "abort" || completion > 0 {
            assert_eq!(rows.len() / 8, 5 + completion - 1);
        }
    }
    // Missing decode routed_experts is only valid when 0 decode rows are needed.
    for (completion, expect_present) in [(4, false), (1, true)] {
        let decode = MockWorker::start_returning_error(
            StatusCode::OK,
            json!({
                "output_ids": (0..completion).collect::<Vec<_>>(),
                "meta_info": {
                    "prompt_tokens": 5, "completion_tokens": completion,
                    "finish_reason": {"type": "length"}
                }
            }),
        )
        .await;
        let app = radix_router(
            &[
                (&prefill, WorkerMode::Prefill),
                (&decode, WorkerMode::Decode),
            ],
            HashTree::new(),
        );
        let res = send(
            &app,
            "POST",
            &json!({"input_ids": [1, 2, 3, 4, 5],
                "sampling_params": {"max_new_tokens": completion}, "return_routed_experts": true
            }),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        let field = response["meta_info"].get("routed_experts");
        if expect_present {
            let rows = BASE64_STANDARD
                .decode(field.unwrap().as_str().unwrap())
                .unwrap();
            assert_eq!(rows, prompt_rows);
        } else {
            assert!(field.is_none());
        }
    }
}

#[tokio::test]
async fn pd_generate_decode_rejection_does_not_wait_for_metadata() {
    let prefill = MockWorker::start_hanging(std::time::Duration::from_secs(10)).await;
    let error = json!({"error": "duplicate rid"});
    let decode = MockWorker::start_returning_error(StatusCode::BAD_REQUEST, error.clone()).await;
    let app = radix_router(
        &[
            (&prefill, WorkerMode::Prefill),
            (&decode, WorkerMode::Decode),
        ],
        HashTree::new(),
    );
    let res = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        send(
            &app,
            "POST",
            &json!({
                "input_ids": [1, 2, 3], "rid": "duplicate", "return_routed_experts": true,
                "return_logprob": true
            }),
        ),
    )
    .await
    .expect("decode rejection must precede the five-second prefill timeout");
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
    assert_eq!(response, error);
}

#[tokio::test]
async fn pd_generate_merges_routed_experts_for_each_sample() {
    let sample =
        |rows: &[u8]| json!({"meta_info": {"routed_experts": BASE64_STANDARD.encode(rows)}});
    let prefill = MockWorker::start_returning_error(
        StatusCode::OK,
        json!([sample(&[1, 2]), sample(&[3, 4])]),
    )
    .await;
    let decode =
        MockWorker::start_returning_error(StatusCode::OK, json!([sample(&[5]), sample(&[6])]))
            .await;
    let app = radix_router(
        &[
            (&prefill, WorkerMode::Prefill),
            (&decode, WorkerMode::Decode),
        ],
        HashTree::new(),
    );
    for request in [
        json!({"input_ids": [[1, 2], [3, 4]], "return_routed_experts": true}),
        json!({"input_ids": [1, 2], "sampling_params": {"n": 2}, "return_routed_experts": true}),
    ] {
        let res = send(&app, "POST", &request).await;
        assert_eq!(res.status(), StatusCode::OK);
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        assert_eq!(response, json!([sample(&[1, 2, 5]), sample(&[3, 4, 6])]));
    }
}

#[tokio::test]
async fn generate_routes_text_to_the_worker_caching_its_prefix() {
    let (cached, uncached) = (
        MockWorker::start(vec![]).await,
        MockWorker::start(vec![]).await,
    );
    let tree = HashTree::new();
    let hashes = compute_block_hashes(&prompt_ids("local radix cache hit"), 1);
    tree.insert(&KvWorkerId::new(cached.url.clone(), 0), None, &hashes);
    let workers = [(&uncached, WorkerMode::Plain), (&cached, WorkerMode::Plain)];
    let app = radix_router(&workers, tree);

    // Without tokens the pick is a load tie broken at random, so one request proves nothing.
    let body = json!({"text": "local radix cache hit"});
    for _ in 0..16 {
        assert_eq!(send(&app, "POST", &body).await.status(), StatusCode::OK);
    }
    assert!(uncached.captured.lock().unwrap().last_body.is_none());
}
