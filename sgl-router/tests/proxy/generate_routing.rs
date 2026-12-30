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
    send_to(app, method, "/generate", body).await
}

async fn send_to(app: &Router, method: &str, path: &str, body: &Value) -> Response {
    let request = Request::builder()
        .method(method)
        .uri(path)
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

    let merged = json!([[null, 1, null], [-0.5, 2, null], [-0.25, 3, null]]);
    let decode_only = json!([[-0.25, 3, null]]);
    for (flag, enabled, start, expected) in [
        ("return_logprob", true, Value::Null, &merged),
        ("return_sampling_logprobs", true, json!(0), &merged),
        ("return_sampling_mask", true, json!(0), &merged),
        ("return_logprob", false, json!(0), &decode_only),
        ("return_sampling_mask", true, json!(-1), &decode_only),
        ("return_sampling_mask", true, Value::Null, &decode_only),
    ] {
        let body = json!({"input_ids": [1, 2, 3], flag: enabled, "logprob_start_len": start});
        let res = send(&app, "POST", &body).await;
        assert_eq!(res.status(), StatusCode::OK);
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        assert_eq!(
            &response["meta_info"]["input_token_logprobs"], expected,
            "{flag}={enabled} logprob_start_len={start}"
        );
    }
}

/// A batch gets each prompt's input logprobs merged into its own response; a
/// prompt that asked for none has no array to merge.
#[tokio::test]
async fn pd_generate_merges_prefill_input_logprobs_per_prompt() {
    let answer = |prompts: Value| {
        let responses = prompts.as_array().unwrap().iter();
        let responses = responses.map(|meta| json!({"text": "ok", "meta_info": meta}));
        Value::Array(responses.collect())
    };
    let prefill = MockWorker::start_returning_error(
        StatusCode::OK,
        answer(json!([{"input_token_logprobs": [[null, 1, null]]}, {}])),
    )
    .await;
    let decode = MockWorker::start_returning_error(
        StatusCode::OK,
        answer(json!([{"input_token_logprobs": []}, {}])),
    )
    .await;
    let workers = [
        (&prefill, WorkerMode::Prefill),
        (&decode, WorkerMode::Decode),
    ];
    let app = radix_router(&workers, HashTree::new());

    for (flags, start, merged) in [
        (json!([true, false]), json!(0), json!([[null, 1, null]])),
        (json!(true), json!([0, -1]), json!([[null, 1, null]])),
        (json!([false, false]), json!(0), json!([])),
    ] {
        let body = json!({"input_ids": [[1], [2]], "return_sampling_logprobs": flags,
                          "logprob_start_len": start});
        let res = send(&app, "POST", &body).await;
        assert_eq!(res.status(), StatusCode::OK);
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        assert_eq!(
            response,
            answer(json!([{"input_token_logprobs": merged}, {}])),
            "{body}"
        );
    }
}

fn routes(ids: &[i32]) -> String {
    BASE64_STANDARD.encode(
        ids.iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

#[tokio::test]
async fn pd_generate_merges_only_the_decode_suffix_per_prompt() {
    // Skip the first input token. Rows contain two expert IDs each.
    let p = json!([
        {"meta_info": {"routed_experts": routes(&[4, 0])}},
        {"meta_info": {"routed_experts": routes(&[5, 6, 0, 7])}}
    ]);
    let d = json!([
        {"text": "a", "meta_info": {"prompt_tokens": 2, "completion_tokens": 2,
                                      "routed_experts": routes(&[99, 0, 9, 1])}},
        {"text": "b", "meta_info": {"prompt_tokens": 3, "completion_tokens": 2,
                                      "routed_experts": routes(&[3, 2])}}
    ]);
    let prefill = MockWorker::start_returning_error(StatusCode::OK, p).await;
    let decode = MockWorker::start_returning_error(StatusCode::OK, d.clone()).await;
    let app = radix_router(
        &[
            (&prefill, WorkerMode::Prefill),
            (&decode, WorkerMode::Decode),
        ],
        HashTree::new(),
    );
    for enabled in [true, false] {
        let body = json!({"input_ids": [[10, 11], [20, 21, 22]], "return_routed_experts": enabled,
                          "routed_experts_start_len": 1});
        let res = send(&app, "POST", &body).await;
        assert_eq!(res.status(), StatusCode::OK);
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        let mut expected = d.clone();
        if enabled {
            expected[0]["meta_info"]["routed_experts"] = routes(&[4, 0, 9, 1]).into();
            expected[1]["meta_info"]["routed_experts"] = routes(&[5, 6, 0, 7, 3, 2]).into();
        }
        assert_eq!(response, expected);
    }
}

#[tokio::test]
async fn pd_generate_returns_prompt_routes_when_decode_has_none() {
    for (completion_tokens, start, prompt_routes, expected) in [
        (0, 0, routes(&[2, 0]), routes(&[2])),
        (1, 0, routes(&[2, 0]), routes(&[2, 0])),
        (1, 2, routes(&[]), routes(&[])),
    ] {
        let p = json!({"meta_info": {"routed_experts": prompt_routes, "input_token_logprobs": [[null, 10, null]]}});
        let d = json!({"text": "a", "meta_info": {"prompt_tokens": 2, "completion_tokens": completion_tokens, "input_token_logprobs": []}});
        let prefill = MockWorker::start_returning_error(StatusCode::OK, p).await;
        let decode = MockWorker::start_returning_error(StatusCode::OK, d).await;
        let app = radix_router(
            &[
                (&prefill, WorkerMode::Prefill),
                (&decode, WorkerMode::Decode),
            ],
            HashTree::new(),
        );
        let body = json!({"input_ids": [10, 11], "return_routed_experts": true, "return_logprob": true,
                          "routed_experts_start_len": start, "sampling_params": {"max_new_tokens": completion_tokens}});
        let res = send(&app, "POST", &body).await;
        assert_eq!(res.status(), StatusCode::OK);
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        assert_eq!(response["meta_info"]["routed_experts"], expected);
        assert_eq!(
            response["meta_info"]["input_token_logprobs"],
            json!([[null, 10, null]])
        );
    }
}

/// Both OpenAI routes go to the engine as sent with `return_routed_experts`,
/// whose response keeps the tensor under `sglext` and omits it when empty.
#[tokio::test]
async fn pd_openai_merges_prefill_routed_experts() {
    let p = json!({"sglext": {"routed_experts": routes(&[4, 0])}, "usage": {"prompt_tokens": 2, "completion_tokens": 1}});
    let prefill = MockWorker::start_returning_error(StatusCode::OK, p).await;
    for (path, input) in [
        ("/v1/completions", json!({"prompt": "hi"})),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ),
    ] {
        for (completion_tokens, decode_routes, expected) in [
            // Decode read back the two prompt slots; only its last row is its own.
            (2, Some(routes(&[99, 0, 9])), routes(&[4, 0, 9])),
            (1, None, routes(&[4, 0])),
        ] {
            let mut d = json!({"choices": [{"text": "a"}],
                               "usage": {"prompt_tokens": 2, "completion_tokens": completion_tokens}});
            if let Some(decode_routes) = decode_routes {
                d["sglext"] = json!({"routed_experts": decode_routes});
            }
            let decode = MockWorker::start_returning_error(StatusCode::OK, d.clone()).await;
            let app = radix_router(
                &[
                    (&prefill, WorkerMode::Prefill),
                    (&decode, WorkerMode::Decode),
                ],
                HashTree::new(),
            );
            for n in [1, 2] {
                let mut body = json!({"model": MODEL, "return_routed_experts": true, "n": n});
                body.as_object_mut()
                    .unwrap()
                    .extend(input.as_object().unwrap().clone());
                let res = send_to(&app, "POST", path, &body).await;
                assert_eq!(res.status(), StatusCode::OK, "{path} n={n}");
                let response: Value =
                    serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
                let mut want = d.clone();
                if n == 1 {
                    want["sglext"] = json!({"routed_experts": expected});
                }
                assert_eq!(
                    response, want,
                    "{path} n={n} completion_tokens={completion_tokens}"
                );
            }
        }
    }
}

/// With `return_meta_info` the engine copies the raw `meta_info` into each chat
/// choice and leaves `sglext` without the tensor; `/v1/completions` ignores the flag.
#[tokio::test]
async fn pd_chat_merges_prefill_routed_experts_into_the_choice_meta_info() {
    let p = json!({"choices": [{"meta_info": {"routed_experts": routes(&[4, 0])}}],
                   "sglext": {"routed_experts": routes(&[4, 0])},
                   "usage": {"prompt_tokens": 2, "completion_tokens": 1}});
    let d = json!({"choices": [{"text": "a", "meta_info": {"prompt_tokens": 2, "completion_tokens": 2,
                                                           "routed_experts": routes(&[99, 0, 9])}}],
                   "sglext": {"routed_experts": routes(&[99, 0, 9])},
                   "usage": {"prompt_tokens": 2, "completion_tokens": 2}});
    let prefill = MockWorker::start_returning_error(StatusCode::OK, p).await;
    let decode = MockWorker::start_returning_error(StatusCode::OK, d.clone()).await;
    let app = radix_router(
        &[
            (&prefill, WorkerMode::Prefill),
            (&decode, WorkerMode::Decode),
        ],
        HashTree::new(),
    );
    let chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    for (path, input, n, choice_routes, sglext_routes) in [
        (
            "/v1/chat/completions",
            chat.clone(),
            1,
            routes(&[4, 0, 9]),
            routes(&[99, 0, 9]),
        ),
        (
            "/v1/chat/completions",
            chat,
            2,
            routes(&[99, 0, 9]),
            routes(&[99, 0, 9]),
        ),
        (
            "/v1/completions",
            json!({"prompt": "hi"}),
            1,
            routes(&[99, 0, 9]),
            routes(&[4, 0, 9]),
        ),
    ] {
        let mut body = json!({"model": MODEL, "return_routed_experts": true, "return_meta_info": true, "n": n});
        body.as_object_mut()
            .unwrap()
            .extend(input.as_object().unwrap().clone());
        let res = send_to(&app, "POST", path, &body).await;
        assert_eq!(res.status(), StatusCode::OK, "{path} n={n}");
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        let mut want = d.clone();
        want["choices"][0]["meta_info"]["routed_experts"] = json!(choice_routes);
        want["sglext"]["routed_experts"] = json!(sglext_routes);
        assert_eq!(response, want, "{path} n={n}");
    }
}

/// The engine may coerce a flag or start value serde cannot read, so the request
/// is forwarded and decode's response returned as is instead of a 400.
#[tokio::test]
async fn pd_openai_forwards_unreadable_routed_experts_values() {
    let p = json!({"sglext": {"routed_experts": routes(&[4, 0])}, "usage": {"prompt_tokens": 2, "completion_tokens": 1}});
    let d = json!({"choices": [{"text": "a"}],
                   "usage": {"prompt_tokens": 2, "completion_tokens": 2},
                   "sglext": {"routed_experts": routes(&[99, 0, 9])}});
    let prefill = MockWorker::start_returning_error(StatusCode::OK, p).await;
    let decode = MockWorker::start_returning_error(StatusCode::OK, d.clone()).await;
    let app = radix_router(
        &[
            (&prefill, WorkerMode::Prefill),
            (&decode, WorkerMode::Decode),
        ],
        HashTree::new(),
    );
    for (path, input) in [
        (
            "/v1/completions",
            json!({"prompt": "hi", "return_routed_experts": 1}),
        ),
        (
            "/v1/completions",
            json!({"prompt": "hi", "return_routed_experts": true, "routed_experts_start_len": "0"}),
        ),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}], "return_routed_experts": "true"}),
        ),
    ] {
        let mut body = json!({"model": MODEL});
        body.as_object_mut()
            .unwrap()
            .extend(input.as_object().unwrap().clone());
        let res = send_to(&app, "POST", path, &body).await;
        assert_eq!(res.status(), StatusCode::OK, "{path} {input}");
        let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
        assert_eq!(response, d, "{path} {input}");
    }
}

/// `routed_experts_start_len: -1` is the engine's last-prompt-row-only sentinel.
#[tokio::test]
async fn pd_generate_keeps_the_last_prompt_row_for_a_minus_one_start() {
    let p = json!({"meta_info": {"routed_experts": routes(&[7])}});
    let d = json!({"text": "a", "meta_info": {"prompt_tokens": 2, "completion_tokens": 2,
                                              "routed_experts": routes(&[9, 8])}});
    let prefill = MockWorker::start_returning_error(StatusCode::OK, p).await;
    let decode = MockWorker::start_returning_error(StatusCode::OK, d.clone()).await;
    let app = radix_router(
        &[
            (&prefill, WorkerMode::Prefill),
            (&decode, WorkerMode::Decode),
        ],
        HashTree::new(),
    );
    let body = json!({"text": "hi", "return_routed_experts": true, "routed_experts_start_len": -1});
    let res = send(&app, "POST", &body).await;
    assert_eq!(res.status(), StatusCode::OK);
    let response: Value = serde_json::from_slice(&collect_body(res.into_body()).await).unwrap();
    let mut want = d;
    want["meta_info"]["routed_experts"] = json!(routes(&[7, 8]));
    assert_eq!(response, want);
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
