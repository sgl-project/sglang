// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use sgl_router::policies_reorg::factory::build_resolver;
use sgl_router::state::kv_events::KvEventIndex;

#[tokio::test]
async fn media_posts_preserve_bytes_and_only_the_owner_serves_followups() {
    let mut ctx = context(&[], vec![]);
    let mutable = Arc::get_mut(&mut ctx).unwrap();
    mutable.config.model.policy = PolicyKind::MediaAffinity;
    let (resolver, _) = build_resolver(&mutable.config.model, &KvEventIndex::new(), None).unwrap();
    mutable.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
    for id in ["a", "b"] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        ctx.registry
            .add(WorkerSpec {
                id: WorkerId(id.into()),
                mode: Stage::Plain,
                model_ids: vec![ModelId("tiny".into())],
                url: format!("http://{}", listener.local_addr().unwrap()),
                ..Default::default()
            })
            .unwrap();
        let worker = Router::new()
            .route(
                "/v1/videos",
                post(move |body: String| async move { Json(json!({"id":id,"body":body})) }),
            )
            .route(
                "/v1/videos/{id}/content",
                get(
                    move |uri: axum::http::Uri, headers: axum::http::HeaderMap| async move {
                        assert_eq!(headers["range"], "bytes=0-16");
                        assert_eq!(headers["if-range"], r#""v1""#);
                        (
                            StatusCode::PARTIAL_CONTENT,
                            [
                                ("content-range", "bytes 0-16/42"),
                                ("accept-ranges", "bytes"),
                                ("etag", r#""v1""#),
                            ],
                            format!("{id}:{}", uri.query().unwrap()),
                        )
                    },
                ),
            )
            .route(
                "/v1/audio/speech",
                post(|| async { ([("content-type", "audio/wav")], vec![0u8, 255]) }),
            );
        tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });
    }
    let router = build_router_with_body_limit(ctx.clone(), 256);
    let submit = |path: &str, body: &'static str| {
        Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap()
    };
    let body = r#"{ "size":"832x480","num_frames":17,"condition_hash":"ref","seed":1 }"#;
    let post_video = async || {
        let response = router
            .clone()
            .oneshot(submit("/v1/videos", body))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()
    };

    for _ in 0..2 {
        assert_eq!(post_video().await, json!({"id":"a","body":body}));
    }
    let owner = ctx.registry.get(&WorkerId("a".into())).unwrap();
    assert_eq!(owner.router_inflight_load(), 0);
    let _busy = [owner.load_guard(), owner.load_guard()];
    assert_eq!(post_video().await, json!({"id":"b","body":body}));

    let get = Request::get("/v1/videos/a/content?variant=preview")
        .header("range", "bytes=0-16")
        .header("if-range", r#""v1""#)
        .body(Body::empty())
        .unwrap();
    let response = router.clone().oneshot(get).await.unwrap();
    assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(response.headers()["content-range"], "bytes 0-16/42");
    assert_eq!(response.headers()["accept-ranges"], "bytes");
    assert_eq!(response.headers()["etag"], r#""v1""#);
    assert_eq!(
        response.into_body().collect().await.unwrap().to_bytes(),
        "a:variant=preview"
    );
    let response = router
        .clone()
        .oneshot(submit("/v1/audio/speech", r#"{"input":"hello"}"#))
        .await
        .unwrap();
    assert_eq!(response.headers()["content-type"], "audio/wav");
    assert_eq!(
        response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .as_ref(),
        &[0, 255]
    );
    let oversized = Request::post("/v1/images/generations")
        .body(Body::from("x".repeat(257)))
        .unwrap();
    assert_eq!(
        router.oneshot(oversized).await.unwrap().status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}
