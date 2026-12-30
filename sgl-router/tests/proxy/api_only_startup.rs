// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use axum::{
    routing::{get, post},
    Json, Router,
};
use reqwest::{Client, StatusCode};
use serde_json::{json, Value};
use std::{
    process::{Child, Command, Stdio},
    time::Duration,
};

const KEY: &str = "api-only-startup-test";
const DEADLINE: Duration = Duration::from_secs(15);

struct RouterProcess(Child);

impl Drop for RouterProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn start_router(client: &Client, management_key: Option<&str>) -> (RouterProcess, String) {
    // Match the existing binary launch tests: reserve an OS-assigned port.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut command = Command::new(env!("CARGO_BIN_EXE_sgl-router"));
    command.args([
        "--model-id",
        "tiny",
        "--no-tokenizer",
        "--policy",
        "power_of_two",
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
    ]);
    if let Some(key) = management_key {
        command.args(["--worker-management-api-key", key]);
    }
    let mut process = RouterProcess(
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let base = format!("http://127.0.0.1:{port}");
    tokio::time::timeout(DEADLINE, async {
        loop {
            assert!(
                process.0.try_wait().unwrap().is_none(),
                "router exited before serving"
            );
            if client
                .get(format!("{base}/healthz"))
                .send()
                .await
                .is_ok_and(|response| response.status() == StatusCode::OK)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("router did not become live");
    (process, base)
}

async fn workers(client: &Client, base: &str) -> Value {
    client
        .get(format!("{base}/workers"))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap()
}

async fn chat(client: &Client, base: &str) -> reqwest::Response {
    client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}]}))
        .send()
        .await
        .unwrap()
}

async fn assert_empty_and_live(client: &Client, base: &str) {
    assert_eq!(workers(client, base).await, json!([]));
    assert_eq!(
        client
            .get(format!("{base}/healthz"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        client
            .get(format!("{base}/readyz"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    let response = chat(client, base).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.headers()["x-router-error-code"],
        "no_prefill_workers_available"
    );
}

async fn accepted(response: reqwest::Response) -> Value {
    let status = response.status();
    let body: Value = response.json().await.unwrap();
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    body
}

async fn completed(client: &Client, base: &str, accepted: &Value) -> Value {
    tokio::time::timeout(DEADLINE, async {
        loop {
            let worker: Value = client
                .get(format!(
                    "{base}/workers/{}",
                    accepted["worker_id"].as_str().unwrap()
                ))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(worker["operation"]["id"], accepted["operation_id"]);
            assert_ne!(worker["operation"]["state"], "failed", "{worker}");
            if worker["operation"]["state"] == "succeeded" {
                return worker;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("worker operation did not complete")
}

#[tokio::test]
async fn api_only_startup_add_remove_and_recreate() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new()
        .route("/server_info", get(|| async { Json(json!({"served_model_name": "tiny"})) }))
        .route("/model_info", get(|| async { Json(json!({"served_model_name": "tiny"})) }))
        .route("/v1/chat/completions", post(|| async {
            Json(json!({"id": "api-only-worker", "object": "chat.completion", "model": "tiny",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello from worker"}, "finish_reason": "stop"}]}))
        }));
    let (shutdown, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let client = Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap();
    let (mut process, base) = start_router(&client, Some(KEY)).await;
    assert_empty_and_live(&client, &base).await;
    let input = json!({"url": url, "mode": "plain", "model_ids": ["tiny"]});

    for token in [None, Some("wrong-key")] {
        let mut request = client.post(format!("{base}/workers")).json(&input);
        if let Some(token) = token {
            request = request.bearer_auth(token);
        }
        assert_eq!(
            request.send().await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(workers(&client, &base).await, json!([]));
    }

    for generation in 0..2 {
        let created = accepted(
            client
                .post(format!("{base}/workers"))
                .bearer_auth(KEY)
                .json(&input)
                .send()
                .await
                .unwrap(),
        )
        .await;
        let worker = completed(&client, &base, &created).await;
        assert_eq!(worker["runtime"]["registered"], true);
        assert_eq!(worker["source"], "api");
        assert_eq!(workers(&client, &base).await.as_array().unwrap().len(), 1);
        assert_eq!(
            client
                .get(format!("{base}/readyz"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        let response = chat(&client, &base).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "hello from worker"
        );

        if generation == 0 {
            let endpoint = format!("{base}/workers/{}", worker["id"].as_str().unwrap());
            let revision = worker["revision"].as_u64().unwrap().to_string();
            for token in [None, Some("wrong-key")] {
                let mut request = client.delete(&endpoint).header("if-match", &revision);
                if let Some(token) = token {
                    request = request.bearer_auth(token);
                }
                assert_eq!(
                    request.send().await.unwrap().status(),
                    StatusCode::UNAUTHORIZED
                );
                assert_eq!(workers(&client, &base).await.as_array().unwrap().len(), 1);
            }
            let removed = accepted(
                client
                    .delete(endpoint)
                    .bearer_auth(KEY)
                    .header("if-match", revision)
                    .send()
                    .await
                    .unwrap(),
            )
            .await;
            assert_eq!(completed(&client, &base, &removed).await["deleted"], true);
            assert_empty_and_live(&client, &base).await;
        }
    }
    assert!(process.0.try_wait().unwrap().is_none());
    drop(process);

    // Missing management configuration retains the existing fail-closed contract.
    let (_process, base) = start_router(&client, None).await;
    let response = client
        .post(format!("{base}/workers"))
        .bearer_auth(KEY)
        .json(&input)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.headers()["x-router-error-code"],
        "worker_control_unavailable"
    );
    assert_empty_and_live(&client, &base).await;
    drop(shutdown);
    tokio::time::timeout(Duration::from_secs(2), server)
        .await
        .unwrap()
        .unwrap();
}
