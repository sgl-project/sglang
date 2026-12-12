// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::discovery::{ModelId, WorkerId, WorkerMode};
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::workers::control::{
    AcceptedOperation, WorkerControlError, WorkerControlService, WorkerInput, WorkerListFilter,
    WorkerSource, WorkerView,
};
use axum::extract::rejection::{JsonRejection, QueryRejection};
use axum::extract::{Path, Query, State};
use axum::http::header::{AUTHORIZATION, IF_MATCH, LOCATION, WWW_AUTHENTICATE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use std::sync::Arc;

#[derive(Debug, Default, Deserialize)]
pub struct WorkerListQuery {
    model_id: Option<String>,
    mode: Option<WorkerMode>,
    source: Option<WorkerSource>,
}

pub async fn create_worker(
    State(context): State<Arc<AppContext>>,
    headers: HeaderMap,
    input: Result<Json<WorkerInput>, JsonRejection>,
) -> Result<Response, ApiError> {
    if let Some(response) = mutation_auth_rejection(&context, &headers) {
        return Ok(response);
    }
    let accepted = control(&context)?.create(worker_input(input)?)?;
    let location = HeaderValue::from_str(&format!("/workers/{}", accepted.worker_id))
        .map_err(|error| ApiError::Internal(error.into()))?;
    Ok(accepted_response(accepted, Some(location)))
}

pub async fn list_workers(
    State(context): State<Arc<AppContext>>,
    query: Result<Query<WorkerListQuery>, QueryRejection>,
) -> Result<Json<Vec<WorkerView>>, ApiError> {
    let Query(query) =
        query.map_err(|error| ApiError::BadRequest(format!("invalid worker filter: {error}")))?;
    let filter = WorkerListFilter {
        model_id: query.model_id.map(ModelId),
        mode: query.mode,
        source: query.source,
    };
    Ok(Json(control(&context)?.list(&filter)))
}

pub async fn get_worker(
    State(context): State<Arc<AppContext>>,
    Path(id): Path<String>,
) -> Result<Json<WorkerView>, ApiError> {
    let id = WorkerId(id);
    control(&context)?
        .get(&id)
        .map(Json)
        .ok_or_else(|| WorkerControlError::NotFound(id).into())
}

pub async fn replace_worker(
    State(context): State<Arc<AppContext>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    input: Result<Json<WorkerInput>, JsonRejection>,
) -> Result<Response, ApiError> {
    if let Some(response) = mutation_auth_rejection(&context, &headers) {
        return Ok(response);
    }
    let accepted = control(&context)?.replace(
        &WorkerId(id),
        worker_input(input)?,
        expected_revision(&headers)?,
    )?;
    Ok(accepted_response(accepted, None))
}

pub async fn remove_worker(
    State(context): State<Arc<AppContext>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if let Some(response) = mutation_auth_rejection(&context, &headers) {
        return Ok(response);
    }
    let accepted = control(&context)?.remove(&WorkerId(id), expected_revision(&headers)?)?;
    Ok(accepted_response(accepted, None))
}

fn control(context: &AppContext) -> Result<&Arc<WorkerControlService>, ApiError> {
    context
        .worker_control
        .as_ref()
        .ok_or_else(|| WorkerControlError::Unavailable.into())
}

fn mutation_auth_rejection(context: &AppContext, headers: &HeaderMap) -> Option<Response> {
    let Some(expected) = context.config.server.worker_management_auth.as_ref() else {
        return Some(ApiError::from(WorkerControlError::Unavailable).into_response());
    };
    if headers.get(AUTHORIZATION) != Some(expected) {
        let mut response = ApiError::from(WorkerControlError::Unauthorized).into_response();
        response
            .headers_mut()
            .insert(WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        return Some(response);
    }
    None
}

fn worker_input(
    input: Result<Json<WorkerInput>, JsonRejection>,
) -> Result<WorkerInput, WorkerControlError> {
    input.map(|Json(input)| input).map_err(|error| {
        WorkerControlError::Invalid(format!("invalid worker specification: {error}"))
    })
}

fn expected_revision(headers: &HeaderMap) -> Result<u64, WorkerControlError> {
    let raw = headers
        .get(IF_MATCH)
        .ok_or(WorkerControlError::MissingRevision)?
        .to_str()
        .map_err(|_| WorkerControlError::InvalidRevision)?;
    raw.trim_matches('"')
        .parse()
        .map_err(|_| WorkerControlError::InvalidRevision)
}

fn accepted_response(accepted: AcceptedOperation, location: Option<HeaderValue>) -> Response {
    let mut response = (StatusCode::ACCEPTED, Json(accepted)).into_response();
    if let Some(location) = location {
        response.headers_mut().insert(LOCATION, location);
    }
    response
}

#[cfg(test)]
mod tests {
    use crate::discovery::{DiscoveryEvent, ModelId, WorkerId, WorkerMode, WorkerSpec};
    use crate::server::app::build_router;
    use crate::server::app_context::AppContext;
    use crate::workers::control::{ExternalWorkerSource, OperationState, WorkerControlService};
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use http_body_util::BodyExt;
    use serde_json::{json, Value};
    use std::sync::Arc;
    use tower::ServiceExt;

    async fn spawn_fake_worker() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = axum::Router::new()
            .route(
                "/model_info",
                axum::routing::get(|| async { axum::Json(json!({"served_model_name":"m"})) }),
            )
            .route(
                "/server_info",
                axum::routing::get(|| async { axum::Json(json!({"served_model_name":"m"})) }),
            );
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://127.0.0.1:{port}")
    }

    async fn spawn_slow_fake_worker() -> (String, Arc<tokio::sync::Notify>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let started = Arc::new(tokio::sync::Notify::new());
        let route = |started: Arc<tokio::sync::Notify>| {
            axum::routing::get(move || {
                let started = Arc::clone(&started);
                async move {
                    started.notify_one();
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    axum::Json(json!({"served_model_name":"m"}))
                }
            })
        };
        let app = axum::Router::new()
            .route("/model_info", route(Arc::clone(&started)))
            .route("/server_info", route(Arc::clone(&started)));
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://127.0.0.1:{port}"), started)
    }

    async fn body_json(response: axum::response::Response) -> Value {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn context_with_control() -> (
        Arc<AppContext>,
        Arc<WorkerControlService>,
        tokio::sync::mpsc::Receiver<crate::workers::control::WorkerControlCommand>,
    ) {
        let mut context = AppContext::stub();
        enable_worker_management(&mut context);
        let (control, rx) =
            WorkerControlService::new(Arc::clone(&context.registry), ExternalWorkerSource::Static);
        context.worker_control = Some(Arc::clone(&control));
        (Arc::new(context), control, rx)
    }

    fn enable_worker_management(context: &mut AppContext) {
        context.config.server.worker_management_auth = Some(axum::http::HeaderValue::from_static(
            "Bearer test-management-key",
        ));
    }

    fn json_request(method: Method, uri: &str, body: Value) -> Request<Body> {
        Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .header("authorization", "Bearer test-management-key")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn create_and_get_worker_through_public_router() {
        let (context, _control, _control_rx) = context_with_control();
        let app = build_router(context);
        let response = app
            .clone()
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url":"http://worker-1:30000","mode":"plain"}),
            ))
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let location = response
            .headers()
            .get("location")
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let accepted = body_json(response).await;
        let worker_id = accepted["worker_id"].as_str().unwrap();
        assert_eq!(location, format!("/workers/{worker_id}"));
        assert_eq!(accepted["revision"], 1);

        let response = app
            .oneshot(
                Request::builder()
                    .uri(format!("/workers/{worker_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let worker = body_json(response).await;
        assert_eq!(worker["source"], "api");
        assert_eq!(worker["operation"]["state"], "pending");
    }

    #[tokio::test]
    async fn failed_retry_restores_discovery_suppressed_during_replace() {
        let existing_url = spawn_fake_worker().await;
        let (worker_url, introspection_started) = spawn_slow_fake_worker().await;
        let mut context = AppContext::stub();
        enable_worker_management(&mut context);
        let registry = Arc::clone(&context.registry);
        let (control, control_rx) =
            WorkerControlService::new(Arc::clone(&registry), ExternalWorkerSource::Kubernetes);
        context.worker_control = Some(Arc::clone(&control));
        let (discovery_tx, discovery_rx) = tokio::sync::mpsc::channel(4);
        let manager = tokio::spawn(crate::workers::manager::run_with_config_and_control(
            discovery_rx,
            control_rx,
            Arc::clone(&control),
            None,
            None,
            None,
            None,
        ));
        let app = build_router(Arc::new(context));

        let existing_id = WorkerId("existing-prefill-for-retry".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: existing_id.clone(),
                url: existing_url,
                mode: WorkerMode::Prefill,
                model_ids: vec![ModelId("m".into())],
                bootstrap_port: Some(8998),
                ..Default::default()
            }))
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while registry.get(&existing_id).is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("existing prefill registration");

        let input = json!({"url":worker_url,"mode":"plain"});
        let response = app
            .clone()
            .oneshot(json_request(Method::POST, "/workers", input.clone()))
            .await
            .unwrap();
        let accepted = body_json(response).await;
        let worker_id = accepted["worker_id"].as_str().unwrap().to_owned();
        let worker_id_t = WorkerId(worker_id.clone());
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            introspection_started.notified(),
        )
        .await
        .expect("initial create introspection start");
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if control.get(&worker_id_t).is_some_and(|worker| {
                    worker
                        .operation
                        .is_some_and(|operation| operation.state == OperationState::Failed)
                }) {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("initial create failure");

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/workers/{worker_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let failed = body_json(response).await;
        assert_eq!(failed["revision"], 1);
        assert_eq!(failed["operation"]["state"], "failed");

        let response = app
            .clone()
            .oneshot(json_request(Method::POST, "/workers", input.clone()))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert_eq!(
            response.headers()["x-router-error-code"],
            "worker_url_conflict"
        );

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::PUT)
                    .uri(format!("/workers/{worker_id}"))
                    .header("content-type", "application/json")
                    .header("authorization", "Bearer test-management-key")
                    .header("if-match", "1")
                    .body(Body::from(input.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let retried = body_json(response).await;
        assert_eq!(retried["worker_id"], worker_id);
        assert_eq!(retried["revision"], 2);

        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            introspection_started.notified(),
        )
        .await
        .expect("retry introspection start");
        let discovered_id = WorkerId("suppressed-during-retry".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: discovered_id.clone(),
                url: worker_url,
                mode: WorkerMode::Prefill,
                model_ids: vec![ModelId("m".into())],
                bootstrap_port: Some(8998),
                ..Default::default()
            }))
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                let failed = control.get(&worker_id_t).is_some_and(|worker| {
                    worker.operation.is_some_and(|operation| {
                        operation.state == OperationState::Failed && worker.revision == Some(2)
                    })
                });
                if failed && registry.get(&discovered_id).is_some() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("discovery restoration after retry failure");
        manager.abort();
    }

    #[tokio::test]
    async fn get_worker_accepts_discovery_id_with_slash() {
        let (context, _control, _control_rx) = context_with_control();
        context
            .registry
            .add(WorkerSpec {
                id: WorkerId("default/uid".into()),
                url: "http://worker-1:30000".into(),
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            })
            .unwrap();

        let response = build_router(context)
            .oneshot(
                Request::builder()
                    .uri("/workers/default/uid")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body_json(response).await["id"], "default/uid");
    }

    #[tokio::test]
    async fn worker_mutations_are_unavailable_without_management_key() {
        let mut context = AppContext::stub();
        let registry = Arc::clone(&context.registry);
        let (control, _control_rx) =
            WorkerControlService::new(Arc::clone(&context.registry), ExternalWorkerSource::Static);
        context.worker_control = Some(control);
        registry
            .add(WorkerSpec {
                id: WorkerId("read-only-worker".into()),
                url: "http://worker-1:30000".into(),
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            })
            .unwrap();
        let app = build_router(Arc::new(context));
        let response = app
            .clone()
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url":"http://worker-1:30000","mode":"plain"}),
            ))
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response.headers()["x-router-error-code"],
            "worker_control_unavailable"
        );

        let get = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/workers/read-only-worker")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get.status(), StatusCode::OK);
        let list = app
            .oneshot(
                Request::builder()
                    .uri("/workers")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn worker_mutations_require_configured_bearer_token() {
        let (context, _control, _control_rx) = context_with_control();
        let app = build_router(context);
        let body = json!({"url":"http://worker-1:30000","mode":"plain"});

        let missing = Request::builder()
            .method(Method::POST)
            .uri("/workers")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(missing).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(response.headers()["www-authenticate"], "Bearer");
        assert_eq!(
            response.headers()["x-router-error-code"],
            "worker_management_unauthorized"
        );
        let envelope = body_json(response).await;
        assert_eq!(envelope["error"]["code"], "worker_management_unauthorized");

        let wrong = Request::builder()
            .method(Method::POST)
            .uri("/workers")
            .header("content-type", "application/json")
            .header("authorization", "Bearer wrong-key")
            .body(Body::from(body.to_string()))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(wrong).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        let authorized = app
            .oneshot(json_request(Method::POST, "/workers", body))
            .await
            .unwrap();
        assert_eq!(authorized.status(), StatusCode::ACCEPTED);
    }

    #[tokio::test]
    async fn replace_requires_current_if_match_revision() {
        let (context, control, _control_rx) = context_with_control();
        let created = control
            .create(crate::workers::control::WorkerInput {
                url: "http://worker-1:30000".into(),
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                bootstrap_port: None,
                version_group: None,
                services: Default::default(),
            })
            .unwrap();
        control.mark_succeeded(&created.operation_id);
        let response = build_router(context)
            .oneshot(
                json_request(
                    Method::PUT,
                    &format!("/workers/{}", created.worker_id),
                    json!({"url":"http://worker-1:30000","mode":"decode"}),
                )
                .map(|body| body),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            response.headers()["x-router-error-code"],
            "missing_worker_revision"
        );

        let request = Request::builder()
            .method(Method::PUT)
            .uri(format!("/workers/{}", created.worker_id))
            .header("content-type", "application/json")
            .header("authorization", "Bearer test-management-key")
            .header("if-match", "0")
            .body(Body::from(
                json!({"url":"http://worker-1:30000","mode":"decode"}).to_string(),
            ))
            .unwrap();
        let response = build_router(Arc::new({
            let mut context = AppContext::stub();
            enable_worker_management(&mut context);
            context.worker_control = Some(control);
            context
        }))
        .oneshot(request)
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert_eq!(response.headers()["x-router-error-code"], "stale_revision");
    }

    #[tokio::test]
    async fn delete_rejects_discovery_managed_worker() {
        let (context, _control, _control_rx) = context_with_control();
        context
            .registry
            .add(WorkerSpec {
                id: WorkerId("discovered".into()),
                url: "http://worker-1:30000".into(),
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            })
            .unwrap();
        let response = build_router(context)
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/workers/discovered")
                    .header("authorization", "Bearer test-management-key")
                    .header("if-match", "1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert_eq!(
            response.headers()["x-router-error-code"],
            "worker_not_api_managed"
        );
    }

    #[tokio::test]
    async fn workers_api_is_unavailable_without_control_service() {
        let response = build_router(Arc::new(AppContext::stub()))
            .oneshot(
                Request::builder()
                    .uri("/workers")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response.headers()["x-router-error-code"],
            "worker_control_unavailable"
        );
    }

    #[tokio::test]
    async fn invalid_worker_json_uses_router_error_contract() {
        let (context, _control, _control_rx) = context_with_control();
        let response = build_router(context)
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url":"http://worker-1:30000","mode":"unknown"}),
            ))
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            response.headers()["x-router-error-code"],
            "invalid_worker_spec"
        );
    }

    #[tokio::test]
    async fn invalid_worker_filter_uses_router_error_contract() {
        let (context, _control, _control_rx) = context_with_control();
        let response = build_router(context)
            .oneshot(
                Request::builder()
                    .uri("/workers?mode=unknown")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response.headers()["x-router-error-code"], "bad_request");
        let body = body_json(response).await;
        assert_eq!(body["error"]["code"], "bad_request");
    }

    #[tokio::test]
    async fn public_router_create_and_remove_reach_worker_manager() {
        let worker_url = spawn_fake_worker().await;
        let mut context = AppContext::stub();
        enable_worker_management(&mut context);
        let registry = Arc::clone(&context.registry);
        let (control, control_rx) =
            WorkerControlService::new(Arc::clone(&registry), ExternalWorkerSource::Static);
        context.worker_control = Some(Arc::clone(&control));
        let context = Arc::new(context);
        let (discovery_tx, discovery_rx) = tokio::sync::mpsc::channel(1);
        let manager = tokio::spawn(crate::workers::manager::run_with_config_and_control(
            discovery_rx,
            control_rx,
            Arc::clone(&control),
            None,
            None,
            None,
            None,
        ));
        let app = build_router(context);

        let response = app
            .clone()
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url":worker_url,"mode":"plain"}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let accepted = body_json(response).await;
        let worker_id = accepted["worker_id"].as_str().unwrap().to_owned();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                if registry.get(&WorkerId(worker_id.clone())).is_some() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("worker registration");

        let response = app
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri(format!("/workers/{worker_id}"))
                    .header("authorization", "Bearer test-management-key")
                    .header("if-match", "1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                if control
                    .get(&WorkerId(worker_id.clone()))
                    .is_some_and(|view| view.deleted)
                {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("worker removal");
        assert!(registry.get(&WorkerId(worker_id)).is_none());

        drop(discovery_tx);
        manager.abort();
    }

    #[tokio::test]
    async fn late_discovery_does_not_duplicate_an_api_worker_url() {
        let worker_url = spawn_fake_worker().await;
        let barrier_url = spawn_fake_worker().await;
        let mut context = AppContext::stub();
        enable_worker_management(&mut context);
        let registry = Arc::clone(&context.registry);
        let (control, control_rx) =
            WorkerControlService::new(Arc::clone(&registry), ExternalWorkerSource::Kubernetes);
        context.worker_control = Some(Arc::clone(&control));
        let (discovery_tx, discovery_rx) = tokio::sync::mpsc::channel(4);
        let manager = tokio::spawn(crate::workers::manager::run_with_config_and_control(
            discovery_rx,
            control_rx,
            Arc::clone(&control),
            None,
            None,
            None,
            None,
        ));

        let response = build_router(Arc::new(context))
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url":worker_url,"mode":"plain"}),
            ))
            .await
            .unwrap();
        let accepted = body_json(response).await;
        let api_id = WorkerId(accepted["worker_id"].as_str().unwrap().to_owned());
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while registry.get(&api_id).is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("API worker registration");

        let discovered_id = WorkerId("discovered-duplicate".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: discovered_id.clone(),
                url: worker_url.clone(),
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            }))
            .await
            .unwrap();
        discovery_tx
            .send(DiscoveryEvent::ModeChanged {
                id: discovered_id,
                mode: WorkerMode::Plain,
            })
            .await
            .unwrap();
        let barrier_id = WorkerId("discovery-barrier".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: barrier_id.clone(),
                url: barrier_url,
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            }))
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while registry.get(&barrier_id).is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("discovery barrier registration");

        assert_eq!(
            registry
                .all()
                .iter()
                .filter(|worker| worker.url == worker_url)
                .count(),
            1,
        );
        manager.abort();
    }

    #[tokio::test]
    async fn api_removal_restores_suppressed_discovery_worker() {
        let worker_url = spawn_fake_worker().await;
        let barrier_url = spawn_fake_worker().await;
        let mut context = AppContext::stub();
        enable_worker_management(&mut context);
        let registry = Arc::clone(&context.registry);
        let (control, control_rx) =
            WorkerControlService::new(Arc::clone(&registry), ExternalWorkerSource::Kubernetes);
        context.worker_control = Some(Arc::clone(&control));
        let (discovery_tx, discovery_rx) = tokio::sync::mpsc::channel(4);
        let manager = tokio::spawn(crate::workers::manager::run_with_config_and_control(
            discovery_rx,
            control_rx,
            Arc::clone(&control),
            None,
            None,
            None,
            None,
        ));
        let app = build_router(Arc::new(context));

        let response = app
            .clone()
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url":worker_url,"mode":"plain"}),
            ))
            .await
            .unwrap();
        let accepted = body_json(response).await;
        let api_id = WorkerId(accepted["worker_id"].as_str().unwrap().to_owned());
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while registry.get(&api_id).is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("API worker registration");

        let discovered_id = WorkerId("suppressed-discovery".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: discovered_id.clone(),
                url: worker_url,
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            }))
            .await
            .unwrap();
        let barrier_id = WorkerId("suppression-barrier".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: barrier_id.clone(),
                url: barrier_url,
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            }))
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while registry.get(&barrier_id).is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("discovery barrier registration");
        assert!(registry.get(&discovered_id).is_none());

        let response = app
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri(format!("/workers/{api_id}"))
                    .header("authorization", "Bearer test-management-key")
                    .header("if-match", "1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while registry.get(&discovered_id).is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("suppressed discovery worker restoration");
        manager.abort();
    }

    #[tokio::test]
    async fn failed_api_create_restores_suppressed_discovery_worker() {
        let existing_url = spawn_fake_worker().await;
        let (worker_url, introspection_started) = spawn_slow_fake_worker().await;
        let mut context = AppContext::stub();
        enable_worker_management(&mut context);
        let registry = Arc::clone(&context.registry);
        let (control, control_rx) =
            WorkerControlService::new(Arc::clone(&registry), ExternalWorkerSource::Kubernetes);
        context.worker_control = Some(Arc::clone(&control));
        let (discovery_tx, discovery_rx) = tokio::sync::mpsc::channel(4);
        let manager = tokio::spawn(crate::workers::manager::run_with_config_and_control(
            discovery_rx,
            control_rx,
            Arc::clone(&control),
            None,
            None,
            None,
            None,
        ));
        let app = build_router(Arc::new(context));

        let existing_id = WorkerId("existing-prefill".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: existing_id.clone(),
                url: existing_url,
                mode: WorkerMode::Prefill,
                model_ids: vec![ModelId("m".into())],
                bootstrap_port: Some(8998),
                ..Default::default()
            }))
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while registry.get(&existing_id).is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("existing prefill registration");

        let response = app
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url":worker_url,"mode":"plain"}),
            ))
            .await
            .unwrap();
        let accepted = body_json(response).await;
        let api_id = WorkerId(accepted["worker_id"].as_str().unwrap().to_owned());
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            introspection_started.notified(),
        )
        .await
        .expect("API worker introspection start");

        let discovered_id = WorkerId("suppressed-prefill".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: discovered_id.clone(),
                url: worker_url,
                mode: WorkerMode::Prefill,
                model_ids: vec![ModelId("m".into())],
                bootstrap_port: Some(8998),
                ..Default::default()
            }))
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                let failed = control.get(&api_id).is_some_and(|worker| {
                    worker
                        .operation
                        .is_some_and(|operation| operation.state == OperationState::Failed)
                });
                if failed && registry.get(&discovered_id).is_some() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("suppressed discovery worker restoration after API failure");
        manager.abort();
    }

    #[tokio::test]
    async fn api_create_does_not_race_pending_discovery_for_the_same_url() {
        let (worker_url, introspection_started) = spawn_slow_fake_worker().await;
        let barrier_url = spawn_fake_worker().await;
        let mut context = AppContext::stub();
        enable_worker_management(&mut context);
        let registry = Arc::clone(&context.registry);
        let (control, control_rx) =
            WorkerControlService::new(Arc::clone(&registry), ExternalWorkerSource::Kubernetes);
        context.worker_control = Some(Arc::clone(&control));
        let (discovery_tx, discovery_rx) = tokio::sync::mpsc::channel(2);
        let manager = tokio::spawn(crate::workers::manager::run_with_config_and_control(
            discovery_rx,
            control_rx,
            Arc::clone(&control),
            None,
            None,
            None,
            None,
        ));

        let discovered_id = WorkerId("discovered-pending".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: discovered_id.clone(),
                url: worker_url.clone(),
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            }))
            .await
            .unwrap();
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            introspection_started.notified(),
        )
        .await
        .expect("discovery introspection start");

        let response = build_router(Arc::new(context))
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url":worker_url,"mode":"plain"}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let accepted = body_json(response).await;
        let api_id = WorkerId(accepted["worker_id"].as_str().unwrap().to_owned());

        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                let operation_finished = control.get(&api_id).is_some_and(|worker| {
                    worker.operation.is_some_and(|operation| {
                        matches!(
                            operation.state,
                            OperationState::Succeeded | OperationState::Failed
                        )
                    })
                });
                if registry.get(&discovered_id).is_some() && operation_finished {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("discovery and API operations");

        assert_eq!(
            registry
                .all()
                .iter()
                .filter(|worker| worker.url == worker_url)
                .count(),
            1,
        );
        assert_eq!(
            control
                .get(&api_id)
                .and_then(|worker| worker.operation)
                .map(|operation| operation.state),
            Some(OperationState::Failed),
        );

        let replacement_id = WorkerId("discovered-replacement".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: replacement_id.clone(),
                url: worker_url,
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            }))
            .await
            .unwrap();
        discovery_tx
            .send(DiscoveryEvent::Removed { id: discovered_id })
            .await
            .unwrap();
        discovery_tx
            .send(DiscoveryEvent::ModeChanged {
                id: replacement_id.clone(),
                mode: WorkerMode::Plain,
            })
            .await
            .unwrap();
        let barrier_id = WorkerId("post-conflict-barrier".into());
        discovery_tx
            .send(DiscoveryEvent::Added(WorkerSpec {
                id: barrier_id.clone(),
                url: barrier_url,
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            }))
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while registry.get(&barrier_id).is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("post-conflict discovery barrier");
        assert!(registry.get(&replacement_id).is_some());
        manager.abort();
    }

    #[tokio::test]
    async fn workers_api_rejects_incompatible_pd_transfer_backend_and_keeps_pool_clean() {
        async fn spawn_pd_worker(body: Value) -> String {
            let body = Arc::new(body);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let serve = move || {
                let body = Arc::clone(&body);
                async move { axum::Json((*body).clone()) }
            };
            let app = axum::Router::new()
                .route("/model_info", axum::routing::get(serve.clone()))
                .route("/server_info", axum::routing::get(serve));
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            format!("http://127.0.0.1:{port}")
        }

        let prefill_url = spawn_pd_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
            "disaggregation_transfer_backend": "nixl",
        }))
        .await;
        let decode_url = spawn_pd_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
            "disaggregation_transfer_backend": "mooncake",
        }))
        .await;

        let mut context = AppContext::stub();
        enable_worker_management(&mut context);
        let registry = Arc::clone(&context.registry);
        let (control, control_rx) =
            WorkerControlService::new(Arc::clone(&registry), ExternalWorkerSource::Static);
        context.worker_control = Some(Arc::clone(&control));
        let (discovery_tx, discovery_rx) = tokio::sync::mpsc::channel(4);
        let manager = tokio::spawn(crate::workers::manager::run_with_config_and_control(
            discovery_rx,
            control_rx,
            Arc::clone(&control),
            None,
            None,
            None,
            None,
        ));
        let app = build_router(Arc::new(context));

        // Register Prefill (nixl) through POST /workers -> 202 Accepted -> Succeeded.
        let response = app
            .clone()
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url": prefill_url, "mode": "prefill", "bootstrap_port": 8998}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let prefill_id = body_json(response).await["worker_id"]
            .as_str()
            .unwrap()
            .to_owned();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while !control.get(&WorkerId(prefill_id.clone())).is_some_and(|v| {
                v.operation
                    .is_some_and(|op| op.state == OperationState::Succeeded)
            }) {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("prefill create should succeed");

        // Register incompatible Decode (mooncake) through POST /workers -> 202 Accepted -> Failed.
        let response = app
            .clone()
            .oneshot(json_request(
                Method::POST,
                "/workers",
                json!({"url": decode_url, "mode": "decode"}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let decode_id = body_json(response).await["worker_id"]
            .as_str()
            .unwrap()
            .to_owned();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while !control.get(&WorkerId(decode_id.clone())).is_some_and(|v| {
                v.operation.is_some_and(|op| {
                    matches!(op.state, OperationState::Succeeded | OperationState::Failed)
                })
            }) {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("decode create operation should reach a terminal state");

        let response = app
            .oneshot(
                Request::builder()
                    .uri(format!("/workers/{decode_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let view = body_json(response).await;
        assert_eq!(view["operation"]["state"], "failed");
        let err_msg = view["operation"]["error"].as_str().unwrap();
        assert!(
            err_msg.contains("mooncake")
                && err_msg.contains("nixl")
                && err_msg.contains("decode")
                && err_msg.contains("prefill")
                && err_msg.contains("--disaggregation-transfer-backend"),
            "operation error must explain incompatible backends; got: {err_msg}"
        );
        assert!(view["runtime"].is_null());

        let model = ModelId("m".into());
        assert!(registry.get(&WorkerId(prefill_id)).is_some());
        assert!(registry.get(&WorkerId(decode_id)).is_none());
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Prefill).len(),
            1
        );
        assert!(registry
            .workers_for_mode(&model, WorkerMode::Decode)
            .is_empty());

        drop(discovery_tx);
        manager.abort();
    }
}
