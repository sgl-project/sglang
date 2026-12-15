// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Authenticated Router-level lifecycle/selector control, separate from Engine's
//! same-named endpoint, which accepts resolved physical-owner commands.

use crate::{orchestration::ControlError, server::app_context::AppContext};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};
use sgl_kv_orchestrator::protocol::ControlKind;
use std::sync::Arc;

async fn call(
    ctx: Arc<AppContext>,
    headers: HeaderMap,
    mut body: Value,
    kind: Option<ControlKind>,
) -> Response {
    let Some(runtime) = &ctx.orchestration else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"success": false, "error": {"code": "disabled"}})),
        )
            .into_response();
    };
    if !runtime.authorized(&headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"success": false, "error": {"code": "unauthorized"}})),
        )
            .into_response();
    }
    let result = if let Some(fields) = body.as_object_mut() {
        if let Some(kind) = kind {
            fields.insert("kind".into(), json!(kind));
        }
        runtime.api(body).await
    } else {
        Err(ControlError::InvalidPayload(
            "expected a JSON object".into(),
        ))
    };
    match result {
        Ok(data) => Json(json!({"success": true, "data": data})).into_response(),
        Err(error) => {
            let status = match error {
                ControlError::Capacity(_) => StatusCode::TOO_MANY_REQUESTS,
                ControlError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
                ControlError::InvalidPayload(_)
                | ControlError::Conflict(_)
                | ControlError::Rejected(_) => StatusCode::BAD_REQUEST,
            };
            (status, Json(json!({"success": false, "error": error}))).into_response()
        }
    }
}

pub async fn control(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    call(ctx, headers, body, None).await
}

pub async fn events(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    call(ctx, headers, body, Some(ControlKind::SessionEvent)).await
}

pub async fn capabilities(State(ctx): State<Arc<AppContext>>, headers: HeaderMap) -> Response {
    call(ctx, headers, json!({}), Some(ControlKind::Capabilities)).await
}
