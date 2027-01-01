// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! JSON media submissions have no token budget, prompt lowering, or P/D handoff.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Weak};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, MatchedPath, Path, State};
use axum::http::{
    header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, ETAG, LAST_MODIFIED},
    HeaderMap, StatusCode, Uri,
};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Router};
use moka::sync::Cache;
use serde::Deserialize;

use crate::buckets_reorg::BucketGroups;
use crate::discovery::ModelId;
use crate::off_worker;
use crate::policies_reorg::media::{MediaRequest, Shape};
use crate::policies_reorg::{PickError, PickRequest, Stage};
use crate::proxy::ClosedConnection;
use crate::server::app_context::{AppContext, ChatRouting};
use crate::server::error::ApiError;
use crate::workers::Worker;

const IMAGES: &str = "/v1/images/generations";
const VIDEOS: &str = "/v1/videos";
const SPEECH: &str = "/v1/audio/speech";

type Jobs = Cache<(&'static str, String), Weak<Worker>>;

pub(crate) fn routes(max_body_bytes: usize) -> Router<Arc<AppContext>> {
    let jobs: Jobs = Cache::builder()
        .max_capacity(16384)
        .time_to_live(Duration::from_secs(3600))
        .build();
    Router::new()
        .route(IMAGES, post(submit))
        .route(VIDEOS, post(submit))
        .route(SPEECH, post(submit))
        .route("/v1/videos/{id}", get(retrieve))
        .route("/v1/videos/{id}/content", get(retrieve))
        .route("/v1/images/{id}/content", get(retrieve))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(Extension(jobs))
}

#[derive(Deserialize)]
struct Fields {
    height: Option<u32>,
    width: Option<u32>,
    num_frames: Option<u32>,
    size: Option<String>,
    quality: Option<String>,
    condition_hash: Option<String>,
    cache_salt: Option<String>,
    model: Option<String>,
}

fn hash(value: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

fn parse(path: &str, body: &[u8]) -> Result<MediaRequest, ApiError> {
    let invalid = || ApiError::BadRequest("expected a JSON media request object".into());
    if body.iter().find(|c| !c.is_ascii_whitespace()) != Some(&b'{') {
        return Err(invalid());
    }
    let fields: Fields = serde_json::from_slice(body).map_err(|_| invalid())?;
    let scope = (path, fields.model.as_deref(), fields.cache_salt.as_deref());
    let condition = fields
        .condition_hash
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|v| hash((scope, v)));
    let shape = (|| {
        if path == SPEECH {
            return None;
        }
        let (width, height) = match (fields.width, fields.height) {
            (Some(w), Some(h)) => (w, h),
            (None, None) => {
                let (w, h) = fields.size.as_deref()?.split_once('x')?;
                (w.parse().ok()?, h.parse().ok()?)
            }
            _ => return None,
        };
        let frames = if path == IMAGES {
            1
        } else {
            fields.num_frames?
        };
        if width == 0 || height == 0 || frames == 0 {
            return None;
        }
        Some(Shape {
            width,
            height,
            frames,
            quality_scope: hash((scope, fields.quality.as_deref().unwrap_or("auto"))),
        })
    })();
    Ok(MediaRequest::new(shape, condition))
}

async fn select(
    ctx: &AppContext,
    model: &ModelId,
    media: &MediaRequest,
) -> Result<Arc<Worker>, ApiError> {
    let ChatRouting::Reorg(resolvers) = &ctx.chat_routing else {
        return Err(ApiError::Internal(anyhow::anyhow!(
            "media requires bucket routing"
        )));
    };
    let resolver = resolvers
        .get(model)
        .ok_or_else(|| ApiError::ModelNotFound(model.0.clone()))?;
    let mut request = PickRequest::new(model, Stage::Plain, 0);
    request.media = Some(media);
    let mut full = false;
    for bucket in resolver
        .resolve(0, None, None, None)
        .map_err(|e| ApiError::Internal(e.into()))?
    {
        let BucketGroups::Plain(group) = &bucket.groups else {
            continue;
        };
        request.bucket = &bucket.id;
        match group.pick(&ctx.registry, &request).await {
            Ok(pick) => return Ok(pick.engine),
            Err(PickError::NoCandidates) => continue,
            Err(PickError::NoAdmissibleEngine(_) | PickError::AdmissionRejected(_)) => full = true,
            Err(e) => return Err(ApiError::Internal(e.into())),
        }
    }
    if full {
        Err(ApiError::PolicySelectionFailed {
            model: model.0.clone(),
        })
    } else {
        Err(ApiError::NoHealthyWorkers {
            model: model.0.clone(),
        })
    }
}

async fn submit(
    State(ctx): State<Arc<AppContext>>,
    Extension(jobs): Extension<Jobs>,
    path: MatchedPath,
    mut headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let path = path.as_str();
    let request = off_worker::run_for_body(body.len(), || parse(path, &body))?;
    let model = ModelId(ctx.config.model.id.clone());
    let worker = select(&ctx, &model, &request).await?;
    let _guard = (!request.reserved()).then(|| worker.load_guard());
    let _active = ctx.router_inflight_load.register_aged(
        worker.id.clone(),
        worker.url.clone(),
        0,
        0,
        Duration::ZERO,
    );
    headers.remove("x-data-parallel-rank");
    // A lost response can still have created a job. Never replay the POST.
    let response = ctx
        .proxy
        .forward_buffered_to(
            &worker.url,
            worker.protocol(),
            ClosedConnection::Fail,
            &worker.breaker,
            path,
            &headers,
            body,
            None,
        )
        .await?;
    if response.status().is_success() {
        request.record_success();
        if path != SPEECH {
            #[derive(Deserialize)]
            struct Job {
                id: String,
            }
            let body = response.body();
            if let Ok(job) =
                off_worker::run_for_body(body.len(), || serde_json::from_slice::<Job>(body))
            {
                if !job.id.is_empty() && job.id.len() <= 256 {
                    let endpoint = if path == VIDEOS { VIDEOS } else { IMAGES };
                    jobs.insert((endpoint, job.id), Arc::downgrade(&worker));
                }
            }
        }
    }
    Ok(response.map(Body::from))
}

async fn retrieve(
    State(ctx): State<Arc<AppContext>>,
    Extension(jobs): Extension<Jobs>,
    Path(id): Path<String>,
    uri: Uri,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let endpoint = if uri.path().starts_with("/v1/videos/") {
        VIDEOS
    } else {
        IMAGES
    };
    let Some(worker) = jobs
        .get(&(endpoint, id))
        .and_then(|owner| owner.upgrade())
        .filter(|w| {
            ctx.registry
                .get(&w.id)
                .is_some_and(|current| Arc::ptr_eq(w, &current))
        })
    else {
        return Ok(StatusCode::NOT_FOUND.into_response());
    };
    let upstream = super::worker_info::fetch(
        &ctx,
        &headers,
        &worker,
        uri.path_and_query().unwrap().as_str(),
    )
    .await?;
    let mut response = Response::builder().status(upstream.status());
    for name in [
        CONTENT_TYPE,
        CONTENT_LENGTH,
        CONTENT_RANGE,
        ACCEPT_RANGES,
        ETAG,
        LAST_MODIFIED,
    ] {
        if let Some(value) = upstream.headers().get(&name) {
            response = response.header(name, value);
        }
    }
    Ok(response
        .body(Body::from_stream(upstream.bytes_stream()))
        .unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_size_and_explicit_dimensions_share_a_shape() {
        let a = parse(IMAGES, br#"{"size":"832x480","prompt":"a"}"#).unwrap();
        let b = parse(IMAGES, br#"{"width":832,"height":480,"seed":43}"#).unwrap();
        let shape = a.shape.unwrap();
        assert_eq!(shape, b.shape.unwrap());
        assert_eq!((shape.width, shape.height, shape.frames), (832, 480, 1));
        assert_ne!(
            shape,
            parse(IMAGES, br#"{"size":"832x480","quality":"high"}"#)
                .unwrap()
                .shape
                .unwrap()
        );
    }

    #[test]
    fn video_needs_a_complete_signature_but_condition_can_stand_alone() {
        let a = parse(VIDEOS, br#"{"height":480,"width":832,"num_frames":17}"#).unwrap();
        assert_eq!(a.shape.unwrap().frames, 17);
        for body in [
            r#"{"height":480,"width":832}"#,
            r#"{"height":0,"width":832,"num_frames":17}"#,
            r#"{"size":"auto","num_frames":1}"#,
        ] {
            assert!(parse(VIDEOS, body.as_bytes()).unwrap().shape.is_none());
        }
        let speech = parse(SPEECH, br#"{"condition_hash":"a"}"#).unwrap();
        assert_ne!(
            speech.condition.unwrap(),
            parse(SPEECH, br#"{"condition_hash":"a","cache_salt":"tenant"}"#)
                .unwrap()
                .condition
                .unwrap()
        );
        assert!(parse(SPEECH, br#"{"condition_hash":" "}"#)
            .unwrap()
            .condition
            .is_none());
        assert!(parse(SPEECH, b"[]").is_err());
        assert!(parse(VIDEOS, br#"{"num_frames":-1}"#).is_err());
    }
}
