// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::server::spans::abort_span;
use axum::http::{header::AUTHORIZATION, HeaderMap};
use opentelemetry::KeyValue;
use reqwest::{Client, RequestBuilder, Url};
use std::time::Duration;
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;

/// Cancels unfinished engine work without delaying request cleanup.
#[derive(Default)]
pub struct AbortOnDrop(Option<Pending>);

struct Pending {
    request: RequestBuilder,
    /// The dispatch the cancelled request was sent under.
    parent: tracing::Span,
    attributes: Vec<KeyValue>,
}

impl AbortOnDrop {
    // Only router-minted IDs are safe: the engine aborts by prefix.
    pub(super) fn new(
        client: &Client,
        worker_url: &str,
        worker: &Url,
        headers: &HeaderMap,
        rid: Option<&str>,
    ) -> Self {
        Self(rid.filter(|rid| !rid.is_empty()).map(|rid| {
            let mut request = client
                .post(worker.join("/abort_request").expect("validated worker URL"))
                .json(&serde_json::json!({"rid": rid, "abort_all": false}))
                .timeout(Duration::from_secs(5));
            if let Some(auth) = headers.get(AUTHORIZATION) {
                request = request.header(AUTHORIZATION, auth);
            }
            Pending {
                request,
                parent: tracing::Span::current(),
                attributes: vec![
                    KeyValue::new("sgl_router.worker.url", worker_url.to_owned()),
                    KeyValue::new("sgl_router.request.rid", rid.to_owned()),
                    KeyValue::new("url.path", "/abort_request"),
                ],
            }
        }))
    }

    pub fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        let Some(pending) = self.0.take() else {
            return;
        };
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            // Created here: only a request that is sent is a span.
            let span = abort_span(&pending.parent, pending.attributes);
            let failed = span.clone();
            runtime.spawn(
                async move {
                    if let Err(error) = pending
                        .request
                        .send()
                        .await
                        .and_then(|r| r.error_for_status())
                    {
                        failed
                            .set_status(opentelemetry::trace::Status::error("engine abort failed"));
                        tracing::warn!(%error, "engine abort failed");
                    }
                }
                .instrument(span),
            );
        }
    }
}
