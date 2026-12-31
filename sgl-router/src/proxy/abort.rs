// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::server::spans::{abort_span, attr};
use axum::http::{header::AUTHORIZATION, HeaderMap};
use opentelemetry::KeyValue;
use reqwest::{Client, RequestBuilder, Url};
use std::time::Duration;
use tracing::Instrument;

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
            // Captured only when the abort span can exist: every request
            // arms this guard and almost every one disarms it.
            let (parent, attributes) = if crate::server::spans::abort_stage_enabled() {
                let mut attributes =
                    crate::server::spans::http_client_attributes(worker_url, "/abort_request");
                attributes.push(KeyValue::new(attr::WORKER_URL, worker_url.to_owned()));
                attributes.push(KeyValue::new(attr::REQUEST_RID, rid.to_owned()));
                (tracing::Span::current(), attributes)
            } else {
                (tracing::Span::none(), Vec::new())
            };
            Pending {
                request,
                parent,
                attributes,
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
                        crate::server::spans::set_client_error(&failed, "engine_abort_failed");
                        tracing::warn!(%error, "engine abort failed");
                    }
                }
                .instrument(span),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::sync::Notify;
    use tracing_subscriber::layer::{Context as LayerContext, SubscriberExt};
    use tracing_subscriber::Layer;

    /// The names of the spans that ended, in the order they ended.
    #[derive(Clone, Default)]
    struct Ended(Arc<Mutex<Vec<&'static str>>>);

    impl<S> Layer<S> for Ended
    where
        S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    {
        fn on_close(&self, id: tracing::span::Id, ctx: LayerContext<'_, S>) {
            if let Some(span) = ctx.span(&id) {
                self.0.lock().unwrap().push(span.name());
            }
        }
    }

    /// A worker whose `/abort_request` answers only once `release` is notified.
    async fn hanging_worker(release: Arc<Notify>, answered: Arc<Notify>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = axum::Router::new().route(
            "/abort_request",
            axum::routing::post(move || {
                let release = Arc::clone(&release);
                let answered = Arc::clone(&answered);
                async move {
                    release.notified().await;
                    answered.notify_one();
                    axum::http::StatusCode::OK
                }
            }),
        );
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        url
    }

    #[test]
    fn the_dispatch_ends_while_its_abort_is_in_flight() {
        let ended = Ended::default();
        let subscriber = tracing_subscriber::registry().with(ended.clone());
        tracing::subscriber::with_default(subscriber, || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                let release = Arc::new(Notify::new());
                let answered = Arc::new(Notify::new());
                let url = hanging_worker(Arc::clone(&release), Arc::clone(&answered)).await;

                let dispatch = tracing::info_span!("router.dispatch");
                let abort = {
                    let _entered = dispatch.enter();
                    AbortOnDrop::new(
                        &Client::new(),
                        &url,
                        &Url::parse(&url).unwrap(),
                        &HeaderMap::new(),
                        Some("rid"),
                    )
                };
                drop(abort);
                drop(dispatch);
                assert!(
                    ended.0.lock().unwrap().contains(&"router.dispatch"),
                    "the dispatch ended with the request that owned it, not with its abort"
                );
                release.notify_one();
                tokio::time::timeout(Duration::from_secs(5), answered.notified())
                    .await
                    .expect("the worker answered the abort");
            });
        });
    }
}
