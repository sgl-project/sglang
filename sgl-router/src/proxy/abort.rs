// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use axum::http::{header::AUTHORIZATION, HeaderMap, HeaderValue};
use reqwest::{Client, RequestBuilder, Url};
use std::time::Duration;

/// Cancels unfinished engine work without delaying request cleanup.
#[derive(Default)]
pub struct AbortOnDrop(Option<RequestBuilder>);

impl AbortOnDrop {
    // Only router-minted IDs are safe: the engine aborts by prefix.
    pub(super) fn new(
        client: &Client,
        worker: &Url,
        admin_auth: Option<&HeaderValue>,
        headers: &HeaderMap,
        rid: Option<&str>,
    ) -> Self {
        Self(rid.filter(|rid| !rid.is_empty()).map(|rid| {
            let mut request = client
                .post(worker.join("/abort_request").expect("validated worker URL"))
                .json(&serde_json::json!({"rid": rid, "abort_all": false}))
                .timeout(Duration::from_secs(5));
            if let Some(auth) = admin_auth.or_else(|| headers.get(AUTHORIZATION)) {
                request = request.header(AUTHORIZATION, auth);
            }
            request
        }))
    }

    pub fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        let Some(request) = self.0.take() else { return };
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                if let Err(error) = request.send().await.and_then(|r| r.error_for_status()) {
                    tracing::warn!(%error, "engine abort failed");
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abort_prefers_worker_admin_auth_and_falls_back_to_caller() {
        let client = Client::new();
        let worker = Url::parse("http://worker.example").unwrap();
        let admin = HeaderValue::from_static("Bearer admin");
        let caller = HeaderValue::from_static("Bearer caller");
        for (key, incoming, expected) in [
            (Some(&admin), Some(&caller), Some(&admin)),
            (Some(&admin), None, Some(&admin)),
            (None, Some(&caller), Some(&caller)),
            (None, None, None),
        ] {
            let mut headers = HeaderMap::new();
            if let Some(value) = incoming {
                headers.insert(AUTHORIZATION, value.clone());
            }
            let mut abort = AbortOnDrop::new(&client, &worker, key, &headers, Some("rid"));
            let request = abort.0.take().unwrap().build().unwrap();
            assert!(request.headers().get_all(AUTHORIZATION).iter().eq(expected));
        }
    }
}
