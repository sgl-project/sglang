// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Bounded ingress for Router lifecycle requests and passive routing observations.

use crate::{
    models::SessionIdentity,
    protocol::MAX_SCOPE_TOKENS,
    runtime::Actor,
    session_index::{IndexError, RequestIdentity},
    OrchestrationConfig,
};
use bytes::Bytes;
use reqwest::header::{HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, RwLock,
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot};

/// Router admission errors. The text is diagnostic and never selects the wire code.
#[derive(Debug, Serialize)]
#[serde(tag = "code", content = "reason", rename_all = "snake_case")]
pub enum ControlError {
    InvalidPayload(String),
    Capacity(String),
    Conflict(String),
    Rejected(String),
    #[serde(rename = "unknown")]
    Unavailable(&'static str),
}

impl From<IndexError> for ControlError {
    fn from(error: IndexError) -> Self {
        match error {
            IndexError::Capacity(_) => Self::Capacity(error.to_string()),
            IndexError::Conflict => Self::Conflict(error.to_string()),
            _ => Self::Rejected(error.to_string()),
        }
    }
}

impl From<&str> for ControlError {
    fn from(reason: &str) -> Self {
        Self::Rejected(reason.into())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KvContext {
    pub session_id: String,
    pub incarnation: String,
    pub branch_id: String,
    pub revision: u64,
    pub branch_revision: u64,
    pub request_id: String,
    pub request_incarnation: String,
}

impl KvContext {
    pub(crate) fn task(&self, caller: &str) -> SessionIdentity {
        SessionIdentity {
            caller_id: caller.into(),
            session_id: self.session_id.clone(),
            incarnation: self.incarnation.clone(),
        }
    }

    pub(crate) fn request(&self) -> RequestIdentity {
        RequestIdentity {
            request_id: self.request_id.clone(),
            incarnation: self.request_incarnation.clone(),
        }
    }
}

pub(crate) enum Message {
    Api(Value, oneshot::Sender<Result<Value, ControlError>>),
    Routed {
        context: Box<KvContext>,
        tokens: Option<Vec<u32>>,
        original_end: usize,
        salt: Option<String>,
        worker: String,
        observed_at: Instant,
        prefetch_end: Option<usize>,
    },
}

pub(crate) type Namespaces = Arc<RwLock<BTreeMap<String, String>>>;

/// Bounded admission handle. Queue pressure drops optional route observations;
/// inference retains its ordinary path.
pub struct Runtime {
    namespaces: Namespaces,
    tx: mpsc::Sender<Message>,
    dropped_routes: Arc<AtomicU64>,
    config: OrchestrationConfig,
}

impl Runtime {
    pub fn start(
        config: OrchestrationConfig,
        workers: impl Fn() -> Vec<String> + Send + 'static,
        auth: Option<HeaderValue>,
    ) -> Result<Arc<Self>, reqwest::Error> {
        let (tx, rx) = mpsc::channel(config.queue_capacity);
        let dropped_routes = Arc::new(AtomicU64::new(0));
        let actor = Actor::new(
            config.clone(),
            Box::new(workers),
            auth,
            dropped_routes.clone(),
        )?;
        let runtime = Arc::new(Self {
            namespaces: actor.namespaces.clone(),
            tx,
            dropped_routes,
            config,
        });
        tokio::spawn(actor.run(rx));
        Ok(runtime)
    }

    /// A worker epoch may change its cache namespace without changing its URL.
    pub fn routing_salts<'a>(
        &self,
        urls: impl Iterator<Item = &'a str>,
        salt: Option<&str>,
    ) -> BTreeMap<Option<String>, Vec<&'a str>> {
        let namespaces = self.namespaces.read().unwrap();
        let mut groups = BTreeMap::new();
        for url in urls {
            groups
                .entry(namespaces.get(url))
                .or_insert_with(Vec::new)
                .push(url);
        }
        groups
            .into_iter()
            .map(|(ns, urls)| {
                let encoded = match ns {
                    Some(ns) => Some(crate::client::encode_salt(ns, salt)),
                    None => salt.map(str::to_owned),
                };
                (encoded, urls)
            })
            .collect()
    }

    pub fn authorized(&self, headers: &HeaderMap) -> bool {
        self.bearer_matches(headers.get("authorization"))
    }

    pub fn request_prefetch_authorized(&self, headers: &HeaderMap) -> bool {
        // This header is local to the Router and outside the proxy's forwarding
        // whitelist. Inference can keep its own Authorization header.
        self.bearer_matches(headers.get("x-kv-control-authorization"))
    }

    fn bearer_matches(&self, header: Option<&HeaderValue>) -> bool {
        header
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.strip_prefix("Bearer ") == Some(self.config.control_bearer.as_str()))
    }

    pub async fn api(&self, value: Value) -> Result<Value, ControlError> {
        let (tx, rx) = oneshot::channel();
        const UNAVAILABLE: ControlError = ControlError::Unavailable(
            "control response unavailable; query with the same message_id",
        );
        self.tx
            .try_send(Message::Api(value, tx))
            .map_err(|error| match error {
                mpsc::error::TrySendError::Full(_) => {
                    ControlError::Capacity("orchestration queue full".into())
                }
                mpsc::error::TrySendError::Closed(_) => UNAVAILABLE,
            })?;
        match tokio::time::timeout(
            Duration::from_millis(
                self.config
                    .rpc_timeout_ms
                    .saturating_mul((self.config.max_workers + 4) as u64),
            ),
            rx,
        )
        .await
        {
            Ok(Ok(value)) => value,
            _ => Err(UNAVAILABLE),
        }
    }

    /// Strip Router-only metadata before Engine deserialization. The configured
    /// caller is trusted; body caller_id is never consulted. Incarnations are
    /// explicit, so legacy session_id alone remains an unknown lifecycle signal.
    pub fn extract(&self, body: Bytes) -> Result<(Bytes, Option<KvContext>), String> {
        if !may_have_kv_context(&body) {
            return Ok((body, None));
        }
        let mut value: Value = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
        let Some(meta) = value.as_object_mut().and_then(|v| v.remove("kv_context")) else {
            return Ok((body, None));
        };
        let meta: KvContext = serde_json::from_value(meta).map_err(|e| e.to_string())?;
        if value
            .get("session_id")
            .is_some_and(|s| s != &json!(meta.session_id))
        {
            return Err("session_id conflicts with kv_context".into());
        }
        for id in [
            &meta.session_id,
            &meta.incarnation,
            &meta.branch_id,
            &meta.request_id,
            &meta.request_incarnation,
        ] {
            if id.is_empty() || id.len() > self.config.limits.max_identifier_bytes {
                return Err("invalid kv_context identity".into());
            }
        }
        Ok((
            Bytes::from(serde_json::to_vec(&value).map_err(|e| e.to_string())?),
            Some(meta),
        ))
    }

    pub fn routed(
        &self,
        context: &KvContext,
        worker: &str,
        tokens: Option<&[u32]>,
        salt: Option<&str>,
        prefetch_end: Option<usize>,
    ) {
        let Ok(permit) = self.tx.try_reserve() else {
            self.dropped_routes.fetch_add(1, Ordering::Relaxed);
            return;
        };
        permit.send(Message::Routed {
            context: Box::new(context.clone()),
            worker: worker.into(),
            // Inference keeps the full input. Only the reusable control prefix
            // needs to fit the Engine's scope limit.
            original_end: tokens.map_or(0, <[u32]>::len),
            tokens: tokens.map(|t| t[..t.len().min(MAX_SCOPE_TOKENS)].to_vec()),
            salt: salt.map(str::to_string),
            observed_at: Instant::now(),
            prefetch_end,
        });
    }
}

// An escaped JSON key can also spell kv_context. Only fall back for a
// Unicode escape in a key, so escaped content in ordinary prompts stays cheap.
fn may_have_kv_context(body: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(body) else {
        return true;
    };
    if text.contains(r#""kv_context""#) {
        return true;
    }
    if !text.contains(r"\u") {
        return false;
    }
    let mut i = 0;
    while i < body.len() {
        if body[i] != b'"' {
            i += 1;
            continue;
        }
        i += 1;
        let mut unicode = false;
        while i < body.len() && body[i] != b'"' {
            if body[i] == b'\\' {
                i += 1;
                unicode |= body.get(i) == Some(&b'u');
            }
            i += 1;
        }
        i += 1;
        if unicode
            && body
                .get(i..)
                .and_then(|tail| tail.iter().find(|b| !b.is_ascii_whitespace()))
                == Some(&b':')
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn routing_salts_follow_worker_namespace() {
        let runtime = Runtime::start(crate::runtime::test_config(), Vec::new, None).unwrap();
        let ns = "DeepSeek-V4-Flash:tp4:p256:torch.float8_e4m3fn";
        for url in ["a", "b"] {
            runtime
                .namespaces
                .write()
                .unwrap()
                .insert(url.into(), ns.into());
        }
        let groups = runtime.routing_salts(["a", "b", "legacy"].into_iter(), Some("abc"));
        assert_eq!(groups[&Some("abc".into())], ["legacy"]);
        // Python encode_cache_salt(ns, "abc").
        assert_eq!(
            groups
                [&Some("f64a0531166a6d835a6fbdabab126e2f15862d7366da920174be2394471b565e".into())],
            ["a", "b"]
        );
    }

    #[tokio::test]
    async fn extract_skips_unmarked_bodies_and_scans_escaped_keys() {
        let runtime = Runtime::start(crate::runtime::test_config(), Vec::new, None).unwrap();
        let body = Bytes::from_static(br#"{"incomplete": "#);
        let (returned, context) = runtime.extract(body.clone()).unwrap();
        assert_eq!(returned.as_ptr(), body.as_ptr());
        assert_eq!(returned, body);
        assert!(context.is_none());
        assert!(!may_have_kv_context(
            br#"{"messages":[{"content":"hello \u00e9"}]}"#
        ));
        assert!(may_have_kv_context(br#"{"kv_\u0063ontext":{}}"#));
    }
}
