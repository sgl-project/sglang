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
use http::{HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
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
    Routed(Box<Route>),
}

pub(crate) struct Route {
    pub context: KvContext,
    pub tokens: Vec<u32>,
    pub original_end: usize,
    pub salt: Option<String>,
    pub worker: String,
    pub observed_at: Instant,
    pub prefetch_end: Option<usize>,
}

/// Bounded admission handle. Queue pressure drops optional route observations;
/// inference retains its ordinary path.
pub struct Runtime {
    tx: mpsc::Sender<Message>,
    dropped_routes: Arc<AtomicU64>,
    config: OrchestrationConfig,
}

impl Runtime {
    pub async fn start(
        config: OrchestrationConfig,
        workers: impl Fn() -> Vec<String> + Send + 'static,
    ) -> anyhow::Result<Arc<Self>> {
        config.validate()?;
        let (tx, rx) = mpsc::channel(config.queue_capacity);
        let dropped_routes = Arc::new(AtomicU64::new(0));
        let actor = Actor::new(config.clone(), Box::new(workers), dropped_routes.clone()).await?;
        let runtime = Arc::new(Self {
            tx,
            dropped_routes,
            config,
        });
        tokio::spawn(actor.run(rx));
        Ok(runtime)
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
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "))
            == Some(self.config.control_bearer.as_str())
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
        Self::extract_context(body, self.config.limits.max_identifier_bytes)
    }

    fn extract_context(
        body: Bytes,
        max_identifier_bytes: usize,
    ) -> Result<(Bytes, Option<KvContext>), String> {
        if !may_have_kv_context(&body) {
            return Ok((body, None));
        }
        let mut value: Value = serde_json::from_slice(&body).map_err(|error| error.to_string())?;
        let Some(fields) = value.as_object_mut() else {
            return Ok((body, None));
        };
        let Some(raw) = fields.remove("kv_context") else {
            return Ok((body, None));
        };
        let context: KvContext = serde_json::from_value(raw).map_err(|error| error.to_string())?;
        if fields
            .get("session_id")
            .is_some_and(|id| id.as_str() != Some(&context.session_id))
        {
            return Err("session_id conflicts with kv_context".into());
        }
        for id in [
            &context.session_id,
            &context.incarnation,
            &context.branch_id,
            &context.request_id,
            &context.request_incarnation,
        ] {
            if id.is_empty() || id.len() > max_identifier_bytes {
                return Err("invalid kv_context identity".into());
            }
        }
        // Forward only the native session field used by linker writes.
        if !fields.contains_key("session_id") && !fields.contains_key("session_params") {
            fields.insert(
                "session_id".into(),
                Value::String(context.session_id.clone()),
            );
        }
        let forwarded = serde_json::to_vec(&value).map_err(|error| error.to_string())?;
        Ok((forwarded.into(), Some(context)))
    }

    pub fn routed(
        &self,
        context: &KvContext,
        worker: &str,
        tokens: Option<&[u32]>,
        salt: Option<&str>,
        prefetch_end: Option<usize>,
    ) {
        let Some(tokens) = tokens else { return };
        let Ok(permit) = self.tx.try_reserve() else {
            self.dropped_routes.fetch_add(1, Ordering::Relaxed);
            return;
        };
        permit.send(Message::Routed(Box::new(Route {
            context: context.clone(),
            worker: worker.into(),
            // Inference keeps the full input. Only the reusable control prefix
            // needs to fit the Engine's scope limit.
            original_end: tokens.len(),
            tokens: tokens[..tokens.len().min(MAX_SCOPE_TOKENS)].to_vec(),
            salt: salt.map(str::to_string),
            observed_at: Instant::now(),
            prefetch_end,
        })));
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
    let mut cursor = 0;
    while cursor < body.len() {
        if body[cursor] != b'"' {
            cursor += 1;
            continue;
        }
        cursor += 1;
        let mut unicode = false;
        while cursor < body.len() && body[cursor] != b'"' {
            if body[cursor] == b'\\' {
                cursor += 1;
                unicode |= body.get(cursor) == Some(&b'u');
            }
            cursor += 1;
        }
        cursor += 1;
        if unicode
            && body
                .get(cursor..)
                .and_then(|tail| tail.iter().find(|byte| !byte.is_ascii_whitespace()))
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

    #[test]
    fn extract_skips_unmarked_bodies_and_scans_escaped_keys() {
        let body = Bytes::from_static(br#"{"incomplete": "#);
        let (returned, context) = Runtime::extract_context(body.clone(), 128).unwrap();
        assert_eq!(returned.as_ptr(), body.as_ptr());
        assert_eq!(returned, body);
        assert!(context.is_none());
        assert!(!may_have_kv_context(
            br#"{"messages":[{"content":"hello \u00e9"}]}"#
        ));
        assert!(may_have_kv_context(br#"{"kv_\u0063ontext":{}}"#));
    }
}
