//! Bounded ingress for Router lifecycle requests and passive routing observations.
use crate::{
    models::SessionIdentity,
    protocol::MAX_SCOPE_TOKENS,
    runtime::{error, Actor},
    session_index::RequestIdentity,
    OrchestrationConfig,
};
use bytes::Bytes;
use reqwest::header::{HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot};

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
    Api(Value, oneshot::Sender<Value>),
    Routed {
        context: KvContext,
        tokens: Option<Vec<u32>>,
        original_end: usize,
        salt: Option<String>,
        worker: String,
        observed_at: Instant,
        prefetch_end: Option<usize>,
    },
}
/// Bounded admission handle. Queue pressure drops optional route observations;
/// inference retains its ordinary path.
pub struct Runtime {
    tx: mpsc::Sender<Message>,
    dropped_routes: Arc<AtomicU64>,
    config: OrchestrationConfig,
}
impl Runtime {
    pub fn start(
        config: OrchestrationConfig,
        workers: impl Fn() -> Vec<String> + Send + 'static,
        auth: Option<HeaderValue>,
    ) -> Arc<Self> {
        let (tx, rx) = mpsc::channel(config.queue_capacity);
        let dropped_routes = Arc::new(AtomicU64::new(0));
        let runtime = Arc::new(Self {
            tx,
            dropped_routes: dropped_routes.clone(),
            config: config.clone(),
        });
        let actor = Actor::new(config, Box::new(workers), auth, dropped_routes);
        tokio::spawn(actor.run(rx));
        runtime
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
    pub async fn api(&self, value: Value) -> Value {
        let (tx, rx) = oneshot::channel();
        if self.tx.try_send(Message::Api(value, tx)).is_err() {
            return error("capacity", "orchestration queue full");
        }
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
            _ => error(
                "unknown",
                "control response unavailable; query with the same message_id",
            ),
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
            context: context.clone(),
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

    #[test]
    fn extract_returns_scanner_negative_invalid_json_without_parsing() {
        let (tx, _rx) = mpsc::channel(1);
        let config = serde_json::from_value(serde_json::json!({
            "caller_id": "router-kv-orchestrator",
            "control_bearer": "test-control",
            "queue_capacity": 8,
            "max_operations": 8,
            "max_workers": 2,
            "max_engine_bytes": 65536,
            "rpc_timeout_ms": 1000,
            "poll_ms": 50,
            "operation_ttl_ms": 1000,
            "limits": {
                "max_sessions": 8,
                "max_branches": 16,
                "max_requests": 16,
                "max_token_material_bytes": 65536,
                "max_claims": 8,
                "max_intents": 8,
                "max_identifier_bytes": 128,
                "max_components": 8
            }
        }))
        .unwrap();
        let runtime = Runtime {
            tx,
            dropped_routes: Arc::new(AtomicU64::new(0)),
            config,
        };
        let body = Bytes::from_static(br#"{"incomplete": "#);
        assert!(!may_have_kv_context(&body));
        assert!(serde_json::from_slice::<Value>(&body).is_err());
        let (returned, context) = runtime.extract(body.clone()).unwrap();
        assert_eq!(returned.as_ptr(), body.as_ptr());
        assert_eq!(returned, body);
        assert!(context.is_none());
    }

    #[test]
    fn metadata_scan_handles_ordinary_text_and_escaped_keys() {
        assert!(!may_have_kv_context(
            br#"{"messages":[{"content":"hello \u00e9"}]}"#
        ));
        assert!(may_have_kv_context(br#"{"kv_context":{}}"#));
        assert!(may_have_kv_context(br#"{"kv_\u0063ontext" : {}}"#));
    }
}
