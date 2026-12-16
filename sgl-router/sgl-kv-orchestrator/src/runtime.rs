// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! A single owner serializes admission and receipts. No storage RPC runs here.

mod control;
mod delivery;
mod lifecycle;

use crate::{
    ingress::{ControlError, Message, Route},
    models::SessionIdentity,
    policy,
    protocol::*,
    session_index::{Association, RequestIdentity, SessionIndex},
    transport::{now_ms, Transport},
    OrchestrationConfig,
};
use bytes::Bytes;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

type Key = (SessionIdentity, String);
type Result<T> = std::result::Result<T, ControlError>;

pub(crate) struct Actor {
    config: OrchestrationConfig,
    workers: Box<dyn Fn() -> Vec<String> + Send>,
    index: SessionIndex,
    routes: BTreeMap<(SessionIdentity, String), (String, Domain, Instant)>,
    operations: BTreeMap<Key, Intent>,
    events: BTreeMap<Key, EventReceipt>,
    transport: Transport,
    backoff: BTreeMap<Domain, Instant>,
    dropped: Arc<AtomicU64>,
    feedback: Feedback,
    serial: u64,
    instance: String,
    last_seen: BTreeMap<SessionIdentity, Instant>,
    retired: BTreeMap<SessionIdentity, Instant>,
    memberships: BTreeMap<(SessionIdentity, Domain), String>,
}

#[derive(Default, serde::Serialize)]
struct Feedback {
    prefetch_sent: u64,
    prefetch_objects: u64,
    pin_sent: u64,
    attach_sent: u64,
    deferred: u64,
    unknown: u64,
    failed: u64,
}

struct EventReceipt {
    fingerprint: String,
    data: Value,
    expires: Instant,
}

struct Intent {
    sequence: u64,
    fingerprint: String,
    snapshot_revision: u64,
    scopes: Vec<Scope>,
    jobs: Vec<Job>,
    gaps: Vec<&'static str>,
    expires: Option<Instant>,
    automatic: bool,
}

#[derive(serde::Serialize)]
struct Scope {
    branch: Option<String>,
    controlled_end: u64,
    original_end: u64,
    end_token: u64,
}

struct Job {
    worker: String,
    domain: Domain,
    branch: Option<String>,
    pages: Vec<String>,
    action: Hint,
    claim: Option<Claim>,
    deadline: Instant,
    update: Update,
    sent: Option<(Bytes, String)>,
    cancelled: bool,
    attempts: u8,
    ready: Instant,
}

struct Claim {
    id: String,
    revision: u64,
    until: u64,
    released: bool,
    confirmed: bool,
}

impl Job {
    fn queued(worker: String, domain: Domain, action: Hint, ttl: Duration) -> Self {
        let now = Instant::now();
        Self {
            worker,
            domain,
            branch: None,
            pages: vec![],
            action,
            claim: None,
            deadline: now + ttl,
            ready: now,
            update: Update::new(Status::Queued),
            sent: None,
            cancelled: false,
            attempts: 0,
        }
    }

    fn live(&self) -> bool {
        self.claim.as_ref().is_some_and(|claim| {
            !claim.released
                && claim.until > now_ms()
                && !matches!(
                    self.update.status,
                    Status::Failed
                        | Status::Missing
                        | Status::Cancelled
                        | Status::Unsupported
                        | Status::Deferred
                )
        })
    }

    fn matches(&self, other: &Self) -> bool {
        self.domain == other.domain
            && self.pages == other.pages
            && self
                .claim
                .as_ref()
                .zip(other.claim.as_ref())
                .is_some_and(|(left, right)| left.id == right.id)
    }

    fn cancel(&mut self) {
        if self.cancelled
            || matches!(self.action, Hint::Close | Hint::Unpin)
            || self.claim.as_ref().is_some_and(|claim| claim.until == 0)
        {
            return;
        }
        self.cancelled = true;
        if self.update.status == Status::Queued {
            self.update.status = Status::Cancelled;
        }
    }

    fn quiescent(&self) -> bool {
        !self.update.status.pending()
            && self.update.status != Status::Unknown
            && !(self.cancelled
                && (self.live()
                    || self.action == Hint::SessionPin && self.update.status == Status::Completed))
    }

    fn released(&self) -> bool {
        self.quiescent()
            && !self.live()
            && (self.cancelled
                || self.claim.as_ref().is_some_and(|claim| {
                    claim.released || claim.until == 0 && self.update.status == Status::Completed
                }))
    }

    fn view(&self) -> Value {
        let claim = self.claim.as_ref().map(|claim| {
            let state = if claim.released
                || (claim.until == 0 && self.update.status == Status::Completed)
            {
                ClaimState::Released
            } else if claim.until > 0 && claim.until <= now_ms() {
                ClaimState::Expired
            } else if self.update.status == Status::Completed {
                ClaimState::Active
            } else {
                ClaimState::Unknown
            };
            json!({
                "claim_id": claim.id,
                "revision": claim.revision,
                "confirmed": claim.confirmed,
                "state": state,
            })
        });
        let action = match self.action {
            Hint::Pin | Hint::SessionPin | Hint::Unpin => "sglang.pin",
            Hint::Prefetch | Hint::SessionPrefetch => "sglang.prefetch",
            Hint::Attach => "attach",
            Hint::Close => "close",
            Hint::Inspect => "inspect",
        };
        json!({
            "worker_url": self.worker,
            "action": action,
            "hint": self.action,
            "result": {"update": self.update},
            "claim": claim,
            "quiescent": self.quiescent(),
            "cancel_requested": self.cancelled,
        })
    }
}

impl Intent {
    fn settled(&self) -> bool {
        self.jobs
            .iter()
            .all(|job| !job.update.status.pending() && !job.live())
    }

    fn view(&self, id: &str) -> Value {
        json!({
            "intent_id": id,
            "snapshot_revision": self.snapshot_revision,
            "known_scope": self.scopes,
            "operations": self.jobs.iter().map(Job::view).collect::<Vec<_>>(),
            "admission_gaps": self.gaps,
            "quiescent": self.jobs.iter().all(Job::quiescent),
            "released": !self.jobs.is_empty() && self.jobs.iter().all(Job::released),
        })
    }
}

fn digest(value: &[u8]) -> String {
    format!("{:x}", Sha256::digest(value))
}

impl Actor {
    pub async fn new(
        config: OrchestrationConfig,
        workers: Box<dyn Fn() -> Vec<String> + Send>,
        dropped: Arc<AtomicU64>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            index: SessionIndex::new(config.limits.clone()),
            transport: Transport::bind(&config).await?,
            config,
            workers,
            dropped,
            feedback: Feedback::default(),
            serial: 0,
            instance: uuid::Uuid::new_v4().simple().to_string(),
            last_seen: BTreeMap::new(),
            retired: BTreeMap::new(),
            memberships: BTreeMap::new(),
            routes: BTreeMap::new(),
            operations: BTreeMap::new(),
            events: BTreeMap::new(),
            backoff: BTreeMap::new(),
        })
    }

    pub async fn run(mut self, mut rx: mpsc::Receiver<Message>) {
        let mut tick = tokio::time::interval(Duration::from_millis(self.config.poll_ms));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                message = rx.recv() => match message {
                    None => break,
                    Some(Message::Api(body, reply)) => {
                        let _ = reply.send(self.api(body));
                    }
                    Some(Message::Routed(route)) => {
                        if let Err(error) = self.routed(*route) {
                            tracing::debug!(?error, "skipping KV route observation");
                        }
                    }
                },
                response = self.transport.receive() => {
                    if let Some((peer, id, update)) = response {
                        self.complete(peer, id, update);
                    }
                },
                _ = tick.tick() => self.reap(),
            }
            self.dispatch().await;
        }
    }

    fn ttl(&self) -> Duration {
        Duration::from_millis(self.config.operation_ttl_ms)
    }

    fn reap(&mut self) {
        let now = Instant::now();
        let ttl = self.ttl();
        self.expire_sessions(now);
        self.backoff.retain(|_, until| *until > now);
        self.events.retain(|_, event| event.expires > now);
        self.operations.retain(|_, op| {
            for job in &mut op.jobs {
                if job.update.status.pending() && now >= job.deadline {
                    job.update.status = if job.sent.is_some() {
                        self.feedback.unknown += 1;
                        Status::Unknown
                    } else {
                        self.feedback.deferred += 1;
                        Status::Deferred
                    };
                    job.update.code = Some("timeout".into());
                }
            }
            if op.settled() {
                return *op.expires.get_or_insert(now + ttl) > now;
            }
            true
        });
    }
}

#[cfg(test)]
pub(crate) fn test_config() -> OrchestrationConfig {
    serde_json::from_value(json!({
        "caller_id": "test",
        "hint_endpoint": "tcp://127.0.0.1:0",
        "hint_secret": "testing",
        "control_bearer": "test",
        "queue_capacity": 4,
        "max_operations": 8,
        "max_workers": 1,
        "max_engine_bytes": 8192,
        "rpc_timeout_ms": 500,
        "poll_ms": 10,
        "operation_ttl_ms": 2000,
        "limits": {
            "max_sessions": 4,
            "max_branches": 4,
            "max_requests": 4,
            "max_token_material_bytes": 8192,
            "max_claims": 4,
            "max_intents": 4,
            "max_identifier_bytes": 128,
            "max_components": 4,
        },
    }))
    .unwrap()
}
