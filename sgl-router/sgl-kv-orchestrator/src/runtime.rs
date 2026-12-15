// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::{
    client::{Capabilities, EngineClient},
    engine_job::Job,
    ingress::{ControlError, Message},
    models::SessionIdentity,
    protocol::{tag, validate_input, Action, ControlKind, SessionEvent},
    session_index::SessionIndex,
    OrchestrationConfig,
};
use futures::{future::BoxFuture, stream::FuturesUnordered, StreamExt};
use reqwest::header::HeaderValue;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant, SystemTime},
};
use tokio::sync::mpsc;

mod control;
mod discovery;
mod lifecycle;

fn digest(value: &impl Serialize) -> String {
    let mut canonical = serde_json::to_value(value).expect("serializable identity");
    canonical.sort_all_objects();
    format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&canonical).unwrap())
    )
}

fn required_text<'a>(value: &'a Value, field: &str) -> Result<&'a str, ControlError> {
    value[field]
        .as_str()
        .ok_or_else(|| ControlError::Rejected(format!("{field} required")))
}

fn read_task(value: &Value, caller: &str) -> Result<SessionIdentity, ControlError> {
    Ok(SessionIdentity {
        caller_id: caller.into(),
        session_id: required_text(value, "session_id")?.into(),
        incarnation: required_text(value, "incarnation")?.into(),
    })
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct IntentId {
    task: SessionIdentity,
    id: String,
}

#[derive(Default)]
struct Intent {
    fingerprint: String,
    snapshot_revision: u64,
    known_scope: Vec<Value>,
    admission_gaps: Vec<String>,
    jobs: Vec<Job>,
    expires: Option<Instant>,
    released: bool,
    request_triggered: bool,
    token_bytes: usize,
}

struct EventReceipt {
    fingerprint: String,
    data: Option<Value>,
    expires: Instant,
}

#[derive(Default)]
struct Owner {
    prefetch_backoff_until: Option<Instant>,
    caps: Option<Capabilities>,
    available: bool,
    discovery: Option<Instant>,
    discovering: bool,
}

enum Poll {
    Discovery(String, Result<Capabilities, String>),
    Action(IntentId, Box<Job>),
}

pub(crate) struct Actor {
    pub(crate) namespaces: crate::ingress::Namespaces,
    config: OrchestrationConfig,
    client: EngineClient,
    workers: Box<dyn Fn() -> Vec<String> + Send>,
    dropped_routes: Arc<AtomicU64>,
    index: SessionIndex,
    intents: BTreeMap<IntentId, Intent>,
    events: BTreeMap<IntentId, EventReceipt>,
    owners: BTreeMap<String, Owner>,
    busy: BTreeSet<String>,
    polls: FuturesUnordered<BoxFuture<'static, Poll>>,
    pending: Vec<(Vec<String>, Message)>,
    last_route: BTreeMap<SessionIdentity, BTreeMap<String, (String, Instant)>>,
    job_counter: u64,
    instance: String,
}

impl Actor {
    pub(crate) fn new(
        config: OrchestrationConfig,
        workers: Box<dyn Fn() -> Vec<String> + Send>,
        auth: Option<HeaderValue>,
        dropped_routes: Arc<AtomicU64>,
    ) -> Result<Self, reqwest::Error> {
        Ok(Self {
            client: EngineClient::new(config.rpc_timeout_ms, config.max_engine_bytes, auth)?,
            namespaces: Default::default(),
            index: SessionIndex::new(config.limits.clone()),
            config,
            workers,
            dropped_routes,
            intents: BTreeMap::new(),
            events: BTreeMap::new(),
            owners: BTreeMap::new(),
            busy: BTreeSet::new(),
            polls: FuturesUnordered::new(),
            pending: Vec::new(),
            last_route: BTreeMap::new(),
            job_counter: 0,
            instance: format!(
                "{:x}",
                SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ),
        })
    }

    pub(crate) async fn run(mut self, mut rx: mpsc::Receiver<Message>) {
        let mut tick = tokio::time::interval(Duration::from_millis(self.config.poll_ms));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                message = rx.recv() => match message {
                    Some(message) => self.receive(message),
                    None => break,
                },
                Some(poll) = self.polls.next(), if !self.polls.is_empty() => {
                    self.complete(poll);
                    self.resume_pending();
                    self.reap(false);
                    self.dispatch();
                }
                _ = tick.tick() => self.pump(),
            }
        }
    }

    fn task(&self, value: &Value) -> Result<SessionIdentity, ControlError> {
        read_task(value.get("task").unwrap_or(value), &self.config.caller_id)
    }

    fn receive(&mut self, message: Message) {
        let workers = match &message {
            Message::Routed {
                context,
                tokens: Some(_),
                worker,
                ..
            } if self
                .index
                .session_revision(&context.task(&self.config.caller_id))
                .is_some() =>
            {
                self.candidates(Some(worker))
            }
            Message::Api(value, _) => {
                if let Err(reason) = validate_input(value) {
                    if let Message::Api(_, reply) = message {
                        let _ = reply.send(Err(ControlError::InvalidPayload(reason)));
                    }
                    return;
                }
                let discover = match tag(&value["kind"]) {
                    Some(ControlKind::Submit) => true,
                    Some(ControlKind::SessionEvent) => matches!(
                        tag(&value["event"]),
                        Some(
                            SessionEvent::RequestObserved
                                | SessionEvent::Prepare
                                | SessionEvent::Resume
                        )
                    ),
                    _ => false,
                };
                let new_intent = self.task(value).is_ok_and(|task| {
                    let id = value["message_id"]
                        .as_str()
                        .or_else(|| value["event_id"].as_str())
                        .unwrap_or("");
                    let key = IntentId {
                        task,
                        id: id.into(),
                    };
                    self.index.session_revision(&key.task).is_some()
                        && !self.intents.contains_key(&key)
                        && !self.events.contains_key(&key)
                });
                if discover && new_intent {
                    self.candidates(value["worker_url"].as_str())
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        };
        if !workers.iter().any(|url| self.caps(url).is_some()) {
            for url in &workers {
                self.discover(url, Duration::from_millis(self.config.poll_ms));
            }
            if !self.discovery_ready(&workers) {
                if self.pending.len() < self.config.queue_capacity {
                    self.pending.push((workers, message));
                } else {
                    match message {
                        Message::Api(_, reply) => {
                            let _ = reply.send(Err(ControlError::Capacity(
                                "orchestration wait queue full".into(),
                            )));
                        }
                        Message::Routed { .. } => {
                            self.dropped_routes.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                return;
            }
        }
        self.apply_message(message);
    }

    fn resume_pending(&mut self) {
        for (workers, message) in std::mem::take(&mut self.pending) {
            if matches!(&message, Message::Api(_, reply) if reply.is_closed()) {
                continue;
            }
            if self.discovery_ready(&workers) {
                self.apply_message(message);
            } else {
                self.pending.push((workers, message));
            }
        }
    }

    fn apply_message(&mut self, message: Message) {
        match message {
            Message::Api(value, reply) => {
                let _ = reply.send(self.apply(&value));
            }
            Message::Routed {
                context,
                tokens,
                original_end,
                salt,
                worker,
                observed_at,
                prefetch_end,
            } => {
                let task = context.task(&self.config.caller_id);
                if self.index.session_revision(&task).is_none()
                    || self
                        .last_route
                        .get(&task)
                        .and_then(|routes| routes.get(&context.branch_id))
                        .is_some_and(|(_, at)| *at > observed_at)
                {
                    return;
                }
                let branch = context.branch_id.clone();
                let request = context.request();
                let associated = tokens.is_some_and(|tokens| {
                    self.record(*context, original_end, tokens, salt, &worker)
                        .is_ok()
                });
                if !associated {
                    return;
                }
                self.changed_route(&task, branch, &worker, observed_at);
                let backed_off = self
                    .owners
                    .get(&worker)
                    .and_then(|owner| owner.prefetch_backoff_until)
                    .is_some_and(|until| Instant::now() < until);
                if let Some(end) =
                    prefetch_end.filter(|_| !backed_off && observed_at.elapsed() < self.ttl())
                {
                    let id = IntentId {
                        task,
                        id: format!(
                            "route-{}",
                            digest(&(&request.request_id, &request.incarnation, &worker))
                        ),
                    };
                    let command = json!({
                        "action": Action::Prefetch,
                        "worker_url": worker,
                        "allow_partial": true,
                        "target": {
                            "kind": "request",
                            "request_id": request.request_id,
                            "request_incarnation": request.incarnation,
                        },
                    });
                    if let Err(reason) = self.submit(&command, &id, Some(end)) {
                        tracing::debug!(?reason, "request prefetch unavailable");
                    }
                }
            }
        }
        self.reap(false);
        self.dispatch();
    }

    fn dispatch(&mut self) {
        let interval = Duration::from_millis(self.config.poll_ms);
        let mut next = BTreeMap::<_, (&IntentId, &mut Job)>::new();
        for (id, intent) in &mut self.intents {
            for job in &mut intent.jobs {
                if self.busy.contains(&job.url)
                    || !job.needs_poll()
                    || job
                        .last_polled
                        .is_some_and(|last| last.elapsed() < interval)
                {
                    continue;
                }
                match next.entry(job.url.clone()) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert((id, job));
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot)
                        if job.last_polled < slot.get().1.last_polled =>
                    {
                        slot.insert((id, job));
                    }
                    _ => {}
                }
            }
        }
        for (url, (id, job)) in next {
            self.busy.insert(url);
            job.last_polled = Some(Instant::now());
            let client = self.client.clone();
            let caller = self.config.caller_id.clone();
            let id = id.clone();
            let mut job = Box::new(job.clone());
            self.polls.push(Box::pin(async move {
                job.last_error = job.advance(&client, &caller).await.err();
                Poll::Action(id, job)
            }));
        }
    }

    fn complete(&mut self, poll: Poll) {
        match poll {
            Poll::Discovery(url, caps) => self.discovered(url, caps),
            Poll::Action(id, job) => self.complete_action(id, *job),
        }
    }

    fn complete_action(&mut self, id: IntentId, mut job: Job) {
        self.busy.remove(&job.url);
        let Some(current) = self
            .intents
            .get_mut(&id)
            .and_then(|intent| intent.jobs.iter_mut().find(|other| other.id == job.id))
        else {
            return;
        };
        if current.owner_lost {
            return;
        }
        if let Some(owner) = self.owners.get_mut(&job.url) {
            owner.observe(current, &job, self.config.poll_ms);
        }
        job.cancel_requested |= current.cancel_requested;
        let released = job.released_revision.map(|_| job.clone());
        *current = job;
        if let Some(release) = released {
            for intent in self.intents.values_mut() {
                for related_job in &mut intent.jobs {
                    if related_job.id != release.id
                        && related_job.matches_claim(&release)
                        && related_job.claim_revision()
                            <= release.released_revision.unwrap_or_default()
                    {
                        related_job.released_revision = release.released_revision;
                        related_job.claim = release.claim.clone();
                    }
                }
                intent.released |= !intent.jobs.is_empty()
                    && intent
                        .jobs
                        .iter()
                        .all(|job| job.released_revision.is_some());
            }
        }
    }

    fn ttl(&self) -> Duration {
        Duration::from_millis(self.config.operation_ttl_ms)
    }

    fn reap(&mut self, under_pressure: bool) {
        let now = Instant::now();
        let ttl = self.ttl();
        self.intents.retain(|_, intent| {
            for job in &mut intent.jobs {
                if job.claim_id().is_none() && !job.done() && job.deadline <= now {
                    job.cancel_requested = true;
                }
            }
            if intent.jobs.iter().all(Job::done) {
                let expiry = *intent.expires.get_or_insert(now + ttl);
                return expiry > now && !(under_pressure && intent.request_triggered);
            }
            true
        });
        self.events.retain(|key, event| {
            event.expires > now || (event.data.is_none() && self.intents.contains_key(key))
        });
    }

    fn pump(&mut self) {
        self.reap(false);
        self.refresh_owners();
        self.dispatch();
    }
}

#[cfg(test)]
pub(crate) fn test_config() -> OrchestrationConfig {
    serde_json::from_value(json!({
        "caller_id": "test",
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

#[cfg(test)]
mod backoff_tests;
