// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::{
    client::{Capabilities, EngineClient},
    engine_job::Job,
    ingress::{ControlError, KvContext, Message},
    models::{PrefixTarget, SessionIdentity},
    protocol::{
        tag, valid_tier, validate_action_payload, Action, ControlKind, OperationStatus, PinMode,
        SessionEvent, MAX_INTEGER, MAX_SCOPE_TOKENS, MAX_TIME_MS, MAX_TTL_SECONDS,
    },
    session_index::{Association, RequestIdentity, SessionIndex},
    OrchestrationConfig,
};
use futures::{future::BoxFuture, stream::FuturesUnordered, StreamExt};
use reqwest::header::HeaderValue;
use serde::{Deserialize, Serialize};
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

const IDLE_CAPABILITY_POLL_INTERVAL: Duration = Duration::from_secs(1);
const CAPABILITY_REFRESH_INTERVAL: Duration = Duration::from_secs(2);

fn prefetch_backoff(poll_ms: u64) -> Duration {
    Duration::from_millis(poll_ms.saturating_mul(4).clamp(100, 1000))
}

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

fn read_request(value: &Value) -> Result<RequestIdentity, ControlError> {
    Ok(RequestIdentity {
        request_id: required_text(value, "request_id")?.into(),
        incarnation: required_text(value, "request_incarnation")?.into(),
    })
}

fn validate_input(value: &Value) -> Result<(), String> {
    if value
        .get("ttl_ms")
        .is_some_and(|v| v.as_u64().is_none_or(|n| n > MAX_TIME_MS))
    {
        return Err("ttl_ms requires an integer in 0..86400000".into());
    }
    if value.get("delay_ms").is_some() {
        return Err("send prepare when the prefetch should start".into());
    }
    for key in ["revision", "branch_revision"] {
        if value
            .get(key)
            .is_some_and(|n| n.as_u64().is_none_or(|n| n > MAX_INTEGER))
        {
            return Err(format!("{key} exceeds the safe integer domain"));
        }
    }
    // Leave a representable successor for closing a session or releasing a PIN.
    if value["revision"].as_u64() == Some(MAX_INTEGER) {
        let needs_finish = tag(&value["kind"]) == Some(ControlKind::SessionEvent)
            && !matches!(
                tag(&value["event"]),
                Some(SessionEvent::TaskFinished | SessionEvent::TaskCancelled)
            );
        let needs_release = tag(&value["action"]) == Some(Action::Pin)
            && tag(&value["mode"]) != Some(PinMode::Release);
        if needs_finish || needs_release {
            return Err("revision leaves no room for cleanup".into());
        }
    }
    let ttl = &value["ttl_seconds"];
    if !ttl.is_null()
        && ttl
            .as_f64()
            .is_none_or(|n| !(n > 0.0 && n <= MAX_TTL_SECONDS))
    {
        return Err("invalid ttl_seconds".into());
    }
    let priority = &value["priority"];
    if !priority.is_null() && i32::deserialize(priority).is_err() {
        return Err("invalid priority".into());
    }
    for tokens in [
        value.get("input_ids"),
        value.get("target").and_then(|v| v.get("token_ids")),
    ]
    .into_iter()
    .flatten()
    .filter(|v| !v.is_null())
    {
        let tokens = tokens.as_array().ok_or("tokens must be a flat array")?;
        if tokens.len() > MAX_SCOPE_TOKENS
            || tokens
                .iter()
                .any(|token| token.as_u64().is_none_or(|n| n > u32::MAX as u64))
        {
            return Err("token capacity/type violation".into());
        }
    }
    Ok(())
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct IntentId {
    task: SessionIdentity,
    id: String,
}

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

    fn candidates(&self, preferred: Option<&str>) -> Vec<String> {
        let workers = (self.workers)();
        match preferred {
            Some(url) => workers
                .into_iter()
                .filter(|worker| worker == url)
                .take(1)
                .collect(),
            None => workers.into_iter().take(self.config.max_workers).collect(),
        }
    }

    fn caps(&self, url: &str) -> Option<&Capabilities> {
        let owner = self.owners.get(url)?;
        owner.caps.as_ref().filter(|_| owner.available)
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

    fn discovery_ready(&self, workers: &[String]) -> bool {
        workers.iter().any(|url| self.caps(url).is_some())
            || workers
                .iter()
                .all(|url| self.owners.get(url).is_none_or(|owner| !owner.discovering))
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

    fn discover(&mut self, url: &str, interval: Duration) {
        if !self.owners.contains_key(url) && self.owners.len() >= self.config.max_workers {
            let Some(idle) = self
                .owners
                .iter()
                .find(|(other, owner)| {
                    !owner.discovering
                        && !self.busy.contains(*other)
                        && !self.intents.values().any(|intent| {
                            intent
                                .jobs
                                .iter()
                                .any(|job| &job.url == *other && !job.done())
                        })
                })
                .map(|(url, _)| url.clone())
            else {
                return;
            };
            self.owners.remove(&idle);
            self.namespaces.write().unwrap().remove(&idle);
        }
        let owner = self.owners.entry(url.into()).or_default();
        if owner.discovering
            || owner
                .discovery
                .is_some_and(|last| last.elapsed() < interval)
        {
            return;
        }
        owner.discovering = true;
        owner.discovery = Some(Instant::now());
        let client = self.client.clone();
        let url = url.to_owned();
        self.polls.push(Box::pin(async move {
            let caps = client.capabilities(&url).await;
            Poll::Discovery(url, caps)
        }));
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
            Poll::Discovery(url, caps) => {
                let owner = self.owners.get_mut(&url).expect("discovery owner");
                owner.discovering = false;
                owner.available = caps.is_ok();
                if let Ok(caps) = caps {
                    if owner.caps.as_ref().map(|previous| &previous.epoch) != Some(&caps.epoch) {
                        owner.prefetch_backoff_until = None;
                        for job in self
                            .intents
                            .values_mut()
                            .flat_map(|intent| &mut intent.jobs)
                        {
                            if job.url == url && job.caps.epoch != caps.epoch {
                                job.mark_owner_lost();
                            }
                        }
                    }
                    let mut namespaces = self.namespaces.write().unwrap();
                    if let Some(namespace) = &caps.key_namespace {
                        namespaces.insert(url, namespace.clone());
                    } else {
                        namespaces.remove(&url);
                    }
                    owner.caps = Some(caps);
                }
            }
            Poll::Action(id, job) => {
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
                    // A new, identity-checked receipt already proves the current
                    // epoch. Errors and cached receipts must not delay recovery.
                    if owner.available
                        && job.last_error.is_none()
                        && !Arc::ptr_eq(&current.receipt, &job.receipt)
                        && owner
                            .caps
                            .as_ref()
                            .is_some_and(|caps| caps.epoch == job.caps.epoch)
                    {
                        owner.discovery = Some(Instant::now());
                    }
                    if job.action == Action::Prefetch && job.done() {
                        let update = &job.receipt["update"];
                        match (job.status, update["code"].as_str()) {
                            (
                                Some(OperationStatus::Deferred),
                                Some("queue_pressure" | "capacity"),
                            ) => {
                                owner.prefetch_backoff_until =
                                    Some(Instant::now() + prefetch_backoff(self.config.poll_ms));
                            }
                            (Some(OperationStatus::Completed | OperationStatus::Partial), _) => {
                                owner.prefetch_backoff_until = None
                            }
                            _ => {}
                        }
                    }
                }
                let mut job = *job;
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
        let active: BTreeSet<_> = self
            .intents
            .values()
            .flat_map(|intent| &intent.jobs)
            .filter(|job| !job.done())
            .map(|job| job.url.clone())
            .collect();
        let interval = Duration::from_millis(self.config.poll_ms);
        for url in self.candidates(None) {
            if !active.contains(&url) {
                let idle = if self.caps(&url).is_some() {
                    CAPABILITY_REFRESH_INTERVAL
                } else {
                    IDLE_CAPABILITY_POLL_INTERVAL
                };
                self.discover(&url, interval.max(idle));
            }
        }
        for url in active {
            // Capabilities RPCs run on the Engine scheduler. Keep fast polls for discovery and recovery.
            let retry = if self.caps(&url).is_some() {
                interval.max(CAPABILITY_REFRESH_INTERVAL)
            } else {
                interval
            };
            self.discover(&url, retry);
        }
        self.dispatch();
    }

    fn record(
        &mut self,
        context: KvContext,
        original_end: usize,
        tokens: Vec<u32>,
        salt: Option<String>,
        worker: &str,
    ) -> Result<(), ControlError> {
        let caps = self
            .owners
            .get(worker)
            .filter(|owner| owner.available)
            .and_then(|owner| owner.caps.as_ref())
            .ok_or("worker capabilities unknown")?;
        let mut compatibility = caps.compatibility.clone();
        compatibility.cache_salt = salt;
        self.index
            .associate_for_worker(
                Association {
                    session: context.task(&self.config.caller_id),
                    session_revision: context.revision,
                    branch_revision: context.branch_revision,
                    request: Some(context.request()),
                    branch_id: context.branch_id,
                    compatibility,
                    tokens,
                    original_end: original_end as u64,
                },
                caps.hash_namespace(),
            )
            .map_err(ControlError::from)
    }

    fn changed_route(&mut self, task: &SessionIdentity, branch: String, worker: &str, at: Instant) {
        let old = self
            .last_route
            .entry(task.clone())
            .or_default()
            .insert(branch.clone(), (worker.into(), at));
        if old.is_some_and(|(url, _)| url == worker) {
            return;
        }
        for (id, intent) in &mut self.intents {
            if &id.task == task {
                for job in &mut intent.jobs {
                    if job.branch.as_ref() == Some(&branch) && job.url != worker && !job.done() {
                        job.cancel_requested = true;
                    }
                }
                intent.released |=
                    !intent.jobs.is_empty() && intent.jobs.iter().all(|job| job.cancel_requested);
            }
        }
    }

    fn apply(&mut self, value: &Value) -> Result<Value, ControlError> {
        let kind = tag(&value["kind"]).ok_or("unsupported Router control kind")?;
        if matches!(kind, ControlKind::Capabilities | ControlKind::Feedback) {
            let owners: Vec<_> = self
                .owners
                .iter()
                .filter_map(|(url, owner)| {
                    let caps = owner.caps.as_ref()?;
                    let mut entry = json!({
                        "worker_url": url,
                        "engine_id": caps.engine_id,
                        "engine_epoch": caps.epoch,
                        "cache_generation": caps.generation,
                        "discovery_available": owner.available,
                    });
                    if kind == ControlKind::Capabilities && owner.available {
                        entry["namespace"] = json!(caps.compatibility.namespace);
                        entry["public_protocol"] = caps.public.as_ref().clone();
                    }
                    Some(entry)
                })
                .collect();
            return Ok(if kind == ControlKind::Feedback {
                json!({"owners": owners})
            } else {
                json!({
                    "enabled": true,
                    "caller_id": self.config.caller_id,
                    "engine_session_required": false,
                    "lifecycle": "explicit",
                    "owners": owners,
                    "dropped_route_events": self.dropped_routes.load(Ordering::Relaxed),
                    "index": format!("{:?}", self.index.usage()),
                })
            });
        }
        let id = required_text(
            value,
            if kind == ControlKind::SessionEvent {
                "event_id"
            } else {
                "message_id"
            },
        )?;
        if id.is_empty() || id.len() > self.config.limits.max_identifier_bytes {
            return Err("message_id/event_id outside identifier budget".into());
        }
        self.reap(false);
        let key = IntentId {
            task: self.task(value)?,
            id: id.into(),
        };
        match kind {
            ControlKind::Query | ControlKind::Cancel => {
                let intent = self.intents.get_mut(&key).ok_or_else(|| {
                    if self.index.session_revision(&key.task).is_none() {
                        "task_started required"
                    } else {
                        "unknown intent"
                    }
                })?;
                if kind == ControlKind::Cancel {
                    Self::cancel(intent);
                } else {
                    for job in &mut intent.jobs {
                        job.request_claim_refresh();
                    }
                }
                Ok(Self::intent_view(&key, intent))
            }
            ControlKind::Submit => self.submit(value, &key, None),
            ControlKind::SessionEvent => self.event(value, &key),
            _ => Err("unsupported Router control kind".into()),
        }
    }

    fn cancel(intent: &mut Intent) {
        intent.released = true;
        for job in &mut intent.jobs {
            if !job.done() {
                job.cancel_requested = true;
            }
        }
    }

    fn event(&mut self, value: &Value, key: &IntentId) -> Result<Value, ControlError> {
        let task = &key.task;
        let event = tag(&value["event"]).ok_or("unsupported lifecycle signal")?;
        let fingerprint = digest(value);
        if let Some(receipt) = self.events.get(key) {
            if receipt.fingerprint != fingerprint {
                return Err(ControlError::Conflict("event ID payload conflict".into()));
            }
            if event == SessionEvent::TaskStarted && self.index.session_revision(task).is_none() {
                return Ok(json!({"state": "inactive"}));
            }
            return Ok(receipt.data.clone().unwrap_or_else(|| {
                self.intents
                    .get(key)
                    .map_or(json!({"state": "expired"}), |intent| {
                        Self::intent_view(key, intent)
                    })
            }));
        }
        if self.intents.contains_key(key) {
            return Err(ControlError::Conflict(
                "event ID conflicts with an intent".into(),
            ));
        }
        let revision = value["revision"].as_u64().ok_or("revision required")?;
        let closing = matches!(
            event,
            SessionEvent::TaskFinished | SessionEvent::TaskCancelled
        );
        if event != SessionEvent::TaskStarted && self.index.session_revision(task).is_none() {
            return Err("task_started required".into());
        }
        let budget = self
            .config
            .queue_capacity
            .saturating_add(self.config.max_operations)
            .saturating_add(self.config.limits.max_sessions);
        if !closing && self.events.len() >= budget {
            return Err(ControlError::Capacity("lifecycle receipt capacity".into()));
        }
        let mut creates_intent = false;
        let data = match event {
            SessionEvent::TaskStarted => {
                let parent = value
                    .get("parent")
                    .map(|p| read_task(p, &self.config.caller_id))
                    .transpose()?;
                self.index.start_session(task.clone(), parent, revision)?;
                json!({"state": "active", "lifecycle": "explicit"})
            }
            SessionEvent::TaskFinished | SessionEvent::TaskCancelled => {
                let tasks = self
                    .index
                    .finish(task, revision, value["cascade"] == true)?;
                let mut claims = BTreeSet::new();
                let mut intents = Vec::new();
                for ended in &tasks {
                    self.last_route.remove(ended);
                }
                for (id, intent) in self
                    .intents
                    .iter_mut()
                    .filter(|(id, _)| tasks.contains(&id.task))
                {
                    if intent.jobs.iter().any(|job| !job.done()) {
                        intents.push(json!({"task": id.task, "intent_id": id.id}));
                    }
                    for job in intent.jobs.iter().filter(|job| !job.done()) {
                        if let Some(claim) = job.claim_id() {
                            claims.insert((&id.task, claim.to_owned()));
                        }
                    }
                    Self::cancel(intent);
                }
                json!({
                    "state": "cleanup_requested",
                    "tasks": tasks,
                    "intents": intents,
                    "claims": claims.into_iter().map(|(task, claim)| json!({"task": task, "claim_id": claim})).collect::<Vec<_>>(),
                    "quiescent": intents.is_empty(),
                })
            }
            SessionEvent::RequestObserved => {
                let tokens: Vec<u32> = serde_json::from_value(value["input_ids"].clone())
                    .map_err(|error| ControlError::Rejected(error.to_string()))?;
                let context = KvContext {
                    session_id: task.session_id.clone(),
                    incarnation: task.incarnation.clone(),
                    branch_id: required_text(value, "branch_id")?.into(),
                    revision,
                    branch_revision: value["branch_revision"]
                        .as_u64()
                        .ok_or("branch_revision required")?,
                    request_id: required_text(value, "request_id")?.into(),
                    request_incarnation: required_text(value, "request_incarnation")?.into(),
                };
                let worker = required_text(value, "worker_url")?;
                let branch = context.branch_id.clone();
                self.record(
                    context,
                    tokens.len(),
                    tokens,
                    value["cache_salt"].as_str().map(str::to_owned),
                    worker,
                )?;
                self.changed_route(task, branch, worker, Instant::now());
                json!({"state": "associated"})
            }
            SessionEvent::RequestFinished => {
                self.index
                    .forget_request(task, &read_request(value)?, revision)?;
                json!({"state": "request_unbound", "task_state": "active"})
            }
            SessionEvent::Prepare | SessionEvent::Resume => {
                if self
                    .index
                    .session_revision(task)
                    .is_some_and(|current| revision <= current)
                {
                    return Err("stale lifecycle revision".into());
                }
                let mut command = value.clone();
                command["action"] = json!(Action::Prefetch);
                creates_intent = true;
                let data = self.submit(&command, key, None)?;
                self.index.advance_revision(task, revision)?;
                data
            }
        };
        if self.events.len() >= budget {
            if let Some((oldest, _)) = self
                .events
                .iter()
                .filter(|(_, event)| event.data.is_some())
                .min_by_key(|(_, event)| event.expires)
            {
                let oldest = oldest.clone();
                self.events.remove(&oldest);
            }
        }
        self.events.insert(
            key.clone(),
            EventReceipt {
                fingerprint,
                data: (!creates_intent).then(|| data.clone()),
                expires: Instant::now() + self.ttl(),
            },
        );
        Ok(data)
    }

    fn submit(
        &mut self,
        value: &Value,
        key: &IntentId,
        request_end: Option<usize>,
    ) -> Result<Value, ControlError> {
        let fingerprint = digest(value);
        if let Some(intent) = self.intents.get(key) {
            return if intent.fingerprint == fingerprint {
                Ok(Self::intent_view(key, intent))
            } else {
                Err(ControlError::Conflict("message ID payload conflict".into()))
            };
        }
        if self.events.contains_key(key) {
            return Err(ControlError::Conflict(
                "message ID conflicts with a retained event".into(),
            ));
        }
        if self.intents.len() >= self.config.max_operations {
            self.reap(true);
        }
        let task = &key.task;
        let snapshot_revision = self
            .index
            .session_revision(task)
            .ok_or("task_started required")?;
        if self.intents.len() >= self.config.max_operations {
            return Err(ControlError::Capacity("operation capacity".into()));
        }
        let action = tag(&value["action"]).ok_or("unsupported action")?;
        let pin = action == Action::Pin;
        if pin {
            tag::<PinMode>(&value["mode"]).ok_or("invalid PIN mode")?;
            let claim = required_text(value, "claim_id")?;
            if claim.is_empty() || claim.len() > self.config.limits.max_identifier_bytes {
                return Err("invalid PIN claim".into());
            }
        }
        for &field in if pin {
            &["location"][..]
        } else {
            &["source", "destination"]
        } {
            let location = &value[field];
            if !location.is_null()
                && (!location.is_object()
                    || location
                        .get("tier")
                        .is_some_and(|tier| !tier.as_str().is_some_and(valid_tier)))
            {
                return Err(ControlError::Rejected(format!("invalid {field} location")));
            }
        }

        let scopes = self.index.resolve(task, &value["target"])?;
        let mut workers = self.candidates(value["worker_url"].as_str());

        let deadline = Instant::now()
            + Duration::from_millis(
                value["ttl_ms"]
                    .as_u64()
                    .unwrap_or(self.config.operation_ttl_ms)
                    .min(self.config.operation_ttl_ms),
            );
        let mut intent = Intent {
            fingerprint,
            snapshot_revision,
            known_scope: Vec::new(),
            admission_gaps: Vec::new(),
            jobs: Vec::new(),
            expires: None,
            released: false,
            request_triggered: request_end.is_some(),
            token_bytes: 0,
        };
        let mut seen = BTreeSet::new();
        for scope in scopes {
            let mut prefix = scope.target;
            // A caller-supplied digest has no recorded worker binding.
            if prefix.page_hashes.is_some() && prefix.key_namespace.is_none() {
                let url = required_text(value, "worker_url")?;
                prefix.key_namespace = self
                    .caps(url)
                    .and_then(Capabilities::hash_namespace)
                    .map(str::to_owned);
            }
            if let Some(end) = request_end {
                let page = prefix.compatibility.page_size;
                prefix.end_token = prefix.end_token.min(end as u64 / page * page);
                if prefix.end_token == 0 {
                    continue;
                }
                if let Some(tokens) = &mut prefix.token_ids {
                    tokens.truncate(prefix.end_token as usize);
                }
                if let Some(hashes) = &mut prefix.page_hashes {
                    hashes.truncate((prefix.end_token / page) as usize);
                }
            }
            intent.known_scope.push(json!({
                "branch": scope.branch,
                "end_token": prefix.end_token,
                "controlled_end": prefix.end_token,
                "original_end": scope.original_end,
            }));
            if pin {
                if let Some(hashes) = &mut prefix.page_hashes {
                    hashes.drain(..hashes.len() - 1);
                }
            }
            if !seen.insert(digest(&prefix)) {
                continue;
            }
            let claim = pin.then(|| {
                format!(
                    "claim-{}",
                    digest(&(&self.config.caller_id, task, &value["claim_id"], &prefix))
                )
            });
            let existing_owner = claim.as_deref().and_then(|claim| {
                self.intents
                    .values()
                    .flat_map(|intent| &intent.jobs)
                    .find(|job| job.claim_id() == Some(claim) && !job.done())
            });
            if let Some((preferred, _)) = scope
                .branch
                .as_ref()
                .and_then(|branch| self.last_route.get(task)?.get(branch))
            {
                workers.sort_by_key(|url| url != preferred);
            }
            let chosen = workers
                .iter()
                .filter_map(|url| self.caps(url).map(|caps| (url, caps)))
                .find_map(|(url, caps)| {
                    if !caps.compatible(&prefix)
                        || existing_owner
                            .is_some_and(|job| job.url != *url || job.caps.epoch != caps.epoch)
                    {
                        return None;
                    }
                    let pinned_tier =
                        existing_owner.and_then(|job| job.payload["location"]["tier"].as_str());
                    let payload =
                        self.payload(value, &prefix, caps, claim.as_deref(), pinned_tier)?;
                    Some((url, caps, payload))
                });
            let Some((url, caps, payload)) = chosen else {
                intent
                    .admission_gaps
                    .push("no healthy compatible executable worker".into());
                continue;
            };
            let url = url.clone();
            let caps = caps.clone();
            if !payload["target"].is_null() {
                intent.token_bytes += prefix.bytes();
            }
            validate_action_payload(action, &payload)
                .map_err(|error| ControlError::Rejected(format!("{error:?}")))?;
            self.job_counter += 1;
            let id = format!("router-{}-{}", self.instance, self.job_counter);
            let mut job = Job::new(id, url, caps, action, payload, deadline);
            job.branch = scope.branch;
            intent.jobs.push(job);
        }
        self.check_capacity(&intent)?;
        let view = if intent.request_triggered {
            Value::Null
        } else {
            Self::intent_view(key, &intent)
        };
        self.intents.insert(key.clone(), intent);
        Ok(view)
    }

    fn payload(
        &self,
        value: &Value,
        prefix: &PrefixTarget,
        caps: &Capabilities,
        claim: Option<&str>,
        pinned_tier: Option<&str>,
    ) -> Option<Value> {
        if let Some(claim_id) = claim {
            let requested = value["location"]["tier"].as_str();
            if requested
                .zip(pinned_tier)
                .is_some_and(|(requested, pinned)| requested != pinned)
            {
                return None;
            }
            let tier = caps.pin_tier(
                requested.or(pinned_tier),
                &[
                    (!value["ttl_seconds"].is_null()).then_some("eviction_exclusion"),
                    (!value["priority"].is_null()).then_some("eviction_priority"),
                    value["required_protection"].as_str(),
                ],
            )?;
            let mut payload = json!({
                "location": caps.bind_location(&value["location"], tier)?,
                "mode": value["mode"],
                "claim_id": claim_id,
                "revision": value["revision"],
                "ttl_seconds": value["ttl_seconds"],
            });
            if tag(&value["mode"]) == Some(PinMode::Acquire) || caps.hash_namespace().is_none() {
                payload["target"] = json!(prefix);
            }
            for field in ["priority", "required_protection"] {
                if !value[field].is_null() {
                    payload[field] = value[field].clone();
                }
            }
            Some(payload)
        } else {
            let (source, destination) = caps.prefetch_path(
                value["source"]["tier"].as_str(),
                value["destination"]["tier"].as_str(),
            )?;
            Some(json!({
                "target": prefix,
                "source": caps.bind_location(&value["source"], source)?,
                "destination": caps.bind_location(&value["destination"], destination)?,
                "allow_partial": value["allow_partial"].as_bool().unwrap_or(false),
                "timeout_ms": self.config.operation_ttl_ms,
            }))
        }
    }

    fn check_capacity(&mut self, planned: &Intent) -> Result<(), ControlError> {
        let limits = self.config.limits.clone();
        let max_operations = self.config.max_operations;
        let check = |intents: &BTreeMap<IntentId, Intent>| {
            let all = intents.values().chain(std::iter::once(planned));
            let jobs = all.clone().flat_map(|intent| &intent.jobs);
            let claims: BTreeSet<_> = jobs
                .clone()
                .filter(|job| !job.done())
                .filter_map(|job| job.claim_id().map(|id| (&job.url, &job.caps.epoch, id)))
                .collect();
            if claims.len() > limits.max_claims {
                return Err(ControlError::Capacity("claim capacity".into()));
            }
            if jobs.count() > max_operations
                || all
                    .clone()
                    .filter(|intent| intent.jobs.iter().any(|job| !job.done()))
                    .count()
                    > limits.max_intents
            {
                return Err(ControlError::Capacity("operation capacity".into()));
            }
            if all.map(|intent| intent.token_bytes).sum::<usize>() > limits.max_token_material_bytes
            {
                return Err(ControlError::Capacity(
                    "operation token material capacity".into(),
                ));
            }
            Ok(())
        };
        if check(&self.intents).is_ok() {
            return Ok(());
        }
        self.reap(true);
        check(&self.intents)
    }

    fn intent_view(id: &IntentId, intent: &Intent) -> Value {
        json!({
            "message_id": id.id,
            "task": id.task,
            "snapshot_revision": intent.snapshot_revision,
            "known_scope": intent.known_scope,
            "admission_gaps": intent.admission_gaps,
            "released": intent.released,
            "quiescent": intent.jobs.iter().all(Job::quiescent),
            "operations": intent.jobs.iter().map(Job::view).collect::<Vec<_>>(),
        })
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
