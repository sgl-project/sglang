// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Session revisions, idempotent event receipts and request associations.

use super::{digest, read_task, required_text, Actor, EventReceipt, IntentId};
use crate::{
    ingress::{ControlError, KvContext},
    models::SessionIdentity,
    protocol::{tag, SessionEvent},
    session_index::{Association, RequestIdentity},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeSet, time::Instant};

fn read_request(value: &Value) -> Result<RequestIdentity, ControlError> {
    Ok(RequestIdentity {
        request_id: required_text(value, "request_id")?.into(),
        incarnation: required_text(value, "request_incarnation")?.into(),
    })
}

impl Actor {
    pub(super) fn event(&mut self, value: &Value, key: &IntentId) -> Result<Value, ControlError> {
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
        let creates_intent = matches!(event, SessionEvent::Prepare | SessionEvent::Resume);
        let data = self.apply_event(event, value, key, revision)?;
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

    fn apply_event(
        &mut self,
        event: SessionEvent,
        value: &Value,
        key: &IntentId,
        revision: u64,
    ) -> Result<Value, ControlError> {
        let task = &key.task;
        Ok(match event {
            SessionEvent::TaskStarted => {
                let parent = value
                    .get("parent")
                    .map(|parent| read_task(parent, &self.config.caller_id))
                    .transpose()?;
                self.index.start_session(task.clone(), parent, revision)?;
                json!({"state": "active", "lifecycle": "explicit"})
            }
            SessionEvent::TaskFinished | SessionEvent::TaskCancelled => {
                self.finish_task(task, revision, value["cascade"] == true)?
            }
            SessionEvent::RequestObserved => {
                self.observe_request(task, revision, value)?;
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
                let data = self.submit(value, key, None)?;
                self.index.advance_revision(task, revision)?;
                data
            }
        })
    }

    fn finish_task(
        &mut self,
        task: &SessionIdentity,
        revision: u64,
        cascade: bool,
    ) -> Result<Value, ControlError> {
        let tasks = self.index.finish(task, revision, cascade)?;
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
        let claims: Vec<_> = claims
            .into_iter()
            .map(|(task, claim)| json!({"task": task, "claim_id": claim}))
            .collect();
        Ok(json!({
            "state": "cleanup_requested",
            "tasks": tasks,
            "intents": intents,
            "claims": claims,
            "quiescent": intents.is_empty(),
        }))
    }

    fn observe_request(
        &mut self,
        task: &SessionIdentity,
        revision: u64,
        value: &Value,
    ) -> Result<(), ControlError> {
        let tokens: Vec<u32> = Vec::deserialize(&value["input_ids"])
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
        Ok(())
    }

    pub(super) fn record(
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

    pub(super) fn changed_route(
        &mut self,
        task: &SessionIdentity,
        branch: String,
        worker: &str,
        at: Instant,
    ) {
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
}
