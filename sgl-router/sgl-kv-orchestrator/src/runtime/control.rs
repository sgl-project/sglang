// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Control dispatch, intent admission and per-prefix worker selection.

use super::{digest, required_text, Actor, Intent, IntentId};
use crate::{
    client::Capabilities,
    engine_job::Job,
    ingress::ControlError,
    models::{PrefixTarget, SessionIdentity},
    protocol::{tag, valid_tier, validate_action_payload, Action, ControlKind, PinMode},
    session_index::ResolvedPrefix,
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

impl Actor {
    pub(super) fn apply(&mut self, value: &Value) -> Result<Value, ControlError> {
        let kind = tag(&value["kind"]).ok_or("unsupported Router control kind")?;
        match kind {
            ControlKind::Capabilities | ControlKind::Feedback => Ok(self.owner_view(kind)),
            ControlKind::SessionEvent => {
                let key = self.intent_key(value, "event_id")?;
                self.event(value, &key)
            }
            ControlKind::Submit => {
                let key = self.intent_key(value, "message_id")?;
                self.submit(value, &key, None)
            }
            ControlKind::Query | ControlKind::Cancel => {
                let key = self.intent_key(value, "message_id")?;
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
        }
    }

    fn intent_key(&mut self, value: &Value, field: &str) -> Result<IntentId, ControlError> {
        let id = required_text(value, field)?;
        if id.is_empty() || id.len() > self.config.limits.max_identifier_bytes {
            return Err("message_id/event_id outside identifier budget".into());
        }
        self.reap(false);
        Ok(IntentId {
            task: self.task(value)?,
            id: id.into(),
        })
    }

    pub(super) fn cancel(intent: &mut Intent) {
        intent.released = true;
        for job in &mut intent.jobs {
            if !job.done() {
                job.cancel_requested = true;
            }
        }
    }

    pub(super) fn submit(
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
        let action = self.validate_action(value)?;
        let mut intent = Intent {
            fingerprint,
            snapshot_revision,
            request_triggered: request_end.is_some(),
            ..Intent::default()
        };
        self.plan_jobs(&mut intent, task, action, value, request_end)?;
        self.check_capacity(&intent)?;
        let view = if intent.request_triggered {
            Value::Null
        } else {
            Self::intent_view(key, &intent)
        };
        self.intents.insert(key.clone(), intent);
        Ok(view)
    }

    fn validate_action(&self, value: &Value) -> Result<Action, ControlError> {
        let action = if tag(&value["kind"]) == Some(ControlKind::SessionEvent) {
            Action::Prefetch
        } else {
            tag(&value["action"]).ok_or("unsupported action")?
        };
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

        Ok(action)
    }

    fn plan_jobs(
        &mut self,
        intent: &mut Intent,
        task: &SessionIdentity,
        action: Action,
        value: &Value,
        request_end: Option<usize>,
    ) -> Result<(), ControlError> {
        let scopes = self.index.resolve(task, &value["target"])?;
        let mut workers = self.candidates(value["worker_url"].as_str());

        let deadline = Instant::now()
            + Duration::from_millis(
                value["ttl_ms"]
                    .as_u64()
                    .unwrap_or(self.config.operation_ttl_ms)
                    .min(self.config.operation_ttl_ms),
            );
        let mut seen = BTreeSet::new();
        for mut scope in scopes {
            let prefix = &mut scope.target;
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
            if action == Action::Pin {
                if let Some(hashes) = &mut prefix.page_hashes {
                    hashes.drain(..hashes.len() - 1);
                }
            }
            if !seen.insert(digest(prefix)) {
                continue;
            }
            let chosen = self.choose_worker(value, task, action, &scope, &mut workers);
            let Some((url, caps, payload)) = chosen else {
                intent
                    .admission_gaps
                    .push("no healthy compatible executable worker".into());
                continue;
            };
            if !payload["target"].is_null() {
                intent.token_bytes += scope.target.bytes();
            }
            validate_action_payload(action, &payload)
                .map_err(|error| ControlError::Rejected(format!("{error:?}")))?;
            self.job_counter += 1;
            let id = format!("router-{}-{}", self.instance, self.job_counter);
            let mut job = Job::new(id, url, caps, action, payload, deadline);
            job.branch = scope.branch;
            intent.jobs.push(job);
        }
        Ok(())
    }

    fn choose_worker(
        &self,
        value: &Value,
        task: &SessionIdentity,
        action: Action,
        scope: &ResolvedPrefix,
        workers: &mut [String],
    ) -> Option<(String, Capabilities, Value)> {
        let prefix = &scope.target;
        let claim = (action == Action::Pin).then(|| {
            format!(
                "claim-{}",
                digest(&(&self.config.caller_id, task, &value["claim_id"], prefix))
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
        workers
            .iter()
            .filter_map(|url| self.caps(url).map(|caps| (url, caps)))
            .find_map(|(url, caps)| {
                if !caps.compatible(prefix)
                    || existing_owner
                        .is_some_and(|job| job.url != *url || job.caps.epoch != caps.epoch)
                {
                    return None;
                }
                let pinned_tier =
                    existing_owner.and_then(|job| job.payload["location"]["tier"].as_str());
                let payload = self.payload(value, prefix, caps, claim.as_deref(), pinned_tier)?;
                Some((url.clone(), caps.clone(), payload))
            })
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

    pub(super) fn intent_view(id: &IntentId, intent: &Intent) -> Value {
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
