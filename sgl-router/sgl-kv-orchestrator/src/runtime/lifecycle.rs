// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Lifecycle revisions and passive inference observations.

use super::*;

impl Actor {
    pub(super) fn identity(&self, task: Task) -> SessionIdentity {
        SessionIdentity {
            caller_id: self.config.caller_id.clone(),
            session_id: task.session_id,
            incarnation: task.incarnation,
        }
    }

    pub(super) fn routed(&mut self, route: Route) -> Result<()> {
        let task = route.context.task(&self.config.caller_id);
        let domain = self.domain(&route.worker)?;
        let requirements = Requirements::default();
        let supports = |hint| {
            self.transport
                .select(&domain, hint, &route.worker, &requirements)
                .is_some()
        };
        let changed = self
            .index
            .associate(&task, &route, &domain, supports(Hint::Close))?;
        if changed {
            for ((owner, _), intent) in &mut self.operations {
                if owner != &task {
                    continue;
                }
                for job in &mut intent.jobs {
                    if job.branch.as_ref() == Some(&route.context.branch_id)
                        && ((job.worker != route.worker && job.action == Hint::Prefetch)
                            || job.domain != domain)
                    {
                        job.cancel();
                    }
                }
            }
        }
        let Some(end) = route
            .prefetch_end
            .filter(|_| route.observed_at.elapsed() < self.ttl())
        else {
            return Ok(());
        };
        let read = supports(Hint::Prefetch)
            && self
                .backoff
                .get(&domain)
                .is_none_or(|until| *until <= Instant::now());
        // A shared hit may need session membership even when there was no put.
        let attach = supports(Hint::Attach);
        let request = route.context.request();
        let fingerprint = digest(
            &serde_json::to_vec(&(&request.request_id, &request.incarnation, &route.worker))
                .map_err(|error| ControlError::InvalidPayload(error.to_string()))?,
        );
        let command = Request {
            worker_url: Some(route.worker),
            target: Some(Selector::Request(request)),
            ..Default::default()
        };
        for (enabled, label, action) in [
            (read, "route", Hint::Prefetch),
            (attach, "attach", Hint::Attach),
        ] {
            if enabled {
                let key = (task.clone(), format!("{label}-{fingerprint}"));
                self.submit(&key, &command, fingerprint.clone(), action, Some(end))?;
            }
        }
        Ok(())
    }

    pub(super) fn expire_sessions(&mut self, now: Instant) {
        self.retired.retain(|_, until| *until > now);
        let idle = Duration::from_millis(self.config.session_idle_ms);
        let expired: Vec<_> = self
            .index
            .active
            .iter()
            .filter(|(_, session)| now.duration_since(session.last_seen) >= idle)
            .map(|(task, _)| task.clone())
            .collect();
        for task in expired {
            if let Ok(ended) = self.index.finish(&task, MAX_INTEGER, false) {
                self.end_sessions(ended);
            }
        }
    }

    fn end_sessions(&mut self, ended: Vec<(SessionIdentity, Memberships)>) -> Value {
        let (tasks, receivers): (Vec<_>, Vec<_>) = ended.into_iter().unzip();
        let mut intents = Vec::new();
        let mut live = BTreeSet::new();
        for ((owner, id), intent) in &mut self.operations {
            if !tasks.contains(owner) || intent.settled() {
                continue;
            }
            for job in &mut intent.jobs {
                if let Some(claim) = job.claim.as_ref().filter(|_| job.live()) {
                    live.insert((owner.clone(), claim.id.clone()));
                }
                job.cancel();
            }
            intents.push(json!({"task": owner, "intent_id": id}));
        }
        let ttl = self.ttl();
        for (task, memberships) in tasks.iter().zip(receivers) {
            if self.retired.len() >= self.config.limits.max_sessions {
                if let Some(oldest) = self
                    .retired
                    .iter()
                    .min_by_key(|(_, at)| *at)
                    .map(|(id, _)| id.clone())
                {
                    self.retired.remove(&oldest);
                }
            }
            self.retired
                .insert(task.clone(), Instant::now() + self.ttl());
            if !memberships.is_empty() {
                let jobs = memberships
                    .into_iter()
                    .map(|(domain, worker)| Job::queued(worker, domain, Hint::Close, ttl))
                    .collect();
                let id = self.next_id();
                intents.push(json!({"task": task, "intent_id": id}));
                self.operations.insert(
                    (task.clone(), id),
                    Intent {
                        sequence: self.serial,
                        jobs,
                        automatic: true,
                        ..Intent::default()
                    },
                );
            }
        }
        let claims: Vec<_> = live
            .into_iter()
            .map(|(owner, id)| json!({"task": owner, "claim_id": id}))
            .collect();
        json!({
            "state": "cleanup_requested",
            "tasks": tasks,
            "claims": claims,
            "intents": intents,
            "quiescent": intents.is_empty()
        })
    }

    pub(super) fn event(
        &mut self,
        key: &Key,
        mut request: Request,
        fingerprint: String,
    ) -> Result<Value> {
        let event = request.event.ok_or("event required")?;
        let task = &key.0;
        let current = self.index.session_revision(task);
        let revision = request
            .revision
            .unwrap_or_else(|| current.map_or(0, |rev| rev + 1));
        let result = match event {
            SessionEvent::TaskStarted => {
                let parent = request.parent.map(|parent| self.identity(parent));
                self.index.start_session(task.clone(), parent, revision)?;
                json!({"state": "active", "lifecycle": "explicit"})
            }
            SessionEvent::RequestObserved => {
                let tokens = request.input_ids.take().ok_or("input_ids required")?;
                self.routed(Route {
                    context: crate::KvContext {
                        session_id: task.session_id.clone(),
                        incarnation: task.incarnation.clone(),
                        revision,
                        request_id: request.request_id.ok_or("request_id required")?,
                        request_incarnation: request
                            .request_incarnation
                            .ok_or("request_incarnation required")?,
                        branch_id: request.branch_id.ok_or("branch_id required")?,
                        branch_revision: request
                            .branch_revision
                            .ok_or("branch_revision required")?,
                    },
                    original_end: tokens.len(),
                    tokens,
                    salt: request.cache_salt,
                    worker: request.worker_url.ok_or("worker_url required")?,
                    observed_at: Instant::now(),
                    prefetch_end: None,
                })?;
                json!({"state": "associated"})
            }
            SessionEvent::RequestFinished => {
                self.index
                    .forget_request(task, &request.request_id()?, revision)?;
                json!({"state": "request_unbound", "task_state": "active"})
            }
            SessionEvent::TaskFinished | SessionEvent::TaskCancelled => {
                let ended = self.index.finish(task, revision, request.cascade)?;
                self.end_sessions(ended)
            }
            SessionEvent::Prepare
            | SessionEvent::Resume
            | SessionEvent::ToolWait
            | SessionEvent::RequestStarted => {
                if revision <= current.ok_or("task_started required")? || revision >= MAX_INTEGER {
                    return Err("stale lifecycle revision".into());
                }
                let hint = match event {
                    SessionEvent::ToolWait => Hint::SessionPin,
                    SessionEvent::RequestStarted => Hint::Unpin,
                    _ if matches!(request.target, Some(Selector::StoredSession)) => {
                        Hint::SessionPrefetch
                    }
                    _ => Hint::Prefetch,
                };
                if matches!(hint, Hint::SessionPin | Hint::Unpin) {
                    request.target = Some(Selector::StoredSession);
                }
                let data = self.submit(key, &request, fingerprint, hint, None)?;
                self.index.advance(task, revision)?;
                return Ok(data);
            }
        };
        if self.events.len() >= self.config.max_operations {
            if let Some(oldest) = self
                .events
                .iter()
                .min_by_key(|(_, ev)| ev.expires)
                .map(|(event_key, _)| event_key.clone())
            {
                self.events.remove(&oldest);
            }
        }
        self.events.insert(
            key.clone(),
            EventReceipt {
                fingerprint,
                data: result.clone(),
                expires: Instant::now() + self.ttl(),
            },
        );
        Ok(result)
    }
}

impl Request {
    fn request_id(&self) -> Result<RequestIdentity> {
        Ok(RequestIdentity {
            request_id: self.request_id.clone().ok_or("request_id required")?,
            incarnation: self
                .request_incarnation
                .clone()
                .ok_or("request_incarnation required")?,
        })
    }
}
