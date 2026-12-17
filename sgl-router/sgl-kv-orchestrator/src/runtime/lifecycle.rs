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

    fn observe(
        &mut self,
        association: Association,
        worker: &str,
        domain: &Domain,
        at: Instant,
    ) -> Result<()> {
        let task = association.session.clone();
        let branch = association.branch_id.clone();
        let route = (task.clone(), branch.clone());
        if self
            .routes
            .get(&route)
            .is_some_and(|(_, _, last)| *last > at)
        {
            return Err("stale route".into());
        }
        self.index
            .associate_for_worker(association, Some(&domain.pool))?;
        self.last_seen.insert(task.clone(), at);
        if self
            .transport
            .select(domain, Hint::Close, worker, &Requirements::default())
            .is_some()
        {
            self.memberships
                .insert((task.clone(), domain.clone()), worker.into());
        }
        let old = self
            .routes
            .insert(route, (worker.into(), domain.clone(), at));
        if old.is_some_and(|(old_url, previous, _)| old_url != worker || previous != *domain) {
            for ((owner, _), intent) in &mut self.operations {
                if owner != &task {
                    continue;
                }
                for job in &mut intent.jobs {
                    if job.branch.as_ref() == Some(&branch)
                        && ((job.worker != worker && job.action == Hint::Prefetch)
                            || job.domain != *domain)
                    {
                        job.cancel();
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn routed(&mut self, route: Route) -> Result<()> {
        let Route {
            context,
            tokens,
            original_end,
            salt,
            worker,
            observed_at: at,
            prefetch_end,
        } = route;
        let task = context.task(&self.config.caller_id);
        let domain = self.domain(&worker)?;
        let request = context.request();
        self.observe(
            Association {
                session: task.clone(),
                session_revision: context.revision,
                branch_id: context.branch_id,
                branch_revision: context.branch_revision,
                request: Some(request.clone()),
                compatibility: domain.compatibility(salt),
                tokens,
                original_end: original_end as u64,
            },
            &worker,
            &domain,
            at,
        )?;
        let Some(end) = prefetch_end.filter(|_| at.elapsed() < self.ttl()) else {
            return Ok(());
        };
        let command = Request {
            worker_url: Some(worker.clone()),
            action: Some(Action::Prefetch),
            target: Some(Selector::Request {
                request_id: request.request_id.clone(),
                request_incarnation: request.incarnation.clone(),
            }),
            ..Default::default()
        };
        let fingerprint = digest(
            &serde_json::to_vec(&(&request.request_id, &request.incarnation, &worker))
                .map_err(|err| ControlError::InvalidPayload(err.to_string()))?,
        );
        if self
            .backoff
            .get(&domain)
            .is_none_or(|until| *until <= Instant::now())
            && self
                .transport
                .select(&domain, Hint::Prefetch, &worker, &command.requirements)
                .is_some()
        {
            self.submit(
                &(task.clone(), format!("route-{fingerprint}")),
                &command,
                fingerprint.clone(),
                Some(end),
                None,
            )?;
        }
        // An existing remote page may have been shared without another put.
        if self
            .transport
            .select(&domain, Hint::Attach, &worker, &command.requirements)
            .is_some()
        {
            self.submit(
                &(task, format!("attach-{fingerprint}")),
                &command,
                fingerprint,
                Some(end),
                Some(Hint::Attach),
            )?;
        }
        Ok(())
    }

    pub(super) fn expire_sessions(&mut self, now: Instant) {
        self.retired.retain(|_, until| *until > now);
        let idle = Duration::from_millis(self.config.session_idle_ms);
        let expired: Vec<_> = self
            .last_seen
            .iter()
            .filter(|(_, at)| now.duration_since(**at) >= idle)
            .map(|(task, _)| task.clone())
            .collect();
        for task in expired {
            if let Ok(ended) = self.index.finish(&task, MAX_INTEGER, false) {
                self.end_sessions(&ended);
            }
        }
    }

    fn end_sessions(&mut self, ended: &[SessionIdentity]) -> Vec<Value> {
        let mut intents = Vec::new();
        for ((owner, id), intent) in &mut self.operations {
            if ended.contains(owner) && !intent.settled() {
                for job in &mut intent.jobs {
                    job.cancel();
                }
                intents.push(json!({"task": owner, "intent_id": id}));
            }
        }
        self.routes.retain(|(owner, _), _| !ended.contains(owner));
        for task in ended {
            self.last_seen.remove(task);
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
            let mut jobs = Vec::new();
            let ttl = self.ttl();
            self.memberships.retain(|(owner, domain), worker| {
                if owner != task {
                    return true;
                }
                jobs.push(Job::queued(
                    worker.clone(),
                    domain.clone(),
                    Hint::Close,
                    ttl,
                ));
                false
            });
            if !jobs.is_empty() {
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
        intents
    }

    fn cleanup_receipt(&mut self, ended: &[SessionIdentity]) -> Value {
        let mut live = BTreeSet::new();
        for ((owner, _), intent) in &self.operations {
            if !ended.contains(owner) {
                continue;
            }
            for job in intent.jobs.iter().filter(|job| job.live()) {
                if let Some(claim) = &job.claim {
                    live.insert((owner, &claim.id));
                }
            }
        }
        let claims: Vec<_> = live
            .into_iter()
            .map(|(owner, id)| json!({"task": owner, "claim_id": id}))
            .collect();
        let intents = self.end_sessions(ended);
        json!({
            "state": "cleanup_requested",
            "tasks": ended,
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
                self.last_seen.insert(task.clone(), Instant::now());
                json!({"state": "active", "lifecycle": "explicit"})
            }
            SessionEvent::RequestObserved => {
                let tokens = request.input_ids.take().ok_or("input_ids required")?;
                let worker = request.worker_url.as_deref().ok_or("worker_url required")?;
                let domain = self.domain(worker)?;
                self.observe(
                    Association {
                        session: task.clone(),
                        session_revision: revision,
                        request: Some(request.request_id()?),
                        branch_id: request.branch_id.ok_or("branch_id required")?,
                        branch_revision: request
                            .branch_revision
                            .ok_or("branch_revision required")?,
                        original_end: tokens.len() as u64,
                        tokens,
                        compatibility: domain.compatibility(request.cache_salt),
                    },
                    worker,
                    &domain,
                    Instant::now(),
                )?;
                json!({"state": "associated"})
            }
            SessionEvent::RequestFinished => {
                self.index
                    .forget_request(task, &request.request_id()?, revision)?;
                self.last_seen.insert(task.clone(), Instant::now());
                json!({"state": "request_unbound", "task_state": "active"})
            }
            SessionEvent::TaskFinished | SessionEvent::TaskCancelled => {
                let ended = self.index.finish(task, revision, request.cascade)?;
                self.cleanup_receipt(&ended)
            }
            SessionEvent::Prepare
            | SessionEvent::Resume
            | SessionEvent::ToolWait
            | SessionEvent::RequestStarted => {
                if revision <= current.ok_or("task_started required")? || revision >= MAX_INTEGER {
                    return Err("stale lifecycle revision".into());
                }
                let hint = match event {
                    SessionEvent::ToolWait => Some(Hint::SessionPin),
                    SessionEvent::RequestStarted => Some(Hint::Unpin),
                    _ => None,
                };
                request.action = Some(Action::Prefetch);
                if hint.is_some() {
                    request.target = Some(Selector::StoredSession);
                }
                let data = self.submit(key, &request, fingerprint, None, hint)?;
                self.index.advance_revision(task, revision)?;
                return Ok(data);
            }
        };
        if self.events.len() >= self.config.max_operations {
            if let Some(oldest) = self
                .events
                .iter()
                .min_by_key(|(_, ev)| ev.expires)
                .map(|(key, _)| key.clone())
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
