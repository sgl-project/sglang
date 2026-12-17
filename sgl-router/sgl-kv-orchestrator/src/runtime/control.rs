// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Freeze targets at admission. A missing exact target never widens to the whole store.

use super::*;

impl Actor {
    pub(super) fn domain(&self, worker: &str) -> Result<Domain> {
        let mut matches = self
            .transport
            .registered()
            .filter(|reg| reg.workers.iter().any(|url| url == worker));
        let domain = &matches.next().ok_or("unknown storage worker")?.domain;
        if matches.any(|reg| reg.domain != *domain) {
            return Err("ambiguous storage layout".into());
        }
        Ok(domain.clone())
    }

    fn capabilities(&self) -> Value {
        let owners: Vec<_> = self
            .transport
            .registered()
            .map(|reg| {
                json!({
                    "worker_url": reg.workers.first(),
                    "workers": reg.workers,
                    "backend": reg.backend,
                    "role": reg.role,
                    "tiers": reg.tiers,
                    "domain": reg.domain,
                    "actions": reg.actions,
                    "discovery_available": true
                })
            })
            .collect();
        json!({
            "enabled": true,
            "caller_id": self.config.caller_id,
            "owners": owners,
            "feedback": self.feedback,
            "dropped_route_events": self.dropped.load(Ordering::Relaxed),
            "index": self.index.usage(),
            "active": self.operations.values().filter(|intent| !intent.settled()).count()
        })
    }

    pub(super) fn api(&mut self, body: Value) -> Result<Value> {
        let fingerprint = digest(body.to_string().as_bytes());
        let mut request: Request = serde_json::from_value(body)
            .map_err(|error| ControlError::InvalidPayload(error.to_string()))?;
        policy::validate(&request)?;
        let kind = request.kind.unwrap_or(ControlKind::Submit);
        if matches!(kind, ControlKind::Capabilities | ControlKind::Feedback) {
            return Ok(self.capabilities());
        }
        let simple = request.task.is_none() && request.incarnation.is_none();
        let task = match request.task.take() {
            Some(task) => self.identity(task),
            None => self.identity(Task {
                session_id: request.session_id.take().ok_or("task required")?,
                incarnation: request
                    .incarnation
                    .take()
                    .unwrap_or_else(|| "default".into()),
            }),
        };
        let id = if kind == ControlKind::SessionEvent {
            request.event_id.take()
        } else {
            request.message_id.take()
        };
        let id = match id {
            Some(id) if !id.is_empty() && id.len() <= self.config.limits.max_identifier_bytes => id,
            None if simple && matches!(kind, ControlKind::SessionEvent | ControlKind::Submit) => {
                self.next_id()
            }
            _ => return Err("message_id or event_id required".into()),
        };
        let key = (task, id);
        if matches!(kind, ControlKind::Query | ControlKind::Cancel) {
            let intent = self.operations.get_mut(&key).ok_or("unknown intent")?;
            if kind == ControlKind::Cancel {
                for job in &mut intent.jobs {
                    job.cancel();
                }
            }
            return Ok(intent.view(&key.1));
        }
        if let Some(intent) = self.operations.get(&key) {
            return replay(&intent.fingerprint, &fingerprint, intent.view(&key.1));
        }
        if let Some(receipt) = self.events.get(&key) {
            return replay(&receipt.fingerprint, &fingerprint, receipt.data.clone());
        }
        if self.operations.iter().any(|((owner, _), op)| {
            owner.session_id == key.0.session_id
                && owner != &key.0
                && op.jobs.iter().any(|job| {
                    job.action == Hint::Close
                        && (job.update.status.pending() || job.update.status == Status::Unknown)
                })
        }) {
            return Err(ControlError::Conflict("session cleanup in progress".into()));
        }
        if self.retired.contains_key(&key.0) {
            return Err("closed session incarnation".into());
        }
        let create = simple
            && self.index.session_revision(&key.0).is_none()
            && request.event != Some(SessionEvent::TaskStarted);
        if simple {
            request.target.get_or_insert(Selector::StoredSession);
            if create {
                self.index.start_session(key.0.clone(), None, 0)?;
                self.last_seen.insert(key.0.clone(), Instant::now());
            }
        }
        let result = if kind == ControlKind::SessionEvent {
            self.event(&key, request, fingerprint)
        } else {
            self.submit(&key, &request, fingerprint, None, None)
        };
        if create && result.is_err() {
            // A rejected implicit start must not consume a session slot.
            self.last_seen.remove(&key.0);
            self.index.finish(&key.0, MAX_INTEGER, false)?;
        }
        result
    }

    pub(super) fn submit(
        &mut self,
        key: &Key,
        request: &Request,
        fingerprint: String,
        end: Option<usize>,
        override_hint: Option<Hint>,
    ) -> Result<Value> {
        if let Some(known) = self.operations.get(key) {
            return replay(&known.fingerprint, &fingerprint, known.view(&key.1));
        }
        let task = &key.0;
        let revision = self
            .index
            .session_revision(task)
            .ok_or("task_started required")?;
        let target = request.target.as_ref().unwrap_or(&Selector::Session);
        let stored = matches!(target, Selector::StoredSession);
        let action =
            override_hint.unwrap_or(match (request.action.ok_or("action required")?, stored) {
                (Action::Prefetch, false) => Hint::Prefetch,
                (Action::Prefetch, true) => Hint::SessionPrefetch,
                (Action::Pin, false) => Hint::Pin,
                (Action::Pin, true) if request.mode == Some(PinMode::Release) => Hint::Unpin,
                (Action::Pin, true) => Hint::SessionPin,
            });
        if stored && request.ttl_seconds.is_some() {
            return Err("session protection requires explicit release".into());
        }
        self.serial += 1;
        let mut intent = Intent {
            sequence: self.serial,
            fingerprint,
            snapshot_revision: revision,
            requirements: request.requirements.clone(),
            automatic: end.is_some(),
            ..Intent::default()
        };
        let targets = if stored {
            vec![None]
        } else {
            self.index
                .select(task, target)?
                .into_iter()
                .map(Some)
                .collect()
        };
        let timeout = request
            .timeout_ms
            .or(request.ttl_ms)
            .unwrap_or(self.config.operation_ttl_ms)
            .min(self.config.operation_ttl_ms);
        let mut candidates = self.candidate_workers(task, request.worker_url.as_deref(), stored)?;
        for scope in targets {
            let branch = scope.as_ref().and_then(|prefix| prefix.branch.clone());
            if let Some(prefix) = &scope {
                let page = prefix.target.compatibility.page_size;
                let controlled_end = prefix
                    .target
                    .end_token
                    .min(end.map_or(u64::MAX, |limit| limit as u64 / page * page));
                if controlled_end == 0 {
                    continue;
                }
                intent.scopes.push(Scope {
                    branch: branch.clone(),
                    original_end: prefix.original_end,
                    controlled_end,
                    end_token: controlled_end,
                });
            }
            let selected =
                self.select_receiver(task, request, scope.as_ref(), action, &mut candidates)?;
            let Some((worker, domain)) = selected else {
                intent.gaps.push("no healthy compatible receiver");
                continue;
            };
            let pages = scope.map_or_else(Vec::new, |scope| policy::pages(scope.target, end));
            if !stored && pages.is_empty() {
                continue;
            }
            if intent
                .jobs
                .iter()
                .any(|job| job.domain == domain && job.pages == pages)
            {
                continue;
            }
            let mut job = Job::queued(worker, domain, action, Duration::from_millis(timeout));
            job.branch = branch;
            job.pages = pages;
            if action == Hint::Pin {
                self.plan_claim(task, request, &mut job)?;
            }
            intent.jobs.push(job);
        }
        self.admit(key, intent)
    }

    fn candidate_workers(
        &self,
        task: &SessionIdentity,
        worker_url: Option<&str>,
        stored: bool,
    ) -> Result<Vec<String>> {
        let mut candidates = (self.workers)();
        if let Some(url) = worker_url {
            candidates.retain(|candidate| candidate == url);
        } else if stored && !self.routes.keys().any(|(owner, _)| owner == task) {
            let domains: BTreeSet<_> = candidates
                .iter()
                .filter_map(|worker| self.domain(worker).ok())
                .collect();
            if domains.len() > 1 {
                return Err("worker_url required for ambiguous storage pools".into());
            }
        }
        Ok(candidates)
    }

    fn select_receiver(
        &self,
        task: &SessionIdentity,
        request: &Request,
        scope: Option<&crate::session_index::ResolvedPrefix>,
        action: Hint,
        candidates: &mut [String],
    ) -> Result<Option<(String, Domain)>> {
        let branch = scope.and_then(|prefix| prefix.branch.as_ref());
        let route = if let Some(branch) = branch {
            self.routes.get(&(task.clone(), branch.clone()))
        } else {
            self.routes
                .iter()
                .filter(|((owner, _), _)| owner == task)
                .map(|(_, route)| route)
                .max_by_key(|(_, _, at)| *at)
        };
        if let Some((url, _, _)) = route {
            candidates.sort_by_key(|worker| worker != url);
        }
        if scope.is_some_and(|scope| {
            scope.target.page_hashes.is_some() && scope.target.key_namespace.is_none()
        }) && request.worker_url.is_none()
        {
            return Err("worker_url required for explicit hashes".into());
        }
        Ok(candidates.iter().find_map(|worker| {
            let domain = self.domain(worker).ok()?;
            if scope.is_some_and(|scope| !domain.accepts(&scope.target))
                || route.is_some_and(|(_, prior, _)| prior != &domain)
                || self
                    .transport
                    .select(&domain, action, worker, &request.requirements)
                    .is_none()
            {
                return None;
            }
            Some((worker.clone(), domain))
        }))
    }

    fn plan_claim(&self, task: &SessionIdentity, request: &Request, job: &mut Job) -> Result<()> {
        let id = request
            .claim_id
            .clone()
            .filter(|id| !id.is_empty() && id.len() <= self.config.limits.max_identifier_bytes)
            .ok_or("claim_id required")?;
        let revision = request
            .revision
            .filter(|rev| *rev < MAX_INTEGER)
            .ok_or("revision required")?;
        let mode = request.mode.unwrap_or(PinMode::Acquire);
        let until = match (mode, request.ttl_seconds) {
            (PinMode::Release, None) => 0,
            (PinMode::Acquire | PinMode::Renew, Some(seconds)) => {
                now_ms() + (seconds * 1000.0).ceil() as u64
            }
            _ => return Err("PIN TTL incompatible with mode".into()),
        };
        job.claim = Some(Claim {
            id,
            revision,
            until,
            released: false,
            confirmed: false,
        });
        let earlier = self
            .operations
            .iter()
            .filter(|((owner, _), _)| owner == task)
            .flat_map(|(_, intent)| &intent.jobs)
            .filter(|previous| previous.matches(job))
            .max_by_key(|previous| previous.claim.as_ref().map(|claim| claim.revision));
        if earlier.is_some_and(|prev| {
            prev.update.status.pending()
                || prev.update.status == Status::Unknown
                || prev
                    .claim
                    .as_ref()
                    .is_some_and(|claim| claim.revision >= revision)
        }) {
            return Err(ControlError::Conflict(
                "stale or pending PIN revision".into(),
            ));
        }
        if mode != PinMode::Acquire && !earlier.is_some_and(Job::live) {
            return Err("no active PIN claim".into());
        }
        Ok(())
    }

    fn admit(&mut self, key: &Key, intent: Intent) -> Result<Value> {
        let limit = self
            .config
            .max_operations
            .min(self.config.limits.max_intents);
        if self.operations.len() >= limit {
            self.operations
                .retain(|_, op| !op.automatic || !op.settled());
        }
        if self.operations.len() >= limit {
            return Err(ControlError::Capacity("operation capacity".into()));
        }
        let mut claims = BTreeSet::new();
        let mut bytes = 0;
        for ((owner, _), op) in self.operations.iter().chain([(key, &intent)]) {
            for job in &op.jobs {
                if let Some(claim) = job.claim.as_ref().filter(|_| job.live()) {
                    claims.insert((owner, &job.domain, &job.pages, &claim.id));
                }
                bytes += job.pages.len() * 64;
            }
        }
        if claims.len() > self.config.limits.max_claims
            || bytes > self.config.limits.max_token_material_bytes
        {
            return Err(ControlError::Capacity("claim or material capacity".into()));
        }
        if intent.scopes.is_empty() && intent.jobs.is_empty() && !intent.gaps.is_empty() {
            return Err(ControlError::Unavailable("no compatible session receiver"));
        }
        for job in &intent.jobs {
            if matches!(
                job.action,
                Hint::Attach | Hint::SessionPin | Hint::SessionPrefetch | Hint::Unpin
            ) {
                self.memberships
                    .insert((key.0.clone(), job.domain.clone()), job.worker.clone());
            }
        }
        self.last_seen.insert(key.0.clone(), Instant::now());
        let view = intent.view(&key.1);
        self.operations.insert(key.clone(), intent);
        Ok(view)
    }
}

fn replay(previous: &str, next: &str, value: Value) -> Result<Value> {
    if previous == next {
        Ok(value)
    } else {
        Err(ControlError::Conflict(
            "message ID reused with a different payload".into(),
        ))
    }
}
