// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Serialize mutations within a storage pool. Other pools progress independently.

use super::*;

impl Actor {
    pub(super) fn next_id(&mut self) -> String {
        self.serial += 1;
        format!("{}-{}", self.instance, self.serial)
    }

    // Submit the longest live deadline for each physical component. Removing a
    // shorter claim must not clear a page shared with another branch or task.
    fn deadlines(&self, key: &Key, job: &Job) -> BTreeMap<String, Vec<u64>> {
        let Some(claim) = &job.claim else {
            return BTreeMap::new();
        };
        let mut result = BTreeMap::new();
        for (name, window) in &job.domain.windows {
            let pages = policy::component_pages(&job.pages, *window);
            let mut deadlines: BTreeMap<_, _> =
                pages.iter().map(|page| (page, claim.until)).collect();
            for ((owner, _), intent) in &self.operations {
                for other in &intent.jobs {
                    if other.domain != job.domain
                        || !other.live()
                        || other.update.status.pending()
                        || (owner == &key.0 && job.matches(other))
                    {
                        continue;
                    }
                    if let Some(other_claim) = &other.claim {
                        for page in policy::component_pages(&other.pages, *window) {
                            if let Some(until) = deadlines.get_mut(page) {
                                *until = (*until).max(other_claim.until);
                            }
                        }
                    }
                }
            }
            result.insert(
                name.clone(),
                pages.iter().map(|hash| deadlines[hash]).collect(),
            );
        }
        result
    }

    pub(super) async fn dispatch(&mut self) {
        self.cleanup();
        let mut busy = BTreeSet::new();
        // Prefix reads are independent. Bound the number in flight and
        // serialize membership changes and deadline updates within each pool.
        let mut reads = 0;
        for job in self.operations.values().flat_map(|op| &op.jobs) {
            if job.update.status == Status::Running {
                if job.action == Hint::Prefetch {
                    reads += 1;
                } else {
                    busy.insert(job.domain.clone());
                }
            }
        }
        let mut queue = Vec::new();
        let mut pending: Vec<_> = self
            .operations
            .iter()
            .filter(|(_, op)| {
                op.jobs
                    .iter()
                    .any(|job| job.update.status == Status::Queued)
            })
            .collect();
        pending.sort_by_key(|(_, op)| op.sequence);
        for (key, intent) in pending {
            for (index, job) in intent.jobs.iter().enumerate() {
                if job.update.status != Status::Queued {
                    continue;
                }
                if job.action == Hint::Prefetch {
                    if reads >= self.config.max_workers {
                        continue;
                    }
                    reads += 1;
                } else if !busy.insert(job.domain.clone()) {
                    continue;
                }
                queue.push((key.clone(), index));
            }
        }
        for (key, index) in queue {
            let id = self.next_id();
            let intent = &self.operations[&key];
            let job = &intent.jobs[index];
            if job.ready > Instant::now() {
                continue;
            }
            let Some(peer) =
                self.transport
                    .select(&job.domain, job.action, &job.worker, &intent.requirements)
            else {
                continue;
            };
            let remaining = job.deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                continue;
            }
            let hint = Delivery {
                id: &id,
                domain: &job.domain,
                session_id: &key.0.session_id,
                action: job.action,
                deadline_ms: now_ms()
                    + remaining
                        .as_millis()
                        .min(self.config.rpc_timeout_ms as u128) as u64,
                max_objects: self.config.max_prefetch_objects,
                pages: &job.pages,
                deadlines: self.deadlines(&key, job),
            };
            let result = tokio::time::timeout(
                remaining.min(Duration::from_millis(self.config.poll_ms)),
                self.transport.send(peer.clone(), &hint),
            )
            .await;
            let Some(job) = self
                .operations
                .get_mut(&key)
                .and_then(|intent| intent.jobs.get_mut(index))
            else {
                continue;
            };
            if matches!(result, Ok(Ok(()))) {
                match job.action {
                    Hint::Prefetch | Hint::SessionPrefetch => self.feedback.prefetch_sent += 1,
                    Hint::Pin | Hint::SessionPin => self.feedback.pin_sent += 1,
                    Hint::Attach => self.feedback.attach_sent += 1,
                    _ => {}
                }
                job.sent = Some((peer, id));
                job.attempts += 1;
                job.deadline = job
                    .deadline
                    .min(Instant::now() + Duration::from_millis(self.config.rpc_timeout_ms));
                job.update.status = Status::Running;
            } else {
                self.feedback.unknown += 1;
                job.update.status = Status::Unknown;
                job.update.code = Some("delivery_unconfirmed".into());
            }
        }
    }

    fn cleanup(&mut self) {
        let ttl = self.ttl();
        for intent in self.operations.values_mut() {
            for job in &mut intent.jobs {
                if !job.cancelled
                    || job.update.status.pending()
                    || job.update.status == Status::Unknown
                {
                    continue;
                }
                if job.live() {
                    if let Some(claim) = job.claim.as_mut() {
                        claim.until = 0;
                        claim.revision += 1;
                        job.update = Update::new(Status::Queued);
                        job.deadline = Instant::now() + ttl;
                        job.sent = None;
                    }
                } else if job.action == Hint::SessionPin && job.update.status == Status::Completed {
                    job.action = Hint::Unpin;
                    job.update = Update::new(Status::Queued);
                    job.deadline = Instant::now() + ttl;
                    job.sent = None;
                }
            }
        }
    }

    pub(super) fn complete(&mut self, peer: Bytes, id: String, update: Update) {
        let Some((key, index)) = self.operations.iter().find_map(|(key, op)| {
            op.jobs
                .iter()
                .position(|job| {
                    job.sent
                        .as_ref()
                        .is_some_and(|(sender, request)| sender == &peer && request == &id)
                })
                .map(|idx| (key.clone(), idx))
        }) else {
            return;
        };
        let Some(mut intent) = self.operations.remove(&key) else {
            return;
        };
        let job = &mut intent.jobs[index];
        job.sent = None;
        job.update = update;
        if job.update.status == Status::Missing
            && matches!(job.action, Hint::SessionPin | Hint::SessionPrefetch)
            && !job.cancelled
            && job.attempts < 3
        {
            job.ready = Instant::now() + Duration::from_millis(50 * u64::from(job.attempts));
            if job.ready < job.deadline {
                job.update = Update::new(Status::Queued);
            }
        }
        if matches!(job.action, Hint::Prefetch | Hint::SessionPrefetch) {
            self.feedback.prefetch_objects += job.update.submitted;
        }
        match job.update.status {
            Status::Unknown => self.feedback.unknown += 1,
            Status::Failed | Status::Unsupported => self.feedback.failed += 1,
            Status::Deferred => self.feedback.deferred += 1,
            _ => {}
        }
        if job.update.status == Status::Deferred {
            self.backoff.insert(
                job.domain.clone(),
                Instant::now() + Duration::from_millis((self.config.poll_ms * 4).clamp(100, 1000)),
            );
        }
        if let (Status::Completed, Some(claim)) = (job.update.status, &mut job.claim) {
            claim.confirmed |= claim.until > now_ms();
            for ((owner, _), prior) in &mut self.operations {
                if owner != &key.0 {
                    continue;
                }
                for previous in prior
                    .jobs
                    .iter_mut()
                    .filter(|previous| previous.matches(job))
                {
                    if let Some(previous_claim) = &mut previous.claim {
                        previous_claim.released = true;
                    }
                }
            }
        }
        self.operations.insert(key, intent);
    }
}
