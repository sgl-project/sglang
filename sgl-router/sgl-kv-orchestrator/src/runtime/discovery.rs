// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Worker capabilities, epoch changes and prefetch backoff.

use super::{Actor, Owner, Poll};
use crate::{
    client::Capabilities,
    engine_job::Job,
    protocol::{Action, ControlKind, OperationStatus},
};
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    sync::{atomic::Ordering, Arc},
    time::{Duration, Instant},
};

const IDLE_CAPABILITY_POLL_INTERVAL: Duration = Duration::from_secs(1);
const CAPABILITY_REFRESH_INTERVAL: Duration = Duration::from_secs(2);

fn prefetch_backoff(poll_ms: u64) -> Duration {
    Duration::from_millis(poll_ms.saturating_mul(4).clamp(100, 1000))
}

impl Owner {
    pub(super) fn observe(&mut self, previous: &Job, job: &Job, poll_ms: u64) {
        // A new, identity-checked receipt already proves the current
        // epoch. Errors and cached receipts must not delay recovery.
        if self.available
            && job.last_error.is_none()
            && !Arc::ptr_eq(&previous.receipt, &job.receipt)
            && self
                .caps
                .as_ref()
                .is_some_and(|caps| caps.epoch == job.caps.epoch)
        {
            self.discovery = Some(Instant::now());
        }
        if job.action == Action::Prefetch && job.done() {
            let update = &job.receipt["update"];
            match (job.status, update["code"].as_str()) {
                (Some(OperationStatus::Deferred), Some("queue_pressure" | "capacity")) => {
                    self.prefetch_backoff_until = Some(Instant::now() + prefetch_backoff(poll_ms));
                }
                (Some(OperationStatus::Completed | OperationStatus::Partial), _) => {
                    self.prefetch_backoff_until = None
                }
                _ => {}
            }
        }
    }
}

impl Actor {
    pub(super) fn candidates(&self, preferred: Option<&str>) -> Vec<String> {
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

    pub(super) fn caps(&self, url: &str) -> Option<&Capabilities> {
        let owner = self.owners.get(url)?;
        owner.caps.as_ref().filter(|_| owner.available)
    }

    pub(super) fn discovery_ready(&self, workers: &[String]) -> bool {
        workers.iter().any(|url| self.caps(url).is_some())
            || workers
                .iter()
                .all(|url| self.owners.get(url).is_none_or(|owner| !owner.discovering))
    }

    pub(super) fn discover(&mut self, url: &str, interval: Duration) {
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

    pub(super) fn discovered(&mut self, url: String, caps: Result<Capabilities, String>) {
        let owner = self.owners.get_mut(&url).expect("discovery owner");
        owner.discovering = false;
        owner.available = caps.is_ok();
        let Ok(caps) = caps else { return };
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

    pub(super) fn refresh_owners(&mut self) {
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
    }

    pub(super) fn owner_view(&self, kind: ControlKind) -> Value {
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
        if kind == ControlKind::Feedback {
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
        }
    }
}
