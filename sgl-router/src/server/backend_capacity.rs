// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Capacity reservations for workers already selected by a queued request.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::discovery::{ModelId, WorkerId, WorkerMode};
use crate::policies_reorg::admission::{AdmissionLimits, Decision, EngineAdmission, EngineMetrics};
use crate::state::load_monitor::engine_reported_load::{
    EngineReportedLoadSnapshot, EngineReportedLoadTable,
};
use crate::workers::{LoadGuard, Worker, WorkerRegistry};

use super::weighted_queue::WeightedQueue;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackendCapacityConfig {
    pub max_inflight_per_worker: usize,
    #[serde(default = "default_poll_interval_ms")]
    pub poll_interval_ms: u64,
    #[serde(default)]
    pub limits: AdmissionLimits,
}

fn default_poll_interval_ms() -> u64 {
    20
}

impl BackendCapacityConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_inflight_per_worker == 0 {
            return Err("backend capacity max_inflight_per_worker must be positive".into());
        }
        if self.poll_interval_ms == 0 {
            return Err("backend capacity poll_interval_ms must be positive".into());
        }
        self.limits.validate().map_err(|err| err.to_string())
    }
}

pub struct BackendCapacity {
    config: BackendCapacityConfig,
    registry: Arc<WorkerRegistry>,
    load: Arc<EngineReportedLoadTable>,
    reservation: Mutex<()>,
    started: AtomicBool,
}

pub struct BackendReservation {
    pub prefill: LoadGuard,
    pub decode: Option<LoadGuard>,
}

impl BackendCapacity {
    pub fn new(
        config: BackendCapacityConfig,
        registry: Arc<WorkerRegistry>,
        load: Arc<EngineReportedLoadTable>,
    ) -> Arc<Self> {
        Arc::new(Self {
            config,
            registry,
            load,
            reservation: Mutex::new(()),
            started: AtomicBool::new(false),
        })
    }

    /// Start feedback-driven queue retries from the running async request path.
    pub fn start_polling(self: &Arc<Self>, queue: &Arc<WeightedQueue>) {
        if self.started.swap(true, Ordering::AcqRel) {
            return;
        }
        let queue = Arc::downgrade(queue);
        let period = self.poll_interval();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(period);
            loop {
                interval.tick().await;
                let Some(queue) = queue.upgrade() else {
                    break;
                };
                if queue.is_closed() {
                    break;
                }
                queue.refresh_dispatch();
            }
        });
    }

    pub fn poll_interval(&self) -> Duration {
        Duration::from_millis(self.config.poll_interval_ms.max(1))
    }

    /// Advisory policy exclusions; final dispatch still requires a reservation.
    pub fn blocked_workers(&self, model: &ModelId) -> Vec<WorkerId> {
        let workers = self.registry.workers_for(model);
        let Ok(_lock) = self.reservation.lock() else {
            return workers
                .into_iter()
                .map(|worker| worker.id.clone())
                .collect();
        };
        let snapshot = self.load.capture_snapshot(Instant::now());
        workers
            .into_iter()
            .filter(|worker| !self.available(worker, &snapshot))
            .map(|worker| worker.id.clone())
            .collect()
    }

    /// Whether a queued request may retry selection for this model now.
    /// This observation never acquires request guards or fixes a destination.
    pub fn has_capacity(&self, model: &ModelId) -> bool {
        let Ok(_lock) = self.reservation.lock() else {
            return false;
        };
        let snapshot = self.load.capture_snapshot(Instant::now());
        let workers: Vec<_> = self
            .registry
            .workers_for(model)
            .into_iter()
            .filter(|worker| self.available(worker, &snapshot))
            .collect();
        workers
            .iter()
            .any(|worker| worker.mode() == WorkerMode::Plain)
            || workers.iter().any(|prefill| {
                prefill.mode() == WorkerMode::Prefill
                    && workers.iter().any(|decode| {
                        decode.mode() == WorkerMode::Decode
                            && decode.version_group() == prefill.version_group()
                    })
            })
    }

    /// Check and claim both selected workers together, without selecting again.
    /// Only admitted dispatches acquire guards; waiting requests consume no slots.
    pub fn try_reserve(
        &self,
        prefill: &Arc<Worker>,
        decode: Option<&Arc<Worker>>,
    ) -> Option<BackendReservation> {
        let _lock = self.reservation.lock().ok()?;
        // Invalid configurations must not accidentally become fail-open gates.
        self.config.validate().ok()?;
        let snapshot = self.load.capture_snapshot(Instant::now());
        if !self.available(prefill, &snapshot)
            || decode.is_some_and(|worker| !self.available(worker, &snapshot))
            || decode.is_some_and(|worker| Arc::ptr_eq(prefill, worker))
        {
            return None;
        }
        Some(BackendReservation {
            prefill: prefill.timestamped_load_guard(),
            decode: decode.map(|worker| worker.timestamped_load_guard()),
        })
    }

    fn available(&self, worker: &Arc<Worker>, snapshot: &EngineReportedLoadSnapshot) -> bool {
        if self.config.validate().is_err()
            || !self
                .registry
                .get(&worker.id)
                .is_some_and(|current| Arc::ptr_eq(&current, worker))
            || worker.awaiting_bootstrap_port()
            || !worker.breaker.would_allow()
        {
            return false;
        }
        let Some(basic) = snapshot.fresh_load_for_url(&worker.url) else {
            return false;
        };
        let native = snapshot.fresh_native_cache_load_for_url(&worker.url);
        let reported = basic
            .num_running_reqs
            .saturating_add(basic.num_waiting_reqs);
        let effective = reported
            .saturating_add(worker.slots_acquired_since(basic.captured_at) as u64)
            .max(worker.router_inflight_load() as u64);
        let mut cap = self.config.max_inflight_per_worker as u64;
        if let Some(native) = native {
            if native.max_running_requests > 0 {
                cap = cap.min(native.max_running_requests);
            }
        }
        if effective >= cap {
            return false;
        }

        let metrics = EngineMetrics::observe(worker, snapshot);
        let limits = &self.config.limits;
        // AdmissionLimits intentionally fails open on missing measurements.
        // Queue capacity gating instead waits for every configured measurement.
        if (limits.max_running_usage.is_some()
            && (metrics.running_requests.is_none() || metrics.running_capacity.is_none()))
            || (limits.max_kv_usage.is_some()
                && (metrics.kv_tokens.is_none() || metrics.kv_capacity.is_none()))
            || (limits.max_waiting_requests.is_some() && metrics.waiting_requests.is_none())
            || (limits.max_pending_prefill_tokens.is_some()
                && metrics.pending_prefill_tokens.is_none())
        {
            return false;
        }
        matches!(limits.check(worker, &metrics), Ok(Decision::Allow))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerSpec};
    use crate::state::load_monitor::engine_reported_load::LoadStat;

    fn setup(
        cap: usize,
    ) -> (
        Arc<BackendCapacity>,
        Arc<Worker>,
        Arc<EngineReportedLoadTable>,
    ) {
        let registry = Arc::new(WorkerRegistry::default());
        let id = WorkerId("capacity-test".into());
        registry
            .add(WorkerSpec {
                id: id.clone(),
                url: "http://capacity-test:30000".into(),
                model_ids: vec![ModelId("model".into())],
                ..Default::default()
            })
            .unwrap();
        let worker = registry.get(&id).unwrap();
        let load = EngineReportedLoadTable::new();
        let gate = BackendCapacity::new(
            BackendCapacityConfig {
                max_inflight_per_worker: cap,
                poll_interval_ms: 20,
                limits: AdmissionLimits::default(),
            },
            registry,
            Arc::clone(&load),
        );
        (gate, worker, load)
    }

    fn report(load: &EngineReportedLoadTable, worker: &Worker, running: u64) {
        load.set(
            &worker.url,
            0,
            LoadStat {
                num_running_reqs: running,
                num_waiting_reqs: 0,
                num_tokens: 0,
                max_total_num_tokens: 0,
                native_cache: None,
            },
            Instant::now(),
        );
    }

    #[test]
    fn reservations_need_feedback_and_release_capacity() {
        let (gate, worker, load) = setup(1);
        assert!(gate.try_reserve(&worker, None).is_none());
        assert_eq!(worker.router_inflight_load(), 0);
        report(&load, &worker, 0);
        let reservation = gate.try_reserve(&worker, None).unwrap();
        assert_eq!(worker.router_inflight_load(), 1);
        assert!(gate.try_reserve(&worker, None).is_none());
        drop(reservation);
        assert_eq!(worker.router_inflight_load(), 0);
        assert!(gate.try_reserve(&worker, None).is_some());
    }

    #[test]
    fn selection_hints_follow_feedback_without_reserving() {
        let (gate, worker, load) = setup(1);
        let model = ModelId("model".into());
        assert!(!gate.has_capacity(&model));
        assert_eq!(gate.blocked_workers(&model), vec![worker.id.clone()]);
        report(&load, &worker, 0);
        assert!(gate.has_capacity(&model));
        assert!(gate.blocked_workers(&model).is_empty());
        assert_eq!(worker.router_inflight_load(), 0);
        let guard = gate.try_reserve(&worker, None).unwrap();
        assert!(!gate.has_capacity(&model));
        assert_eq!(gate.blocked_workers(&model), vec![worker.id.clone()]);
        drop(guard);
        assert!(gate.has_capacity(&model));
        assert_eq!(gate.poll_interval(), Duration::from_millis(20));
    }

    #[test]
    fn reported_load_and_replaced_workers_cannot_reserve() {
        let (gate, worker, load) = setup(1);
        report(&load, &worker, 1);
        assert!(gate.try_reserve(&worker, None).is_none());
        report(&load, &worker, 0);
        gate.registry.remove(&worker.id);
        assert!(gate.try_reserve(&worker, None).is_none());
        assert_eq!(worker.router_inflight_load(), 0);
    }

    #[test]
    fn configured_native_limits_require_native_feedback() {
        let (gate, worker, load) = setup(1);
        report(&load, &worker, 0);
        let constrained = BackendCapacity::new(
            BackendCapacityConfig {
                limits: AdmissionLimits {
                    max_kv_usage: Some(0.9),
                    ..Default::default()
                },
                ..gate.config.clone()
            },
            Arc::clone(&gate.registry),
            load,
        );
        assert!(constrained.try_reserve(&worker, None).is_none());
        assert_eq!(worker.router_inflight_load(), 0);
    }

    #[test]
    fn pair_failure_does_not_acquire_either_guard() {
        let (gate, prefill, load) = setup(1);
        let decode_id = WorkerId("capacity-decode".into());
        gate.registry
            .add(WorkerSpec {
                id: decode_id.clone(),
                url: "http://capacity-decode:30000".into(),
                model_ids: vec![ModelId("model".into())],
                ..Default::default()
            })
            .unwrap();
        let decode = gate.registry.get(&decode_id).unwrap();
        report(&load, &prefill, 0);
        report(&load, &decode, 1);
        assert!(gate.try_reserve(&prefill, Some(&decode)).is_none());
        assert_eq!(prefill.router_inflight_load(), 0);
        assert_eq!(decode.router_inflight_load(), 0);
        report(&load, &decode, 0);
        let reservation = gate.try_reserve(&prefill, Some(&decode)).unwrap();
        assert_eq!(prefill.router_inflight_load(), 1);
        assert_eq!(decode.router_inflight_load(), 1);
        drop(reservation);
        assert_eq!(prefill.router_inflight_load(), 0);
        assert_eq!(decode.router_inflight_load(), 0);
    }

    #[test]
    fn simultaneous_reservations_share_the_capacity_limit() {
        let (gate, worker, load) = setup(1);
        report(&load, &worker, 0);
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let worker = Arc::clone(&worker);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    gate.try_reserve(&worker, None)
                })
            })
            .collect();
        // Keep every returned reservation alive until all contenders finish.
        let reservations: Vec<_> = threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect();
        assert_eq!(
            reservations.iter().filter(|entry| entry.is_some()).count(),
            1
        );
        assert_eq!(worker.router_inflight_load(), 1);
        drop(reservations);
        assert_eq!(worker.router_inflight_load(), 0);
    }

    #[test]
    fn configuration_validates_limits_and_defaults() {
        let mut config: BackendCapacityConfig =
            serde_json::from_str(r#"{"max_inflight_per_worker":1}"#).unwrap();
        assert_eq!(config.poll_interval_ms, 20);
        assert!(config.validate().is_ok());
        config.poll_interval_ms = 0;
        assert!(config.validate().is_err());
        config.poll_interval_ms = 20;
        config.limits.max_running_usage = Some(f64::NAN);
        assert!(config.validate().is_err());
    }
}
