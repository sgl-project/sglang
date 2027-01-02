// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use crate::health::circuit_breaker::CircuitBreakerConfig;
use crate::workers::worker::{normalize_transfer_backend, EngineProfile, WireProtocol, Worker};
use dashmap::DashMap;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

/// Details of a PD transfer-backend conflict between an incoming worker and an
/// already-registered PD peer in the same `(model, version_group)` pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdTransferBackendConflict {
    pub worker: WorkerId,
    pub model: ModelId,
    pub incoming_mode: &'static str,
    pub incoming_backend: String,
    pub existing_worker: WorkerId,
    pub existing_mode: &'static str,
    pub existing_backend: String,
}

impl std::fmt::Display for PdTransferBackendConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "worker {} ({}, transfer backend {:?}) for model {} is incompatible with existing \
             {} worker {} (transfer backend {:?}) — all PD workers in the same pool must use \
             the same --disaggregation-transfer-backend",
            self.worker,
            self.incoming_mode,
            self.incoming_backend,
            self.model,
            self.existing_mode,
            self.existing_worker,
            self.existing_backend,
        )
    }
}

/// Reason a [`WorkerRegistry::add`] call refused the spec.
#[derive(Debug, Clone, thiserror::Error)]
pub enum AddWorkerError {
    /// The spec's mode (plain vs prefill/decode) conflicts with workers
    /// already registered for one of its `model_ids`. The router does
    /// not support mixed PD + plain pools on a single model: the
    /// resolver derives the PD-vs-plain shape from the registered
    /// workers, and a mixed pool would silently degrade to whichever
    /// shape happens to be healthy when the other is breaker-open,
    /// surfacing the wrong error code to clients.
    #[error(
        "worker {worker:?} for model {model:?} would mix PD ({pd_mode}) with plain workers on \
         the same model — sgl-router does not support mixed pools. Use one of: only Plain \
         workers, or only Prefill+Decode workers."
    )]
    MixedPdAndPlain {
        worker: WorkerId,
        model: ModelId,
        /// The role of the *incoming* worker that triggered the conflict
        /// (the *existing* worker has the opposite role).
        pd_mode: &'static str,
    },
    /// The incoming PD worker reports a `disaggregation_transfer_backend`
    /// that disagrees with an already-registered PD peer in the same
    /// `(model, version_group)` pool. All PD peers that may pair must share
    /// the same `--disaggregation-transfer-backend`.
    #[error("{0}")]
    IncompatiblePdTransferBackend(Box<PdTransferBackendConflict>),
}

#[derive(Debug, Default)]
pub struct WorkerRegistry {
    by_id: DashMap<WorkerId, Arc<Worker>>,
    by_model: DashMap<ModelId, HashSet<WorkerId>>,
    /// Serializes the validate→insert section of `add_with_cb` so the
    /// `MixedPdAndPlain` and `IncompatiblePdTransferBackend` checks are atomic
    /// with the subsequent write. Two concurrent registrations from
    /// `manager::register_one` for the same model with conflicting modes or
    /// transfer backends could otherwise both observe an empty pool and both
    /// insert, leaving the registry in a mixed state — the exact corruption
    /// these checks are meant to prevent.
    /// Reads (`workers_for`, `get`, `len`, …) stay lock-free against
    /// the underlying DashMaps; only writes through `add_with_cb` /
    /// `remove` take this lock so contention is bounded by registry
    /// mutation rate (worker-discovery events), not request rate.
    write: Mutex<()>,
}

impl WorkerRegistry {
    pub fn add(&self, spec: WorkerSpec) -> Result<(), AddWorkerError> {
        self.add_with_cb(spec, None, WireProtocol::default())
    }

    /// Add a worker, optionally supplying a circuit-breaker config, and with
    /// the engine profile resolved for it. Pass `None` for a breaker that
    /// never opens.
    ///
    /// Re-adding an existing `WorkerId` is an upsert: the prior entry's
    /// `by_model` memberships are cleared first so a model that the new
    /// spec no longer serves stops resolving to this worker.  Without the
    /// pre-removal step a worker whose model set shrank would still appear
    /// in `workers_for(<dropped model>)` because `by_id.get(...)` would
    /// return the new worker via the stale model→id index.
    ///
    /// Returns [`AddWorkerError::MixedPdAndPlain`] when adding the spec
    /// would mix PD (prefill/decode) workers with plain workers on the
    /// same model, or [`AddWorkerError::IncompatiblePdTransferBackend`] when
    /// a PD worker reports a `disaggregation_transfer_backend` that differs
    /// from an already-registered PD peer in the same `(model, version_group)`
    /// pool (workers with an unknown/`None` backend stay compatible with any
    /// peer). Conflicts are detected against the *existing* registry state —
    /// re-adding the same worker id is fine (the prior entry is ignored for
    /// validation), and adding a worker whose own `model_ids` are unmixed is
    /// fine even if other models or version groups use different shapes.
    ///
    /// On rejection the registry is **not** mutated. If the rejected
    /// spec carries an id that already has an entry, the prior entry
    /// stays put — it's the caller's responsibility to decide whether
    /// to evict it (and, importantly, to also clean up sidecar state
    /// in `KvEventIndex` / `RouterInflightLoadRegistry` if so). Doing that
    /// cleanup here would leak orphan state into those sidecars when
    /// a caller actually wanted to keep the prior entry.
    pub fn add_with_cb(
        &self,
        spec: WorkerSpec,
        cb: Option<CircuitBreakerConfig>,
        profile: impl Into<EngineProfile>,
    ) -> Result<(), AddWorkerError> {
        let incoming_mode = spec.mode;
        let mut profile = profile.into();
        profile.disaggregation_transfer_backend =
            normalize_transfer_backend(profile.disaggregation_transfer_backend);
        let incoming_backend = profile.disaggregation_transfer_backend.as_deref();
        // Hold the write lock for the entire validate→insert sequence.
        // Without it, two concurrent callers for conflicting modes or
        // incompatible PD transfer backends on the same model can both see an
        // empty pool and both proceed to insert, producing a mixed pool state.
        //
        // Mutex poisoning here means a previous writer panicked while
        // holding the lock — and since the critical section spans
        // `remove_locked` + several `by_model` updates + the final
        // `by_id.insert`, a panic mid-section can leave the registry
        // with a partial entry across the two DashMaps. Recovering via
        // `PoisonError::into_inner` would silently continue against
        // that half-written state; propagating the panic instead
        // surfaces the corruption to `manager::register_one`'s task
        // and ultimately trips `supervise_critical_tasks → mark_unready`
        // so the pod stops taking traffic. That's the right outcome.
        let _guard = self.write.lock().unwrap();
        // Validate against existing workers BEFORE we mutate. Re-adding
        // the same id is an upsert; pretend the prior entry is gone for
        // the purposes of the check (otherwise an upsert of an unmixed
        // worker would self-conflict if its current entry already
        // serves the model).
        for model in &spec.model_ids {
            let mut incompatible_peer: Option<(bool, WorkerId, &'static str, String)> = None;
            for existing in self.workers_for(model) {
                if existing.id == spec.id {
                    continue;
                }
                if modes_are_mixed(incoming_mode, existing.mode()) {
                    return Err(AddWorkerError::MixedPdAndPlain {
                        worker: spec.id,
                        model: model.clone(),
                        pd_mode: mode_name(incoming_mode),
                    });
                }
                // Enforce a single PD transfer backend across all PD peers
                // (both cross-role and same-role) within the same
                // `(model, version_group)` pairing scope. Checking same-role
                // peers too prevents an order-dependent poisoned pool where
                // two prefills disagree and no decode can pair with both.
                if incoming_mode != WorkerMode::Plain
                    && existing.mode() != WorkerMode::Plain
                    && existing.version_group() == spec.version_group.as_deref()
                {
                    if let (Some(incoming), Some(existing_backend)) =
                        (incoming_backend, existing.disaggregation_transfer_backend())
                    {
                        if incoming != existing_backend {
                            let same_role = existing.mode() == incoming_mode;
                            let replace = match &incompatible_peer {
                                None => true,
                                Some((prev_same_role, prev_id, _, _)) => {
                                    (same_role, existing.id.0.as_str())
                                        < (*prev_same_role, prev_id.0.as_str())
                                }
                            };
                            if replace {
                                incompatible_peer = Some((
                                    same_role,
                                    existing.id.clone(),
                                    mode_name(existing.mode()),
                                    existing_backend.to_owned(),
                                ));
                            }
                        }
                    }
                }
            }
            if let (Some(incoming), Some((_, existing_worker, existing_mode, existing_backend))) =
                (incoming_backend, incompatible_peer)
            {
                return Err(AddWorkerError::IncompatiblePdTransferBackend(Box::new(
                    PdTransferBackendConflict {
                        worker: spec.id,
                        model: model.clone(),
                        incoming_mode: mode_name(incoming_mode),
                        incoming_backend: incoming.to_owned(),
                        existing_worker,
                        existing_mode,
                        existing_backend,
                    },
                )));
            }
        }
        let mut w = Worker::with_cb_config(spec, cb, profile);
        // An upsert (e.g. bootstrap repair racing the grace expiry) must not reset
        // live state or extend the bootstrap-port grace.
        if let Some(prev) = self.by_id.get(&w.id) {
            w.inherit(&prev);
        }
        let w = Arc::new(w);
        let id = w.id.clone();
        self.remove_locked(&id);
        for m in &w.model_ids {
            self.by_model
                .entry(m.clone())
                .or_default()
                .insert(id.clone());
        }
        self.by_id.insert(id, w);
        Ok(())
    }

    pub fn remove(&self, id: &WorkerId) {
        // Mirror `add_with_cb`'s write-lock acquisition so removals
        // don't race with concurrent adds (a stale `workers_for` snapshot
        // could otherwise let an add succeed against a peer that's
        // about to be removed, or vice versa).
        let _guard = self.write.lock().unwrap();
        self.remove_locked(id);
    }

    /// Internal removal that assumes the write lock is already held.
    /// Use this from any path that has acquired `self.write`.
    fn remove_locked(&self, id: &WorkerId) {
        if let Some((_, w)) = self.by_id.remove(id) {
            for m in &w.model_ids {
                if let Some(mut set) = self.by_model.get_mut(m) {
                    set.remove(id);
                }
            }
        }
    }

    pub fn workers_for(&self, model: &ModelId) -> Vec<Arc<Worker>> {
        self.by_model
            .get(model)
            .map(|ids| {
                ids.iter()
                    .filter_map(|i| self.by_id.get(i).map(|w| Arc::clone(&w)))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Workers eligible for selection; excludes prefills still awaiting a bootstrap port.
    ///
    /// Fails open: when EVERY eligible worker's breaker is shut, it closes them
    /// all and returns the whole pool. With nowhere healthier to send the
    /// request, ejection only turns "might fail on a suspect worker" into
    /// "certainly fails with `no_healthy_workers`" for all traffic. The breakers
    /// are closed (not just bypassed) because dispatch re-checks `allow()`; if
    /// the workers really are down, the next failures reopen them.
    pub fn healthy_workers_for(&self, model: &ModelId) -> Vec<Arc<Worker>> {
        // Use `would_allow` (non-mutating) for filtering — `allow()` would
        // claim a half-open probe slot for every enumerated candidate,
        // starving the worker that the policy actually picks. The probe
        // is claimed at dispatch time by `forward_*_to` in
        // [`crate::proxy`].
        let eligible: Vec<Arc<Worker>> = self
            .workers_for(model)
            .into_iter()
            .filter(|w| !w.awaiting_bootstrap_port())
            .collect();
        let healthy: Vec<Arc<Worker>> = eligible
            .iter()
            .filter(|w| w.breaker.would_allow())
            .cloned()
            .collect();
        if healthy.is_empty() && !eligible.is_empty() {
            tracing::warn!(
                model = %model,
                workers = eligible.len(),
                "every worker's circuit breaker is open; failing open to the whole pool",
            );
            for w in &eligible {
                w.breaker.reset();
            }
            return eligible;
        }
        healthy
    }

    pub fn workers_for_mode(&self, model: &ModelId, mode: WorkerMode) -> Vec<Arc<Worker>> {
        self.workers_for(model)
            .into_iter()
            .filter(|w| w.mode() == mode)
            .collect()
    }

    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    pub fn get(&self, id: &WorkerId) -> Option<Arc<Worker>> {
        self.by_id.get(id).map(|w| Arc::clone(&w))
    }

    /// Snapshot of every registered worker, across all models and modes,
    /// regardless of breaker state. Order is unspecified (iterates the
    /// underlying `DashMap`).
    ///
    /// Used by fleet-wide admin fan-out (e.g. `/flush_cache`) that targets
    /// every worker the router knows about rather than one model's pool, and
    /// by the `/metrics` scrape path to render per-worker gauges
    /// (`sgl_router_worker_health`, `_cb_state`, `_inflight_requests`) plus
    /// the pool-size gauge. The metrics path samples this fresh on each
    /// scrape rather than pushing, so a removed worker stops appearing
    /// immediately.
    pub fn all(&self) -> Vec<Arc<Worker>> {
        self.by_id.iter().map(|e| Arc::clone(e.value())).collect()
    }
}

/// `true` when the two modes can't coexist for the same model — i.e.
/// one is `Plain` and the other is `Prefill` or `Decode`.
fn modes_are_mixed(a: WorkerMode, b: WorkerMode) -> bool {
    matches!(
        (a, b),
        (WorkerMode::Plain, WorkerMode::Prefill | WorkerMode::Decode)
            | (WorkerMode::Prefill | WorkerMode::Decode, WorkerMode::Plain)
    )
}

fn mode_name(m: WorkerMode) -> &'static str {
    match m {
        WorkerMode::Plain => "plain",
        WorkerMode::Prefill => "prefill",
        WorkerMode::Decode => "decode",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};

    fn spec(id: &str, mode: WorkerMode, models: &[&str]) -> WorkerSpec {
        WorkerSpec {
            id: WorkerId(id.into()),
            url: format!("http://{id}:30000"),
            mode,
            model_ids: models.iter().map(|m| ModelId((*m).into())).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn add_then_query_by_model() {
        let r = WorkerRegistry::default();
        let _ = r.add(spec("w1", WorkerMode::Plain, &["m1", "m2"]));
        let _ = r.add(spec("w2", WorkerMode::Plain, &["m1"]));
        let m1 = r.workers_for(&ModelId("m1".into()));
        let m2 = r.workers_for(&ModelId("m2".into()));
        let m_missing = r.workers_for(&ModelId("missing".into()));
        assert_eq!(m1.len(), 2);
        assert_eq!(m2.len(), 1);
        assert!(m_missing.is_empty());
    }

    #[test]
    fn all_returns_every_worker_across_models_and_modes() {
        let r = WorkerRegistry::default();
        let _ = r.add(spec("w1", WorkerMode::Plain, &["m1"]));
        let _ = r.add(spec("p", WorkerMode::Prefill, &["m2"]));
        let _ = r.add(spec("d", WorkerMode::Decode, &["m2"]));
        let mut ids: Vec<String> = r.all().into_iter().map(|w| w.id.0.clone()).collect();
        ids.sort();
        assert_eq!(ids, vec!["d", "p", "w1"]);
    }

    #[test]
    fn upsert_keeps_live_state() {
        let r = WorkerRegistry::default();
        let id = WorkerId("p".into());
        r.add(spec("p", WorkerMode::Prefill, &["m"])).unwrap();
        let first = r.get(&id).unwrap();
        let _guard = first.load_guard();
        r.add(spec("p", WorkerMode::Prefill, &["m"])).unwrap();
        let second = r.get(&id).unwrap();
        assert!(Arc::ptr_eq(&second.breaker, &first.breaker));
        assert_eq!(second.router_inflight_load(), 1);
    }

    #[test]
    fn upsert_adopts_a_changed_breaker_config() {
        let r = WorkerRegistry::default();
        let cb = CircuitBreakerConfig {
            cool_down: std::time::Duration::from_secs(60),
            ..Default::default()
        };
        r.add(spec("p", WorkerMode::Prefill, &[])).unwrap();
        r.add_with_cb(
            spec("p", WorkerMode::Prefill, &["m"]),
            Some(cb.clone()),
            WireProtocol::default(),
        )
        .unwrap();
        assert_eq!(
            r.get(&WorkerId("p".into())).unwrap().breaker.config(),
            Some(&cb)
        );
    }

    #[test]
    fn breaker_without_config_never_opens() {
        let r = WorkerRegistry::default();
        r.add(spec("p", WorkerMode::Prefill, &["m"])).unwrap();
        let worker = r.get(&WorkerId("p".into())).unwrap();
        for _ in 0..10 {
            worker.breaker.record_failure();
        }
        assert!(worker.breaker.would_allow());
    }

    #[test]
    fn all_is_empty_for_fresh_registry() {
        assert!(WorkerRegistry::default().all().is_empty());
    }

    #[test]
    fn remove_drops_from_all_models() {
        let r = WorkerRegistry::default();
        let _ = r.add(spec("w1", WorkerMode::Plain, &["m1", "m2"]));
        r.remove(&WorkerId("w1".into()));
        assert!(r.workers_for(&ModelId("m1".into())).is_empty());
        assert!(r.workers_for(&ModelId("m2".into())).is_empty());
    }

    #[test]
    fn all_lists_multi_model_worker_once() {
        let r = WorkerRegistry::default();
        // "a" serves two models; `all` must still list it once,
        // unlike a per-model enumeration which would double-count.
        let _ = r.add(spec("a", WorkerMode::Plain, &["m1", "m2"]));
        let _ = r.add(spec("b", WorkerMode::Plain, &["m1"]));
        let mut urls: Vec<String> = r.all().iter().map(|w| w.url.clone()).collect();
        urls.sort();
        assert_eq!(urls, vec!["http://a:30000", "http://b:30000"]);
    }

    /// `healthy_workers_for` must drop workers whose breaker is Open.
    /// An earlier version of this test asserted `healthy.len() == 2`
    /// against two workers with untouched breakers — i.e., it pinned
    /// only the no-op case (both Closed) and would have passed even if
    /// `healthy_workers_for` ignored the breaker entirely and was a
    /// thin alias for `workers_for`. Tripping one breaker and asserting
    /// the surviving set excludes it is the actual contract.
    #[test]
    fn healthy_subset_filters_via_breaker() {
        use crate::health::circuit_breaker::CircuitBreakerConfig;
        use std::num::NonZeroU32;
        use std::time::Duration;

        let r = WorkerRegistry::default();
        let _ = r.add_with_cb(
            spec("ok", WorkerMode::Plain, &["m"]),
            None,
            WireProtocol::default(),
        );
        // Give "bad" a threshold=1 breaker so a single record_failure
        // flips it to Open.
        let _ = r.add_with_cb(
            spec("bad", WorkerMode::Plain, &["m"]),
            Some(CircuitBreakerConfig {
                threshold: NonZeroU32::new(1).unwrap(),
                cool_down: Duration::from_secs(30),
            }),
            WireProtocol::default(),
        );
        let bad = r.get(&WorkerId("bad".into())).expect("bad worker present");
        bad.breaker.record_failure();
        assert!(
            !bad.breaker.would_allow(),
            "sanity: threshold=1 + one failure must Open the breaker",
        );

        let healthy = r.healthy_workers_for(&ModelId("m".into()));
        assert_eq!(
            healthy.len(),
            1,
            "only the worker with a non-Open breaker should survive",
        );
        assert_eq!(healthy[0].id, WorkerId("ok".into()));
    }

    /// Fail-open: when every worker's breaker is Open, `healthy_workers_for`
    /// returns the whole pool and closes the breakers so dispatch's `allow()`
    /// admits them, instead of `no_healthy_workers` for all traffic.
    #[test]
    fn all_breakers_open_fails_open_to_whole_pool() {
        use crate::health::circuit_breaker::CircuitBreakerConfig;
        use std::num::NonZeroU32;
        use std::time::Duration;

        let r = WorkerRegistry::default();
        for id in ["a", "b"] {
            let _ = r.add_with_cb(
                spec(id, WorkerMode::Plain, &["m"]),
                Some(CircuitBreakerConfig {
                    threshold: NonZeroU32::new(1).unwrap(),
                    cool_down: Duration::from_secs(30),
                }),
                WireProtocol::default(),
            );
            r.get(&WorkerId(id.into()))
                .unwrap()
                .breaker
                .record_failure();
        }
        let healthy = r.healthy_workers_for(&ModelId("m".into()));
        assert_eq!(healthy.len(), 2, "every worker comes back");
        assert!(
            healthy.iter().all(|w| w.breaker.allow()),
            "fail-open must close the breakers so dispatch admits them",
        );
        assert!(r.healthy_workers_for(&ModelId("absent".into())).is_empty());
    }

    /// PD prefill/decode workers and plain workers cannot coexist on the
    /// same model. The resolver bases its PD-vs-plain shape on registered
    /// workers; mixing the two forces a fallback to whichever bucket
    /// happens to be healthy when the other is breaker-open, surfacing
    /// the wrong 5xx code (`no_healthy_workers` instead of
    /// `no_prefill_workers_available`). Reject the conflicting add up
    /// front so the operator sees the misconfiguration immediately.
    #[test]
    fn plain_then_pd_for_same_model_is_rejected() {
        let r = WorkerRegistry::default();
        assert!(r.add(spec("plain", WorkerMode::Plain, &["m"])).is_ok());
        let err = r
            .add(spec("p", WorkerMode::Prefill, &["m"]))
            .expect_err("PD worker must be rejected when model already has Plain workers");
        let msg = err.to_string();
        assert!(
            msg.contains("PD") && msg.contains("plain"),
            "error must name both modes; got: {msg}"
        );
        // Existing plain worker survives the rejection.
        assert_eq!(
            r.workers_for_mode(&ModelId("m".into()), WorkerMode::Plain)
                .len(),
            1,
        );
        assert!(r
            .workers_for_mode(&ModelId("m".into()), WorkerMode::Prefill)
            .is_empty());
    }

    #[test]
    fn pd_then_plain_for_same_model_is_rejected() {
        let r = WorkerRegistry::default();
        assert!(r.add(spec("p", WorkerMode::Prefill, &["m"])).is_ok());
        assert!(r.add(spec("d", WorkerMode::Decode, &["m"])).is_ok());
        let err = r
            .add(spec("plain", WorkerMode::Plain, &["m"]))
            .expect_err("plain worker must be rejected when model already has PD workers");
        let msg = err.to_string();
        assert!(
            msg.contains("PD") && msg.contains("plain"),
            "error must name both modes; got: {msg}"
        );
    }

    #[test]
    fn plain_only_pool_admits_more_plain_workers() {
        let r = WorkerRegistry::default();
        assert!(r.add(spec("a", WorkerMode::Plain, &["m"])).is_ok());
        assert!(r.add(spec("b", WorkerMode::Plain, &["m"])).is_ok());
        assert_eq!(
            r.workers_for_mode(&ModelId("m".into()), WorkerMode::Plain)
                .len(),
            2,
        );
    }

    #[test]
    fn pd_pool_admits_more_pd_workers_in_both_roles() {
        let r = WorkerRegistry::default();
        assert!(r.add(spec("p1", WorkerMode::Prefill, &["m"])).is_ok());
        assert!(r.add(spec("p2", WorkerMode::Prefill, &["m"])).is_ok());
        assert!(r.add(spec("d1", WorkerMode::Decode, &["m"])).is_ok());
        assert_eq!(
            r.workers_for_mode(&ModelId("m".into()), WorkerMode::Prefill)
                .len(),
            2,
        );
        assert_eq!(
            r.workers_for_mode(&ModelId("m".into()), WorkerMode::Decode)
                .len(),
            1,
        );
    }

    /// Re-adding a worker with a shrunken `model_ids` must drop the worker
    /// from the models it no longer serves.  The earlier implementation
    /// only updated `by_id`, leaving the stale `by_model` entries pointing
    /// at the new worker.
    #[test]
    fn re_add_with_shrunken_model_set_drops_stale_indexes() {
        let r = WorkerRegistry::default();
        let _ = r.add(spec("w1", WorkerMode::Plain, &["m1", "m2"]));
        assert_eq!(r.workers_for(&ModelId("m2".into())).len(), 1);

        let _ = r.add(spec("w1", WorkerMode::Plain, &["m1"]));
        assert_eq!(
            r.workers_for(&ModelId("m2".into())).len(),
            0,
            "w1 no longer serves m2 after re-add"
        );
        assert_eq!(
            r.workers_for(&ModelId("m1".into())).len(),
            1,
            "w1 still serves m1"
        );
    }

    /// Re-adding the same id with a different mode reflects in
    /// `workers_for_mode`.
    #[test]
    fn re_add_with_different_mode_updates_mode_filter() {
        let r = WorkerRegistry::default();
        let _ = r.add(spec("w1", WorkerMode::Prefill, &["m"]));
        let _ = r.add(spec("w1", WorkerMode::Decode, &["m"]));
        assert_eq!(
            r.workers_for_mode(&ModelId("m".into()), WorkerMode::Prefill)
                .len(),
            0,
        );
        assert_eq!(
            r.workers_for_mode(&ModelId("m".into()), WorkerMode::Decode)
                .len(),
            1,
        );
    }

    /// On a rejected upsert with `MixedPdAndPlain`, the registry is
    /// **not** mutated — the prior entry for the rejected id stays
    /// put. Eviction (with the matching `KvEventIndex` /
    /// `RouterInflightLoadRegistry` cleanup) is the manager's responsibility;
    /// doing it here would leak orphan state in those sidecars.
    #[test]
    fn upsert_rejected_with_mixed_modes_leaves_registry_unchanged() {
        let r = WorkerRegistry::default();
        // Healthy PD pool on model m.
        let _ = r.add(spec("p", WorkerMode::Prefill, &["m"]));
        let _ = r.add(spec("d", WorkerMode::Decode, &["m"]));
        // Re-add "p" with Plain mode — discovery has reported a role flip.
        // The decode worker "d" is still on m, so validation rejects.
        let err = r
            .add(spec("p", WorkerMode::Plain, &["m"]))
            .expect_err("plain upsert must be rejected when peer decode worker remains");
        assert!(err.to_string().contains("plain"), "got: {err}");
        // Prior "p" entry survives (still Prefill). The registry
        // deliberately does NOT auto-evict on rejection — eviction
        // (and the matching sidecar cleanup) is the caller's call.
        let p = r
            .get(&WorkerId("p".into()))
            .expect("prior entry must remain — caller owns the cleanup");
        assert_eq!(p.mode(), WorkerMode::Prefill);
        assert_eq!(
            r.workers_for_mode(&ModelId("m".into()), WorkerMode::Prefill)
                .len(),
            1,
        );
        assert_eq!(
            r.workers_for_mode(&ModelId("m".into()), WorkerMode::Decode)
                .len(),
            1,
        );
    }

    /// A *new* (not-yet-registered) worker rejected with `MixedPdAndPlain`
    /// must not affect the pool. Combined with the upsert test above,
    /// this pins that rejection never mutates registry state on its own.
    #[test]
    fn rejected_new_add_leaves_pool_untouched() {
        let r = WorkerRegistry::default();
        let _ = r.add(spec("plain", WorkerMode::Plain, &["m"]));
        let err = r
            .add(spec("p", WorkerMode::Prefill, &["m"]))
            .expect_err("PD worker must be rejected against existing plain pool");
        assert!(err.to_string().contains("plain"), "got: {err}");
        assert_eq!(
            r.workers_for_mode(&ModelId("m".into()), WorkerMode::Plain)
                .len(),
            1,
        );
        assert!(r.get(&WorkerId("p".into())).is_none());
    }

    /// Concurrent registrations from `manager::register_one` race against
    /// each other: each spawned task calls `add_with_cb` in parallel, and
    /// the validate-then-insert sequence inside that method is **not**
    /// atomic. Two threads adding workers of conflicting modes for the
    /// same model can both pass the existing-workers check (each sees an
    /// empty pool) and both proceed to insert, leaving the registry in a
    /// mixed PD+plain state — exactly the corruption the
    /// `MixedPdAndPlain` check is supposed to prevent.
    ///
    /// Invariant we pin: for every model, the resulting pool must be
    /// EITHER all-Plain OR all-PD, never a mix. We don't care which
    /// "winner" mode is selected — the racing manager already serialises
    /// per-WorkerId so it's the cross-id case that needs atomicity here.
    #[test]
    fn concurrent_conflicting_modes_never_produce_mixed_pool() {
        use std::sync::Arc;
        use std::sync::Barrier;
        use std::thread;

        // All threads target one shared model so every `add_with_cb`
        // racer contends on the same `workers_for("m")` slot — that's
        // what makes the read-validate-write window of one thread
        // overlap with another's mutate. An earlier variant spread the
        // load across 4 models and did not reliably reproduce the bug
        // (per-slot contention was diluted to ~N/4 threads). 200
        // iterations × 16 threads triggers the race within the first
        // few iterations on the author's machine; post-fix the
        // invariant must hold across every iteration.
        const N_THREADS: usize = 16;
        const ITER: usize = 200;

        for iter in 0..ITER {
            let r = Arc::new(WorkerRegistry::default());
            let barrier = Arc::new(Barrier::new(N_THREADS));
            let mut handles = Vec::with_capacity(N_THREADS);
            for t in 0..N_THREADS {
                let r = Arc::clone(&r);
                let barrier = Arc::clone(&barrier);
                // Half the threads register Plain workers, half register
                // Prefill, all on the same model. With a non-atomic
                // validate→write inside `add_with_cb`, a Plain and a
                // Prefill thread both see an empty pool and both
                // succeed.
                let mode = if t % 2 == 0 {
                    WorkerMode::Plain
                } else {
                    WorkerMode::Prefill
                };
                let id = format!("iter{iter}-t{t}");
                handles.push(thread::spawn(move || {
                    barrier.wait();
                    let _ = r.add(spec(&id, mode, &["m"]));
                }));
            }
            for h in handles {
                h.join().unwrap();
            }

            // Invariant check: model is single-mode.
            let model = ModelId("m".into());
            let plain = r.workers_for_mode(&model, WorkerMode::Plain).len();
            let prefill = r.workers_for_mode(&model, WorkerMode::Prefill).len();
            let decode = r.workers_for_mode(&model, WorkerMode::Decode).len();
            let pd = prefill + decode;
            assert!(
                plain == 0 || pd == 0,
                "iter {iter}: registry holds a mixed pool — \
                 plain={plain}, prefill={prefill}, decode={decode}. \
                 The MixedPdAndPlain check in `add_with_cb` is not atomic \
                 across concurrent callers.",
            );
            // Sanity: the first thread to take the lock must succeed
            // (no peer exists yet). Defends against a degenerate "fix"
            // that satisfies the single-mode invariant by silently
            // rejecting every add.
            assert!(
                plain + pd >= 1,
                "iter {iter}: no workers were registered — \
                 the lock or mixed-mode check is starving every caller.",
            );
        }
    }

    fn profile_with_backend(backend: Option<&str>) -> EngineProfile {
        EngineProfile {
            disaggregation_transfer_backend: backend.map(str::to_owned),
            ..WireProtocol::default().into()
        }
    }

    #[test]
    fn pd_incompatible_transfer_backend_rejected_both_directions() {
        // Prefill (nixl) first, then incompatible Decode (mooncake).
        let r = WorkerRegistry::default();
        r.add_with_cb(
            spec("p1", WorkerMode::Prefill, &["m"]),
            None,
            profile_with_backend(Some("nixl")),
        )
        .unwrap();
        let err = r
            .add_with_cb(
                spec("d1", WorkerMode::Decode, &["m"]),
                None,
                profile_with_backend(Some("mooncake")),
            )
            .expect_err("decode with mooncake must be rejected against prefill with nixl");
        match &err {
            AddWorkerError::IncompatiblePdTransferBackend(conflict) => {
                assert_eq!(conflict.worker.0, "d1");
                assert_eq!(conflict.model.0, "m");
                assert_eq!(conflict.incoming_mode, "decode");
                assert_eq!(conflict.incoming_backend, "mooncake");
                assert_eq!(conflict.existing_worker.0, "p1");
                assert_eq!(conflict.existing_mode, "prefill");
                assert_eq!(conflict.existing_backend, "nixl");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let msg = err.to_string();
        assert!(
            msg.contains("mooncake")
                && msg.contains("nixl")
                && msg.contains("decode")
                && msg.contains("prefill")
                && msg.contains("--disaggregation-transfer-backend"),
            "error must be actionable; got: {msg}"
        );
        assert_eq!(r.len(), 1);
        assert!(r.get(&WorkerId("p1".into())).is_some());
        assert!(r.get(&WorkerId("d1".into())).is_none());

        // Decode (mooncake) first, then incompatible Prefill (nixl).
        let r = WorkerRegistry::default();
        r.add_with_cb(
            spec("d1", WorkerMode::Decode, &["m"]),
            None,
            profile_with_backend(Some("mooncake")),
        )
        .unwrap();
        let err = r
            .add_with_cb(
                spec("p1", WorkerMode::Prefill, &["m"]),
                None,
                profile_with_backend(Some("nixl")),
            )
            .expect_err("prefill with nixl must be rejected against decode with mooncake");
        match &err {
            AddWorkerError::IncompatiblePdTransferBackend(conflict) => {
                assert_eq!(conflict.worker.0, "p1");
                assert_eq!(conflict.incoming_mode, "prefill");
                assert_eq!(conflict.incoming_backend, "nixl");
                assert_eq!(conflict.existing_worker.0, "d1");
                assert_eq!(conflict.existing_mode, "decode");
                assert_eq!(conflict.existing_backend, "mooncake");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(r.len(), 1);
        assert!(r.get(&WorkerId("d1".into())).is_some());
        assert!(r.get(&WorkerId("p1".into())).is_none());
    }

    #[test]
    fn pd_incompatible_same_role_transfer_backend_rejected() {
        // Two prefills with differing backends would poison the pool so no
        // decode could pair with both.
        let r = WorkerRegistry::default();
        r.add_with_cb(
            spec("p1", WorkerMode::Prefill, &["m"]),
            None,
            profile_with_backend(Some("nixl")),
        )
        .unwrap();
        let err = r
            .add_with_cb(
                spec("p2", WorkerMode::Prefill, &["m"]),
                None,
                profile_with_backend(Some("mooncake")),
            )
            .expect_err("second prefill with different backend must be rejected");
        match &err {
            AddWorkerError::IncompatiblePdTransferBackend(conflict) => {
                assert_eq!(conflict.incoming_mode, "prefill");
                assert_eq!(conflict.existing_mode, "prefill");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(r.len(), 1);
        assert!(r.get(&WorkerId("p2".into())).is_none());

        // Same check for two decodes with differing backends.
        let r = WorkerRegistry::default();
        r.add_with_cb(
            spec("d1", WorkerMode::Decode, &["m"]),
            None,
            profile_with_backend(Some("mooncake")),
        )
        .unwrap();
        let err = r
            .add_with_cb(
                spec("d2", WorkerMode::Decode, &["m"]),
                None,
                profile_with_backend(Some("nixl")),
            )
            .expect_err("second decode with different backend must be rejected");
        match &err {
            AddWorkerError::IncompatiblePdTransferBackend(conflict) => {
                assert_eq!(conflict.incoming_mode, "decode");
                assert_eq!(conflict.existing_mode, "decode");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(r.len(), 1);
        assert!(r.get(&WorkerId("d2".into())).is_none());
    }

    #[test]
    fn pd_transfer_backend_error_prefers_opposite_role_peer() {
        let r = WorkerRegistry::default();
        r.add_with_cb(
            spec("a-decode", WorkerMode::Decode, &["m"]),
            None,
            profile_with_backend(Some("nixl")),
        )
        .unwrap();
        r.add_with_cb(
            spec("z-prefill", WorkerMode::Prefill, &["m"]),
            None,
            profile_with_backend(Some("nixl")),
        )
        .unwrap();
        let err = r
            .add_with_cb(
                spec("d2", WorkerMode::Decode, &["m"]),
                None,
                profile_with_backend(Some("mooncake")),
            )
            .expect_err("decode mismatch must be rejected");
        match &err {
            AddWorkerError::IncompatiblePdTransferBackend(conflict) => {
                assert_eq!(
                    conflict.existing_worker.0, "z-prefill",
                    "opposite-role peer must be reported first even when same-role id sorts earlier"
                );
                assert_eq!(conflict.existing_mode, "prefill");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn pd_compatible_and_unknown_transfer_backends_admitted() {
        let r = WorkerRegistry::default();
        // Trimmed whitespace matches exact backend.
        r.add_with_cb(
            spec("p1", WorkerMode::Prefill, &["m"]),
            None,
            profile_with_backend(Some("nixl")),
        )
        .unwrap();
        r.add_with_cb(
            spec("d1", WorkerMode::Decode, &["m"]),
            None,
            profile_with_backend(Some("  nixl  ")),
        )
        .unwrap();
        // Unknown / empty / whitespace-only backends remain backward-compatible.
        r.add_with_cb(
            spec("d-none", WorkerMode::Decode, &["m"]),
            None,
            profile_with_backend(None),
        )
        .unwrap();
        r.add_with_cb(
            spec("p-empty", WorkerMode::Prefill, &["m"]),
            None,
            profile_with_backend(Some("")),
        )
        .unwrap();
        r.add_with_cb(
            spec("d-blank", WorkerMode::Decode, &["m"]),
            None,
            profile_with_backend(Some("   ")),
        )
        .unwrap();
        assert_eq!(r.workers_for(&ModelId("m".into())).len(), 5);

        // Plain workers are unaffected by disaggregation_transfer_backend.
        let r_plain = WorkerRegistry::default();
        r_plain
            .add_with_cb(
                spec("w1", WorkerMode::Plain, &["m"]),
                None,
                profile_with_backend(Some("nixl")),
            )
            .unwrap();
        r_plain
            .add_with_cb(
                spec("w2", WorkerMode::Plain, &["m"]),
                None,
                profile_with_backend(Some("mooncake")),
            )
            .unwrap();
        assert_eq!(r_plain.workers_for(&ModelId("m".into())).len(), 2);
    }

    #[test]
    fn pd_unknown_peer_does_not_mask_explicit_backend_conflict() {
        let r = WorkerRegistry::default();
        // Legacy prefill (backend unknown) registers first, followed by a nixl decode.
        r.add_with_cb(
            spec("p-legacy", WorkerMode::Prefill, &["m"]),
            None,
            profile_with_backend(None),
        )
        .unwrap();
        r.add_with_cb(
            spec("d-nixl", WorkerMode::Decode, &["m"]),
            None,
            profile_with_backend(Some("nixl")),
        )
        .unwrap();
        // A later mooncake prefill must still be rejected against d-nixl.
        let err = r
            .add_with_cb(
                spec("p-mooncake", WorkerMode::Prefill, &["m"]),
                None,
                profile_with_backend(Some("mooncake")),
            )
            .expect_err("explicit backend conflict must still be caught alongside legacy peers");
        assert!(matches!(
            err,
            AddWorkerError::IncompatiblePdTransferBackend(_)
        ));
        assert!(r.get(&WorkerId("p-mooncake".into())).is_none());
        assert_eq!(r.workers_for(&ModelId("m".into())).len(), 2);
    }

    #[test]
    fn pd_transfer_backend_scoped_to_model_and_version_group() {
        let r = WorkerRegistry::default();
        let mut p_v1 = spec("p-v1", WorkerMode::Prefill, &["m"]);
        p_v1.version_group = Some("v1".into());
        let mut d_v2 = spec("d-v2", WorkerMode::Decode, &["m"]);
        d_v2.version_group = Some("v2".into());
        let mut d_v1_bad = spec("d-v1-bad", WorkerMode::Decode, &["m"]);
        d_v1_bad.version_group = Some("v1".into());

        r.add_with_cb(p_v1, None, profile_with_backend(Some("mooncake")))
            .unwrap();
        // Different version_group never pairs with v1 -> admitted.
        r.add_with_cb(d_v2, None, profile_with_backend(Some("nixl")))
            .unwrap();
        // Different model -> admitted.
        r.add_with_cb(
            spec("d-other-model", WorkerMode::Decode, &["m2"]),
            None,
            profile_with_backend(Some("ascend")),
        )
        .unwrap();
        // Same model and same version_group with mismatched backend -> rejected.
        let err = r
            .add_with_cb(d_v1_bad, None, profile_with_backend(Some("nixl")))
            .expect_err("mismatch within same (model, version_group) must be rejected");
        assert!(matches!(
            err,
            AddWorkerError::IncompatiblePdTransferBackend(_)
        ));
        assert!(r.get(&WorkerId("d-v1-bad".into())).is_none());
        assert_eq!(r.len(), 3);
    }

    #[test]
    fn rejected_upsert_with_incompatible_transfer_backend_leaves_registry_unchanged() {
        let r = WorkerRegistry::default();
        r.add_with_cb(
            spec("p1", WorkerMode::Prefill, &["m"]),
            None,
            profile_with_backend(Some("nixl")),
        )
        .unwrap();
        r.add_with_cb(
            spec("d1", WorkerMode::Decode, &["m"]),
            None,
            profile_with_backend(Some("nixl")),
        )
        .unwrap();

        // Upserting p1 with mooncake conflicts with peer d1(nixl); prior p1 stays intact.
        let err = r
            .add_with_cb(
                spec("p1", WorkerMode::Prefill, &["m"]),
                None,
                profile_with_backend(Some("mooncake")),
            )
            .expect_err("conflicting upsert must be rejected");
        assert!(matches!(
            err,
            AddWorkerError::IncompatiblePdTransferBackend(_)
        ));
        assert_eq!(
            r.get(&WorkerId("p1".into()))
                .unwrap()
                .disaggregation_transfer_backend(),
            Some("nixl")
        );

        // Once peer d1 is removed, sole worker p1 can change backend via upsert.
        r.remove(&WorkerId("d1".into()));
        r.add_with_cb(
            spec("p1", WorkerMode::Prefill, &["m"]),
            None,
            profile_with_backend(Some("mooncake")),
        )
        .unwrap();
        assert_eq!(
            r.get(&WorkerId("p1".into()))
                .unwrap()
                .disaggregation_transfer_backend(),
            Some("mooncake")
        );
    }

    #[test]
    fn concurrent_incompatible_pd_transfer_backends_never_mix_in_pool() {
        use std::sync::Barrier;
        use std::thread;

        const N_THREADS: usize = 16;
        const ITER: usize = 200;

        for iter in 0..ITER {
            let r = Arc::new(WorkerRegistry::default());
            let barrier = Arc::new(Barrier::new(N_THREADS));
            let mut handles = Vec::with_capacity(N_THREADS);
            for t in 0..N_THREADS {
                let r = Arc::clone(&r);
                let barrier = Arc::clone(&barrier);
                let (mode, backend) = if t % 2 == 0 {
                    (WorkerMode::Prefill, "nixl")
                } else {
                    (WorkerMode::Decode, "mooncake")
                };
                let id = format!("iter{iter}-t{t}");
                handles.push(thread::spawn(move || {
                    barrier.wait();
                    let _ = r.add_with_cb(
                        spec(&id, mode, &["m"]),
                        None,
                        profile_with_backend(Some(backend)),
                    );
                }));
            }
            for h in handles {
                h.join().unwrap();
            }

            let workers = r.workers_for(&ModelId("m".into()));
            assert!(
                !workers.is_empty(),
                "iter {iter}: at least one worker must succeed"
            );
            let backends: HashSet<_> = workers
                .iter()
                .filter_map(|w| w.disaggregation_transfer_backend())
                .collect();
            assert_eq!(
                backends.len(),
                1,
                "iter {iter}: pool mixed incompatible PD transfer backends: {backends:?}"
            );
        }
    }
}
