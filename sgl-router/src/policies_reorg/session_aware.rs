// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Bucket-scoped session placement with admitted fallback, rebinding, and
//! optional per-worker active-session admission caps.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::future::BoxFuture;

use crate::config::{AffinityConfig, AffinityMode};
use crate::discovery::ModelId;
use crate::state::affinity_store::CapBindOutcome;
use crate::state::load_monitor::engine_reported_load::{
    EngineReportedLoadSnapshot, EngineReportedLoadTable,
};
use crate::state::AffinityStore;
use crate::workers::Worker;

use super::admission::{
    partition_admitted, AdmissionLimits, Decision, EngineAdmission, EngineMetrics,
};
use super::affinity;
use super::power_of_two::PowerOfTwoPolicy;
use super::{Pick, PickError, PickRequest, Policy, Rejection, Stage};

#[derive(Debug)]
pub struct SessionAwarePolicy {
    store: Arc<AffinityStore>,
    engine_load: Arc<EngineReportedLoadTable>,
    fallback: PowerOfTwoPolicy,
    pub admission: Arc<dyn EngineAdmission>,
    pub config: AffinityConfig,
}

impl SessionAwarePolicy {
    /// The caller owns the shared store's idle timeout and sweeper lifecycle.
    pub fn new(store: Arc<AffinityStore>, engine_load: Arc<EngineReportedLoadTable>) -> Self {
        Self {
            store,
            fallback: PowerOfTwoPolicy::new(Arc::clone(&engine_load)),
            engine_load,
            admission: Arc::new(AdmissionLimits::default()),
            config: AffinityConfig {
                mode: AffinityMode::Prefer,
                ..Default::default()
            },
        }
    }

    fn format_key(stage: Stage, model: &ModelId, bucket: &str, session: &str) -> String {
        // Length prefixes keep arbitrary model, bucket and session strings
        // unambiguous, including embedded delimiters. Roles never share bindings.
        format!(
            "session:{:?}:{}:{}{}:{}{}",
            stage,
            model.0.len(),
            model.0,
            bucket.len(),
            bucket,
            session
        )
    }

    fn assignment_key(request: &PickRequest<'_>) -> Option<String> {
        let session = request.session_key.filter(|key| !key.is_empty())?;
        Some(Self::format_key(
            request.stage,
            request.model,
            request.bucket,
            session,
        ))
    }

    fn check(&self, engine: &Worker, load: &EngineReportedLoadSnapshot) -> Result<(), PickError> {
        let metrics = EngineMetrics::observe(engine, load);
        match self.admission.check(engine, &metrics)? {
            Decision::Allow => Ok(()),
            Decision::Reject(reason) => Err(PickError::AdmissionRejected(Rejection {
                engine: engine.id.clone(),
                reason,
            })),
        }
    }

    fn partition_under_session_cap(
        &self,
        engines: &[Arc<Worker>],
        max_sessions: usize,
    ) -> (Vec<Arc<Worker>>, Vec<Rejection>) {
        let mut eligible = Vec::with_capacity(engines.len());
        let mut full = Vec::new();
        for engine in engines {
            if self.store.active_sessions_on(&engine.id) < max_sessions {
                eligible.push(Arc::clone(engine));
            } else {
                full.push(Rejection {
                    engine: engine.id.clone(),
                    reason: format!("max_active_sessions_per_worker ({max_sessions})"),
                });
            }
        }
        (eligible, full)
    }

    async fn pick_bound(
        &self,
        key: String,
        bound: &Arc<Worker>,
        engines: &[Arc<Worker>],
        request: &PickRequest<'_>,
        max_sessions: Option<usize>,
    ) -> Result<Pick, PickError> {
        let load = self.engine_load.capture_snapshot(Instant::now());
        let rejection = match self.check(bound, &load) {
            Ok(()) => None,
            Err(error @ PickError::AdmissionRejected(_)) => Some(error),
            Err(error) => return Err(error),
        };
        let primary = Pick {
            engine: Arc::clone(bound),
            reason: "session_primary",
        };
        if rejection.is_none() && self.config.mode != AffinityMode::Balanced {
            return Ok(primary);
        }
        let alternatives: Vec<_> = engines
            .iter()
            .filter(|e| e.id != bound.id)
            .cloned()
            .collect();
        if alternatives.is_empty() {
            return rejection.map_or(Ok(primary), Err);
        }
        let fallback = async {
            // The fallback samples only engines that pass KV/load admission
            // and (when capped) have a free active-session slot.
            let (admitted, mut rejections) =
                partition_admitted(self.admission.as_ref(), &alternatives, &load)?;
            let candidates = if let Some(cap) = max_sessions {
                let (with_slot, full) = self.partition_under_session_cap(&admitted, cap);
                rejections.extend(full);
                with_slot
            } else {
                admitted
            };
            if candidates.is_empty() {
                return Err(PickError::NoAdmissibleEngine(rejections));
            }
            self.pick_fallback(&candidates, request).await
        }
        .await;
        let mut pick = affinity::choose(
            &self.config,
            rejection.is_none().then_some(primary.clone()),
            fallback,
            &load,
            // Without a prefix signal, either engine prefills the whole input.
            |_| request.total_input_tokens,
        )?;
        if pick.engine.id == bound.id {
            return Ok(pick);
        }
        if let Some(cap) = max_sessions {
            match self
                .store
                .try_bind_with_cap(key, &pick.engine, &alternatives, cap)
            {
                Ok(CapBindOutcome::Bound(effective)) => {
                    pick.engine = Arc::clone(effective);
                    pick.reason = "session_rebound";
                    return Ok(pick);
                }
                Ok(CapBindOutcome::Existing(effective)) => {
                    if !Arc::ptr_eq(effective, &pick.engine) {
                        self.check(effective, &load)?;
                    }
                    pick.engine = Arc::clone(effective);
                    pick.reason = "session_rebound";
                    return Ok(pick);
                }
                Err(()) => {
                    // Target filled concurrently: keep old binding untouched (no slot leak).
                    return rejection.map_or(Ok(primary), Err);
                }
            }
        }
        // Uncapped: excluding the old binding lets a concurrent replacement win.
        let effective = self.store.bind(key, &pick.engine, &alternatives);
        if !Arc::ptr_eq(effective, &pick.engine) {
            self.check(effective, &load)?;
        }
        pick.engine = Arc::clone(effective);
        pick.reason = "session_rebound";
        Ok(pick)
    }

    async fn pick_first_bind_capped(
        &self,
        key: String,
        engines: &[Arc<Worker>],
        request: &PickRequest<'_>,
        max_sessions: usize,
    ) -> Result<Pick, PickError> {
        let deadline =
            Instant::now() + Duration::from_millis(self.config.session_admission_wait_ms);
        let notifier = self.store.release_notifier();

        loop {
            // Register notification BEFORE checking occupancy to prevent lost wakeups.
            let notified = notifier.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            // A racing request for the same session may have bound it while we waited.
            if let Some(bound) = self.store.bound(&key, engines) {
                return self
                    .pick_bound(key, bound, engines, request, Some(max_sessions))
                    .await;
            }

            let load = self.engine_load.capture_snapshot(Instant::now());
            let (admitted, mut rejections) =
                partition_admitted(self.admission.as_ref(), engines, &load)?;
            if admitted.is_empty() {
                return Err(PickError::NoAdmissibleEngine(rejections));
            }

            let (with_slot, full) = self.partition_under_session_cap(&admitted, max_sessions);
            if !with_slot.is_empty() {
                let mut pick = self.pick_fallback(&with_slot, request).await?;
                match self
                    .store
                    .try_bind_with_cap(key.clone(), &pick.engine, engines, max_sessions)
                {
                    Ok(CapBindOutcome::Bound(effective)) => {
                        pick.engine = Arc::clone(effective);
                        pick.reason = "assigned";
                        return Ok(pick);
                    }
                    Ok(CapBindOutcome::Existing(effective)) => {
                        if !Arc::ptr_eq(effective, &pick.engine) {
                            self.check(effective, &load)?;
                        }
                        pick.engine = Arc::clone(effective);
                        pick.reason = "session_primary";
                        return Ok(pick);
                    }
                    Err(()) => {
                        // Another newcomer claimed the last slot on pick.engine; retry immediately.
                        continue;
                    }
                }
            }

            rejections.extend(full);
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(PickError::NoAdmissibleEngine(rejections));
            }
            if tokio::time::timeout(remaining, notified).await.is_err() {
                // One final check after timeout before rejecting.
                if let Some(bound) = self.store.bound(&key, engines) {
                    return self
                        .pick_bound(key, bound, engines, request, Some(max_sessions))
                        .await;
                }
                return Err(PickError::NoAdmissibleEngine(rejections));
            }
        }
    }
}

impl Policy for SessionAwarePolicy {
    fn pick<'a>(
        &'a self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        Box::pin(async move {
            if engines.is_empty() {
                return Err(PickError::NoCandidates);
            }
            let key = Self::assignment_key(request);
            let max_sessions = self.config.max_active_sessions_per_worker;
            if let Some(bound) = key.as_ref().and_then(|k| self.store.bound(k, engines)) {
                return self
                    .pick_bound(key.unwrap(), bound, engines, request, max_sessions)
                    .await;
            }

            if let (Some(key), Some(cap)) = (key.as_ref(), max_sessions) {
                return self
                    .pick_first_bind_capped(key.clone(), engines, request, cap)
                    .await;
            }

            // Uncapped or session-less request: preserve existing behavior verbatim.
            let load = self.engine_load.capture_snapshot(Instant::now());
            let (admitted, rejections) =
                partition_admitted(self.admission.as_ref(), engines, &load)?;
            if admitted.is_empty() {
                return Err(PickError::NoAdmissibleEngine(rejections));
            }
            let mut pick = self.pick_fallback(&admitted, request).await?;
            let Some(key) = key else {
                pick.reason = "no_session";
                return Ok(pick);
            };

            let effective = self.store.bind(key, &pick.engine, engines);
            if !Arc::ptr_eq(effective, &pick.engine) {
                // A racing first assignment wins. Check it once, without
                // rewriting a rejected binding or retrying another engine.
                self.check(effective, &load)?;
                pick.reason = "session_primary";
            } else {
                pick.reason = "assigned";
            }
            pick.engine = Arc::clone(effective);
            Ok(pick)
        })
    }

    fn fallback(&self) -> Option<&dyn Policy> {
        Some(&self.fallback)
    }

    fn release_session(
        &self,
        model: &ModelId,
        bucket: &str,
        stage: Stage,
        session_key: &str,
    ) -> bool {
        if session_key.is_empty() {
            return false;
        }
        let key = Self::format_key(stage, model, bucket, session_key);
        self.store.release(&key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{WorkerId, WorkerMode, WorkerSpec};
    use crate::state::load_monitor::router_inflight_load::MockClock;

    fn worker(id: &str) -> Arc<Worker> {
        Arc::new(Worker::new(WorkerSpec {
            id: WorkerId(id.into()),
            url: format!("http://{id}"),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        }))
    }

    fn req<'a>(model: &'a ModelId, session: Option<&'a str>) -> PickRequest<'a> {
        let mut r = PickRequest::new(model, Stage::Plain, 512);
        r.bucket = "default";
        r.session_key = session;
        r
    }

    #[tokio::test]
    async fn session_cap_admits_continuations_waits_for_release_and_leaves_no_id_unchanged() {
        let store = AffinityStore::new(Duration::from_secs(60));
        let load = EngineReportedLoadTable::new();
        let mut policy = SessionAwarePolicy::new(Arc::clone(&store), load);
        policy.config.max_active_sessions_per_worker = Some(1);
        policy.config.session_admission_wait_ms = 500;
        let policy = Arc::new(policy);

        let model = ModelId("m".into());
        let fleet = vec![worker("e0")];

        // First session binds e0 and consumes its single slot.
        let p1 = policy.pick(&fleet, &req(&model, Some("s1"))).await.unwrap();
        assert_eq!(p1.engine.id.0, "e0");
        assert_eq!(p1.reason, "assigned");
        assert_eq!(store.active_sessions_on(&fleet[0].id), 1);

        // Continuation of s1 never queues and never double-counts.
        let p1_cont = policy.pick(&fleet, &req(&model, Some("s1"))).await.unwrap();
        assert_eq!(p1_cont.engine.id.0, "e0");
        assert_eq!(p1_cont.reason, "session_primary");
        assert_eq!(store.active_sessions_on(&fleet[0].id), 1);

        // Request without session ID bypasses the session cap unchanged.
        let no_id = policy.pick(&fleet, &req(&model, None)).await.unwrap();
        assert_eq!(no_id.engine.id.0, "e0");
        assert_eq!(no_id.reason, "no_session");
        assert_eq!(store.active_sessions_on(&fleet[0].id), 1);

        // Newcomer s2 waits until s1 is explicitly released, then admits immediately.
        let p_clone = Arc::clone(&policy);
        let fleet_clone = fleet.clone();
        let model_clone = model.clone();
        let waiter = tokio::spawn(async move {
            p_clone
                .pick(&fleet_clone, &req(&model_clone, Some("s2")))
                .await
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(!waiter.is_finished());
        assert!(policy.release_session(&model, "default", Stage::Plain, "s1"));

        let p2 = waiter.await.unwrap().unwrap();
        assert_eq!(p2.engine.id.0, "e0");
        assert_eq!(p2.reason, "assigned");
        assert_eq!(store.active_sessions_on(&fleet[0].id), 1);
    }

    #[tokio::test]
    async fn session_cap_bounded_wait_times_out_and_idle_expiry_reclaims_slot() {
        let clock = Arc::new(MockClock::new(Instant::now()));
        let store = AffinityStore::with_clock(Duration::from_secs(10), clock.clone());
        let load = EngineReportedLoadTable::new();
        let mut policy = SessionAwarePolicy::new(Arc::clone(&store), load);
        policy.config.max_active_sessions_per_worker = Some(1);
        policy.config.session_admission_wait_ms = 40;

        let model = ModelId("m".into());
        let fleet = vec![worker("e0")];

        policy.pick(&fleet, &req(&model, Some("s1"))).await.unwrap();
        // s2 times out cleanly after bounded wait while s1 holds the slot (e.g. tool-wait).
        let err = policy
            .pick(&fleet, &req(&model, Some("s2")))
            .await
            .unwrap_err();
        assert!(matches!(err, PickError::NoAdmissibleEngine(_)));
        assert_eq!(store.active_sessions_on(&fleet[0].id), 1);

        // Idle expiry frees the slot so s2 can now be admitted.
        clock.advance(Duration::from_secs(15));
        assert_eq!(store.sweep_expired(), 1);
        assert_eq!(store.active_sessions_on(&fleet[0].id), 0);

        let p2 = policy.pick(&fleet, &req(&model, Some("s2"))).await.unwrap();
        assert_eq!(p2.engine.id.0, "e0");
        assert_eq!(store.active_sessions_on(&fleet[0].id), 1);
    }

    #[tokio::test]
    async fn session_cap_preserves_kv_capacity_admission_limits() {
        let store = AffinityStore::new(Duration::from_secs(60));
        let load = EngineReportedLoadTable::new();
        let mut policy = SessionAwarePolicy::new(Arc::clone(&store), Arc::clone(&load));
        policy.config.max_active_sessions_per_worker = Some(4);
        policy.config.session_admission_wait_ms = 20;
        policy.admission = Arc::new(AdmissionLimits {
            max_inflight_requests: Some(1),
            ..Default::default()
        });

        let model = ModelId("m".into());
        let w = worker("e0");
        w.active_requests
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let fleet = vec![w];

        // Even though session slots are free (0 < 4), KV/inflight admission rejects immediately.
        let err = policy
            .pick(&fleet, &req(&model, Some("s1")))
            .await
            .unwrap_err();
        assert!(matches!(err, PickError::NoAdmissibleEngine(_)));
        assert_eq!(store.len(), 0);
    }
}
