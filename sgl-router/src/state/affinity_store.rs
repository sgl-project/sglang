// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Session and routing-key assignments with idle expiry and optional per-worker
//! active-session caps. The store keeps bindings and per-worker occupancy counts;
//! deciding whether to reuse, create, wait for, or replace a binding is the policy's.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::Notify;

use super::load_monitor::router_inflight_load::{
    spawn_sweeper, Clock, JanitorHandle, SystemTimeClock,
};
use crate::discovery::WorkerId;
use crate::workers::Worker;

#[derive(Debug)]
struct Assignment {
    engine: WorkerId,
    last_seen: Instant,
}

#[derive(Debug, Default)]
struct StoreState {
    assignments: HashMap<String, Assignment>,
    worker_counts: HashMap<WorkerId, usize>,
}

impl StoreState {
    fn inc(&mut self, worker: &WorkerId) {
        *self.worker_counts.entry(worker.clone()).or_insert(0) += 1;
    }

    fn dec(&mut self, worker: &WorkerId) {
        if let Some(count) = self.worker_counts.get_mut(worker) {
            if *count <= 1 {
                self.worker_counts.remove(worker);
            } else {
                *count -= 1;
            }
        }
    }

    fn count(&self, worker: &WorkerId) -> usize {
        self.worker_counts.get(worker).copied().unwrap_or(0)
    }
}

/// Outcome of an atomic capped bind attempt.
#[derive(Debug)]
pub enum CapBindOutcome<'e> {
    /// A racing or existing live binding in `engines` won; no new slot was consumed.
    Existing(&'e Arc<Worker>),
    /// Bound `engine` and reserved one active-session slot on it.
    Bound(&'e Arc<Worker>),
}

#[derive(Debug)]
pub struct AffinityStore {
    state: Mutex<StoreState>,
    slot_released: Arc<Notify>,
    clock: Arc<dyn Clock>,
    idle: Duration,
}

impl AffinityStore {
    pub fn new(idle: Duration) -> Arc<Self> {
        Self::with_clock(idle, Arc::new(SystemTimeClock))
    }

    pub fn with_clock(idle: Duration, clock: Arc<dyn Clock>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(StoreState::default()),
            slot_released: Arc::new(Notify::new()),
            clock,
            idle,
        })
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, StoreState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Number of currently bound sessions (including tool-wait sessions) on `worker`.
    pub fn active_sessions_on(&self, worker: &WorkerId) -> usize {
        self.lock_state().count(worker)
    }

    /// Notifier woken whenever any worker frees an active-session slot (explicit
    /// release, idle expiry, or migration away from a worker).
    pub fn release_notifier(&self) -> Arc<Notify> {
        Arc::clone(&self.slot_released)
    }

    /// The bound engine when it is still among `engines`; refreshes the binding.
    pub fn bound<'e>(&self, key: &str, engines: &'e [Arc<Worker>]) -> Option<&'e Arc<Worker>> {
        let mut state = self.lock_state();
        let assignment = state.assignments.get_mut(key)?;
        let engine = engines
            .iter()
            .find(|engine| engine.id == assignment.engine)?;
        assignment.last_seen = self.clock.now();
        Some(engine)
    }

    pub fn contains(&self, key: &str) -> bool {
        self.lock_state().assignments.contains_key(key)
    }

    /// The bound engine id, whether or not it is still a candidate.
    pub fn binding(&self, key: &str) -> Option<WorkerId> {
        self.lock_state()
            .assignments
            .get(key)
            .map(|a| a.engine.clone())
    }

    /// Binds `engine`, unless a concurrent pick already bound another engine
    /// that is still in `engines`; that binding wins so racing first touches
    /// converge on one engine.
    pub fn bind<'e>(
        &self,
        key: String,
        engine: &'e Arc<Worker>,
        engines: &'e [Arc<Worker>],
    ) -> &'e Arc<Worker> {
        let now = self.clock.now();
        let mut notify = false;
        let chosen = {
            let mut state = self.lock_state();
            if let Some(existing) = state.assignments.get(&key) {
                let existing_id = existing.engine.clone();
                if let Some(bound) = engines.iter().find(|bound| bound.id == existing_id) {
                    if let Some(entry) = state.assignments.get_mut(&key) {
                        entry.last_seen = now;
                    }
                    bound
                } else {
                    state.dec(&existing_id);
                    state.inc(&engine.id);
                    if let Some(entry) = state.assignments.get_mut(&key) {
                        entry.engine = engine.id.clone();
                        entry.last_seen = now;
                    }
                    notify = true;
                    engine
                }
            } else {
                state.inc(&engine.id);
                state.assignments.insert(
                    key,
                    Assignment {
                        engine: engine.id.clone(),
                        last_seen: now,
                    },
                );
                engine
            }
        };
        if notify {
            self.slot_released.notify_waiters();
        }
        chosen
    }

    /// Atomically binds `key` to `engine` only if `engine` has fewer than
    /// `max_sessions` active sessions.
    ///
    /// - If `key` is already bound to a worker present in `engines`, refreshes
    ///   `last_seen` and returns `Ok(CapBindOutcome::Existing(bound))` without
    ///   consuming another slot.
    /// - If `key` is bound to an engine NOT in `engines` (migration or dead
    ///   engine), reserves a slot on `engine` and atomically frees the old
    ///   engine's slot. If `engine` is at `max_sessions`, leaves the previous
    ///   binding untouched and returns `Err(())`.
    /// - If `key` is unbound and `engine` is at `max_sessions`, returns `Err(())`.
    pub fn try_bind_with_cap<'e>(
        &self,
        key: String,
        engine: &'e Arc<Worker>,
        engines: &'e [Arc<Worker>],
        max_sessions: usize,
    ) -> Result<CapBindOutcome<'e>, ()> {
        let now = self.clock.now();
        let mut notify = false;
        let outcome = {
            let mut state = self.lock_state();
            if let Some(existing) = state.assignments.get(&key) {
                let existing_id = existing.engine.clone();
                if let Some(bound) = engines.iter().find(|bound| bound.id == existing_id) {
                    if let Some(entry) = state.assignments.get_mut(&key) {
                        entry.last_seen = now;
                    }
                    Ok(CapBindOutcome::Existing(bound))
                } else if state.count(&engine.id) >= max_sessions {
                    Err(())
                } else {
                    state.dec(&existing_id);
                    state.inc(&engine.id);
                    if let Some(entry) = state.assignments.get_mut(&key) {
                        entry.engine = engine.id.clone();
                        entry.last_seen = now;
                    }
                    notify = true;
                    Ok(CapBindOutcome::Bound(engine))
                }
            } else if state.count(&engine.id) >= max_sessions {
                Err(())
            } else {
                state.inc(&engine.id);
                state.assignments.insert(
                    key,
                    Assignment {
                        engine: engine.id.clone(),
                        last_seen: now,
                    },
                );
                Ok(CapBindOutcome::Bound(engine))
            }
        };
        if notify {
            self.slot_released.notify_waiters();
        }
        outcome
    }

    /// Explicitly ends a session binding, reclaiming its worker slot and waking
    /// any waiting newcomers. Returns `true` if a binding was removed.
    pub fn release(&self, key: &str) -> bool {
        let removed = {
            let mut state = self.lock_state();
            if let Some(old) = state.assignments.remove(key) {
                state.dec(&old.engine);
                true
            } else {
                false
            }
        };
        if removed {
            self.slot_released.notify_waiters();
        }
        removed
    }

    pub fn len(&self) -> usize {
        self.lock_state().assignments.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lock_state().assignments.is_empty()
    }

    pub fn sweep_expired(&self) -> usize {
        let now = self.clock.now();
        let removed = {
            let mut state = self.lock_state();
            let expired: Vec<String> = state
                .assignments
                .iter()
                .filter(|(_, assignment)| {
                    now.saturating_duration_since(assignment.last_seen) > self.idle
                })
                .map(|(k, _)| k.clone())
                .collect();
            let count = expired.len();
            for key in expired {
                if let Some(old) = state.assignments.remove(&key) {
                    state.dec(&old.engine);
                }
            }
            count
        };
        if removed > 0 {
            self.slot_released.notify_waiters();
        }
        removed
    }

    /// Periodic eviction; `None` outside a Tokio runtime.
    pub fn spawn_sweeper(self: &Arc<Self>, interval: Duration) -> Option<JanitorHandle> {
        let store = Arc::clone(self);
        tokio::runtime::Handle::try_current()
            .ok()
            .map(|_| spawn_sweeper(move || store.sweep_expired(), interval, "affinity-eviction"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerMode, WorkerSpec};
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

    #[test]
    fn a_live_binding_wins_over_a_later_bind_and_a_dead_one_is_replaced() {
        let store = AffinityStore::new(Duration::from_secs(60));
        let (a, b) = (worker("a"), worker("b"));
        let fleet = [a.clone(), b.clone()];
        assert_eq!(store.bind("k".into(), &a, &fleet).id.0, "a");
        assert_eq!(store.active_sessions_on(&a.id), 1);
        assert_eq!(store.bind("k".into(), &b, &fleet).id.0, "a");
        assert_eq!(store.active_sessions_on(&a.id), 1);
        assert_eq!(store.active_sessions_on(&b.id), 0);
        assert_eq!(store.bind("k".into(), &b, &fleet[1..]).id.0, "b");
        assert_eq!(store.active_sessions_on(&a.id), 0);
        assert_eq!(store.active_sessions_on(&b.id), 1);
        assert_eq!(store.bound("k", &fleet).unwrap().id.0, "b");
        assert!(store.bound("k", &fleet[..1]).is_none());
    }

    #[test]
    fn idle_bindings_are_swept_and_hits_refresh() {
        let clock = Arc::new(MockClock::new(Instant::now()));
        let store = AffinityStore::with_clock(Duration::from_secs(10), clock.clone());
        let fleet = [worker("a")];
        store.bind("hot".into(), &fleet[0], &fleet);
        store.bind("cold".into(), &fleet[0], &fleet);
        assert_eq!(store.active_sessions_on(&fleet[0].id), 2);
        clock.advance(Duration::from_secs(8));
        store.bound("hot", &fleet);
        clock.advance(Duration::from_secs(8));
        assert_eq!(store.sweep_expired(), 1);
        assert!(store.contains("hot") && !store.contains("cold"));
        assert_eq!(store.active_sessions_on(&fleet[0].id), 1);
    }

    #[test]
    fn concurrent_bindings_do_not_count_as_evictions() {
        use std::sync::Barrier;

        let clock = Arc::new(MockClock::new(Instant::now()));
        let store = AffinityStore::with_clock(Duration::from_secs(60), clock);
        let engine = worker("a");
        let start = Arc::new(Barrier::new(5));
        std::thread::scope(|scope| {
            for writer in 0..4 {
                let store = Arc::clone(&store);
                let engine = Arc::clone(&engine);
                let start = Arc::clone(&start);
                scope.spawn(move || {
                    start.wait();
                    for key in 0..5000 {
                        store.bind(
                            format!("{writer}-{key}"),
                            &engine,
                            std::slice::from_ref(&engine),
                        );
                    }
                });
            }
            start.wait();
            for _ in 0..1000 {
                // The clock never advances: every binding must survive,
                // even when requests insert new keys during a sweep.
                assert_eq!(store.sweep_expired(), 0);
            }
        });
        assert_eq!(store.len(), 20_000);
        assert_eq!(store.active_sessions_on(&engine.id), 20_000);
    }

    #[test]
    fn capped_bind_enforces_limit_supports_migration_rollback_and_explicit_release() {
        let store = AffinityStore::new(Duration::from_secs(60));
        let (a, b) = (worker("a"), worker("b"));
        let fleet = [a.clone(), b.clone()];

        assert!(matches!(
            store.try_bind_with_cap("s1".into(), &a, &fleet, 2),
            Ok(CapBindOutcome::Bound(w)) if w.id == a.id
        ));
        // Duplicate continuation on existing key does not double-count.
        assert!(matches!(
            store.try_bind_with_cap("s1".into(), &a, &fleet, 2),
            Ok(CapBindOutcome::Existing(w)) if w.id == a.id
        ));
        assert_eq!(store.active_sessions_on(&a.id), 1);

        assert!(store.try_bind_with_cap("s2".into(), &a, &fleet, 2).is_ok());
        assert_eq!(store.active_sessions_on(&a.id), 2);
        // Third session on worker a is rejected at cap=2.
        assert!(store.try_bind_with_cap("s3".into(), &a, &fleet, 2).is_err());
        assert_eq!(store.active_sessions_on(&a.id), 2);

        // Fill worker b to cap=2.
        assert!(store.try_bind_with_cap("s3".into(), &b, &fleet, 2).is_ok());
        assert!(store.try_bind_with_cap("s4".into(), &b, &fleet, 2).is_ok());
        // Migration of s1 from a -> b fails atomically because b is full; s1 stays on a.
        assert!(store
            .try_bind_with_cap("s1".into(), &b, &fleet[1..], 2)
            .is_err());
        assert_eq!(store.binding("s1"), Some(a.id.clone()));
        assert_eq!(store.active_sessions_on(&a.id), 2);
        assert_eq!(store.active_sessions_on(&b.id), 2);

        // Explicit release frees a slot on b and allows atomic migration from a -> b.
        assert!(store.release("s3"));
        assert!(!store.release("s3")); // idempotent
        assert_eq!(store.active_sessions_on(&b.id), 1);

        assert!(matches!(
            store.try_bind_with_cap("s1".into(), &b, &fleet[1..], 2),
            Ok(CapBindOutcome::Bound(w)) if w.id == b.id
        ));
        assert_eq!(store.active_sessions_on(&a.id), 1);
        assert_eq!(store.active_sessions_on(&b.id), 2);
        assert_eq!(store.binding("s1"), Some(b.id.clone()));
    }

    #[test]
    fn concurrent_capped_binds_never_exceed_cap_or_double_count_continuations() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;

        let store = AffinityStore::new(Duration::from_secs(60));
        let engine = worker("a");
        let fleet = [engine.clone()];
        let cap = 32usize;
        let bound_new = AtomicUsize::new(0);
        let start = Arc::new(Barrier::new(8));

        std::thread::scope(|scope| {
            // 4 threads racing 200 distinct newcomer keys against cap=32.
            for t in 0..4 {
                let store = Arc::clone(&store);
                let engine = Arc::clone(&engine);
                let fleet = fleet.clone();
                let start = Arc::clone(&start);
                let bound_new = &bound_new;
                scope.spawn(move || {
                    start.wait();
                    for i in 0..200 {
                        let key = format!("new-{t}-{i}");
                        if let Ok(CapBindOutcome::Bound(_)) =
                            store.try_bind_with_cap(key, &engine, &fleet, cap)
                        {
                            bound_new.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
            // 4 threads hammering duplicate binds on the SAME key "shared-key".
            for _ in 0..4 {
                let store = Arc::clone(&store);
                let engine = Arc::clone(&engine);
                let fleet = fleet.clone();
                let start = Arc::clone(&start);
                let bound_new = &bound_new;
                scope.spawn(move || {
                    start.wait();
                    for _ in 0..500 {
                        if let Ok(CapBindOutcome::Bound(_)) =
                            store.try_bind_with_cap("shared-key".into(), &engine, &fleet, cap)
                        {
                            bound_new.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });

        assert_eq!(bound_new.load(Ordering::Relaxed), cap);
        assert_eq!(store.active_sessions_on(&engine.id), cap);
        assert_eq!(store.len(), cap);
    }
}
