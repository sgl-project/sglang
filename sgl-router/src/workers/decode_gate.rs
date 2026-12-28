// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::discovery::WorkerId;
use dashmap::DashMap;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

#[derive(Debug)]
pub struct DecodeGate {
    limit: Option<NonZeroU32>,
    gates: DashMap<(WorkerId, Option<u32>), Arc<Semaphore>>,
}

impl DecodeGate {
    pub fn new(limit: Option<NonZeroU32>) -> Self {
        Self {
            limit,
            gates: DashMap::new(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.limit.is_some()
    }

    pub async fn admit(&self, worker: &WorkerId, rank: Option<u32>, slot: &DecodeSlot) {
        let Some(limit) = self.limit else { return };
        let gate = Arc::clone(
            &self
                .gates
                .entry((worker.clone(), rank))
                .or_insert_with(|| Arc::new(Semaphore::new(limit.get() as usize))),
        );
        let permit = gate.acquire_owned().await.expect("gates are never closed");
        *slot.0.lock().unwrap() = Some(permit);
    }

    /// Drop every per-rank gate entry for `worker`.
    ///
    /// Called by [`crate::workers::manager`] when a worker is removed or leaves
    /// the prefill role so departed workers do not leak semaphores indefinitely.
    /// In-flight [`DecodeSlot`]s hold an [`OwnedSemaphorePermit`] (which retains
    /// its own `Arc<Semaphore>`), so removing the map entry never aborts or
    /// panics active requests; a later `admit` for the same `WorkerId` starts
    /// with a fresh semaphore.
    pub fn remove_worker(&self, worker: &WorkerId) {
        if self.limit.is_none() {
            return;
        }
        self.gates.retain(|(id, _), _| id != worker);
    }

    /// Number of tracked `(worker, dp_rank)` gate entries.
    pub fn len(&self) -> usize {
        self.gates.len()
    }

    /// Whether no `(worker, dp_rank)` gate entries are currently tracked.
    pub fn is_empty(&self) -> bool {
        self.gates.is_empty()
    }
}

#[derive(Debug, Clone, Default)]
pub struct DecodeSlot(Arc<Mutex<Option<OwnedSemaphorePermit>>>);

impl DecodeSlot {
    pub fn release(&self) {
        self.0.lock().unwrap().take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn remove_worker_evicts_all_ranks_and_preserves_other_workers() {
        let gate = DecodeGate::new(NonZeroU32::new(2));
        let w1 = WorkerId("ns/pod-1".into());
        let w2 = WorkerId("ns/pod-2".into());

        for (worker, rank) in [
            (&w1, None),
            (&w1, Some(0)),
            (&w1, Some(1)),
            (&w2, Some(0)),
            (&w2, Some(1)),
        ] {
            let slot = DecodeSlot::default();
            gate.admit(worker, rank, &slot).await;
            slot.release();
        }
        assert_eq!(gate.len(), 5);

        gate.remove_worker(&w1);
        assert_eq!(
            gate.len(),
            2,
            "removing w1 must evict all of its ranks while keeping w2 intact"
        );
        assert!(!gate.is_empty());

        // Re-admitting w2 reuses its existing entries without growing the map.
        for rank in [Some(0), Some(1)] {
            let slot = DecodeSlot::default();
            gate.admit(&w2, rank, &slot).await;
            slot.release();
        }
        assert_eq!(gate.len(), 2);

        // Removing an unknown worker is a no-op; removing w2 empties the map.
        gate.remove_worker(&WorkerId("ns/unknown".into()));
        assert_eq!(gate.len(), 2);

        gate.remove_worker(&w2);
        assert_eq!(gate.len(), 0);
        assert!(gate.is_empty());
    }

    #[tokio::test]
    async fn remove_worker_on_disabled_gate_is_noop() {
        let gate = DecodeGate::new(None);
        let w1 = WorkerId("ns/pod-1".into());
        let slot = DecodeSlot::default();
        gate.admit(&w1, Some(0), &slot).await;
        assert!(gate.is_empty());

        gate.remove_worker(&w1);
        assert!(gate.is_empty());
        slot.release();
    }

    #[tokio::test]
    async fn inflight_slot_and_waiter_complete_cleanly_after_remove_worker() {
        let gate = Arc::new(DecodeGate::new(NonZeroU32::new(1)));
        let w1 = WorkerId("ns/pod-1".into());

        // Hold the sole permit on (w1, Some(0)).
        let inflight = DecodeSlot::default();
        gate.admit(&w1, Some(0), &inflight).await;
        assert_eq!(gate.len(), 1);

        // Park a second task waiting on the same semaphore before eviction.
        let gate_waiter = Arc::clone(&gate);
        let w1_waiter = w1.clone();
        let waiter = tokio::spawn(async move {
            let slot = DecodeSlot::default();
            gate_waiter.admit(&w1_waiter, Some(0), &slot).await;
            slot.release();
        });
        tokio::task::yield_now().await;

        // Evict w1 while both the permit holder and waiter are active.
        gate.remove_worker(&w1);
        assert!(gate.is_empty());

        // Releasing the in-flight permit wakes the waiter without panic or error.
        inflight.release();
        tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .expect("waiter must wake after in-flight slot releases")
            .expect("waiter task must not panic");
        assert!(gate.is_empty());
    }

    #[tokio::test]
    async fn re_adding_worker_after_remove_creates_fresh_semaphore() {
        let gate = Arc::new(DecodeGate::new(NonZeroU32::new(1)));
        let w1 = WorkerId("ns/pod-1".into());

        // Old worker holds its sole permit.
        let old_slot = DecodeSlot::default();
        gate.admit(&w1, Some(0), &old_slot).await;
        gate.remove_worker(&w1);
        assert!(gate.is_empty());

        // Re-admitting the same WorkerId allocates a fresh semaphore and is not
        // blocked by the departed worker's in-flight slot.
        let new_slot = DecodeSlot::default();
        tokio::time::timeout(Duration::from_secs(1), gate.admit(&w1, Some(0), &new_slot))
            .await
            .expect("fresh semaphore must admit immediately without blocking on old slot");
        assert_eq!(gate.len(), 1);

        // The fresh semaphore still enforces limit=1 for concurrent callers.
        let gate_second = Arc::clone(&gate);
        let w1_second = w1.clone();
        let second = tokio::spawn(async move {
            let slot = DecodeSlot::default();
            gate_second.admit(&w1_second, Some(0), &slot).await;
            slot.release();
        });
        tokio::task::yield_now().await;
        assert!(
            !second.is_finished(),
            "fresh semaphore must still enforce the concurrency limit"
        );

        new_slot.release();
        tokio::time::timeout(Duration::from_secs(2), second)
            .await
            .expect("second caller must be admitted once new_slot releases")
            .expect("second task must not panic");
        old_slot.release();
        assert_eq!(gate.len(), 1);
    }

    #[tokio::test]
    async fn churn_of_ten_thousand_ephemeral_dp_workers_leaks_zero_entries() {
        const WORKERS: usize = 10_000;
        const DP_RANKS: u32 = 8;

        let gate = DecodeGate::new(NonZeroU32::new(1));
        for i in 0..WORKERS {
            let id = WorkerId(format!("default/prefill-pod-{i}"));
            for rank in 0..DP_RANKS {
                let slot = DecodeSlot::default();
                gate.admit(&id, Some(rank), &slot).await;
                slot.release();
            }
            assert_eq!(gate.len(), DP_RANKS as usize);
            gate.remove_worker(&id);
        }
        assert_eq!(gate.len(), 0);
        assert!(gate.is_empty());
    }
}
