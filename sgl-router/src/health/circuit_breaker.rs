// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

// NOTE: `opened_at` uses `tokio::time::Instant` rather than `std::time::Instant`
// so that `#[tokio::test(start_paused = true)]` + `tokio::time::advance` can
// move the clock forward in tests. `std::time::Instant` is not paused by
// tokio's mock clock, so `elapsed()` would always return near-zero inside a
// paused-time test, preventing the Open → HalfOpen transition from being
// exercised deterministically.

use std::num::NonZeroU32;
use std::sync::Mutex;
use std::time::Duration;
use tokio::time::Instant;

/// Consistent `(admit, state_code)` pair read under a single breaker lock.
/// See [`CircuitBreaker::snapshot`].
#[derive(Debug, Clone, Copy)]
pub struct CircuitSnapshot {
    /// Would the breaker admit a request right now (`would_allow` semantics).
    pub admit: bool,
    /// State code: 0=closed, 1=open, 2=half_open.
    pub state_code: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CircuitBreakerConfig {
    pub threshold: NonZeroU32,
    pub cool_down: Duration,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            threshold: NonZeroU32::new(3).expect("3 is non-zero"),
            cool_down: Duration::from_secs(30),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum State {
    Closed,
    Open { opened_at: Instant },
    HalfOpen { probe_in_flight: bool },
}

#[derive(Debug)]
struct Inner {
    state: State,
    consecutive_failures: u32,
    probe_generation: u64,
}

#[derive(Debug)]
pub struct CircuitBreaker {
    inner: Mutex<Inner>,
    config: CircuitBreakerConfig,
    /// A disabled breaker ignores failures, so it never opens.
    enabled: bool,
}

impl CircuitBreaker {
    pub fn new() -> Self {
        Self::with_config(CircuitBreakerConfig::default())
    }

    pub fn with_config(config: CircuitBreakerConfig) -> Self {
        Self {
            inner: Mutex::new(Inner {
                state: State::Closed,
                consecutive_failures: 0,
                probe_generation: 0,
            }),
            config,
            enabled: true,
        }
    }

    /// The breaker of every worker under `--disable-circuit-breaker`.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::new()
        }
    }

    /// `None` for a [`disabled`](Self::disabled) breaker.
    pub fn config(&self) -> Option<&CircuitBreakerConfig> {
        self.enabled.then_some(&self.config)
    }

    /// Non-mutating predicate: would [`allow`] return `true` if called
    /// right now?
    ///
    /// Used by enumeration / filter paths (e.g.
    /// [`crate::workers::registry::WorkerRegistry::healthy_workers_for`])
    /// that need to inspect breaker readiness without claiming a half-open
    /// probe slot. Calling `allow()` for filtering would leak probe slots
    /// to unselected candidates and starve dispatch: the policy would
    /// enumerate a worker as "healthy", then the proxy's `allow()` at
    /// dispatch time would see `probe_in_flight=true` and reject.
    ///
    /// Semantics:
    /// - `Closed` → `true`
    /// - `Open` past `cool_down` → `true` (a probe slot is available)
    /// - `Open` within `cool_down` → `false`
    /// - `HalfOpen { probe_in_flight: true }` → `false`
    /// - `HalfOpen { probe_in_flight: false }` → `true`
    pub fn would_allow(&self) -> bool {
        let g = self.inner.lock().unwrap();
        match g.state {
            State::Closed => true,
            State::Open { opened_at } => opened_at.elapsed() >= self.config.cool_down,
            State::HalfOpen { probe_in_flight } => !probe_in_flight,
        }
    }

    /// Single-lock snapshot of `(admit, state_code)` for the `/metrics`
    /// scrape path, feeding `sgl_router_worker_health` and
    /// `sgl_router_worker_cb_state` (0=closed, 1=open, 2=half_open). Reading
    /// admit and state separately would take the lock twice and could observe
    /// a transition between the two reads, emitting a self-contradictory pair
    /// for one scrape. This reads both under one lock so they always agree.
    ///
    /// Note `admit` and `state_code` can still legitimately disagree within
    /// a *consistent* read: an `Open` breaker past its cooldown returns
    /// `admit=true` (a probe slot is available) while `state_code=1`. That
    /// is the breaker's real state, not a race.
    pub fn snapshot(&self) -> CircuitSnapshot {
        let g = self.inner.lock().unwrap();
        let (admit, state_code) = match g.state {
            State::Closed => (true, 0),
            State::Open { opened_at } => (opened_at.elapsed() >= self.config.cool_down, 1),
            State::HalfOpen { probe_in_flight } => (!probe_in_flight, 2),
        };
        CircuitSnapshot { admit, state_code }
    }

    /// Admit a caller that will explicitly record its outcome.
    pub fn allow(&self) -> bool {
        self.acquire().map(|permit| permit.disarm()).is_some()
    }

    /// Claim admission, releasing an unfinished recovery probe on cancellation.
    pub fn acquire(&self) -> Option<CircuitPermit<'_>> {
        let mut g = self.inner.lock().unwrap();
        let generation = match g.state {
            State::Closed => None,
            State::Open { opened_at } if opened_at.elapsed() < self.config.cool_down => {
                return None;
            }
            State::HalfOpen {
                probe_in_flight: true,
            } => return None,
            _ => {
                g.probe_generation = g.probe_generation.wrapping_add(1);
                g.state = State::HalfOpen {
                    probe_in_flight: true,
                };
                Some(g.probe_generation)
            }
        };
        Some(CircuitPermit {
            breaker: self,
            generation,
        })
    }

    /// Record a successful response.
    ///
    /// - **Closed:** clears `consecutive_failures`.
    /// - **HalfOpen:** closes the breaker and clears `consecutive_failures`.
    /// - **Open:** no-op. `allow` / `acquire` gate admission, not completion,
    ///   so an already-in-flight request admitted before the breaker tripped
    ///   can finish while `Open`; it must not prematurely close the breaker
    ///   before `cool_down` elapses and a half-open probe succeeds. Use
    ///   [`reset`](Self::reset) to force an `Open` breaker closed.
    pub fn record_success(&self) {
        let mut g = self.inner.lock().unwrap();
        if matches!(g.state, State::Closed | State::HalfOpen { .. }) {
            g.consecutive_failures = 0;
            g.state = State::Closed;
        }
    }

    /// Force the breaker Closed with a clean failure streak, whatever its state.
    /// Used by [`crate::workers::registry::WorkerRegistry::healthy_workers_for`]
    /// to fail open when every worker's breaker is shut. A probe still in
    /// flight resolves normally against the Closed breaker.
    pub fn reset(&self) {
        let mut g = self.inner.lock().unwrap();
        g.consecutive_failures = 0;
        g.state = State::Closed;
    }

    pub fn record_failure(&self) {
        if !self.enabled {
            return;
        }
        let mut g = self.inner.lock().unwrap();
        match g.state {
            State::Closed | State::HalfOpen { .. } => {
                g.consecutive_failures += 1;
                if g.consecutive_failures >= self.config.threshold.get() {
                    g.state = State::Open {
                        opened_at: Instant::now(),
                    };
                }
            }
            State::Open { .. } => {
                // Already open: ticking consecutive_failures or refreshing opened_at
                // would pin us Open during a failure storm. The cool_down is
                // measured from first-open; failures during Open are ignored.
            }
        }
    }

    /// Record a backpressure response (HTTP 503 / 429): the worker answered, so
    /// it is responsive — busy, not faulty.
    ///
    /// - **Closed:** no-op. A busy worker must not open the breaker, and —
    ///   unlike [`record_success`](Self::record_success) — backpressure must
    ///   NOT reset an in-progress failure streak, so a worker interleaving real
    ///   5xx faults with 503s still trips.
    /// - **HalfOpen:** close. Any response observed here proves the worker is
    ///   answering, which is what the probe exists to find out. Leaving HalfOpen
    ///   unresolved would wedge the breaker permanently — the probe slot is
    ///   released only by a success or failure, and backpressure is neither —
    ///   shutting a recovered-but-busy worker out forever (a worse false-shed
    ///   than the one ignoring 503 removes). The responder is not necessarily
    ///   the probe: [`allow`](Self::allow) gates admission, not completion, so a
    ///   request admitted while Closed can land here. [`record_success`] has the
    ///   same property.
    /// - **Open:** no-op, and reachable — `allow` gates admission, not
    ///   completion, so a request admitted while Closed can return after
    ///   concurrent failures have opened the breaker. A late backpressure answer
    ///   must not reset a breaker that has already tripped, exactly as
    ///   [`record_failure`](Self::record_failure) ignores failures while Open.
    pub fn record_backpressure(&self) {
        let mut g = self.inner.lock().unwrap();
        if matches!(g.state, State::HalfOpen { .. }) {
            g.consecutive_failures = 0;
            g.state = State::Closed;
        }
    }
}

/// Releases only the recovery probe claimed by this admission.
pub struct CircuitPermit<'a> {
    breaker: &'a CircuitBreaker,
    generation: Option<u64>,
}

impl CircuitPermit<'_> {
    /// Leave outcome accounting to the caller or streaming completion hook.
    pub fn disarm(mut self) {
        self.generation = None;
    }
}

impl Drop for CircuitPermit<'_> {
    fn drop(&mut self) {
        let Some(generation) = self.generation else {
            return;
        };
        let mut g = self.breaker.inner.lock().unwrap();
        if g.probe_generation == generation {
            if let State::HalfOpen { probe_in_flight } = &mut g.state {
                *probe_in_flight = false;
            }
        }
    }
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cb(threshold: u32, cool_down_secs: u64) -> CircuitBreaker {
        CircuitBreaker::with_config(CircuitBreakerConfig {
            threshold: NonZeroU32::new(threshold).unwrap(),
            cool_down: Duration::from_secs(cool_down_secs),
        })
    }

    #[test]
    fn cancelled_permits_release_only_their_own_probe() {
        let b = cb(1, 0);
        let closed = b.acquire().unwrap();
        b.record_failure();
        let old_probe = b.acquire().unwrap();
        b.record_success();
        b.record_failure();
        let current_probe = b.acquire().unwrap();
        drop((closed, old_probe));
        assert!(!b.would_allow());
        drop(current_probe);
        assert!(b.would_allow());
        assert_eq!(b.snapshot().state_code, 2);
    }

    #[test]
    fn state_code_is_closed_by_default() {
        assert_eq!(CircuitBreaker::new().snapshot().state_code, 0);
    }

    #[test]
    fn state_code_reports_open_only_after_threshold() {
        let b = cb(2, 30);
        b.record_failure();
        assert_eq!(
            b.snapshot().state_code,
            0,
            "1 failure < threshold 2 stays closed",
        );
        b.record_failure();
        assert_eq!(
            b.snapshot().state_code,
            1,
            "reaching threshold opens the breaker",
        );
    }

    #[tokio::test(start_paused = true)]
    async fn state_code_reports_half_open_after_cooldown_probe() {
        let b = cb(1, 10);
        b.record_failure();
        assert_eq!(
            b.snapshot().state_code,
            1,
            "threshold=1 opens on first failure"
        );
        tokio::time::advance(Duration::from_secs(11)).await;
        // `allow()` claims the probe slot, transitioning Open -> HalfOpen.
        assert!(b.allow());
        assert_eq!(b.snapshot().state_code, 2);
    }

    #[tokio::test(start_paused = true)]
    async fn snapshot_reports_open_but_admittable_after_cooldown() {
        // The contract the scrape path depends on: a single read can show an
        // Open breaker (state_code=1) that nonetheless admits (admit=true)
        // once cooldown has elapsed — and the two halves never disagree due
        // to a torn read because they come from one lock acquisition.
        let b = cb(1, 10);
        b.record_failure();
        let s = b.snapshot();
        assert!(!s.admit, "open within cooldown must not admit");
        assert_eq!(s.state_code, 1);

        tokio::time::advance(Duration::from_secs(11)).await;
        let s = b.snapshot();
        assert!(s.admit, "open past cooldown admits a probe");
        assert_eq!(s.state_code, 1, "...but is still reported as open");
    }

    #[tokio::test(start_paused = true)]
    async fn backpressure_resolves_half_open_probe() {
        // Regression guard: a backpressure (503/429) answer to a half-open
        // probe must RESOLVE the probe, not wedge the breaker. The probe slot
        // is otherwise released only by success/failure; without
        // record_backpressure handling HalfOpen, a recovered-but-busy worker
        // would be shut out forever.
        let b = cb(1, 10);
        b.record_failure(); // Open
        assert_eq!(b.snapshot().state_code, 1);
        tokio::time::advance(Duration::from_secs(11)).await;
        assert!(
            b.allow(),
            "cooldown elapsed → claims the probe slot (HalfOpen)"
        );
        assert_eq!(b.snapshot().state_code, 2);

        b.record_backpressure();
        assert_eq!(
            b.snapshot().state_code,
            0,
            "a 503 probe answer must close the breaker, not leave it wedged half-open",
        );
        assert!(
            b.would_allow(),
            "worker must admit again after the probe resolves"
        );
    }

    #[test]
    fn backpressure_in_closed_state_preserves_failure_streak() {
        // Unlike record_success, record_backpressure must NOT reset an
        // in-progress streak: 2 faults + a 503 + 1 fault still hits threshold 3.
        let b = cb(3, 30);
        b.record_failure();
        b.record_failure();
        b.record_backpressure();
        assert_eq!(
            b.snapshot().state_code,
            0,
            "2 faults < threshold 3, still closed"
        );
        b.record_failure();
        assert_eq!(
            b.snapshot().state_code,
            1,
            "the 503 must not have reset the streak; the 3rd fault opens the breaker",
        );
    }

    #[test]
    fn backpressure_alone_never_opens_a_closed_breaker() {
        let b = cb(3, 30);
        for _ in 0..10 {
            b.record_backpressure();
        }
        assert_eq!(
            b.snapshot().state_code,
            0,
            "backpressure alone must never open the breaker, regardless of volume",
        );
    }

    #[tokio::test(start_paused = true)]
    async fn success_while_open_does_not_close_before_cooldown() {
        let b = cb(1, 30);
        let in_flight = b.acquire().unwrap();
        b.record_failure();
        assert_eq!(b.snapshot().state_code, 1);
        assert!(!b.would_allow());

        // Late completion of an in-flight request must not close an Open breaker.
        b.record_success();
        in_flight.disarm();
        assert_eq!(b.snapshot().state_code, 1);
        assert!(!b.would_allow());

        // Recovery still happens once cooldown elapses and a probe succeeds.
        tokio::time::advance(Duration::from_secs(31)).await;
        assert!(b.allow());
        assert_eq!(b.snapshot().state_code, 2);
        b.record_success();
        assert_eq!(b.snapshot().state_code, 0);
        assert!(b.would_allow());
    }
}
