//! Graceful drain, the Rust side of Python's SIGTERM handling
//! (`TokenizerManager.sigterm_watchdog`).
//!
//! Once a drain begins, every health endpoint answers 503 while requests keep
//! being admitted, as in Python. The listeners close when no client request
//! is left in flight — or at once, skipping the wait, when the last health
//! probe had failed or the drain was forced (Python's `UnHealthy` and
//! `SGLANG_FORCE_SHUTDOWN` exits). Like Python, an in-flight request can hold the drain until
//! the orchestrator terminates the process.
//!
//! Opt-in, supported Prefill/Decode serving also waits for a fresh scheduler-idle report after the drain
//! begins (see [`DrainState::report_scheduler_idle`]), so KV handoff and local
//! PD queues can finish after the frontend in-flight count has already hit
//! zero. A missing quiescence report can only hold the drain for a bounded
//! time once there are no requests in flight.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use tokio::sync::Notify;
use tokio::time::Instant;

use crate::utils::inflight::{InFlight, InFlightCount};

// Older launch metadata omits the deferred KV release timeout (30s by default).
pub(crate) const DEFAULT_PD_QUIESCENCE_TIMEOUT: Duration = Duration::from_secs(30);
// A scheduler sleeping on idle polls once a second. It must get a chance to
// report fresh quiescence even when the KV backend uses a shorter timeout.
const MIN_PD_QUIESCENCE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Default)]
pub(crate) struct DrainState {
    draining: AtomicBool,
    /// Skip the wait for in-flight requests (`SGLANG_FORCE_SHUTDOWN`).
    forced: AtomicBool,
    /// The last deep health probe stalled; a later healthy one clears it, as
    /// Python moves `server_status` between `UnHealthy` and `Up`.
    unhealthy: AtomicBool,
    /// Client generation / P/D pipeline work alive (see [`InFlight`]).
    in_flight: Arc<InFlightCount>,
    /// Supported, opt-in Prefill/Decode waits for a fresh scheduler-idle report.
    requires_scheduler_idle: bool,
    pd_quiescence_timeout: Duration,
    /// Serialize P/D admission with the compound zero-work/idle close check.
    /// Independent atomics alone could latch between tracking and validation.
    admission: Mutex<Admission>,
    changed: Notify,
    /// Fresh idle report observed after the drain began (and since the last
    /// [`Self::track`]); cleared when tracking invalidates a stale report.
    scheduler_idle: AtomicBool,
    /// First terminal outcome shared by all listener and close-deadline waiters.
    /// With the P/D gate, a normal drain latches after the idle report or the
    /// quiescence deadline. Later calls cannot change the outcome.
    drain_end: OnceLock<DrainEnd>,
}

#[derive(Default)]
struct Admission {
    // Set once the frontend empties, then reset only by new generation work.
    quiescence_deadline: Option<Instant>,
}

/// How a drain ended.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DrainEnd {
    /// Every client request finished.
    Drained,
    /// Request handlers drained, but P/D transfer quiescence was unconfirmed.
    QuiescenceUnconfirmed,
    /// The wait was skipped: the drain was forced or the engine unhealthy.
    Forced,
}

enum DrainProgress {
    Waiting,
    AwaitingQuiescence(Instant),
    Ended(DrainEnd),
}

impl DrainState {
    /// `requires_scheduler_idle` is true when the listener advertises support
    /// for the opt-in P/D shutdown gate.
    pub(crate) fn new(requires_scheduler_idle: bool, pd_quiescence_timeout: Duration) -> Self {
        Self {
            requires_scheduler_idle,
            pd_quiescence_timeout: pd_quiescence_timeout.max(MIN_PD_QUIESCENCE_TIMEOUT),
            ..Self::default()
        }
    }

    /// Count one client request (or P/D pipeline hop) until the guard drops.
    /// Invalidates any prior scheduler-idle report so a normal P/D drain must
    /// observe a fresh idle after this work.
    pub(crate) fn track(self: &Arc<Self>) -> InFlight {
        // Publish the count before observing drain state. A concurrent begin
        // either sees the guard or the caller observes the completed latch.
        let guard = self.in_flight.track();
        if self.requires_scheduler_idle && self.is_draining() {
            let mut admission = self.admission.lock().expect("P/D drain admission lock");
            admission.quiescence_deadline = None;
            self.invalidate_scheduler_idle();
        }
        guard
    }

    /// Start draining (idempotent); `force` skips the wait for in-flight
    /// requests (and the P/D idle gate).
    pub(crate) fn begin(&self, force: bool) -> bool {
        let _admission = self.admission_guard();
        if force {
            self.forced.store(true, Ordering::SeqCst);
        }
        let first = !self.draining.swap(true, Ordering::SeqCst);
        if first {
            self.in_flight.notify_on_empty();
            // A pre-drain idle report is stale; wait for a fresh one.
            self.invalidate_scheduler_idle();
            tracing::warn!(
                in_flight = self.in_flight.get(),
                "Drain requested: health now answers 503; draining requests and shutting down"
            );
        }
        self.changed.notify_waiters();
        first
    }

    pub(crate) fn is_draining(&self) -> bool {
        self.draining.load(Ordering::SeqCst)
    }

    /// Whether a normal drain has already latched its end. Prefill/Decode
    /// refuses later generations once this is set; unified serving still
    /// admits them on connections the listener is finishing.
    pub(crate) fn is_latched(&self) -> bool {
        self.drain_end.get().is_some()
    }

    pub(crate) fn terminal_outcome(&self) -> Option<DrainEnd> {
        if self.force_reason().is_some() {
            Some(DrainEnd::Forced)
        } else {
            self.drain_end.get().copied()
        }
    }

    /// Whether the drain was begun forced (`SGLANG_FORCE_SHUTDOWN`). A failed
    /// health probe also skips the wait, but is not a request to force.
    pub(crate) fn is_forced(&self) -> bool {
        self.forced.load(Ordering::SeqCst)
    }

    pub(crate) fn set_unhealthy(&self, unhealthy: bool) {
        if self.unhealthy.swap(unhealthy, Ordering::SeqCst) != unhealthy {
            self.changed.notify_waiters();
        }
    }

    /// Prefill/Decode quiescence: `true` once the scheduler reports fully idle
    /// after the drain began. Ignored for unified serving and for
    /// force/unhealthy drains.
    pub(crate) fn report_scheduler_idle(&self, idle: bool) {
        if !self.tracks_scheduler_idle() || self.scheduler_idle.load(Ordering::SeqCst) == idle {
            return;
        }
        let admission = self.admission_guard();
        if self.is_latched() {
            return;
        }
        let changed = self.scheduler_idle.swap(idle, Ordering::SeqCst) != idle;
        drop(admission);
        if changed {
            self.changed.notify_waiters();
        }
    }

    /// Invalidate a stale idle report before releasing the guards popped from
    /// the scheduler ring. Return the current report to the scheduler so it
    /// only has to cross the language boundary when the observed value changes.
    pub(crate) fn finish_scheduler_poll(
        &self,
        mut guards: impl Iterator<Item = InFlight>,
    ) -> Option<bool> {
        if !self.requires_scheduler_idle {
            return None;
        }
        let first = guards.next();
        let previous_idle = self.tracks_scheduler_idle().then(|| {
            if first.is_some() {
                self.scheduler_idle.store(false, Ordering::SeqCst);
                false
            } else {
                self.scheduler_idle.load(Ordering::SeqCst)
            }
        });
        // Popped guards keep the count above zero until after invalidation.
        if let Some(first) = first {
            self.in_flight
                .release_batch(std::iter::once(first).chain(guards));
        }
        previous_idle
    }

    fn tracks_scheduler_idle(&self) -> bool {
        self.requires_scheduler_idle && self.is_draining() && !self.is_latched()
    }

    fn invalidate_scheduler_idle(&self) {
        if self.requires_scheduler_idle {
            self.scheduler_idle.store(false, Ordering::SeqCst);
        }
    }

    fn scheduler_quiesced(&self) -> bool {
        !self.requires_scheduler_idle || self.scheduler_idle.load(Ordering::SeqCst)
    }

    fn admission_guard(&self) -> Option<MutexGuard<'_, Admission>> {
        self.requires_scheduler_idle
            .then(|| self.admission.lock().expect("P/D drain admission lock"))
    }

    /// Why a drain skips its wait, in Python's words; `None` if it does not.
    pub(crate) fn force_reason(&self) -> Option<&'static str> {
        if !self.is_draining() {
            None
        } else if self.forced.load(Ordering::SeqCst) {
            Some("Signal SIGTERM received while force shutdown flag set. Force exiting.")
        } else if self.unhealthy.load(Ordering::SeqCst) {
            Some("Signal SIGTERM received while health check failed. Force exiting.")
        } else {
            None
        }
    }

    fn drain_progress(&self) -> DrainProgress {
        let mut admission = self.admission_guard();
        if !self.is_draining() {
            return DrainProgress::Waiting;
        }
        if self.force_reason().is_some() {
            return DrainProgress::Ended(DrainEnd::Forced);
        }
        if let Some(end) = self.drain_end.get() {
            return DrainProgress::Ended(*end);
        }
        if self.in_flight.get() != 0 {
            return DrainProgress::Waiting;
        }
        let end = if self.scheduler_quiesced() {
            DrainEnd::Drained
        } else {
            let deadline = *admission
                .as_deref_mut()
                .expect("P/D quiescence requires an admission guard")
                .quiescence_deadline
                .get_or_insert_with(|| Instant::now() + self.pd_quiescence_timeout);
            if Instant::now() < deadline {
                return DrainProgress::AwaitingQuiescence(deadline);
            }
            DrainEnd::QuiescenceUnconfirmed
        };
        if self.drain_end.set(end).is_ok() {
            if end == DrainEnd::QuiescenceUnconfirmed {
                tracing::warn!("P/D quiescence unconfirmed at drain deadline; closing listeners");
            }
            self.changed.notify_waiters();
        }
        DrainProgress::Ended(*self.drain_end.get().expect("drain outcome is latched"))
    }

    /// Wait until `check` yields a value, re-checking on every state change.
    async fn wait_until<T>(&self, check: impl Fn(&Self) -> Option<T>) -> T {
        loop {
            // Register before checking, so a change between the check and
            // the await still wakes this waiter.
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(value) = check(self) {
                return value;
            }
            notified.await;
        }
    }

    /// Resolve once the drain has begun.
    pub(crate) async fn began(&self) {
        self.wait_until(|state| state.is_draining().then_some(()))
            .await;
    }

    /// Resolve once the drain has ended, and how.
    pub(crate) async fn ended(&self) -> DrainEnd {
        loop {
            let changed = self.changed.notified();
            let emptied = self.in_flight.emptied();
            tokio::pin!(changed, emptied);
            changed.as_mut().enable();
            emptied.as_mut().enable();
            match self.drain_progress() {
                DrainProgress::Ended(end) => return end,
                DrainProgress::Waiting => {
                    tokio::select! {
                        _ = changed => {},
                        _ = emptied => {},
                    }
                }
                DrainProgress::AwaitingQuiescence(deadline) => {
                    tokio::select! {
                        _ = changed => {},
                        _ = emptied => {},
                        _ = tokio::time::sleep_until(deadline) => {},
                    }
                }
            }
        }
    }

    /// Resolve once the drain must stop waiting for in-flight requests. A
    /// probe that stalls after the requests drained still forces the close of
    /// connections the listener is finishing.
    pub(crate) async fn forced(&self) {
        self.wait_until(Self::force_reason).await;
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    async fn settles<F: std::future::Future>(future: F) -> Option<F::Output> {
        tokio::time::timeout(Duration::from_millis(100), future)
            .await
            .ok()
    }

    /// A health probe that started before the drain and stalls during it
    /// still forces the drain, as Python's watchdog re-checks `UnHealthy` on
    /// every round of its drain loop.
    #[tokio::test]
    async fn probe_stalling_during_the_drain_forces_it() {
        let state = Arc::new(DrainState::default());
        let _request = state.track();
        state.begin(false);
        assert_eq!(settles(state.ended()).await, None);
        state.set_unhealthy(true);
        assert_eq!(settles(state.ended()).await, Some(DrainEnd::Forced));
        assert!(settles(state.forced()).await.is_some());
        assert_eq!(
            state.force_reason(),
            Some("Signal SIGTERM received while health check failed. Force exiting.")
        );
        assert!(!state.is_forced(), "a failed probe is not a forced drain");
        state.begin(true);
        assert!(state.is_forced());
    }

    /// A request admitted after one waiter saw the drain end (on a connection
    /// the listener is still finishing) must not un-end it for the others.
    #[tokio::test]
    async fn drain_end_is_latched() {
        let state = Arc::new(DrainState::default());
        state.begin(false);
        assert_eq!(settles(state.ended()).await, Some(DrainEnd::Drained));
        let _late = state.track();
        assert_eq!(settles(state.ended()).await, Some(DrainEnd::Drained));
    }

    #[tokio::test(start_paused = true)]
    async fn short_kv_timeouts_allow_a_fresh_idle_report_but_still_expire() {
        for timeout in [Duration::ZERO, Duration::from_millis(250)] {
            let state = DrainState::new(true, timeout);
            state.begin(false);
            let DrainProgress::AwaitingQuiescence(deadline) = state.drain_progress() else {
                panic!("the scheduler has not had a chance to report idle");
            };
            assert_eq!(deadline - Instant::now(), MIN_PD_QUIESCENCE_TIMEOUT);
            tokio::time::advance(Duration::from_secs(1)).await;
            assert!(matches!(
                state.drain_progress(),
                DrainProgress::AwaitingQuiescence(_)
            ));
            state.report_scheduler_idle(true);
            assert_eq!(state.ended().await, DrainEnd::Drained);

            let silent = DrainState::new(true, timeout);
            silent.begin(false);
            let started = Instant::now();
            assert_eq!(silent.ended().await, DrainEnd::QuiescenceUnconfirmed);
            assert_eq!(started.elapsed(), MIN_PD_QUIESCENCE_TIMEOUT);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn pd_drain_times_out_without_claiming_quiescence() {
        let state = Arc::new(DrainState::new(true, DEFAULT_PD_QUIESCENCE_TIMEOUT));
        let work = state.track();
        state.begin(false);
        tokio::time::advance(DEFAULT_PD_QUIESCENCE_TIMEOUT * 2).await;
        assert!(matches!(state.drain_progress(), DrainProgress::Waiting));

        drop(work);
        let quiet_since = Instant::now();
        // No further scheduler notification: the waiting listener drives the deadline.
        assert_eq!(state.ended().await, DrainEnd::QuiescenceUnconfirmed);
        assert_eq!(quiet_since.elapsed(), DEFAULT_PD_QUIESCENCE_TIMEOUT);
        state.report_scheduler_idle(true);
        assert_eq!(state.ended().await, DrainEnd::QuiescenceUnconfirmed);
    }

    #[tokio::test(start_paused = true)]
    async fn pd_drain_restarts_quiescence_wait_after_late_work() {
        let state = Arc::new(DrainState::new(true, DEFAULT_PD_QUIESCENCE_TIMEOUT));
        state.begin(false);
        assert!(matches!(
            state.drain_progress(),
            DrainProgress::AwaitingQuiescence(_)
        ));
        tokio::time::advance(DEFAULT_PD_QUIESCENCE_TIMEOUT / 2).await;
        drop(state.track());
        let quiet_since = Instant::now();
        assert_eq!(state.ended().await, DrainEnd::QuiescenceUnconfirmed);
        assert_eq!(quiet_since.elapsed(), DEFAULT_PD_QUIESCENCE_TIMEOUT);
    }

    /// Prefill/Decode waits for a fresh idle report after begin; a pre-drain
    /// idle is ignored, and tracking invalidates a stale report.
    #[tokio::test]
    async fn pd_drain_waits_for_fresh_scheduler_idle() {
        let state = Arc::new(DrainState::new(true, DEFAULT_PD_QUIESCENCE_TIMEOUT));
        state.report_scheduler_idle(true);
        state.begin(false);
        assert_eq!(settles(state.ended()).await, None);
        state.report_scheduler_idle(true);
        assert_eq!(settles(state.ended()).await, Some(DrainEnd::Drained));
        assert!(state.is_latched());
    }

    #[tokio::test]
    async fn pd_tracking_invalidates_stale_idle_report() {
        let state = Arc::new(DrainState::new(true, DEFAULT_PD_QUIESCENCE_TIMEOUT));
        state.begin(false);
        state.report_scheduler_idle(true);
        let _work = state.track();
        assert_eq!(settles(state.ended()).await, None);
        drop(_work);
        assert_eq!(settles(state.ended()).await, None);
        state.report_scheduler_idle(true);
        assert_eq!(settles(state.ended()).await, Some(DrainEnd::Drained));
    }

    #[tokio::test]
    async fn pd_force_and_unhealthy_bypass_idle_gate() {
        let forced = Arc::new(DrainState::new(true, DEFAULT_PD_QUIESCENCE_TIMEOUT));
        let _keep = forced.track();
        forced.begin(true);
        assert_eq!(settles(forced.ended()).await, Some(DrainEnd::Forced));

        let unhealthy = Arc::new(DrainState::new(true, DEFAULT_PD_QUIESCENCE_TIMEOUT));
        let _keep = unhealthy.track();
        unhealthy.begin(false);
        unhealthy.set_unhealthy(true);
        assert_eq!(settles(unhealthy.ended()).await, Some(DrainEnd::Forced));
    }

    #[tokio::test]
    async fn scheduler_poll_batches_guards_without_releasing_other_work() {
        let state = Arc::new(DrainState::new(true, DEFAULT_PD_QUIESCENCE_TIMEOUT));
        let foreign = Arc::new(InFlightCount::default());
        let foreign_client = foreign.track();
        let client = state.track();
        let popped = [state.track(), foreign.track(), state.track()];
        assert_eq!(state.finish_scheduler_poll(std::iter::empty()), None);
        state.begin(false);
        state.report_scheduler_idle(true);
        assert_eq!(state.finish_scheduler_poll(popped.into_iter()), Some(false));
        assert_eq!(state.in_flight.get(), 1);
        assert_eq!(foreign.get(), 1);
        drop(foreign_client);
        assert_eq!(foreign.get(), 0);
        drop(client);
        assert_eq!(settles(state.ended()).await, None);
        state.report_scheduler_idle(true);
        assert_eq!(state.finish_scheduler_poll(std::iter::empty()), Some(true));
        assert_eq!(settles(state.ended()).await, Some(DrainEnd::Drained));
        assert_eq!(state.finish_scheduler_poll(std::iter::empty()), None);
    }

    /// An orphan pipeline guard (reader dropped while the request is still on
    /// the to-scheduler ring) keeps the P/D drain open until it is dropped.
    #[tokio::test]
    async fn orphan_pipeline_guard_holds_pd_drain() {
        let state = Arc::new(DrainState::new(true, DEFAULT_PD_QUIESCENCE_TIMEOUT));
        state.begin(false);
        state.report_scheduler_idle(true);
        let pipeline = state.track();
        assert_eq!(settles(state.ended()).await, None);
        drop(pipeline);
        assert_eq!(settles(state.ended()).await, None);
        state.report_scheduler_idle(true);
        assert_eq!(settles(state.ended()).await, Some(DrainEnd::Drained));
    }
}
