//! The two Rust↔Python boundary queues.
//!
//! In embedded mode the Rust frontend threads and the Python scheduler loop
//! share one process, so these are in-process `flume` channels — literal
//! `mpsc`/`mpmc`, no shared memory, no serialization beyond the msgpack bytes
//! the payload already is.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;

use crate::message::request::SchedulerRequest;

/// ToSchedulerTx: TokenizerManager → scheduler `recv_requests`.
/// Intake is the sole producer and the Python thread the sole consumer.
/// Carries [`SchedulerRequest`] (scalar msgpack header + named buffers), not a
/// single msgpack blob, so no tensor ever goes through msgpack or gets copied.
#[cfg_attr(test, derive(Clone))]
pub struct ToSchedulerTx {
    tx: flume::Sender<SchedulerRequest>,
    cap: usize,
    priority_tx: flume::Sender<SchedulerRequest>,
    pushed: Arc<PushedCounters>,
}

/// Cumulative generation requests, and their input tokens, pushed onto the
/// request ring, plus the requests the frontend accepted and has not pushed
/// yet with the input ids each had at acceptance ([`Unpushed`]). The
/// scheduler counts the ones it takes in and publishes that count in each
/// load snapshot (`total_received_*`), so accepted minus received is what a
/// snapshot does not show yet, however old it is.
///
/// A token-in request counts its input ids from acceptance, before its media
/// is fetched and expanded; a text request counts none until it is
/// tokenized. Its push counts the final ids and ends the acceptance count, so
/// the total moves by the difference (negative after a truncation), and what
/// was pushed is exactly what the scheduler counts as received.
#[derive(Debug, Default)]
pub struct PushedCounters {
    reqs: AtomicU64,
    tokens: AtomicU64,
    /// The requests accepted and not pushed yet, also counted in `reqs`.
    unpushed_reqs: AtomicU64,
}

impl PushedCounters {
    /// `(requests, input tokens)` pushed so far plus those accepted and not
    /// pushed yet.
    pub fn get(&self) -> (u64, u64) {
        (
            self.reqs.load(Ordering::SeqCst),
            self.tokens.load(Ordering::SeqCst),
        )
    }

    /// The generation requests the frontend accepted and has not pushed yet.
    pub fn unpushed_requests(&self) -> u64 {
        self.unpushed_reqs.load(Ordering::SeqCst)
    }

    /// Count a generation request the frontend accepted, with the
    /// `input_tokens` it has so far, until the returned [`Unpushed`] is
    /// dropped.
    pub fn accept(self: &Arc<Self>, input_tokens: u64) -> Unpushed {
        self.unpushed_reqs.fetch_add(1, Ordering::SeqCst);
        self.add(1, input_tokens);
        Unpushed {
            counters: self.clone(),
            tokens: input_tokens,
        }
    }

    fn add(&self, reqs: u64, tokens: u64) {
        self.reqs.fetch_add(reqs, Ordering::SeqCst);
        self.tokens.fetch_add(tokens, Ordering::SeqCst);
    }

    fn sub(&self, reqs: u64, tokens: u64) {
        self.reqs.fetch_sub(reqs, Ordering::SeqCst);
        self.tokens.fetch_sub(tokens, Ordering::SeqCst);
    }
}

/// A generation request the frontend accepted and has not pushed to the
/// scheduler yet, counted in [`PushedCounters`] with the input tokens it was
/// accepted with while it lives: it travels with the request through media
/// fetch, preprocessing and tokenization, and takes back exactly what its
/// acceptance counted when the request is dropped (refused, aborted, its
/// client gone) or at its push, which counts the final ids instead
/// ([`ToSchedulerTx::try_push_generation`]).
#[derive(Debug)]
pub struct Unpushed {
    counters: Arc<PushedCounters>,
    tokens: u64,
}

impl Drop for Unpushed {
    fn drop(&mut self) {
        self.counters.sub(1, self.tokens);
        self.counters.unpushed_reqs.fetch_sub(1, Ordering::SeqCst);
    }
}

pub struct ToSchedulerRx {
    rx: flume::Receiver<SchedulerRequest>,
    priority_rx: flume::Receiver<SchedulerRequest>,
    /// One-slot buffer holding a message consumed by a blocking [`wait`] so the
    /// scheduler can park on idle without losing it — the next [`drain`] returns
    /// it first. Only ever touched by the single consumer (the Python thread),
    /// so contention is nil; the `Mutex` is just for interior mutability across
    /// the `&self` methods.
    ///
    /// [`wait`]: ToSchedulerRx::wait
    /// [`drain`]: ToSchedulerRx::drain
    stash: Mutex<Option<SchedulerRequest>>,
    /// Wakes a parked [`wait`](ToSchedulerRx::wait) without a request (see
    /// [`ToSchedulerRx::waker`]); one slot, so wakes before a wait coalesce.
    wake_tx: flume::Sender<()>,
    wake_rx: flume::Receiver<()>,
}

/// Ends the scheduler's parked wait for requests at once, without a request
/// to drain: for a state change, or work queued outside the request ring,
/// that the scheduler must act on now rather than at its next idle wake-up.
/// Wakes sent while the scheduler is not parked coalesce into one.
#[derive(Clone)]
pub struct SchedulerWaker(flume::Sender<()>);

impl SchedulerWaker {
    /// End the scheduler's parked wait, or its next one if it is not parked.
    pub fn wake(&self) {
        // Full: a wake is already pending. Disconnected: the scheduler side
        // is gone, and there is nothing to wake.
        let _ = self.0.try_send(());
    }
}

impl ToSchedulerTx {
    /// Non-blocking push. Returns `false` on a full ring (backpressure) so the
    /// caller can fail the request rather than block a worker thread.
    #[inline]
    pub fn try_push(&self, msg: SchedulerRequest) -> bool {
        (self.cap == 0 || self.tx.len() < self.cap) && self.tx.try_send(msg).is_ok()
    }

    pub fn push_ordered_abort(&self, msg: SchedulerRequest) -> bool {
        if self.cap == 0 || self.tx.is_empty() {
            self.push_priority(msg)
        } else {
            self.tx.send(msg).is_ok()
        }
    }

    /// [`try_push`](Self::try_push) for a generation request of
    /// `input_tokens`, counted in [`PushedCounters`]. Counted before the push
    /// and taken back if it fails, so a count read after a snapshot is never
    /// behind what that snapshot received. The request's `unpushed` count, if
    /// it has one, ends after that, so the request is counted throughout and
    /// its tokens move from those it was accepted with to `input_tokens`.
    pub fn try_push_generation(
        &self,
        msg: SchedulerRequest,
        input_tokens: u64,
        unpushed: Option<Unpushed>,
    ) -> bool {
        debug_assert!(
            unpushed
                .as_ref()
                .is_none_or(|unpushed| Arc::ptr_eq(&unpushed.counters, &self.pushed)),
            "an accepted request is counted where it is pushed"
        );
        self.pushed.add(1, input_tokens);
        let pushed = self.try_push(msg);
        if !pushed {
            self.pushed.sub(1, input_tokens);
        }
        drop(unpushed);
        pushed
    }

    /// The counters [`try_push_generation`](Self::try_push_generation) adds to.
    pub fn pushed(&self) -> Arc<PushedCounters> {
        self.pushed.clone()
    }

    /// Reserved, unbounded lane for scheduler cancellation and the one-way
    /// control messages nothing retries. Active-request cardinality bounds
    /// the aborts (the one-way messages are one-off), and request-ring
    /// saturation must not make either lossy.
    #[inline]
    pub fn push_priority(&self, msg: SchedulerRequest) -> bool {
        self.priority_tx.send(msg).is_ok()
    }

    /// The request ring, held weakly: a handle that reads its depth without
    /// keeping it open.
    pub fn downgrade(&self) -> flume::WeakSender<SchedulerRequest> {
        self.tx.downgrade()
    }
}

impl ToSchedulerRx {
    /// Drain up to `max` messages, returning immediately when the ring runs
    /// dry -- mirrors the scheduler's existing `zmq.NOBLOCK` loop in
    /// `request_receiver._pull_raw_reqs`. The requests move out whole: their
    /// buffers are handed to numpy by the pyo3 boundary, never copied here.
    ///
    /// Non-blocking by construction: `try_recv` returns `Err(TryRecvError::Empty)`
    /// instantly when the ring is empty, and `Err(_) => break` exits the loop
    /// right away.
    pub fn drain(&self, max: usize) -> Vec<SchedulerRequest> {
        let mut batch = Vec::new();
        // A message parked by a prior blocking `wait` is delivered first.
        if let Some(m) = self.stash.lock().unwrap().take() {
            batch.push(m);
        }
        while batch.len() < max {
            match self.priority_rx.try_recv() {
                Ok(m) => batch.push(m),
                Err(_) => break,
            }
        }
        while batch.len() < max {
            match self.rx.try_recv() {
                Ok(m) => batch.push(m),
                Err(_) => break, // Empty or Disconnected -> stop now
            }
        }
        batch
    }

    /// Park up to `timeout` for at least one incoming message, so the idle
    /// scheduler loop sleeps instead of spinning at 100% CPU. The message is
    /// **stashed, not returned** — the next [`drain`](Self::drain) yields it —
    /// so this composes with the existing non-blocking drain flow. Returns
    /// whether a message is now available. `flume` wakes the parked thread the
    /// instant a producer pushes, so this adds no latency to real requests.
    pub fn wait(&self, timeout: Duration) -> bool {
        if self.stash.lock().unwrap().is_some() {
            return true;
        }
        let stash = |r: Result<SchedulerRequest, flume::RecvError>| match r {
            Ok(m) => {
                *self.stash.lock().unwrap() = Some(m);
                true
            }
            Err(_) => false, // Disconnected
        };
        let woken = flume::Selector::new()
            .recv(&self.priority_rx, stash)
            .recv(&self.rx, stash)
            .recv(&self.wake_rx, |r| r.is_ok())
            .wait_timeout(timeout);
        woken.unwrap_or(false) // Timeout
    }

    /// A handle that ends a parked [`wait`](Self::wait) at once (returning
    /// `true`), for a state change the scheduler must act on without a request:
    /// the listeners closing at the end of a drain, or an embedding package's
    /// own queue for the scheduler.
    pub fn waker(&self) -> SchedulerWaker {
        SchedulerWaker(self.wake_tx.clone())
    }
}

/// Scheduler output (`Server.push_decode_result_batch` / `push_control_result`
/// / `push_error` / `push_health_ack`) → Rust response dispatcher. The single
/// producer is the Python thread; the consumer is the dispatcher.
#[derive(Clone)]
pub struct FromSchedulerTx {
    tx: flume::Sender<Bytes>,
}

pub struct FromSchedulerRx {
    rx: flume::Receiver<Bytes>,
}

impl FromSchedulerTx {
    /// Blocking push.
    pub fn push(&self, msg: Bytes) -> bool {
        self.tx.send(msg).is_ok()
    }

    /// Non-blocking push.
    #[inline]
    pub fn try_push(&self, msg: Bytes) -> Result<(), Option<Bytes>> {
        match self.tx.try_send(msg) {
            Ok(()) => Ok(()),
            Err(flume::TrySendError::Full(msg)) => Err(Some(msg)),
            Err(flume::TrySendError::Disconnected(_)) => Err(None),
        }
    }
}

impl FromSchedulerRx {
    /// The underlying receiver, so the dispatcher can drain it via
    /// [`wiring::recv`](crate::tokenizer_manager::wiring::recv) (data + shutdown select).
    pub fn receiver(&self) -> &flume::Receiver<Bytes> {
        &self.rx
    }
}

/// Intake enforces the ring limit for ordinary requests so ordered aborts
/// can always join the same FIFO. Zero capacity remains a rendezvous.
pub fn to_scheduler(cap: usize) -> (ToSchedulerTx, ToSchedulerRx) {
    let (tx, rx) = if cap == 0 {
        flume::bounded(0)
    } else {
        flume::unbounded()
    };
    let (priority_tx, priority_rx) = flume::unbounded();
    let (wake_tx, wake_rx) = flume::bounded(1);
    (
        ToSchedulerTx {
            tx,
            cap,
            priority_tx,
            pushed: Arc::default(),
        },
        ToSchedulerRx {
            rx,
            priority_rx,
            stash: Mutex::new(None),
            wake_tx,
            wake_rx,
        },
    )
}

pub fn from_scheduler(cap: usize) -> (FromSchedulerTx, FromSchedulerRx) {
    let (tx, rx) = flume::bounded(cap);
    (FromSchedulerTx { tx }, FromSchedulerRx { rx })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(h: &'static [u8]) -> SchedulerRequest {
        SchedulerRequest {
            header: Bytes::from_static(h),
            buffers: Vec::new(),
        }
    }

    /// `wait` parks when empty (times out), stashes a pushed message
    /// non-destructively, and the next `drain` returns it.
    #[test]
    fn wait_stashes_then_drain_returns_it() {
        let (tx, rx) = to_scheduler(8);
        // Empty ring → times out, nothing stashed.
        assert!(!rx.wait(Duration::from_millis(1)));
        // Push one, then wait stashes it (returns true).
        assert!(tx.try_push(msg(b"a")));
        assert!(rx.wait(Duration::from_millis(200)));
        // Idempotent: already stashed, returns true without touching the ring.
        assert!(rx.wait(Duration::from_millis(1)));
        // Drain yields the stashed message, then the ring is empty.
        assert_eq!(rx.drain(16).len(), 1);
        assert!(rx.drain(16).is_empty());
    }

    /// A blocked `wait` is woken the instant a producer pushes (no polling).
    #[test]
    fn wait_wakes_on_push() {
        let (tx, rx) = to_scheduler(8);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            let _ = tx.try_push(msg(b"a"));
        });
        // Generous timeout, but it should return well before it as soon as the
        // push lands.
        assert!(rx.wait(Duration::from_secs(5)));
        assert_eq!(rx.drain(16).len(), 1);
    }

    /// A generation push counts its request and tokens; one the full ring
    /// refuses is not counted, and neither is a plain push. An accepted
    /// request counts from its acceptance with the ids it had then; its push
    /// leaves exactly its final ids counted, fewer (truncated) or more
    /// (expanded), and a refused one leaves nothing.
    #[test]
    fn generation_push_counts_only_what_the_ring_takes() {
        let (tx, rx) = to_scheduler(2);
        let pushed = tx.pushed();
        let (a, b, c) = (pushed.accept(4), pushed.accept(9), pushed.accept(3));
        assert_eq!(pushed.get(), (3, 16));
        assert!(tx.try_push_generation(msg(b"a"), 7, Some(a)));
        assert!(tx.try_push_generation(msg(b"b"), 6, Some(b)));
        assert_eq!(pushed.get(), (3, 16));
        assert!(!tx.try_push_generation(msg(b"c"), 5, Some(c)));
        assert_eq!(pushed.get(), (2, 13));
        rx.drain(2);
        assert!(tx.try_push(msg(b"control")));
        assert_eq!(pushed.get(), (2, 13));
    }

    #[test]
    fn disconnect_bypasses_capacity_but_preserves_order_across_drains() {
        let (tx, rx) = to_scheduler(1);
        assert!(tx.try_push(msg(b"request")));
        assert!(tx.push_ordered_abort(msg(b"abort")));
        assert!(!tx.try_push(msg(b"full")));
        assert_eq!(rx.drain(1)[0].header, b"request"[..]);
        assert_eq!(rx.drain(1)[0].header, b"abort"[..]);
        assert!(tx.try_push(msg(b"next")));
    }

    #[test]
    fn priority_lane_bypasses_full_request_ring() {
        let (tx, rx) = to_scheduler(1);
        assert!(tx.try_push(msg(b"request")));
        assert!(!tx.try_push(msg(b"full")));
        assert!(tx.push_priority(msg(b"abort")));

        let drained = rx.drain(2);
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].header, Bytes::from_static(b"abort"));
        assert_eq!(drained[1].header, Bytes::from_static(b"request"));
    }

    #[test]
    fn wait_wakes_on_priority_push() {
        let (tx, rx) = to_scheduler(1);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            let _ = tx.push_priority(msg(b"abort"));
        });
        assert!(rx.wait(Duration::from_secs(5)));
        assert_eq!(rx.drain(1)[0].header, Bytes::from_static(b"abort"));
    }

    /// The waker ends a parked `wait` without a message to drain; wakes sent
    /// while nothing waits end only the next wait.
    #[test]
    fn waker_ends_a_parked_wait() {
        let (_tx, rx) = to_scheduler(8);
        let waker = rx.waker();
        let parked = waker.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            parked.wake();
        });
        let started = std::time::Instant::now();
        assert!(rx.wait(Duration::from_secs(5)));
        assert!(started.elapsed() < Duration::from_secs(4));
        assert!(rx.drain(16).is_empty());
        for _ in 0..3 {
            waker.wake();
        }
        assert!(rx.wait(Duration::from_secs(5)));
        assert!(!rx.wait(Duration::from_millis(20)), "the wakes coalesced");
    }

    /// A full from_scheduler channel parks the producer until the consumer drains — the
    /// committed frame is delivered in order, never dropped.
    #[test]
    fn response_push_blocks_until_drained() {
        let (tx, rx) = from_scheduler(1);
        assert!(tx.push(Bytes::from_static(b"a"))); // fits; ring now full
        let t = std::thread::spawn(move || tx.push(Bytes::from_static(b"b")));
        // The parked push can't have completed while the ring is full.
        std::thread::sleep(Duration::from_millis(20));
        // Drain one → frees a slot → the parked push lands.
        assert_eq!(rx.receiver().recv().unwrap(), Bytes::from_static(b"a"));
        assert!(t.join().unwrap(), "push should succeed once space frees");
        assert_eq!(rx.receiver().recv().unwrap(), Bytes::from_static(b"b"));
    }

    /// A closed ring (consumer gone → shutdown) returns `false` instead of
    /// parking forever, so a scheduler blocked in `push` unblocks on teardown.
    #[test]
    fn response_push_returns_false_when_closed() {
        let (tx, rx) = from_scheduler(1);
        drop(rx);
        assert!(!tx.push(Bytes::from_static(b"x")));
    }
}
