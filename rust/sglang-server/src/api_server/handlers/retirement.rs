//! Process-local opt-in cancellation retirement waits for api.v1 Abort.

use std::collections::{HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use tokio::sync::watch;
use tokio::time::Instant;

use super::generate::CaptureError;
use super::handle::{CoreHandle, translate_runtime_error};
use crate::api_server::core::CoreError;
use crate::message::config::DisaggregationMode;
use crate::message::ids::Rid;
use crate::message::io_struct::{
    CancellationRetirementOutput, CancellationRetirementReq, CancellationRetirementStatus,
    ControlRequest,
};
use crate::message::request::RequestKind;
use crate::message::response::ResponseItem;
use crate::tokenizer_manager::wiring::RequestAdmission;

const CAPACITY: usize = 256;
const RETENTION: Duration = Duration::from_secs(300);
const INITIAL_RETRY_DELAY_MS: u64 = 50;
const MAX_RETRY_DELAY_MS: u64 = 1_000;
const DISABLED: &str =
    "cancellation retirement receipts require SGLANG_ENABLE_CANCEL_RETIREMENT_RECEIPTS=1";

type RetirementResult = Result<bool, CoreError>;
type SharedOutcome = watch::Sender<Option<RetirementResult>>;

struct Operation {
    public_rid: String,
    /// Original admission time; waiting clients must not extend this deadline.
    created: Instant,
    outcome: SharedOutcome,
    admission: Option<RequestAdmission>,
}

/// Bounded capture/replay registry owned by [`super::handle::CoreInner`].
pub(super) struct RetirementRegistry {
    ops: Mutex<Operations>,
    /// Published after the embedded scheduler finishes configuring its owners.
    /// Until then, wait-mode requests fail closed.
    scope_error: RwLock<Option<&'static str>>,
}

#[derive(Default)]
struct Operations {
    entries: HashMap<Arc<str>, Operation>,
    // Insertion order is deadline order. Replays never refresh a deadline.
    expirations: VecDeque<(Instant, Arc<str>)>,
}

impl Operations {
    fn insert(&mut self, key: &str, op: Operation) {
        let key: Arc<str> = key.into();
        self.expirations
            .push_back((op.created + RETENTION, Arc::clone(&key)));
        self.entries.insert(key, op);
    }

    fn expire(&mut self, now: Instant) {
        while let Some((deadline, key)) = self.expirations.front() {
            if *deadline > now {
                break;
            }
            let expired = self.entries.remove(key);
            self.expirations.pop_front();
            if let Some(op) = expired {
                publish_outcome(&op.outcome, op.admission.as_ref(), || {
                    Some(Err(retirement_expired()))
                });
            }
        }
    }
}

/// Publish once across the background operation and expiry pruning. Drop this
/// operation's claim on the stream convention before waking failed waiters.
fn publish_outcome(
    outcome: &SharedOutcome,
    admission: Option<&RequestAdmission>,
    result: impl FnOnce() -> Option<RetirementResult>,
) {
    outcome.send_if_modified(|value| {
        if value.is_some() {
            return false;
        }
        let Some(result) = result() else { return false };
        if result.is_err()
            && let Some(admission) = admission
        {
            admission.release_retirement_request();
        }
        *value = Some(result);
        true
    });
}

impl Default for RetirementRegistry {
    fn default() -> Self {
        Self {
            ops: Mutex::new(Operations::default()),
            scope_error: RwLock::new(Some(
                "cancellation retirement capability has not been published by the scheduler",
            )),
        }
    }
}

impl CoreHandle {
    /// Opt-in exact-request retirement wait. Validates configuration and
    /// capture before any cancel. Shared operations survive RPC disconnect.
    pub(crate) async fn abort_and_wait(
        &self,
        public_rid: &str,
        cancellation_id: &str,
        wait_ms: u32,
    ) -> RetirementResult {
        if public_rid.is_empty() {
            return Err(CoreError::InvalidArgument(
                "wait_for_retirement_ms requires an exact nonempty rid".into(),
            ));
        }
        if cancellation_id.is_empty() || cancellation_id.len() > 128 {
            return Err(CoreError::InvalidArgument(
                "wait_for_retirement_ms requires a nonempty cancellation_id of at most 128 UTF-8 bytes"
                    .into(),
            ));
        }
        if wait_ms > 30_000 {
            return Err(CoreError::InvalidArgument(
                "wait_for_retirement_ms must be <= 30000".into(),
            ));
        }
        if let Some(reason) = self.retirement_scope_error() {
            return Err(CoreError::Unimplemented(reason.into()));
        }

        let rx = {
            let mut ops = self.inner.retirements.ops.lock().unwrap();
            let created = Instant::now();
            ops.expire(created);
            if let Some(existing) = ops.entries.get(cancellation_id) {
                if existing.public_rid != public_rid {
                    return Err(CoreError::FailedPrecondition(
                        "cancellation_id is already bound to another request".into(),
                    ));
                }
                existing.outcome.subscribe()
            } else {
                if ops.entries.len() >= CAPACITY {
                    return Err(CoreError::Overloaded(
                        "frontend cancellation receipt table is full; retry with a new cancellation_id".into(),
                    ));
                }
                match self.inner.generations.capture_for_retirement(public_rid) {
                    Ok((captured, admission)) => {
                        let (outcome, rx) = watch::channel(None);
                        ops.insert(
                            cancellation_id,
                            Operation {
                                public_rid: public_rid.to_owned(),
                                created,
                                outcome: outcome.clone(),
                                admission: Some(admission.clone()),
                            },
                        );
                        drop(ops);
                        self.notify_named_abort(public_rid);
                        // Decode needs proof from the scheduler and the KV transfer queue.
                        // Only unified serving can confirm a pending request locally.
                        // Publish it before answering even a zero-duration poll.
                        publish_outcome(&outcome, Some(&admission), || {
                            if Instant::now() >= created + RETENTION {
                                return Some(Err(retirement_expired()));
                            }
                            if self.inner.is_disaggregation {
                                return None;
                            }
                            self.inner
                                .generations
                                .notify_retired(&captured, Some(&admission), &self.inner.abort_tx)
                                .then_some(Ok(true))
                        });
                        if outcome.borrow().is_none() {
                            // Keep the scheduler's key distinct from both the
                            // client key and Python HTTP receipt operations.
                            let scheduler_cancellation_id =
                                format!("rust-{}", uuid::Uuid::new_v4().simple());
                            self.spawn_retirement(
                                captured,
                                scheduler_cancellation_id,
                                admission,
                                created,
                                outcome,
                            );
                        }
                        rx
                    }
                    Err(capture_err) => {
                        let err = match capture_err {
                            CaptureError::NotFound => CoreError::FailedPrecondition(
                                "cancellation target is unknown or already finished".into(),
                            ),
                            CaptureError::Ambiguous => CoreError::FailedPrecondition(
                                "wait_for_retirement_ms refuses ambiguous duplicate public rids"
                                    .into(),
                            ),
                        };
                        // Bind the key to the final error before any retry
                        // can observe the operation, even if the hook blocks.
                        let (tx, rx) = watch::channel(Some(Err(err)));
                        ops.insert(
                            cancellation_id,
                            Operation {
                                public_rid: public_rid.to_owned(),
                                created,
                                outcome: tx,
                                admission: None,
                            },
                        );
                        drop(ops);
                        self.notify_named_abort(public_rid);
                        rx
                    }
                }
            }
        };

        self.wait_retirement(rx, wait_ms).await
    }

    pub(crate) fn set_cancel_retirement_scope(&self, verdict: &str) {
        *self.inner.retirements.scope_error.write().unwrap() = (!verdict.is_empty()).then(|| {
            scheduler_retirement_reason(verdict)
                .unwrap_or("the scheduler reported an unsupported cancellation retirement scope")
        });
    }

    #[cfg(test)]
    pub(crate) fn set_cancel_retirement_receipts_enabled(&self, enabled: bool) {
        self.set_cancel_retirement_scope(if enabled { "" } else { "feature_disabled" });
    }

    /// Test-only: whether the shared outcome has been published (no subscribe).
    #[cfg(test)]
    pub(crate) fn retirement_outcome_published(&self, cancellation_id: &str) -> bool {
        self.retirement_outcome(cancellation_id).is_some()
    }

    /// Test-only: published outcome without expiring or subscribing.
    #[cfg(test)]
    pub(crate) fn retirement_outcome(&self, cancellation_id: &str) -> Option<RetirementResult> {
        let ops = self.inner.retirements.ops.lock().unwrap();
        ops.entries
            .get(cancellation_id)
            .and_then(|op| op.outcome.borrow().clone())
    }

    /// Test-only: live watch receivers for an operation (proves zero-receiver publish).
    #[cfg(test)]
    pub(crate) fn retirement_receiver_count(&self, cancellation_id: &str) -> usize {
        let ops = self.inner.retirements.ops.lock().unwrap();
        ops.entries
            .get(cancellation_id)
            .map(|op| op.outcome.receiver_count())
            .unwrap_or(0)
    }

    fn retirement_scope_error(&self) -> Option<&'static str> {
        if let Some(reason) = *self.inner.retirements.scope_error.read().unwrap() {
            return Some(reason);
        }
        if self.inner.multimodal {
            return Some("cancellation retirement receipts do not support multimodal models");
        }
        if self.inner.is_disaggregation
            && self.inner.metadata.disaggregation_mode != DisaggregationMode::Decode
        {
            return Some("disaggregated cancellation retirement is restricted to Decode transfers");
        }
        if self.inner.metadata.deployment_info.dp_size > 1 {
            return Some("cancellation retirement receipts do not support distributed DP serving");
        }
        if !self.inner.peer_endpoints.is_empty() {
            return Some("cancellation retirement receipts do not support multi-rank peer fan-out");
        }
        None
    }

    fn spawn_retirement(
        &self,
        captured: Rid,
        scheduler_cancellation_id: String,
        admission: RequestAdmission,
        created: Instant,
        outcome: SharedOutcome,
    ) {
        let handle = self.clone();
        tokio::spawn(async move {
            let deadline = created + RETENTION;
            let result = tokio::time::timeout_at(
                deadline,
                handle.run_retirement(&captured, scheduler_cancellation_id, deadline),
            )
            .await
            .unwrap_or_else(|_| Err(retirement_expired()));
            publish_outcome(&outcome, Some(&admission), || {
                // Pruning and a ready receipt compete for one final outcome.
                // Only a winning, timely proof may detach the generation.
                if Instant::now() >= deadline {
                    return Some(Err(retirement_expired()));
                }
                if matches!(result, Ok(true)) {
                    handle.inner.generations.notify_retired(
                        &captured,
                        None,
                        &handle.inner.abort_tx,
                    );
                }
                Some(result)
            });
        });
    }

    async fn run_retirement(
        &self,
        captured: &Rid,
        scheduler_cancellation_id: String,
        deadline: Instant,
    ) -> RetirementResult {
        // Already accepted: do not send legacy Abort first — its priority lane
        // can remove the request before the independent receipt observer runs.
        let mut jitter = None;
        let mut retry_ms = INITIAL_RETRY_DELAY_MS;
        let output = loop {
            if Instant::now() >= deadline {
                return Err(retirement_expired());
            }
            let correlation = Rid::new();
            let control =
                ControlRequest::CancellationRetirementReq(CancellationRetirementReq::new(
                    correlation.as_str().to_owned(),
                    scheduler_cancellation_id.clone(),
                    captured.as_str().to_owned(),
                    Some(captured.as_str().to_owned()),
                ));
            match self.submit_retirement_control(control).await {
                Ok(Some(bytes)) => {
                    // A reply already ready at the deadline must not prove retirement.
                    if Instant::now() >= deadline {
                        return Err(retirement_expired());
                    }
                    let output = CancellationRetirementOutput::decode(&bytes)
                        .map_err(|e| CoreError::InvalidResponse(e.to_string()))?;
                    if output.rid != correlation.as_str()
                        || output.cancellation_id != scheduler_cancellation_id
                        || output.request_instance_id != captured.as_str()
                    {
                        return Err(CoreError::FailedPrecondition(
                            "cancellation retirement receipt identity mismatch".into(),
                        ));
                    }
                    if output.status == CancellationRetirementStatus::Unknown
                        && output.reason == "receipt_capacity"
                    {
                        // A definitive refusal: no cancellation reached the target.
                        return Err(CoreError::Overloaded(
                            "scheduler cancellation receipt table is full; retry with a new cancellation_id".into(),
                        ));
                    }
                    break output;
                }
                Err(CoreError::Overloaded(_)) | Ok(None) => {}
                Err(error) => return Err(error),
            }
            // Keep the original generation and operation binding across ring
            // backpressure or lost replies whose scheduler outcome is unknown.
            let jitter = *jitter.get_or_insert_with(|| {
                let mut hash = DefaultHasher::new();
                scheduler_cancellation_id.hash(&mut hash);
                hash.finish()
            });
            let half = retry_ms / 2;
            tokio::time::sleep(Duration::from_millis(half + jitter % (half + 1))).await;
            retry_ms = (retry_ms * 2).min(MAX_RETRY_DELAY_MS);
        };
        match output.status {
            CancellationRetirementStatus::Retired => Ok(true),
            CancellationRetirementStatus::Unsupported => {
                Err(CoreError::Unimplemented(if output.reason.is_empty() {
                    "cancellation retirement is unsupported for this configuration".into()
                } else {
                    scheduler_retirement_reason(&output.reason)
                        .map(str::to_owned)
                        .unwrap_or(output.reason)
                }))
            }
            CancellationRetirementStatus::Unknown => {
                Err(CoreError::FailedPrecondition(if output.reason.is_empty() {
                    "cancellation retirement is unknown".into()
                } else {
                    scheduler_retirement_reason(&output.reason)
                        .map(str::to_owned)
                        .unwrap_or(output.reason)
                }))
            }
        }
    }

    async fn submit_retirement_control(
        &self,
        request: ControlRequest,
    ) -> Result<Option<bytes::Bytes>, CoreError> {
        // Keep the control call alive independently of any Generate stream.
        let mut call = self.submit(RequestKind::Control(Box::new(request))).await?;
        match call.recv().await {
            Some(ResponseItem::Control(bytes)) => Ok(Some(bytes)),
            Some(ResponseItem::Error(error)) => Err(translate_runtime_error(error)),
            Some(_) => Err(CoreError::InvalidResponse(
                "unexpected generation output for cancellation retirement".into(),
            )),
            None => Ok(None),
        }
    }

    async fn wait_retirement(
        &self,
        mut rx: watch::Receiver<Option<RetirementResult>>,
        wait_ms: u32,
    ) -> RetirementResult {
        if let Some(done) = rx.borrow().clone() {
            return done;
        }
        if wait_ms == 0 {
            return Ok(false);
        }
        let deadline = Instant::now() + Duration::from_millis(u64::from(wait_ms));
        loop {
            match tokio::time::timeout_at(deadline, rx.changed()).await {
                Ok(Ok(())) => {
                    if let Some(done) = rx.borrow().clone() {
                        return done;
                    }
                }
                Ok(Err(_)) => return Err(CoreError::Unavailable),
                Err(_) => {
                    return Ok(false);
                }
            }
        }
    }
}

fn scheduler_retirement_reason(reason: &str) -> Option<&'static str> {
    Some(match reason {
        "feature_disabled" => DISABLED,
        "distributed_scheduler" => "cancellation retirement requires one scheduler rank",
        "disaggregated_scheduler" => "cancellation retirement requires unified serving",
        "unsupported_cache_ownership" => {
            "cancellation retirement does not support this cache configuration"
        }
        "unsupported_mlx_backend" => "cancellation retirement does not support the MLX backend",
        "unsupported_execution_mode" => {
            "cancellation retirement does not support this execution mode"
        }
        "unsupported_request_ownership" => {
            "cancellation retirement does not support this request's resource ownership"
        }
        "unsupported_request_queue" => {
            "cancellation retirement does not support this request queue"
        }
        "request_instance_not_found" => {
            "the scheduler could not find the captured request instance"
        }
        "too_many_waiters" => "too many callers are already waiting on this cancellation",
        "operation_conflict" => "the cancellation is already bound to a different request instance",
        "receipt_expired" => "the scheduler's cancellation receipt expired",
        _ => return None,
    })
}

fn retirement_expired() -> CoreError {
    CoreError::FailedPrecondition("cancellation retirement receipt expired".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_server::handlers::{CoreConfig, CoreMetadata};
    use crate::tokenizer_manager::wiring::{AbortSource, TmEvent};

    fn handle(
        multimodal: bool,
    ) -> (
        CoreHandle,
        flume::Receiver<TmEvent>,
        flume::Receiver<AbortSource>,
    ) {
        handle_with_mode(multimodal, DisaggregationMode::Null)
    }

    fn handle_with_mode(
        multimodal: bool,
        disaggregation_mode: DisaggregationMode,
    ) -> (
        CoreHandle,
        flume::Receiver<TmEvent>,
        flume::Receiver<AbortSource>,
    ) {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let core = CoreHandle::new(
            intake_tx,
            abort_tx,
            CoreConfig {
                response_capacity: 2,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: disaggregation_mode != DisaggregationMode::Null,
                mm_limits: Default::default(),
                multimodal,
                peer_endpoints: Vec::new(),
                metadata: CoreMetadata {
                    disaggregation_mode,
                    ..Default::default()
                },
                metrics: None,
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        core.set_cancel_retirement_receipts_enabled(true);
        (core, intake_rx, abort_rx)
    }

    #[tokio::test]
    async fn scheduler_retirement_verdict_rejects_before_capture() {
        let (core, intake_rx, abort_rx) = handle(false);
        let _pending = core.hold_generation("fence-me");
        core.set_cancel_retirement_scope("unsupported_cache_ownership");
        assert!(matches!(
            core.abort_and_wait("fence-me", "op-fence", 0).await,
            Err(CoreError::Unimplemented(reason)) if reason.contains("cache configuration")
        ));
        assert!(intake_rx.try_recv().is_err());
        assert!(abort_rx.try_recv().is_err());
        core.set_cancel_retirement_scope("");
        assert!(
            core.abort_and_wait("fence-me", "op-fence", 0)
                .await
                .unwrap()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn retirement_does_not_retry_closed_intake() {
        let (core, intake_rx, _) = handle(false);
        drop(intake_rx);
        let result = tokio::time::timeout(
            Duration::from_millis(1),
            core.run_retirement(&Rid::new(), "op-closed".into(), Instant::now() + RETENTION),
        )
        .await;
        assert!(matches!(result, Ok(Err(CoreError::Unavailable))));
    }

    #[tokio::test]
    async fn pending_fence_confirms_retirement_without_scheduler_control() {
        let (core, intake_rx, abort_rx) = handle(false);
        let _pending = core.hold_generation("fence-me");
        let result = core
            .abort_and_wait("fence-me", "op-fence", 0)
            .await
            .unwrap();
        assert!(result);
        assert!(intake_rx.try_recv().is_err());
        // Positive proof: Local cleanup only, never Guard/Request.
        assert!(matches!(
            abort_rx.try_recv(),
            Ok(AbortSource::Local(rid)) if rid.client_facing() == "fence-me"
        ));
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn decode_cannot_confirm_without_a_scheduler_receipt() {
        let (core, intake_rx, abort_rx) = handle_with_mode(false, DisaggregationMode::Decode);
        let _pending = core.hold_generation("decode-rid");
        let result = core
            .abort_and_wait("decode-rid", "decode-cancel", 1_000)
            .await
            .unwrap();
        assert!(!result);
        assert!(matches!(intake_rx.try_recv(), Ok(TmEvent::Intake { .. })));
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn pruning_expires_existing_waiters_before_background_timer_runs() {
        let (outcome, rx) = watch::channel(None);
        let admission = RequestAdmission::pending();
        admission.request_retirement();
        let created = Instant::now();
        let mut ops = Operations::default();
        ops.insert(
            "op",
            Operation {
                public_rid: "request".into(),
                created,
                outcome: outcome.clone(),
                admission: Some(admission.clone()),
            },
        );
        ops.expire(created + RETENTION);
        assert!(ops.entries.is_empty());
        assert!(!admission.retirement_requested());
        publish_outcome(&outcome, Some(&admission), || {
            panic!("a late positive must not detach the generation")
        });
        assert!(matches!(
            rx.borrow().as_ref(),
            Some(Err(CoreError::FailedPrecondition(_)))
        ));
    }

    #[tokio::test]
    async fn same_key_different_public_rid_is_rejected() {
        let (core, _, _) = handle(false);
        let _a = core.hold_generation("a");
        let _b = core.hold_generation("b");
        assert!(core.abort_and_wait("a", "shared-key", 1_000).await.unwrap());
        let err = core
            .abort_and_wait("b", "shared-key", 1_000)
            .await
            .unwrap_err();
        assert!(matches!(err, CoreError::FailedPrecondition(_)));
    }

    #[tokio::test]
    async fn unknown_target_ambiguous_and_multimodal_fail_closed() {
        let (core, intake_rx, _) = handle(false);
        let err = core
            .abort_and_wait("missing", "op-missing", 0)
            .await
            .unwrap_err();
        assert!(matches!(err, CoreError::FailedPrecondition(_)));
        assert!(intake_rx.try_recv().is_err());

        let _first = core.hold_generation("dup");
        let _second = core.hold_generation("dup");
        let err = core.abort_and_wait("dup", "op-dup", 0).await.unwrap_err();
        assert!(matches!(err, CoreError::FailedPrecondition(_)));

        let (mm, intake_rx, _) = handle(true);
        let _pending = mm.hold_generation("mm");
        let err = mm.abort_and_wait("mm", "op-mm", 0).await.unwrap_err();
        assert!(matches!(err, CoreError::Unimplemented(_)));
        assert!(intake_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn unknown_capture_is_cached_against_later_rid_reuse() {
        let (core, intake_rx, _) = handle(false);
        let err = core
            .abort_and_wait("reuse", "op-reuse", 0)
            .await
            .unwrap_err();
        assert!(matches!(err, CoreError::FailedPrecondition(_)));

        let _pending = core.hold_generation("reuse");
        let again = core
            .abort_and_wait("reuse", "op-reuse", 1_000)
            .await
            .unwrap_err();
        assert!(matches!(again, CoreError::FailedPrecondition(_)));
        // Must not start new capture/control work under the cached error key.
        assert!(intake_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn capacity_retains_unexpired_finals_and_rejects_new() {
        let (core, intake_rx, abort_rx) = handle(false);
        let _first = core.hold_generation("retired");
        assert!(core.abort_and_wait("retired", "bound", 0).await.unwrap());
        assert!(matches!(abort_rx.try_recv(), Ok(AbortSource::Local(_))));
        for i in 1..CAPACITY {
            let err = core
                .abort_and_wait(&format!("gone-{i}"), &format!("cap-{i}"), 0)
                .await
                .unwrap_err();
            assert!(matches!(err, CoreError::FailedPrecondition(_)));
        }
        let mut untouched = core.hold_generation("active");
        let err = core
            .abort_and_wait("active", "cap-extra", 0)
            .await
            .unwrap_err();
        assert!(matches!(err, CoreError::Overloaded(_)));
        // An existing key still replays; it was not evicted for capacity.
        assert!(core.abort_and_wait("retired", "bound", 0).await.unwrap());
        assert!(futures::FutureExt::now_or_never(untouched.cancelled()).is_none());
        assert!(intake_rx.try_recv().is_err() && abort_rx.try_recv().is_err());
        assert!(core.abort(
            Some("active"),
            super::super::generate::AbortEnding::CancelledError
        ));
        assert_eq!(
            untouched.cancelled().await.ending,
            super::super::generate::AbortEnding::CancelledError
        );
    }

    #[tokio::test]
    async fn core_validates_rid_opid_and_wait_bounds() {
        let (core, _, _) = handle(false);
        assert!(matches!(
            core.abort_and_wait("", "op", 0).await.unwrap_err(),
            CoreError::InvalidArgument(_)
        ));
        assert!(matches!(
            core.abort_and_wait("r", "", 0).await.unwrap_err(),
            CoreError::InvalidArgument(_)
        ));
        assert!(matches!(
            core.abort_and_wait("r", &"x".repeat(129), 0)
                .await
                .unwrap_err(),
            CoreError::InvalidArgument(_)
        ));
        assert!(matches!(
            core.abort_and_wait("r", "op", 30_001).await.unwrap_err(),
            CoreError::InvalidArgument(_)
        ));
    }

    #[tokio::test]
    async fn dropped_zero_poll_waiter_still_replays_published_fence() {
        let (core, _, _) = handle(false);
        let _pending = core.hold_generation("keep");
        let _ = core.abort_and_wait("keep", "op-keep", 0).await.unwrap();
        // Explicit barrier: outcome published while no live waiter remains.
        while !core.retirement_outcome_published("op-keep") {
            tokio::task::yield_now().await;
        }
        assert_eq!(core.retirement_receiver_count("op-keep"), 0);
        let confirmed = core.abort_and_wait("keep", "op-keep", 1_000).await.unwrap();
        assert!(confirmed);
    }
}
