//! TokenizerManager — to_scheduler side.

use std::collections::HashMap;

use crate::message::detok::DetokMsg;
use crate::message::ids::Rid;
use crate::message::io_struct::{
    AbortReq, CancellationRetirementOutput, CancellationRetirementReq,
    CancellationRetirementStatus, ControlRequest,
};
use crate::message::request::{
    GenerateRequest, MmCancellation, Request, RequestKind, SchedulerRequest,
};
use crate::message::response::ResponseItem;
use crate::message::sampling::SamplingParams;
use crate::message::types::OneOrMany;
use crate::runtime::Runnable;
use crate::tokenizer_manager::channel::ToSchedulerTx;
use crate::tokenizer_manager::family_admission::FamilyAdmission;
pub use crate::tokenizer_manager::to_scheduler_types::{Limits, MmDispatch};
pub(crate) use crate::tokenizer_manager::to_scheduler_validation::input_length_error;
use crate::tokenizer_manager::to_scheduler_validation::{
    check_total_tokens, validate, validate_input_ids,
};
use crate::tokenizer_manager::wiring::{AbortSource, Senders, TmEvent};
use crate::utils::{
    error::{Error, QueueStage},
    fsm::{Event, RequestState, ValidationOutcome},
};

/// Longest client-supplied rid accepted, in UTF-8 bytes. Namespaced caller IDs
/// run to hundreds of bytes and the Python server takes any length; the bound
/// only keeps their per-step wire and detokenizer-table cost finite.
pub(super) const MAX_RID_LEN: usize = 4096;

/// Intake FSM dispatcher stage. Owns its inbox + downstream handles, so the
/// runtime spawns it as a [`Runnable`] rather than calling a free `run_*` fn
/// with positional arguments.
pub struct Intake {
    tok_manager_rx: flume::Receiver<TmEvent>,
    /// Unbounded abort lane (see [`Senders::abort`]). Selected against `rx` so an
    /// abort is handled promptly even while the bounded inbox is saturated.
    abort_rx: flume::Receiver<AbortSource>,
    senders: Senders,
    to_scheduler_tx: ToSchedulerTx,
    limits: Limits,
    mm: MmDispatch,
    /// Family-consistent admission to the MM pool's queue; `None` (the
    /// default) leaves the queue's own capacity check alone.
    family: Option<FamilyAdmission>,
    /// Track request states when intake does not hold it.
    request_states: HashMap<Rid, RequestState>,
    /// The cancellation of each request the MM pool holds, for its abort.
    mm_cancellations: HashMap<Rid, MmCancellation>,
    shutdown: flume::Receiver<()>,
}

impl Intake {
    pub fn new(
        tok_manager_rx: flume::Receiver<TmEvent>,
        abort_rx: flume::Receiver<AbortSource>,
        senders: Senders,
        to_scheduler_tx: ToSchedulerTx,
        limits: Limits,
        mm: MmDispatch,
        shutdown: flume::Receiver<()>,
    ) -> Self {
        Self {
            tok_manager_rx,
            abort_rx,
            senders,
            to_scheduler_tx,
            limits,
            mm,
            family: None,
            request_states: HashMap::new(),
            mm_cancellations: HashMap::new(),
            shutdown,
        }
    }

    /// Keep the top of the MM pool's queue for media already in progress (see
    /// `FamilyAdmission`): from `high_water` times its capacity up, the queue
    /// takes only requests whose media it admitted in the last minute. 0
    /// leaves it off; `ServerArgs::validate` has refused any other value
    /// outside (0, 1).
    pub fn with_family_admission(mut self, high_water: f64) -> Self {
        if high_water != 0.0 {
            self.family = Some(FamilyAdmission::new(high_water));
            tracing::info!(high_water, "MM queue family admission on");
        }
        self
    }
}

/// The scheduler's `AbortReq` for one request.
fn abort_req(rid: &Rid) -> Option<SchedulerRequest> {
    match ControlRequest::AbortReq(AbortReq::new(rid.as_str().to_string(), false)).encode() {
        Ok(header) => Some(SchedulerRequest {
            header,
            buffers: Vec::new(),
        }),
        Err(e) => {
            tracing::error!(rid = %rid, error = %e, "abort encode failed");
            None
        }
    }
}

/// Which lane produced the next item.
enum Lane {
    Abort(AbortSource),
    Event(TmEvent),
}

/// The rid of a request that panics intake, for tests of its panic.
#[cfg(test)]
pub(crate) const TEST_PANIC_RID: &str = "test-panic-intake";

impl Runnable for Intake {
    /// Without it no request reaches the scheduler.
    const FATAL_ON_PANIC: bool = true;

    fn run(mut self) {
        loop {
            // Select, not a drain-then-block: an abort arriving while the inbox is
            // idle must still be handled at once.
            let next = flume::Selector::new()
                .recv(&self.abort_rx, |r| r.ok().map(Lane::Abort))
                .recv(&self.tok_manager_rx, |r| r.ok().map(Lane::Event))
                .recv(&self.shutdown, |_| None)
                .wait();
            match next {
                Some(Lane::Abort(rid)) => self.on_abort(rid),
                // A fresh request first passes the cancellation-safe admission
                // handoff; requests returning from either worker pool are already
                // owned by Intake and continue through the state machine directly.
                Some(Lane::Event(TmEvent::Intake { request, admission })) => {
                    #[cfg(test)]
                    if request.rid.client_facing() == TEST_PANIC_RID {
                        panic!("injected to-scheduler panic");
                    }
                    if admission.try_accept() {
                        self.drive(request);
                    } else {
                        tracing::debug!(
                            rid = %request.rid,
                            "intake discarded request cancelled before admission"
                        );
                    }
                }
                Some(Lane::Event(TmEvent::Tokenized(req) | TmEvent::Encoded(req))) => {
                    self.drive(req)
                }
                Some(Lane::Event(TmEvent::OneWay { control, queued })) => {
                    // The caller may have stopped waiting; the push stands.
                    let _ = queued.send(self.push_one_way(&control));
                }
                None => {
                    // Shutdown, or the inbox closed. Drain whatever is still queued
                    // on the abort lane first: those requests are in flight on the
                    // scheduler, and the selector may report the closed inbox before
                    // it ever looks at a pending abort.
                    while let Ok(source) = self.abort_rx.try_recv() {
                        self.on_abort(source);
                    }
                    return;
                }
            }
        }
    }
}

impl Intake {
    /// Reject a request: → `Failed`, notify the client, deregister (unconditional
    /// — a no-op when nothing was registered).
    /// `registered` says whether this request ever reached `register_detok`. It
    /// must: `Deregister`'s handler is a bare `table.remove(&rid)`, so a
    /// request rejected BEFORE registering would evict whatever entry currently
    /// holds that key — a concurrent request's sink — leaving that client with no
    /// terminal frame and a hung connection. Python cannot hit this because it
    /// validates before `rid_to_state[obj.rid] = state`.
    fn fail(&self, req: &mut Request, err: Error, registered: bool) {
        // Capacity and cancellation outcomes are expected and would spam.
        if err.is_server_fault() {
            tracing::error!(rid = %req.rid, error = %err, "intake rejected request");
        } else if let Some(reason) = err.client_fault_reason() {
            tracing::warn!(rid = %req.rid, error = %reason, "rejected request");
        }
        let _ = req.state.apply(Event::Error(err.clone()));
        let _ = req.sink.try_send(ResponseItem::Error(err)); // client may be gone
        if registered {
            let _ = self.senders.detok_for(&req.rid).send(DetokMsg::Deregister {
                rid: req.rid.clone(),
            });
        }
    }

    /// Whether family admission turns `req` away from the MM pool's queue
    /// (see `FamilyAdmission`). Never when it is off, nor for a rendezvous or
    /// unbounded queue, which has no high-water mark.
    fn sheds_from_mm_queue(&mut self, req: &Request) -> bool {
        let Some(family) = self.family.as_mut() else {
            return false;
        };
        let Some(capacity) = self.mm.tx.capacity().filter(|&capacity| capacity > 0) else {
            return false;
        };
        let mm = req.kind.generate().and_then(|g| g.mm.as_deref());
        family.sheds(mm, self.mm.tx.len(), capacity, std::time::Instant::now())
    }

    /// Drive a request through its intake states until it terminates (failed or
    /// pushed to the channel) or is handed to a pool -- the tokenizer pool
    /// (re-entering as `Tokenized`) or the MM pool (re-entering as `Encoded`).
    /// Each arm acts and advances the FSM; the loop re-dispatches. The arms
    /// are the design table's states, `Failed` the single reject path.
    fn drive(&mut self, mut req: Request) {
        self.mm_cancellations.remove(&req.rid);
        // A pool return whose client left while it was out: the sink is already
        // deregistered and the scheduler never saw the rid, so nothing is
        // pushed or failed. Dropping the request releases any shm it carries.
        if matches!(
            self.request_states.remove(&req.rid),
            Some(RequestState::Aborted)
        ) {
            // Back with its ids tokenized (and expanded, from the mm pool), its
            // abort reports them once fitted to the context, as Python's does
            // for a request aborted once tokenized. One still bound for the mm
            // pool, or whose ids fail the checks, reports none.
            if let (RequestState::PreSendValidating, RequestKind::Generate(g)) =
                (&req.state, &mut req.kind)
                && self.check_final_ids(g).is_ok()
            {
                g.report_prompt_token_ids();
            }
            tracing::debug!(rid = %req.rid, "dropping request aborted");
            return;
        }
        // Flipped once `register_detok` succeeds; `fail` must not deregister before
        // that (see `fail`). A pool return re-enters `drive` already registered.
        // A multimodal processing never registers (see `Received`).
        let mut registered = !matches!(req.state, RequestState::Received)
            && !matches!(req.kind, RequestKind::ProcessMultimodal { .. });
        loop {
            // One clone per pass: the hand-off arms store it as the state the
            // request leaves in.
            let state = req.state.clone();
            match state {
                // Validate, then register the sink before the request leaves Rust.
                // Failures move to `Failed` and fall through to the reject arm.
                RequestState::Received => {
                    if let Err(e) = validate(&mut req, &self.limits) {
                        let _ = req.state.apply(Event::Error(e)); // → Failed
                        continue;
                    }
                    // A tokenize request is answered by the tokenizer pool,
                    // and a multimodal processing by intake, through its own
                    // sink, never by a detok shard.
                    if !matches!(
                        req.kind,
                        RequestKind::Tokenize { .. } | RequestKind::ProcessMultimodal { .. }
                    ) {
                        if !self.register_detok(&req) {
                            let _ = req
                                .state
                                .apply(Event::Error(Error::Internal("detok shard gone".into())));
                            continue;
                        }
                        registered = true;
                    }
                    // `validate` advanced Received → Validating; keep driving.
                }
                // Control, detokenize and tokenize skip normalization (no
                // sampling params) straight to the pre-send checks; generate
                // goes to Normalizing.
                RequestState::Validating => match &req.kind {
                    RequestKind::Control(_)
                    | RequestKind::Detokenize { .. }
                    | RequestKind::Tokenize { .. } => {
                        let _ = req
                            .state
                            .apply(Event::Validated(ValidationOutcome::AlreadyTokenized));
                    }
                    RequestKind::Generate(_) | RequestKind::ProcessMultimodal { .. } => {
                        let _ = req.state.apply(Event::NeedsNormalize);
                    }
                },
                // Normalize + verify sampling params (off the scheduler loop), then
                // pick the branch; a bad param becomes `Failed`.
                RequestState::Normalizing => {
                    let process_only = matches!(req.kind, RequestKind::ProcessMultimodal { .. });
                    let outcome = {
                        let Some(g) = req.kind.generate_mut() else {
                            // Unreachable (control/detokenize never reach here);
                            // reject so a bug can't leak/hang a registered request.
                            self.fail(
                                &mut req,
                                Error::Internal("non-generate request in Normalizing".into()),
                                registered,
                            );
                            return;
                        };
                        match g
                            .sampling_params
                            .normalize(self.limits.skip_tokenizer_init, self.limits.vocab_size)
                        {
                            Err(e) => Err(e),
                            // A multimodal processing has nothing to do
                            // without the MM pipeline or media.
                            Ok(()) if process_only && !(self.mm.enabled && g.has_multimodal()) => {
                                Err(Error::Validation(
                                    "no multimodal data to process for this request".into(),
                                ))
                            }
                            // The Rust MM pipeline produces the final input_ids,
                            // so it wins even over a pre-tokenized prompt (which
                            // still needs placeholder expansion) — the same
                            // precedence as the Python TokenizerManager. The MM
                            // worker expands placeholders in ids only, so the
                            // route is Tokenizing -> Encoding; a prompt that
                            // already has ids skips the pool hop, not the state.
                            Ok(()) if self.mm.enabled && g.has_multimodal() => {
                                Ok(ValidationOutcome::HasMultimodal)
                            }
                            // Client ids skip the pool; text goes to the tokenizer.
                            Ok(()) if g.already_tokenized() => {
                                Ok(ValidationOutcome::AlreadyTokenized)
                            }
                            Ok(()) => Ok(ValidationOutcome::NeedsTokenize),
                        }
                    };
                    match outcome {
                        Err(e) => {
                            let _ = req.state.apply(Event::Error(e)); // → Failed
                        }
                        Ok(o) => {
                            // AlreadyTokenized -> PreSendValidating; NeedsTokenize
                            // and HasMultimodal -> Tokenizing (then PreSend / Encode).
                            let _ = req.state.apply(Event::Validated(o));
                        }
                    }
                }
                // Hand off to the MM worker pool, which returns the request as
                // an `Encoded` event (PreSendValidating with the expanded ids and
                // feature buffers set -- or Failed on error). Doesn't loop. The
                // request is out of reach while there; an abort in that window
                // is recorded in `request_states` and honored when it returns,
                // and cancels the request's `MmCancellation` at once.
                RequestState::Encoding => {
                    // Family admission always answers 429 and has its own metric.
                    if self.sheds_from_mm_queue(&req) {
                        self.fail(&mut req, Error::MmFamilyShed, registered);
                        return;
                    }
                    let rid = req.rid.clone();
                    let mut cancellation = None;
                    if let Some(g) = req.kind.generate_mut()
                        && let Some(mm) = g.mm.as_mut()
                    {
                        mm.admission.queued_at = Some(std::time::Instant::now());
                        cancellation = Some(mm.cancellation.clone());
                    }
                    // Full = the pool can't keep up, so back-pressure like a full
                    // to_scheduler channel. Disconnected = pool gone. Either way
                    // flume hands the request back.
                    match self.mm.tx.try_send(req) {
                        Ok(()) => {
                            if let Some(cancellation) = cancellation {
                                self.mm_cancellations.insert(rid.clone(), cancellation);
                            }
                            self.request_states.insert(rid, state);
                        }
                        Err(e) => {
                            let (err, mut req) = match e {
                                flume::TrySendError::Full(req) => {
                                    (Error::QueueFull(QueueStage::Mm), req)
                                }
                                flume::TrySendError::Disconnected(req) => {
                                    (Error::Internal("mm worker pool gone".into()), req)
                                }
                            };
                            self.fail(&mut req, err, registered);
                        }
                    }
                    return;
                }
                // Hand off to the tokenizer pool; it returns the request as a
                // `Tokenized` event (`then`: PreSendValidating or Encoding -- or
                // Failed on error). Doesn't loop -- except for a prompt that
                // already carries ids (a pre-tokenized multimodal request), which
                // has nothing for the pool: apply `TokenizeDone` here and keep
                // driving, so the state walks the same fixed order without the hop.
                RequestState::Tokenizing { .. } => {
                    if let Some(g) = req.kind.generate()
                        && g.already_tokenized()
                    {
                        let _ = req.state.apply(Event::TokenizeDone);
                        continue;
                    }
                    let rid = req.rid.clone();
                    // Past `Received`, so registration happened.
                    if self.send_to_tokenizer_pool(req, true /* registered */) {
                        self.request_states.insert(rid, state);
                    }
                    return;
                }
                // The checks that need the final `input_ids`: every branch
                // converges here (client ids arrive directly, text arrives from
                // the tokenizer pool), so they run once per request regardless of
                // how it was tokenized. `validate` runs too early — at `Received`
                // a text request has no ids yet.
                RequestState::PreSendValidating => {
                    if let Some(g) = req.kind.generate_mut()
                        && let Err(e) = self.check_final_ids(g)
                    {
                        let _ = req.state.apply(Event::Error(e)); // → Failed
                        continue;
                    }
                    let _ = req.state.apply(Event::PreSendValidated); // → Queued
                }
                // Hand the request to the stage that answers it: the scheduler
                // channel (generate payload or control frame), or -- for detokenize
                // and tokenize — the detok shard or the tokenizer pool itself.
                RequestState::Queued => {
                    // The patterns bind nothing, so the match reads only the
                    // discriminant and `req` can be moved into each push.
                    match req.kind {
                        RequestKind::Generate(_) => self.push_to_channel(req),
                        RequestKind::Control(_) => self.push_control_to_channel(req),
                        RequestKind::Detokenize { .. } => self.push_detokenize_to_shard(req),
                        RequestKind::Tokenize { .. } => self.push_tokenize_to_pool(req),
                        RequestKind::ProcessMultimodal { .. } => self.answer_processed(req),
                    }
                    return;
                }
                // The single reject path for every post-register failure.
                RequestState::Failed(e) => {
                    self.fail(&mut req, e, registered);
                    return;
                }
                // Unreachable (request states never reach here). Reject via `fail`/
                // return (not apply + continue, which would spin on a terminal state).
                other => {
                    self.fail(
                        &mut req,
                        Error::Internal(format!("unexpected state: {other:?}")),
                        registered,
                    );
                    return;
                }
            }
        }
    }

    /// Check a request's final ids, as the scheduler will get them, and fit
    /// them to the context.
    fn check_final_ids(&self, g: &mut GenerateRequest) -> Result<(), Error> {
        validate_input_ids(g, self.limits.vocab_size)
            .and_then(|()| check_total_tokens(g, &self.limits))
    }

    /// Register the response sink with the owning detok shard (by id) so the response
    /// has a home. Carries the per-request detok flags — `return_text_in_logprobs`
    /// (decode logprob text on this shard) and `no_stop_trim` (keep the matched
    /// stop in the output) — so the shard needs no back-reference to the request.
    /// Returns `false` if the shard is gone.
    fn register_detok(&self, req: &Request) -> bool {
        let (decode_logprob_text, no_stop_trim, skip_special_tokens, has_stop_strs) =
            match &req.kind {
                RequestKind::Generate(g) => (
                    g.return_text_in_logprobs.unwrap_or(false),
                    g.sampling_params.no_stop_trim,
                    g.sampling_params.skip_special_tokens,
                    has_stop_strings(&g.sampling_params),
                ),
                RequestKind::Control(_)
                | RequestKind::Detokenize { .. }
                | RequestKind::Tokenize { .. }
                | RequestKind::ProcessMultimodal { .. } => (
                    false, /* decode_logprob_text */
                    false, /* no_stop_trim */
                    true,  /* skip_special_tokens */
                    false, /* has_stop_strs */
                ),
            };
        self.senders
            .detok_for(&req.rid)
            .send(DetokMsg::Register {
                rid: req.rid.clone(),
                sink: req.sink.clone(),
                decode_logprob_text,
                no_stop_trim,
                skip_special_tokens,
                has_stop_strs,
            })
            .is_ok()
    }

    /// Hand a `Detokenize` request to its owning detok shard — the stage that
    /// answers this kind (it never touches the scheduler channel). The shard
    /// already holds this rid's sink: `register_detok` queued `Register` on the
    /// same channel from this same thread, so FIFO gives Register → Decode.
    fn push_detokenize_to_shard(&self, mut req: Request) {
        let RequestKind::Detokenize {
            token_ids,
            skip_special_tokens,
        } = &req.kind
        else {
            self.fail(
                &mut req,
                Error::Internal("non-detokenize request reached push_detokenize_to_shard".into()),
                true,
            );
            return;
        };
        // Infallible: `validate` rejected out-of-range ids at `Received`.
        let token_ids: Vec<u32> = token_ids.iter().map(|&id| id as u32).collect();
        if self
            .senders
            .detok_for(&req.rid)
            .send(DetokMsg::Decode {
                rid: req.rid.clone(),
                token_ids,
                skip_special_tokens: *skip_special_tokens,
            })
            .is_err()
        {
            self.fail(&mut req, Error::Internal("detok shard gone".into()), true);
        }
    }

    /// Hand a `Tokenize` request to the tokenizer pool, which answers it
    /// through the request's own sink. It was never registered with a detok
    /// shard, so a failure here has nothing to deregister.
    fn push_tokenize_to_pool(&self, req: Request) {
        self.send_to_tokenizer_pool(req, false /* registered */);
    }

    /// Answer a `ProcessMultimodal` request through its own sink with its
    /// expanded ids, feature buffers and acceptance count. It was never
    /// registered with a detok shard, so a failure has nothing to deregister.
    fn answer_processed(&self, mut req: Request) {
        let RequestKind::ProcessMultimodal { request, .. } = &mut req.kind else {
            self.fail(
                &mut req,
                Error::Internal("non-processing request reached answer_processed".into()),
                false,
            );
            return;
        };
        let input_ids = request.input_ids.take().unwrap_or_default();
        let buffers = std::mem::take(&mut request.mm_buffers);
        let unpushed = request.unpushed.take();
        // The caller may be gone: the dropped item releases the buffers and
        // ends the count.
        let _ = req.sink.try_send(ResponseItem::Processed {
            input_ids,
            buffers,
            unpushed,
        });
    }

    /// Hand a request to the tokenizer pool without waiting, as the mm hop
    /// does: a full pool queue back-pressures like a full to_scheduler
    /// channel (`QueueFull`). Parking this thread instead would stall every
    /// request on the rank, and the pool returns its work to this thread's
    /// inbox, so with both queues full the two would wait on each other.
    /// Returns whether the pool took it; otherwise the request is failed.
    fn send_to_tokenizer_pool(&self, req: Request, registered: bool) -> bool {
        // Flume hands the request back on either failure.
        let (err, mut req) = match self.senders.tokenizer_tx.try_send(req) {
            Ok(()) => return true,
            Err(flume::TrySendError::Full(req)) => (Error::QueueFull(QueueStage::Tokenizer), req),
            // Pool gone (workers exited).
            Err(flume::TrySendError::Disconnected(req)) => {
                (Error::Internal("tokenizer pool gone".into()), req)
            }
        };
        self.fail(&mut req, err, registered);
        false
    }

    /// Push a bare control request onto the ordinary to_scheduler ring (never
    /// the priority abort lane, which could overtake a generation still in
    /// Intake). Cancellation retirement may fence a target still in
    /// `request_states` and answer locally as never scheduler-admitted.
    fn push_control_to_channel(&mut self, mut req: Request) {
        if let RequestKind::Control(control) = &req.kind
            && let ControlRequest::CancellationRetirementReq(retirement) = control.as_ref()
            && let Some(local) = self.try_fence_retirement_locally(retirement)
        {
            let _ = req.sink.try_send(ResponseItem::Control(local));
            let _ = self.senders.detok_for(&req.rid).send(DetokMsg::Deregister {
                rid: req.rid.clone(),
            });
            return;
        }
        let encode = match &req.kind {
            RequestKind::Control(control) => control.encode(),
            _ => Err(Error::Internal(
                "non-control request reached push_control_to_channel".into(),
            )),
        };
        let header = match encode {
            Ok(b) => b,
            Err(e) => {
                self.fail(&mut req, e, true); // on the push path: registered
                return;
            }
        };
        // Ordinary ring after generation: a saturated ring fails closed with
        // no positive retirement receipt. Never the priority abort lane.
        if !self.to_scheduler_tx.try_push(SchedulerRequest {
            header,
            buffers: Vec::new(),
        }) {
            self.fail(&mut req, Error::QueueFull(QueueStage::Scheduler), true); // registered
        }
    }

    /// If `target_rid` is still in Intake preprocessing, mark it Aborted so a
    /// delayed return cannot reach the scheduler, and return a local retired
    /// receipt. This proves scheduler nonadmission only — not worker completion.
    fn try_fence_retirement_locally(
        &mut self,
        retirement: &CancellationRetirementReq,
    ) -> Option<bytes::Bytes> {
        // Decode receipts require transfer-drain evidence from the scheduler.
        if self.limits.is_disaggregation {
            return None;
        }
        let target = retirement.target_rid().unwrap_or(retirement.get_rid());
        let target_rid = Rid::from(target);
        if !self.request_states.contains_key(&target_rid) {
            return None;
        }
        if let Some(state) = self.request_states.get_mut(&target_rid) {
            *state = RequestState::Aborted;
        }
        CancellationRetirementOutput {
            rid: retirement.get_rid().to_owned(),
            cancellation_id: retirement.cancellation_id().to_owned(),
            request_instance_id: retirement.request_instance_id().to_owned(),
            status: CancellationRetirementStatus::Retired,
            reason: String::new(),
        }
        .encode()
        .ok()
    }

    /// Push a control message the scheduler does not answer. Nothing would
    /// retry it, so it takes the reserved lane: a full request ring cannot
    /// drop it.
    fn push_one_way(&self, control: &ControlRequest) -> Result<(), Error> {
        let header = control.encode()?;
        if self.to_scheduler_tx.push_priority(SchedulerRequest {
            header,
            buffers: Vec::new(),
        }) {
            Ok(())
        } else {
            Err(Error::Internal("to_scheduler channel closed".into()))
        }
    }

    /// Client disconnected (or a detok terminal): deregister the sink, then push an
    /// `AbortReq(rid)` so the scheduler stops generating for it.
    ///
    /// Aborts use the reserved scheduler-control lane, so request-ring
    /// backpressure cannot discard cancellation after public selector state is
    /// retired.
    ///
    /// A request out in a pool never reached the scheduler, so there is nothing to
    /// abort there yet: it is marked `Aborted` and dropped when it returns. One
    /// in the MM pool also has its [`MmCancellation`] cancelled.
    ///
    /// An `/abort_request` ([`AbortSource::Request`]) for a request the
    /// scheduler has keeps its sink, so the scheduler's terminal output still
    /// reaches the client, and queues behind the request on the request ring:
    /// the reserved lane could overtake it, and the scheduler would then run
    /// the request it never saw aborted to completion. On a full ring it is
    /// handled like any other abort and the client's call ends on its own.
    fn on_abort(&mut self, source: AbortSource) {
        let rid = source.rid().clone();
        if matches!(source, AbortSource::Request(_))
            && !self.request_states.contains_key(&rid)
            && let Some(abort) = abort_req(&rid)
            && self.to_scheduler_tx.try_push(abort)
        {
            return;
        }
        let _ = self
            .senders
            .detok_for(&rid)
            .send(DetokMsg::Deregister { rid: rid.clone() });
        if let Some(state) = self.request_states.get_mut(&rid) {
            *state = RequestState::Aborted;
            if let Some(cancellation) = self.mm_cancellations.remove(&rid) {
                cancellation.cancel();
            }
            tracing::debug!(rid = %rid, "abort recorded for request");
            return;
        }
        if matches!(source, AbortSource::Local(_)) {
            return;
        }

        if let Some(abort) = abort_req(&rid)
            && !self.to_scheduler_tx.push_priority(abort)
        {
            tracing::debug!(rid = %rid, "abort ignored during scheduler shutdown");
        }
    }

    /// Serialize the tokenized request to its `TokenizedGenerateReqInput` wire and
    /// push it onto the to_scheduler channel for the scheduler. On backpressure, fail it.
    fn push_to_channel(&self, mut req: Request) {
        // Only generate requests reach here (control uses `push_control_to_channel`).
        // Validate + serialize the header first (borrowing `g`), then move the
        // buffers out; the resulting values own their data, so no borrow
        // outlives a `fail(&mut req)`.
        let serialized = match &mut req.kind {
            RequestKind::Generate(g) if g.already_tokenized() => {
                // Final here, and before the buffers take them.
                g.report_prompt_token_ids();
                let input_tokens = g.input_ids.as_ref().map_or(0, |ids| ids.len() as u64);
                g.encode_header().map(|header| {
                    (
                        header,
                        g.take_buffers(),
                        input_tokens,
                        g.unpushed.take(),
                        g.dispatch_finish_time.clone(),
                    )
                })
            }
            RequestKind::Generate(_) => Err(Error::Tokenize("empty input_ids".into())),
            _ => Err(Error::Internal(
                "non-generate request reached push_to_channel".into(),
            )),
        };
        let (header, buffers, input_tokens, unpushed, dispatch_finish_time) = match serialized {
            Ok(v) => v,
            Err(e) => {
                self.fail(&mut req, e, true); // on the push path: registered
                return;
            }
        };

        // Stamped before the push: once the scheduler has the request, its
        // response can reach the hook that reads the stamp.
        dispatch_finish_time.set_now();
        if !self.to_scheduler_tx.try_push_generation(
            SchedulerRequest { header, buffers },
            input_tokens,
            unpushed,
        ) {
            dispatch_finish_time.clear();
            self.fail(&mut req, Error::QueueFull(QueueStage::Scheduler), true); // registered
        }
        // On success the scheduler owns the request (response arrives by rid); we
        // drop our `Request` here — the detok shard holds the sink.
    }
}

/// Whether a request has stop strings or regexes, before or after `normalize`
/// moves them from the API aliases into `stop_strs` / `stop_regex_strs`.
fn has_stop_strings(p: &SamplingParams) -> bool {
    let set = |v: &Option<OneOrMany<String>>| match v {
        Some(OneOrMany::One(s)) => !s.is_empty(),
        Some(OneOrMany::Many(v)) => v.iter().any(|s| !s.is_empty()),
        None => false,
    };
    set(&p.stop)
        || set(&p.stop_regex)
        || p.stop_strs.iter().any(|s| !s.is_empty())
        || p.stop_regex_strs.iter().any(|s| !s.is_empty())
}

#[cfg(test)]
#[path = "to_scheduler_tests.rs"]
mod tests;
