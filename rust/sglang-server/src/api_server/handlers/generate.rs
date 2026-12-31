//! Generation: submission with the public-ID abort index, the semantic call
//! stream adapters consume, and the per-call lifetime that owns cancellation.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tokio::sync::{mpsc, oneshot};

use crate::message::ids::Rid;
use crate::message::request::{GenerateRequest, PromptTokenIdsSlot, RequestKind};
use crate::message::response::ResponseItem;
use crate::multi_modality::worker::MediaError;
use crate::tokenizer_manager::wiring::{AbortSource, RequestAdmission};
use crate::utils::error::Error;

use super::handle::{CoreHandle, ExpectedResponse, LastOutput, RuntimeCall};
use crate::api_server::core::{
    BodySnapshot, CoreError, CoreEvent, DumpedResponse, InFlight, LoggedHeaders, OpenAiRequest,
    RawBody, ReceivedAs, RequestDump, RequestLog, RequestMetrics, RequestRecord, prefetch,
};

impl CoreHandle {
    pub(crate) async fn generate(
        &self,
        mut request: GenerateRequest,
        received: ReceivedAs,
    ) -> Result<CoreCall, CoreError> {
        // Counted, with its input ids, from here until intake pushes it, so
        // `/v1/loads` shows it while a pause holds it, as Python does, and
        // through media prefetch, preprocessing and tokenization.
        self.count_unpushed(&mut request);
        // Python holds client generates while paused, before tokenizing.
        self.inner.frontend.wait_unpaused().await;
        // Counted from admission, media prefetch included: the drain waits
        // for it.
        let in_flight = self.inner.drain.track();
        let generation = self
            .inner
            .generations
            .register(request.rid.clone(), self.inner.abort_tx.clone());
        self.generate_registered(request, received, generation, in_flight)
            .await
    }

    /// A native `/generate` body as the request log and the crash dump see
    /// it, captured before the adapter merges launch-time defaults into it;
    /// `None` when neither is on.
    /// `raw` is the body as received, for a body that came over HTTP; without
    /// it the crash dump serializes `body`.
    pub(crate) fn snapshot_body(
        &self,
        body: &serde_json::Value,
        raw: Option<RawBody>,
        headers: &http::HeaderMap,
    ) -> Option<BodySnapshot> {
        self.request_log()?.snapshot_body(body, raw, headers)
    }

    /// The request log in force; `None` while nothing is logged or kept.
    fn request_log(&self) -> Option<Arc<RequestLog>> {
        self.inner.request_log.as_ref()?.current()
    }

    /// The whitelisted headers a built request's log lines carry.
    pub(crate) fn logged_headers(&self, headers: &http::HeaderMap) -> LoggedHeaders {
        match self.request_log() {
            Some(log) => log.logged_headers(headers),
            None => LoggedHeaders::default(),
        }
    }

    /// Whether OpenAI requests get their own request-log line.
    pub(crate) fn logs_openai_requests(&self) -> bool {
        self.request_log()
            .is_some_and(|log| log.logs_openai_requests())
    }

    /// Log an OpenAI request's raw `body` as received (from level 2).
    pub(crate) fn log_openai_request(
        &self,
        request: OpenAiRequest,
        body: &[u8],
        headers: &http::HeaderMap,
    ) {
        if let Some(log) = self.request_log() {
            log.openai_received(request, body, headers);
        }
    }

    /// The crash dump's requests (see
    /// [`RequestLog::crash_dump_snapshot`](crate::api_server::core::RequestLog::crash_dump_snapshot));
    /// `None` without `--crash-dump-folder`.
    pub(crate) fn crash_dump_snapshot(&self) -> Option<Vec<u8>> {
        self.request_log()?.crash_dump_snapshot()
    }

    /// The request dumps waiting to be written; `None` on a server whose
    /// logging cannot be changed.
    pub(crate) fn waiting_request_dumps(&self) -> Option<&flume::Receiver<RequestDump>> {
        Some(self.inner.request_log.as_ref()?.dumper()?.waiting())
    }

    /// Register a generation under the public ID `rid` before its request
    /// exists, so an explicit cancellation in the meantime is kept for
    /// [`Self::generate_pending`]. The hold counts as in flight: the drain
    /// waits for the work before `/generate` as for media prefetch.
    pub(crate) fn hold_generation(&self, rid: &str) -> PendingGeneration {
        PendingGeneration {
            generation: self
                .inner
                .generations
                .register(Rid::from_client(rid), self.inner.abort_tx.clone()),
            in_flight: self.inner.drain.track(),
        }
    }

    /// [`Self::generate`] for a request held by [`Self::hold_generation`]
    /// and claimed by it ([`PendingGeneration::claim`]): a cancellation that
    /// selected the hold ends the call without starting the request.
    pub(crate) async fn generate_pending(
        &self,
        mut request: GenerateRequest,
        received: ReceivedAs,
        pending: PendingGeneration,
    ) -> Result<CoreCall, CoreError> {
        debug_assert!(
            pending.generation.rid == request.rid,
            "the request claims its hold"
        );
        // Counted as in `generate`.
        self.count_unpushed(&mut request);
        self.generate_registered(request, received, pending.generation, pending.in_flight)
            .await
    }

    async fn generate_registered(
        &self,
        mut request: GenerateRequest,
        received: ReceivedAs,
        mut generation: Generation,
        in_flight: InFlight,
    ) -> Result<CoreCall, CoreError> {
        let created_at = received.created_at();
        self.set_default_priority(&mut request);
        let mut record = self
            .receive(std::slice::from_ref(&request), received, false, true)
            .pop();
        self.validate(std::slice::from_ref(&request))?;
        tokio::select! {
            biased;
            cancellation = generation.cancelled() => {
                if cancellation == Cancellation::Error {
                    return Err(CoreError::Cancelled("request aborted".into()));
                }
                // Submission observes the same cancellation and ends the call
                // on its abort output without starting the request.
            }
            result = self.prepare_generations(std::slice::from_mut(&mut request)) => result?,
        }
        if let Some(record) = &mut record {
            record.keep_inputs(&mut request);
        }
        let metrics = self.request_metrics(&request, created_at);
        let prompt_token_ids = request.prompt_token_ids.clone();
        self.submit_generation(request, generation)
            .await
            .map(|runtime| {
                self.generation_call(runtime, metrics, record, Some(in_flight), prompt_token_ids)
            })
    }

    /// Submit core-owned work without exposing it through the public Abort
    /// registry. Drop still owns cancellation through `RuntimeCall`.
    /// `log_metrics` is Python's flag of the same name: the health probe's
    /// request is not counted.
    pub(super) async fn generate_internal(
        &self,
        mut request: GenerateRequest,
        received: ReceivedAs,
        log_metrics: bool,
    ) -> Result<CoreCall, CoreError> {
        let created_at = Instant::now();
        self.set_default_priority(&mut request);
        let record = self
            .receive(std::slice::from_ref(&request), received, false, log_metrics)
            .pop();
        // Counted from admission, media prefetch included: the drain waits
        // for it. The health probe is not a client request; the drain never
        // waits for it.
        let in_flight = log_metrics.then(|| self.inner.drain.track());
        // Counted like a client's generation: the scheduler counts the
        // probe's as received too. Unlike Python's `/health_generate`, a
        // pause does not hold the probe.
        self.count_unpushed(&mut request);
        self.prepare_generations(std::slice::from_mut(&mut request))
            .await?;
        let metrics = log_metrics
            .then(|| self.request_metrics(&request, created_at))
            .flatten();
        let prompt_token_ids = request.prompt_token_ids.clone();
        self.submit(RequestKind::Generate(Box::new(request)))
            .await
            .map(|runtime| {
                self.generation_call(runtime, metrics, record, in_flight, prompt_token_ids)
            })
    }

    /// Python logs a request once it is normalized, before tokenization or
    /// media preprocessing; one record per request follows it to the end.
    fn receive(
        &self,
        requests: &[GenerateRequest],
        received: ReceivedAs,
        batch: bool,
        log_metrics: bool,
    ) -> Vec<RequestRecord> {
        let log = match &received {
            // A body keeps the log its snapshot was taken for; without one
            // nothing was on when it came in.
            ReceivedAs::Body { snapshot, .. } => {
                snapshot.as_ref().map(|snapshot| snapshot.log().clone())
            }
            ReceivedAs::Typed(_) => self.request_log(),
        };
        match log {
            Some(log) => log.receive(requests, received, batch, log_metrics),
            None => Vec::new(),
        }
    }

    /// Prepare the group before submitting any surviving request. Explicit
    /// cancellation produces only that item's terminal result, preserving batch
    /// order. Other preparation/admission failures still reject the group and
    /// dropping already-created calls aborts any accepted requests.
    pub(crate) async fn generate_batch(
        &self,
        mut requests: Vec<GenerateRequest>,
        received: ReceivedAs,
    ) -> Result<Vec<CoreCall>, CoreError> {
        let created_at = received.created_at();
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        // Each counted until intake pushes it, a pause included (see
        // `generate`).
        for request in &mut requests {
            self.count_unpushed(request);
        }
        // Python holds client generates while paused, before tokenizing.
        self.inner.frontend.wait_unpaused().await;
        for request in &mut requests {
            self.set_default_priority(request);
        }
        // A body is a batch here even with one item (a list); the core's own
        // requests are one only when they are several.
        let batch = matches!(received, ReceivedAs::Body { .. }) || requests.len() > 1;
        // No records without a request log.
        let records = self
            .receive(&requests, received, batch, true)
            .into_iter()
            .map(Some)
            .chain(std::iter::repeat_with(|| None));
        // One refused item refuses the batch before any item is prepared.
        self.validate(&requests)?;
        // Counted from admission, media prefetch included (see `generate`).
        let in_flight: Vec<InFlight> = requests.iter().map(|_| self.inner.drain.track()).collect();
        let mut generations: Vec<_> = requests
            .iter()
            .map(|request| {
                self.inner
                    .generations
                    .register(request.rid.clone(), self.inner.abort_tx.clone())
            })
            .collect();
        // Fetch concurrently, but stop only the cancelled item's preparation.
        // Per-item cancellation lets try_join_all use wake-driven polling for
        // large batches, without rescanning every receiver on each media wake.
        futures::future::try_join_all(requests.iter_mut().zip(&mut generations).map(
            |(request, generation)| async move {
                tokio::select! {
                    biased;
                    _ = generation.cancelled() => Ok(()),
                    result = self.prepare_generations(std::slice::from_mut(request)) => result,
                }
            },
        ))
        .await?;

        let mut calls = Vec::with_capacity(requests.len());
        for (((mut request, generation), in_flight), mut record) in requests
            .into_iter()
            .zip(generations)
            .zip(in_flight)
            .zip(records)
        {
            if let Some(record) = &mut record {
                record.keep_inputs(&mut request);
            }
            let rid = request.rid.clone();
            let metrics = self.request_metrics(&request, created_at);
            let prompt_token_ids = request.prompt_token_ids.clone();
            let call = match self.submit_generation(request, generation).await {
                Ok(call) => {
                    self.generation_call(call, metrics, record, Some(in_flight), prompt_token_ids)
                }
                // Cancellation may happen during preparation or while waiting
                // for intake. Keep this slot without rolling back siblings.
                Err(CoreError::Cancelled(_)) => {
                    CoreCall::cancelled(rid, self.inner.abort_tx.clone())
                }
                Err(error) => return Err(error),
            };
            calls.push(call);
        }
        Ok(calls)
    }

    /// Cancel active generations by public ID, or all active generations,
    /// ending each call as `ending` says. The admission gate and internal IDs
    /// keep cancellation safe across preprocessing, queueing, duplicate public
    /// IDs, and ID reuse. Every entry's abort comes here, and one by a
    /// non-empty `rid` tells the package's [`crate::AbortHook`] before anything
    /// ends.
    pub(crate) fn abort(&self, rid: Option<&str>, ending: AbortEnding) -> bool {
        if let (Some(hook), Some(rid)) = (&self.inner.abort_hook, rid)
            && !rid.is_empty()
        {
            hook.named_abort(rid);
        }
        self.inner
            .generations
            .abort(rid, ending, &self.inner.abort_tx)
    }

    async fn submit_generation(
        &self,
        request: GenerateRequest,
        generation: Generation,
    ) -> Result<RuntimeCall, CoreError> {
        self.submit_with_generation(RequestKind::Generate(Box::new(request)), Some(generation))
            .await
    }

    fn generation_call(
        &self,
        runtime: RuntimeCall,
        metrics: Option<RequestMetrics>,
        record: Option<RequestRecord>,
        in_flight: Option<InFlight>,
        prompt_token_ids: Option<PromptTokenIdsSlot>,
    ) -> CoreCall {
        CoreCall::new(
            runtime,
            self.inner.metadata.weight_version.clone(),
            self.inner.metadata.deployment_info.reported_dp_rank(),
            metrics,
            record,
            in_flight,
            prompt_token_ids,
        )
    }

    /// Python `_set_default_priority`: an unset priority takes the configured
    /// default instead of ranking as the scheduler's lowest. Applied before
    /// the metrics pick the request's `priority` label, as Python does.
    fn set_default_priority(&self, request: &mut GenerateRequest) {
        if request.priority.is_none() {
            request.priority = self.inner.metadata.default_priority;
        }
    }

    fn request_metrics(
        &self,
        request: &GenerateRequest,
        created_at: Instant,
    ) -> Option<RequestMetrics> {
        let metrics = self.inner.metrics.as_ref()?;
        Some(metrics.start_request(request, created_at))
    }

    /// Each of a client's requests, before any media prefetch:
    /// the DP rank it names ([`Self::check_routed_dp_rank`]),
    /// its `return_hidden_states` against the server's mode,
    /// a `"last"` without a bootstrap host on a prefill server, then the launch's
    /// [`crate::GenerateValidator`]; the first refusal is the error.
    pub(super) fn validate(&self, requests: &[GenerateRequest]) -> Result<(), CoreError> {
        requests.iter().try_for_each(|request| {
            self.check_routed_dp_rank(request.routed_dp_rank)
                .inspect_err(|error| {
                    tracing::warn!(rid = %request.rid, %error, "rejected request");
                })
        })?;
        // Python `TokenizerManager._validate_one_request` takes the highest
        // mode of a batch, so one item above the server's mode refuses them all.
        let server_mode = self.inner.metadata.return_hidden_states_mode;
        // A prefill server answers a request without a bootstrap host itself,
        // and `process_batch_result_disagg_prefill` collects no hidden states.
        const PREFILL_LAST_REFUSAL: &str = "return_hidden_states \"last\" needs a bootstrap host on a prefill server: a request without one is answered by the prefill server, which collects no hidden states.";
        let prefill = self.inner.metadata.disaggregation_mode
            == crate::message::config::DisaggregationMode::Prefill;
        for request in requests {
            if let Some(message) = server_mode.refusal(request.return_hidden_states) {
                tracing::warn!(rid = %request.rid, error = %message, "rejected request");
                return Err(CoreError::InvalidArgument(message.into()));
            }
            if prefill
                && request.bootstrap_host.is_none()
                && request.return_hidden_states == crate::message::config::HiddenStatesMode::Last
            {
                tracing::warn!(rid = %request.rid, error = PREFILL_LAST_REFUSAL, "rejected request");
                return Err(CoreError::InvalidArgument(PREFILL_LAST_REFUSAL.into()));
            }
        }
        let Some(validator) = &self.inner.generate_validator else {
            return Ok(());
        };
        requests.iter().try_for_each(|request| {
            validator.validate(request).map_err(|message| {
                tracing::warn!(rid = %request.rid, error = %message, "rejected request");
                CoreError::InvalidArgument(message)
            })
        })
    }

    /// Python `TokenizerManager.generate_request`'s `routed_dp_rank` check:
    /// rank 0 of a single-rank deployment is ignored, a rank outside the
    /// deployment's `[0, dp_size)` is refused. Then this listener's own: it
    /// feeds only its own DP rank's scheduler, so it refuses a request naming
    /// another rather than run it on the wrong rank. Clients reach each rank
    /// at its own listener, which DP rank 0 publishes.
    fn check_routed_dp_rank(&self, rank: Option<i64>) -> Result<(), CoreError> {
        let Some(rank) = rank else {
            return Ok(());
        };
        let dp_size = i64::from(self.inner.metadata.deployment_info.dp_size.max(1));
        if dp_size == 1 && rank == 0 {
            return Ok(());
        }
        if !(0..dp_size).contains(&rank) {
            return Err(CoreError::InvalidArgument(format!(
                "routed_dp_rank={rank} out of range [0, {dp_size})"
            )));
        }
        let own = self.inner.dp_rank;
        if rank != i64::from(own) {
            return Err(CoreError::InvalidArgument(format!(
                "routed_dp_rank={rank} names DP rank {rank}, which this listener (DP rank \
                 {own}) does not serve; send the request to DP rank {rank}'s listener"
            )));
        }
        Ok(())
    }

    pub(super) async fn prepare_generations(
        &self,
        requests: &mut [GenerateRequest],
    ) -> Result<(), CoreError> {
        // This worker has no local MM pool: the router's encoder owns the media.
        // Reject raw media before fetching any URL or admitting the request.
        if self.inner.metadata.external_encoder_handoff {
            if requests.iter().any(GenerateRequest::has_multimodal) {
                return Err(CoreError::InvalidArgument(
                    "external encoder mode requires encoder_handoff for multimodal requests".into(),
                ));
            }
            return Ok(());
        }
        // A multimodal model's requests wait here until the MM pool starts, so
        // none is admitted without the processor's media hooks. The wait has
        // no deadline: the pool starts during launch, and runtime shutdown
        // cancels a waiting handler with the api runtime.
        let processor = if self.inner.multimodal {
            Some(self.wait_mm_processor().await)
        } else {
            self.mm_processor()
        };
        prefetch::prefetch_all(
            requests,
            &self.inner.mm_limits,
            processor,
            &self.inner.metadata.media_policy,
        )
        .await
        .map_err(|error| {
            if let (MediaError::Client(message), Some(request)) = (&error, requests.first()) {
                tracing::warn!(rid = %request.rid, error = %message, "rejected request");
            }
            CoreError::from(error)
        })
    }
}

/// One generation's semantic response stream, including pre-admission cancellation.
///
/// Runtime response variants are translated here so adapters cannot depend on
/// scheduler/control encodings. Dropping an unfinished call retains the
/// cancellation guarantees owned by [`RuntimeCall`].
pub(crate) struct CoreCall {
    runtime: RuntimeCall,
    events_finished: bool,
    /// The launch weight version and this listener's DP rank, stamped on
    /// every output (see [`CoreOutput`](crate::api_server::core::CoreOutput)).
    weight_version: Option<Arc<str>>,
    dp_rank: Option<u32>,
    /// Where intake leaves the prompt ids of a request that asked for them,
    /// stamped on every output once there.
    prompt_token_ids: Option<PromptTokenIdsSlot>,
    /// Observes every runtime item as the call receives it.
    metrics: Option<RequestMetrics>,
    /// Logs the request's `Finish` and keeps its crash-dump entry.
    record: Option<RequestRecord>,
    /// Holds the drain open while this client request is alive.
    _in_flight: Option<InFlight>,
}

impl CoreCall {
    fn new(
        runtime: RuntimeCall,
        weight_version: Option<Arc<str>>,
        dp_rank: Option<u32>,
        metrics: Option<RequestMetrics>,
        mut record: Option<RequestRecord>,
        in_flight: Option<InFlight>,
        prompt_token_ids: Option<PromptTokenIdsSlot>,
    ) -> Self {
        if let Some(record) = &mut record {
            record.admit();
        }
        Self {
            runtime,
            events_finished: false,
            weight_version,
            dp_rank,
            prompt_token_ids,
            metrics,
            record,
            _in_flight: in_flight,
        }
    }

    fn observe(&mut self, item: Option<&ResponseItem>) {
        if let Some(metrics) = &mut self.metrics {
            metrics.observe(item);
        }
        if let (Some(record), Some(item)) = (&mut self.record, item) {
            record.observe(item);
        }
    }

    /// Retain a cancelled batch item's ID and position without runtime work.
    fn cancelled(rid: Rid, abort_tx: flume::Sender<AbortSource>) -> Self {
        let (response_tx, response_rx) = mpsc::channel(1);
        response_tx
            .try_send(ResponseItem::Error(Error::Disconnected))
            .expect("new response channel has room for its terminal error");
        Self::new(
            RuntimeCall {
                mm_queue_full_shed: false,
                rid,
                response_rx,
                abort_tx,
                admission: RequestAdmission::pending(),
                expected_response: ExpectedResponse::Generate,
                in_flight: false,
                generation: None,
                last_output: LastOutput::default(),
                abort_deadline: None,
                request_end: None,
            },
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    /// See [`RequestRecord::dumped_response`].
    pub(crate) fn dumped_response(&self) -> Option<DumpedResponse> {
        self.record.as_ref()?.dumped_response()
    }

    /// ID that adapters should return to their client.
    pub(crate) fn public_id(&self) -> &str {
        self.runtime.rid.client_facing()
    }

    /// Receive the next semantic event. A runtime channel that closes before a
    /// terminal response is converted into one terminal failure event; adapters
    /// never need to infer whether an empty runtime channel means success.
    pub(crate) async fn recv(&mut self) -> Option<CoreEvent> {
        if self.events_finished {
            return None;
        }

        let item = self.runtime.recv().await;
        self.observe(item.as_ref());
        let event = match item {
            Some(item) => self.generation_event(item),
            None => CoreEvent::Failed(CoreError::Internal(
                "response truncated before completion".into(),
            )),
        };
        self.events_finished = event.is_terminal();
        Some(event)
    }

    /// Append every semantic event that is ready without waiting. Channel
    /// emptiness and closure remain private runtime details.
    pub(crate) fn drain_ready(&mut self, events: &mut Vec<CoreEvent>) {
        while !self.events_finished {
            let event = match self.runtime.try_recv() {
                Ok(item) => {
                    self.observe(Some(&item));
                    self.generation_event(item)
                }
                // Preserve every queued event before reporting a premature
                // close. The next awaited `recv` translates that close into
                // one terminal failure, maintaining stream order while still
                // hiding channel mechanics from adapters.
                Err(mpsc::error::TryRecvError::Disconnected | mpsc::error::TryRecvError::Empty) => {
                    break;
                }
            };
            self.events_finished = event.is_terminal();
            events.push(event);
        }
    }

    #[cfg(test)]
    pub(crate) fn from_test_generation_parts(
        rid: Rid,
        response_rx: mpsc::Receiver<ResponseItem>,
        abort_tx: flume::Sender<AbortSource>,
    ) -> Self {
        let admission = RequestAdmission::pending();
        assert!(admission.try_accept(), "test calls start already admitted");
        Self::new(
            RuntimeCall {
                mm_queue_full_shed: false,
                rid,
                response_rx,
                abort_tx,
                admission,
                expected_response: ExpectedResponse::Generate,
                in_flight: true,
                generation: None,
                last_output: LastOutput::default(),
                abort_deadline: None,
                request_end: None,
            },
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    fn generation_event(&self, item: ResponseItem) -> CoreEvent {
        let mut event = generation_event(item, &self.runtime);
        let output = match &mut event {
            CoreEvent::Delta(output) | CoreEvent::Finished(output) => Some(output),
            // A status abort's output ends a native stream as a normal frame.
            CoreEvent::Failed(CoreError::RuntimeRejected { output, .. }) => Some(&mut **output),
            CoreEvent::PrefillStarted | CoreEvent::Failed(_) => None,
        };
        if let Some(output) = output {
            output.weight_version = self.weight_version.clone();
            output.dp_rank = self.dp_rank;
            output.prompt_token_ids = self
                .prompt_token_ids
                .as_ref()
                .and_then(|slot| slot.get().cloned());
        }
        event
    }
}

impl Drop for CoreCall {
    fn drop(&mut self) {
        if let Some(metrics) = &self.metrics {
            metrics.call_dropped();
        }
    }
}

/// Await the next event from `call`, then drain whatever queued behind it (so the
/// caller can coalesce a backlog, as Python's `state.out_list` does), handing the
/// call back for `FuturesUnordered` to re-poll. An empty result means the semantic
/// stream was already exhausted. Shared by the HTTP and gRPC batch multiplexers.
pub(crate) async fn recv_indexed(
    index: usize,
    mut call: CoreCall,
) -> (usize, CoreCall, Vec<CoreEvent>) {
    let mut items = Vec::new();
    match call.recv().await {
        Some(item) => items.push(item),
        None => return (index, call, items), // already exhausted
    }
    call.drain_ready(&mut items);
    (index, call, items)
}

fn generation_event(item: ResponseItem, runtime: &RuntimeCall) -> CoreEvent {
    match item {
        ResponseItem::Frame(output) => CoreEvent::Delta(output.into()),
        ResponseItem::PrefillStarted => CoreEvent::PrefillStarted,
        ResponseItem::Done(output) => {
            if let Some((legacy_http_status, message)) = output
                .finish_reason
                .as_ref()
                .and_then(|reason| reason.abort_status())
            {
                CoreEvent::Failed(CoreError::from_runtime_rejection(
                    message.to_owned(),
                    legacy_http_status,
                    output.into(),
                ))
            } else {
                CoreEvent::Finished(output.into())
            }
        }
        ResponseItem::Error(error) => CoreEvent::Failed(runtime.translate_error(error)),
        ResponseItem::Control(_)
        | ResponseItem::Data(_)
        | ResponseItem::TokenIds(_)
        | ResponseItem::Processed { .. } => CoreEvent::Failed(CoreError::InvalidResponse(
            "unexpected non-generation response".into(),
        )),
    }
}

type Entries = HashMap<String, HashMap<Rid, Entry>>;

/// How an explicit cancellation ends the calls it selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortEnding {
    /// A cancelled error, as the gRPC `Abort` RPC reports it.
    CancelledError,
    /// A terminal output whose finish reason is the abort, as Python's
    /// `/abort_request` ends a request.
    AbortFinishReason,
}

/// An explicit cancellation of a generation not yet started: how it ends the
/// generation, and whether it aborted all generations rather than naming
/// this one's ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aborted {
    pub ending: AbortEnding,
    pub abort_all: bool,
}

/// How a call learns to end from an explicit cancellation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cancellation {
    /// End now with a cancelled error; the runtime is told to drop the request.
    Error,
    /// End now on a frontend abort output: Intake never claimed the request.
    Unstarted,
    /// The scheduler was asked to abort the request and keeps its response
    /// sink: end on the scheduler's terminal output, partial generation
    /// included, or on a frontend abort output if it never comes.
    Scheduler,
}

/// Public-ID lookup for explicit cancellation. Internal IDs remain unique;
/// this index never replaces the runtime's request identity or admission gate.
#[derive(Clone, Default)]
pub(super) struct Generations(Arc<Mutex<Entries>>);

struct Entry {
    admission: RequestAdmission,
    /// The cancellation, and whether it was an abort of all generations.
    cancelled: oneshot::Sender<(Cancellation, bool)>,
}

impl Generations {
    /// Whether any client generation is between registration and its
    /// terminal response.
    pub(super) fn is_empty(&self) -> bool {
        self.0.lock().unwrap().is_empty()
    }

    fn register(&self, rid: Rid, abort_tx: flume::Sender<AbortSource>) -> Generation {
        let admission = RequestAdmission::pending();
        let (cancelled, cancellation) = oneshot::channel();
        self.0
            .lock()
            .unwrap()
            .entry(rid.client_facing().into())
            .or_default()
            .insert(
                rid.clone(),
                Entry {
                    admission: admission.clone(),
                    cancelled,
                },
            );
        Generation {
            registry: self.clone(),
            rid,
            admission,
            cancellation,
            observed: None,
            abort_all: false,
            abort_tx,
            armed: true,
        }
    }

    fn abort(
        &self,
        rid: Option<&str>,
        ending: AbortEnding,
        abort_tx: &flume::Sender<AbortSource>,
    ) -> bool {
        // Detach a snapshot under the lock, then notify outside it. Completion
        // and a new request reusing the same public ID cannot remove each other.
        Self::notify(self.detach(rid), rid.is_none(), ending, abort_tx)
    }

    /// The entries an abort of `rid`, or of all, selects, taken out of the
    /// index.
    fn detach(&self, rid: Option<&str>) -> Vec<HashMap<Rid, Entry>> {
        let mut entries = self.0.lock().unwrap();
        match rid {
            Some(rid) => entries.remove(rid).into_iter().collect(),
            None => std::mem::take(&mut *entries).into_values().collect(),
        }
    }

    /// End the `selected` entries' generations as `ending` says;
    /// `abort_all` if the abort selected every generation.
    fn notify(
        selected: Vec<HashMap<Rid, Entry>>,
        abort_all: bool,
        ending: AbortEnding,
        abort_tx: &flume::Sender<AbortSource>,
    ) -> bool {
        let mut matched = false;
        for entries in selected {
            for (rid, entry) in entries {
                matched = true;
                // Stop backend work immediately, even if the client is not
                // polling its response stream. The same admission gate also
                // prevents a queued request from starting after cancellation.
                match ending {
                    AbortEnding::CancelledError => {
                        // Cancel admission before notifying, so a racing
                        // terminal cannot complete the request and skip the
                        // abort, and notify before the abort can tear down
                        // the response sink the call may be polling.
                        let requires_abort = entry.admission.cancel_requires_abort();
                        let _ = entry.cancelled.send((Cancellation::Error, abort_all));
                        if requires_abort {
                            let _ = abort_tx.send(AbortSource::Guard(rid));
                        }
                    }
                    AbortEnding::AbortFinishReason => {
                        if entry.admission.cancel_if_pending() {
                            let _ = entry.cancelled.send((Cancellation::Unstarted, abort_all));
                        } else if entry.admission.is_accepted() {
                            let _ = entry.cancelled.send((Cancellation::Scheduler, abort_all));
                            let _ = abort_tx.send(AbortSource::Request(rid));
                        }
                    }
                }
            }
        }
        matched
    }

    fn remove(&self, rid: &Rid) {
        let mut entries = self.0.lock().unwrap();
        if let Some(group) = entries.get_mut(rid.client_facing()) {
            group.remove(rid);
            if group.is_empty() {
                entries.remove(rid.client_facing());
            }
        }
    }
}

/// Lives from preprocessing through the terminal response. Drop owns both
/// removal from the public-ID index and cancellation of unfinished work.
pub(super) struct Generation {
    registry: Generations,
    rid: Rid,
    pub(super) admission: RequestAdmission,
    cancellation: oneshot::Receiver<(Cancellation, bool)>,
    /// The cancellation once observed. Preparation, submission and the
    /// response stream may each observe it, and a oneshot receiver must not
    /// be polled again after consuming its notification.
    observed: Option<Cancellation>,
    /// Whether the observed cancellation was an abort of all generations.
    abort_all: bool,
    abort_tx: flume::Sender<AbortSource>,
    armed: bool,
}

impl Generation {
    pub(super) async fn cancelled(&mut self) -> Cancellation {
        if let Some(cancellation) = self.observed {
            return cancellation;
        }
        let received = (&mut self.cancellation).await;
        self.observe(received.ok())
    }

    fn observe(&mut self, received: Option<(Cancellation, bool)>) -> Cancellation {
        let (cancellation, abort_all) = received.unwrap_or((Cancellation::Error, false));
        self.abort_all = abort_all;
        *self.observed.insert(cancellation)
    }

    /// The cancellation, if it has already happened.
    pub(super) fn try_cancelled(&mut self) -> Option<Cancellation> {
        if self.observed.is_none() {
            match self.cancellation.try_recv() {
                Ok(received) => {
                    self.observe(Some(received));
                }
                Err(oneshot::error::TryRecvError::Closed) => {
                    self.observe(None);
                }
                Err(oneshot::error::TryRecvError::Empty) => {}
            }
        }
        self.observed
    }

    pub(super) fn complete(&mut self) {
        self.admission.complete();
        self.registry.remove(&self.rid);
        self.armed = false;
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        if self.armed {
            self.registry.remove(&self.rid);
            if self.admission.cancel_requires_abort() {
                let _ = self.abort_tx.send(AbortSource::Guard(self.rid.clone()));
            }
        }
    }
}

/// A generation registered for explicit cancellation before its request
/// exists ([`CoreHandle::hold_generation`]). Dropping it unregisters it.
pub(crate) struct PendingGeneration {
    generation: Generation,
    /// Holds the drain open until the request ends or the hold drops.
    in_flight: InFlight,
}

impl PendingGeneration {
    /// Make this the generation of `request`, which arrived for it. The
    /// request takes the held internal rid rather than the entry moving to
    /// the request's, so an abort that has already detached the entry still
    /// names the rid that is submitted. A request under another public ID
    /// cannot be reached by aborts naming the held one: it registers afresh,
    /// keeping a cancellation that already selected the hold.
    pub(crate) fn claim(self, request: &mut GenerateRequest) -> Self {
        let Self {
            generation: mut held,
            in_flight,
        } = self;
        if held.rid.client_facing() == request.rid.client_facing() {
            request.rid = held.rid.clone();
            return Self {
                generation: held,
                in_flight,
            };
        }
        tracing::warn!(
            held = held.rid.client_facing(),
            rid = request.rid.client_facing(),
            "a request held before /generate arrived under another rid; later aborts of the \
             held rid do not reach it"
        );
        let (cancellation, abort_all) = (held.try_cancelled(), held.abort_all);
        let mut fresh = held
            .registry
            .register(request.rid.clone(), held.abort_tx.clone());
        drop(held);
        if let Some(cancellation) = cancellation {
            fresh.admission.cancel_if_pending();
            fresh.observed = Some(cancellation);
            fresh.abort_all = abort_all;
        }
        Self {
            generation: fresh,
            in_flight,
        }
    }

    /// Resolves once an explicit cancellation selects the generation.
    pub(crate) async fn cancelled(&mut self) -> Aborted {
        let ending = match self.generation.cancelled().await {
            Cancellation::Error => AbortEnding::CancelledError,
            Cancellation::Unstarted | Cancellation::Scheduler => AbortEnding::AbortFinishReason,
        };
        Aborted {
            ending,
            abort_all: self.generation.abort_all,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::handle::{CoreConfig, CoreMetadata};
    use super::AbortEnding::{AbortFinishReason, CancelledError};
    use super::*;
    use crate::api_server::core::FrontendMetrics;
    use crate::api_server::core::{CoreErrorKind, CoreOutput, DrainEnd};
    use crate::api_server::handlers::test_utils::*;
    use crate::message::config::DisaggregationMode;
    use crate::message::multimodal::MmItem;
    use crate::message::request::MmData;
    use crate::message::response::{CachedTokensDetails, ChunkEvent, ChunkExtras};
    use crate::tokenizer_manager::channel::PushedCounters;
    use crate::tokenizer_manager::wiring::TmEvent;
    use bytes::Bytes;
    use std::time::Duration;

    #[tokio::test]
    async fn only_full_mm_queues_opt_into_shedding() {
        use crate::utils::error::QueueStage::{Mm, Scheduler, Tokenizer};
        for (enabled, stage, expected) in [
            (false, Mm, 503),
            (true, Mm, 429),
            (true, Tokenizer, 503),
            (true, Scheduler, 503),
        ] {
            let mut harness = Harness::unbounded(8);
            Arc::get_mut(&mut harness.handle.inner)
                .unwrap()
                .metadata
                .mm_queue_full_shed = enabled;
            let mut call = harness
                .handle
                .generate(public_request("full"), ReceivedAs::without_headers())
                .await
                .unwrap();
            let request = accept_intake(harness.intake_rx.recv().unwrap());
            request
                .sink
                .try_send(ResponseItem::Error(Error::QueueFull(stage)))
                .unwrap();
            let Some(CoreEvent::Failed(error)) = call.recv().await else {
                panic!("expected a terminal queue refusal");
            };
            assert_eq!(
                error.http_status().as_u16(),
                expected,
                "{stage:?}, shed={enabled}"
            );
            assert_eq!(error.kind(), CoreErrorKind::ResourceExhausted);
            let message = if expected == 429 {
                "mm queue full"
            } else {
                "to_scheduler channel full"
            };
            assert_eq!(error.to_string(), message);
        }
    }

    #[tokio::test]
    async fn external_encoder_rejects_raw_media_before_prefetch() {
        let mut harness = Harness::unbounded(8);
        Arc::get_mut(&mut harness.handle.inner)
            .unwrap()
            .metadata
            .external_encoder_handoff = true;
        let raw_media = GenerateRequest {
            mm: Some(Box::new(MmData {
                image_data: vec![MmItem::Source("https://unused.invalid/image".into())],
                ..Default::default()
            })),
            ..Default::default()
        };
        let error = harness
            .handle
            .prepare_generations(&mut [raw_media])
            .await
            .unwrap_err();
        assert!(
            matches!(error, CoreError::InvalidArgument(message) if message.contains("encoder_handoff"))
        );
        harness
            .handle
            .prepare_generations(&mut [GenerateRequest::default()])
            .await
            .unwrap();
    }

    #[test]
    fn scheduler_status_is_classified_once_for_non_http_adapters() {
        for (status, expected) in [
            (400, CoreErrorKind::InvalidArgument),
            (404, CoreErrorKind::NotFound),
            (408, CoreErrorKind::DeadlineExceeded),
            (412, CoreErrorKind::FailedPrecondition),
            (413, CoreErrorKind::ResourceExhausted),
            (429, CoreErrorKind::ResourceExhausted),
            (432, CoreErrorKind::InvalidArgument),
            (499, CoreErrorKind::Cancelled),
            (500, CoreErrorKind::Internal),
            (503, CoreErrorKind::Unavailable),
            (504, CoreErrorKind::DeadlineExceeded),
        ] {
            let error =
                CoreError::from_runtime_rejection("rejected".into(), status, Default::default());
            assert_eq!(error.kind(), expected, "legacy status {status}");
            assert!(matches!(
                error,
                CoreError::RuntimeRejected {
                    legacy_http_status,
                    ..
                } if legacy_http_status == status
            ));
        }
    }

    #[tokio::test]
    async fn generation_exposes_public_id_and_semantic_events() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(
                GenerateRequest {
                    rid: Rid::from_client("public-id"),
                    ..Default::default()
                },
                ReceivedAs::without_headers(),
            )
            .await
            .unwrap();
        assert_eq!(call.public_id(), "public-id");
        assert_ne!(call.runtime.rid.as_str(), "public-id");

        let request = accept_intake(harness.intake_rx.recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Frame(ChunkEvent {
                text: "delta".into(),
                ..Default::default()
            }))
            .unwrap();
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent {
                text: "final".into(),
                ..Default::default()
            }))
            .unwrap();

        assert!(matches!(
            call.recv().await,
            Some(CoreEvent::Delta(CoreOutput { text, .. })) if text == "delta"
        ));
        assert!(matches!(
            call.recv().await,
            Some(CoreEvent::Finished(CoreOutput { text, .. })) if text == "final"
        ));
        assert!(call.recv().await.is_none());
        drop(call);
        assert!(harness.abort_rx.try_recv().is_err());
    }

    /// A generation that sets no priority is scheduled and counted under the
    /// configured default, as Python's `_set_default_priority` runs before
    /// `collect_metrics` picks the label; and its TTFT and e2e latency count
    /// from when an HTTP layer started it, as Python's do from before the
    /// work such a layer does.
    #[tokio::test]
    async fn metrics_take_the_default_priority_and_the_layer_start() {
        let dir = std::env::temp_dir().join(format!("core-priority-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = crate::message::config::MetricsConfig {
            labels: [("priority".to_string(), String::new())].into(),
            priority_label: true,
            ..crate::message::config::MetricsConfig::for_dir(&dir)
        };
        let metrics = Arc::new(FrontendMetrics::new(&config, DisaggregationMode::Null).unwrap());
        let (intake_tx, intake_rx) = flume::unbounded();
        let handle = CoreHandle::new(
            intake_tx,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Vec::new(),
                multimodal: false,
                peer_endpoints: Vec::new(),
                metadata: CoreMetadata {
                    default_priority: Some(5),
                    ..Default::default()
                },
                metrics: Some(metrics.clone()),
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let layer_work = 5.0;
        let received = ReceivedAs::Body {
            snapshot: None,
            started_at: Some(Instant::now() - Duration::from_secs_f64(layer_work)),
        };
        let mut call = handle
            .generate(GenerateRequest::default(), received)
            .await
            .unwrap();
        let request = accept_intake(intake_rx.recv().unwrap());
        let RequestKind::Generate(generate) = &request.kind else {
            unreachable!()
        };
        assert_eq!(generate.priority, Some(5));
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent {
                completion_tokens: 1,
                finish_reason: Some(crate::message::finish_reason::FinishReason::Known(
                    crate::message::finish_reason::FinishKind::stop(None),
                )),
                ..Default::default()
            }))
            .unwrap();
        while call.recv().await.is_some() {}
        drop(call);

        metrics.flush().unwrap();
        let files = crate::utils::prometheus::read_dir_files(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let text = crate::utils::prometheus::render(&crate::utils::prometheus::merge(
            files
                .iter()
                .map(|(name, data)| (name.as_str(), data.as_slice())),
        ));
        assert!(
            text.contains(r#"sglang:num_requests_total{is_streaming="false",priority="5"} 1.0"#),
            "{text}"
        );
        for family in [
            "sglang:time_to_first_token_seconds",
            "sglang:e2e_request_latency_seconds",
        ] {
            let prefix = format!(r#"{family}_sum{{is_streaming="false",priority="5"}} "#);
            let sum: f64 = text
                .lines()
                .find_map(|line| line.strip_prefix(prefix.as_str()))
                .unwrap_or_else(|| panic!("{family}: {text}"))
                .parse()
                .unwrap();
            assert!(sum >= layer_work, "{family}: {sum}");
        }
    }

    #[tokio::test]
    async fn plain_scheduler_abort_remains_a_terminal_output() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(
                GenerateRequest {
                    rid: "plain-abort".into(),
                    ..Default::default()
                },
                ReceivedAs::without_headers(),
            )
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent {
                finish_reason: serde_json::from_value(serde_json::json!({
                    "type": "abort",
                    "message": "Aborted",
                    "status_code": null,
                    "err_type": null
                }))
                .unwrap(),
                ..Default::default()
            }))
            .unwrap();

        assert!(matches!(
            call.recv().await,
            Some(CoreEvent::Finished(CoreOutput {
                finish_reason: Some(_),
                ..
            }))
        ));
        assert!(call.recv().await.is_none());
        drop(call);
        assert!(harness.abort_rx.try_recv().is_err());
    }

    /// A scheduler abort that carried a status fails the call with that
    /// status and keeps the terminal output, and the scheduler's message
    /// names the request by the client's rid, not the suffixed one this
    /// server sent the scheduler — raw, or as Python's `repr` (`{rid=}`)
    /// with the client's escaping and quoting kept, as Python shows it.
    #[tokio::test]
    async fn status_abort_names_the_client_rid() {
        // (client rid, Python's `repr` of it)
        for (client_rid, client_repr) in [
            ("client-rid", "'client-rid'"),
            (r"back\slash", r"'back\\slash'"),
            ("new\nline", r"'new\nline'"),
            ("it's", r#""it's""#),
        ] {
            let harness = Harness::unbounded(8);
            let mut call = harness
                .handle
                .generate(
                    GenerateRequest {
                        rid: Rid::from_client(client_rid),
                        ..Default::default()
                    },
                    ReceivedAs::without_headers(),
                )
                .await
                .unwrap();
            let internal = call.runtime.rid.as_str().to_owned();
            let suffix = &internal[client_rid.len()..];
            // `repr` of the suffixed rid: the suffix lands inside the quotes.
            let (body, quote) = client_repr.split_at(client_repr.len() - 1);
            let internal_repr = format!("{body}{suffix}{quote}");
            let request = accept_intake(harness.intake_rx.recv().unwrap());
            request
                .sink
                .try_send(ResponseItem::Done(ChunkEvent {
                    prompt_tokens: 3,
                    finish_reason: serde_json::from_value(serde_json::json!({
                        "type": "abort",
                        "message": format!(
                            "Request {internal} failed: req.rid={internal_repr}"
                        ),
                        "status_code": 500,
                        "err_type": null
                    }))
                    .unwrap(),
                    ..Default::default()
                }))
                .unwrap();

            let Some(CoreEvent::Failed(error)) = call.recv().await else {
                panic!("a status abort fails the call");
            };
            let expected = format!("Request {client_rid} failed: req.rid={client_repr}");
            assert_eq!(error.http_status().as_u16(), 500);
            assert_eq!(error.to_string(), expected, "client rid {client_rid:?}");
            let output = error
                .into_rejected_output()
                .expect("a status abort keeps its output");
            assert_eq!(output.prompt_tokens, 3);
            assert_eq!(
                output.finish_reason.unwrap().abort_status(),
                Some((500, expected.as_str()))
            );
        }
    }

    #[tokio::test]
    async fn generate_batch_failure_aborts_already_accepted_calls() {
        let (intake_tx, intake_rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = test_handle(intake_tx, abort_tx, 8);

        let submitter = tokio::spawn(async move {
            handle
                .generate_batch(
                    vec![
                        GenerateRequest {
                            rid: "accepted".into(),
                            ..Default::default()
                        },
                        GenerateRequest {
                            rid: "rejected".into(),
                            ..Default::default()
                        },
                    ],
                    ReceivedAs::without_headers(),
                )
                .await
        });

        // Accept the first rendezvous, then close the channel before the batch
        // task can submit its second item. Rolling the batch back must abort the
        // request that Intake already claimed.
        let request = accept_intake(intake_rx.recv_async().await.unwrap());
        assert_eq!(request.rid.as_str(), "accepted");
        drop(intake_rx);
        assert!(matches!(
            submitter.await.unwrap(),
            Err(CoreError::Unavailable)
        ));

        assert!(matches!(
            abort_rx.recv().unwrap(),
            AbortSource::Guard(rid) if rid.as_str() == "accepted"
        ));
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn generation_preprocessing_rejects_before_intake() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = configured_handle(
            intake_tx,
            abort_tx,
            8,
            Default::default(),
            false,
            false,
            vec![("image".to_owned(), 1)],
        );
        let request = GenerateRequest {
            mm: Some(Box::new(MmData {
                image_data: vec![
                    MmItem::Source("/not-read-before-limit-1".into()),
                    MmItem::Source("/not-read-before-limit-2".into()),
                ],
                ..Default::default()
            })),
            ..Default::default()
        };

        assert!(matches!(
            handle.generate(request, ReceivedAs::without_headers()).await,
            Err(CoreError::InvalidArgument(message))
                if message == "Image count 2 exceeds limit 1 per request."
        ));
        assert!(intake_rx.try_recv().is_err());
        assert!(abort_rx.try_recv().is_err());
    }

    /// A call dropped after TM intake accepted it keeps its request for a
    /// crash dump: `CoreCall::new` admits the record.
    #[tokio::test]
    async fn dropped_call_keeps_its_request_for_the_crash_dump() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, _abort_rx) = flume::unbounded();
        let handle = CoreHandle::new(
            intake_tx,
            abort_tx,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Vec::new(),
                multimodal: false,
                peer_endpoints: Vec::new(),
                metadata: CoreMetadata::default(),
                metrics: None,
                request_log: Some(crate::api_server::core::RequestLogControl::fixed(
                    crate::api_server::core::RequestLog::for_test(None, true),
                )),
                generate_validator: None,
                abort_hook: None,
            },
        );
        let call = handle
            .generate(
                GenerateRequest {
                    rid: Rid::from_client("gone"),
                    text: Some("hi".into()),
                    ..Default::default()
                },
                ReceivedAs::without_headers(),
            )
            .await
            .unwrap();
        let _request = accept_intake(intake_rx.recv().unwrap());
        drop(call);
        let snapshot: serde_json::Value =
            serde_json::from_slice(&handle.crash_dump_snapshot().unwrap()).unwrap();
        assert_eq!(snapshot["unfinished"], serde_json::json!([]));
        assert_eq!(snapshot["finished"][0]["rid"], "gone");
    }

    fn public_request(rid: &str) -> GenerateRequest {
        GenerateRequest {
            rid: Rid::from_client(rid),
            ..Default::default()
        }
    }

    /// An explicit abort ends only the aborted item; while the media fetch
    /// holds both items, `/v1/loads` counts both as accepted with their input
    /// ids, and the aborted one leaves that count, requests and tokens.
    #[tokio::test]
    async fn explicit_abort_during_batch_preprocessing_preserves_other_items() {
        for aborted in ["A", "B"] {
            let mut harness = Harness::unbounded(8);
            Arc::get_mut(&mut harness.handle.inner)
                .unwrap()
                .metadata
                .media_policy
                .domains = vec!["127.0.0.1".into()];
            harness
                .handle
                .set_pushed_counters(Arc::new(PushedCounters::default()));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let requests = ["A", "B"]
                .into_iter()
                .map(|rid| {
                    let mut request = public_request(rid);
                    request.input_ids = Some(vec![7; if rid == "A" { 5 } else { 3 }]);
                    if rid == aborted {
                        request.mm = Some(Box::new(MmData {
                            image_data: vec![MmItem::Source(format!("http://{addr}/blocked.png"))],
                            ..Default::default()
                        }));
                    }
                    request
                })
                .collect();
            let mut batch = Box::pin(
                harness
                    .handle
                    .generate_batch(requests, ReceivedAs::without_headers()),
            );
            assert!(futures::poll!(batch.as_mut()).is_pending());
            // Hold the media response open so cancellation happens during
            // preprocessing, not after the request reaches intake.
            let (media, _) = tokio::time::timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            assert!(harness.intake_rx.try_recv().is_err());
            assert_eq!(harness.handle.pushed(), (2, 8), "accepted with their ids");
            assert!(harness.handle.abort(Some(aborted), CancelledError));
            let mut calls = tokio::time::timeout(Duration::from_secs(5), batch)
                .await
                .expect("cancelled media must not hold up its sibling")
                .unwrap();
            drop(media);

            assert_eq!(
                calls.iter().map(CoreCall::public_id).collect::<Vec<_>>(),
                ["A", "B"]
            );
            let request = accept_intake(harness.intake_rx.try_recv().unwrap());
            assert_ne!(request.rid.client_facing(), aborted);
            assert!(harness.intake_rx.try_recv().is_err());
            // The sibling stays counted until intake pushes it.
            let sibling = if aborted == "A" { 3 } else { 5 };
            assert_eq!(harness.handle.pushed(), (1, sibling));
            request
                .sink
                .try_send(ResponseItem::Done(ChunkEvent::default()))
                .unwrap();
            for call in &mut calls {
                let was_aborted = call.public_id() == aborted;
                let event = call.recv().await;
                if was_aborted {
                    assert!(matches!(
                        event,
                        Some(CoreEvent::Failed(CoreError::Cancelled(_)))
                    ));
                } else {
                    assert!(matches!(event, Some(CoreEvent::Finished(_))));
                }
                assert!(call.recv().await.is_none());
            }
            assert!(!harness.handle.abort(None, CancelledError));
            assert!(harness.abort_rx.try_recv().is_err());
        }
    }

    /// A multimodal processing counts as accepted and not pushed while its
    /// media is fetched and processed, as a `/generate` does, so the backlog
    /// the overload guard and `/v1/loads` read includes it; a processing that
    /// ends (here, cancelled mid-fetch) takes its count back.
    #[tokio::test]
    async fn a_multimodal_processing_counts_as_accepted_until_it_ends() {
        let mut harness = Harness::unbounded(8);
        Arc::get_mut(&mut harness.handle.inner)
            .unwrap()
            .metadata
            .media_policy
            .domains = vec!["127.0.0.1".into()];
        harness
            .handle
            .set_pushed_counters(Arc::new(PushedCounters::default()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut request = public_request("p");
        request.input_ids = Some(vec![7; 5]);
        request.mm = Some(Box::new(MmData {
            image_data: vec![MmItem::Source(format!("http://{addr}/blocked.png"))],
            ..Default::default()
        }));
        let mut processing = Box::pin(harness.handle.process_multimodal(request));
        assert!(futures::poll!(processing.as_mut()).is_pending());
        let (media, _) = tokio::time::timeout(Duration::from_secs(5), listener.accept())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(harness.handle.pushed(), (1, 5), "accepted with its ids");
        drop(processing);
        drop(media);
        assert_eq!(harness.handle.pushed(), (0, 0));
        assert!(harness.intake_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn explicit_abort_during_batch_admission_preserves_other_items() {
        let (intake_tx, intake_rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = test_handle(intake_tx, abort_tx, 8);
        let mut batch = Box::pin(handle.generate_batch(
            ["A", "B", "C"].into_iter().map(public_request).collect(),
            ReceivedAs::without_headers(),
        ));
        assert!(futures::poll!(batch.as_mut()).is_pending());
        let first = accept_intake(intake_rx.recv_async().await.unwrap());
        assert_eq!(first.rid.client_facing(), "A");

        // A is accepted; B is blocked on intake; C has not been submitted yet.
        assert!(futures::poll!(batch.as_mut()).is_pending());
        assert!(handle.abort(Some("B"), CancelledError));
        assert!(futures::poll!(batch.as_mut()).is_pending());
        let last = accept_intake(intake_rx.recv_async().await.unwrap());
        assert_eq!(last.rid.client_facing(), "C");
        let mut calls = batch.await.unwrap();
        assert_eq!(
            calls.iter().map(CoreCall::public_id).collect::<Vec<_>>(),
            ["A", "B", "C"]
        );
        assert!(intake_rx.try_recv().is_err());
        assert!(abort_rx.try_recv().is_err(), "A must remain active");

        for request in [first, last] {
            request
                .sink
                .try_send(ResponseItem::Done(ChunkEvent::default()))
                .unwrap();
        }
        for (index, call) in calls.iter_mut().enumerate() {
            let event = call.recv().await;
            if index == 1 {
                assert!(matches!(
                    event,
                    Some(CoreEvent::Failed(CoreError::Cancelled(_)))
                ));
            } else {
                assert!(matches!(event, Some(CoreEvent::Finished(_))));
            }
            assert!(call.recv().await.is_none());
        }
        assert!(!handle.abort(None, CancelledError));
        assert!(abort_rx.try_recv().is_err());
    }

    async fn assert_duplicate_abort_and_reuse(public_id: &str) {
        let harness = Harness::unbounded(8);
        let mut first = harness
            .handle
            .generate(public_request(public_id), ReceivedAs::without_headers())
            .await
            .unwrap();
        let mut second = harness
            .handle
            .generate(public_request(public_id), ReceivedAs::without_headers())
            .await
            .unwrap();
        let old_a = accept_intake(harness.intake_rx.recv().unwrap());
        let old_b = accept_intake(harness.intake_rx.recv().unwrap());
        assert!(harness.handle.abort(Some(public_id), CancelledError));
        assert!(!harness.handle.abort(Some(public_id), CancelledError));
        // Backend cancellation does not depend on polling either response.
        let aborted: std::collections::HashSet<_> = (0..2)
            .map(|_| harness.abort_rx.try_recv().unwrap().rid().clone())
            .collect();
        assert_eq!(aborted, [old_a.rid, old_b.rid].into_iter().collect());

        let new = harness
            .handle
            .generate(public_request(public_id), ReceivedAs::without_headers())
            .await
            .unwrap();
        let new_request = accept_intake(harness.intake_rx.recv().unwrap());
        for call in [&mut first, &mut second] {
            assert!(matches!(
                call.recv().await,
                Some(CoreEvent::Failed(CoreError::Cancelled(_)))
            ));
            assert!(call.recv().await.is_none());
        }
        drop((first, second));
        assert!(harness.abort_rx.try_recv().is_err());
        assert!(harness.handle.abort(Some(public_id), CancelledError));
        assert_eq!(harness.abort_rx.try_recv().unwrap().rid(), &new_request.rid);
        drop(new);
        assert!(harness.abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn explicit_abort_cancels_duplicates_but_not_later_id_reuse() {
        assert_duplicate_abort_and_reuse("same").await;
    }

    #[tokio::test]
    async fn long_public_id_abort_cancels_duplicates_but_not_later_reuse() {
        assert_duplicate_abort_and_reuse(&"x".repeat(200)).await;
    }

    #[tokio::test]
    async fn explicit_abort_before_admission_prevents_intake_acceptance() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(public_request("queued"), ReceivedAs::without_headers())
            .await
            .unwrap();
        assert!(harness.handle.abort(Some("queued"), CancelledError));
        let TmEvent::Intake { admission, .. } = harness.intake_rx.recv().unwrap() else {
            panic!("expected intake");
        };
        assert!(!admission.try_accept());
        assert!(matches!(
            call.recv().await,
            Some(CoreEvent::Failed(CoreError::Cancelled(_)))
        ));
        drop(call);
        assert!(harness.abort_rx.try_recv().is_err());
    }

    /// A submission blocked on admission wakes on an explicit abort without
    /// starting the request: the gRPC ending fails it, the `/abort_request`
    /// ending returns a call that finishes on the abort.
    #[tokio::test]
    async fn explicit_abort_wakes_a_submission_blocked_on_admission() {
        for ending in [CancelledError, AbortFinishReason] {
            let (intake_tx, intake_rx) = flume::bounded(0);
            let (abort_tx, abort_rx) = flume::unbounded();
            let handle = test_handle(intake_tx, abort_tx, 8);
            let mut submit =
                Box::pin(handle.generate(public_request("blocked"), ReceivedAs::without_headers()));
            assert!(futures::poll!(submit.as_mut()).is_pending());
            assert!(handle.abort(Some("blocked"), ending));
            match (ending, submit.await) {
                (CancelledError, Err(CoreError::Cancelled(_))) => {}
                (AbortFinishReason, Ok(mut call)) => {
                    let Some(CoreEvent::Finished(output)) = call.recv().await else {
                        panic!("the call finishes on the abort");
                    };
                    let reason = output.finish_reason.unwrap();
                    assert_eq!(reason.kind_name(), Some("abort"));
                    assert_eq!(reason.abort_status(), None, "a plain abort");
                    assert!(call.recv().await.is_none());
                }
                (ending, result) => panic!("{ending:?}: unexpected {:?}", result.err()),
            }
            if let Ok(TmEvent::Intake { admission, .. }) = intake_rx.try_recv() {
                assert!(!admission.try_accept());
            }
            assert!(abort_rx.try_recv().is_err());
        }
    }

    /// An explicit cancellation is published before its backend abort, which
    /// lets Intake tear down the response sink. A call that then finds its
    /// sink closed ends on the cancellation, not as a truncated response.
    /// The abort lane here is a rendezvous, so the abort is held handing over
    /// its backend abort while the sink is dropped.
    #[tokio::test]
    async fn explicit_abort_ends_the_call_before_its_sink_closes() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::bounded(0);
        let handle = test_handle(intake_tx, abort_tx, 8);
        let mut call = handle
            .generate(public_request("raced"), ReceivedAs::without_headers())
            .await
            .unwrap();
        let TmEvent::Intake { request, admission } = intake_rx.recv().unwrap() else {
            panic!("expected intake");
        };
        assert!(admission.try_accept());
        let aborter = {
            let handle = handle.clone();
            std::thread::spawn(move || handle.abort(Some("raced"), CancelledError))
        };
        while admission.is_accepted() {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        drop(request);
        assert!(matches!(
            call.recv().await,
            Some(CoreEvent::Failed(CoreError::Cancelled(message))) if message == "client disconnected"
        ));
        assert!(
            matches!(abort_rx.recv().unwrap(), AbortSource::Guard(rid) if rid.client_facing() == "raced")
        );
        assert!(aborter.join().unwrap());
    }

    /// A claimed hold's request is submitted under the held internal rid, so
    /// an abort that detached the held entry before the request was admitted
    /// still names the submitted request once it notifies. A request under
    /// another public ID keeps a cancellation the hold already saw.
    #[tokio::test]
    async fn a_claimed_hold_keeps_the_rid_a_detached_abort_names() {
        for ending in [AbortFinishReason, CancelledError] {
            let harness = Harness::unbounded(8);
            let pending = harness.handle.hold_generation("held");
            let detached = harness.handle.inner.generations.detach(Some("held"));
            let mut request = public_request("held");
            let pending = pending.claim(&mut request);
            let handle = harness.handle.clone();
            let call = tokio::spawn(async move {
                handle
                    .generate_pending(request, ReceivedAs::without_headers(), pending)
                    .await
            });
            let submitted = accept_intake(harness.intake_rx.recv_async().await.unwrap());
            assert!(Generations::notify(
                detached,
                false,
                ending,
                &harness.handle.inner.abort_tx
            ));
            let aborted = harness
                .abort_rx
                .try_recv()
                .expect("the abort reaches the runtime");
            assert_eq!(aborted.rid(), &submitted.rid, "{ending:?}");
            call.abort();
        }

        let harness = Harness::unbounded(8);
        let pending = harness.handle.hold_generation("held");
        assert!(harness.handle.abort(Some("held"), AbortFinishReason));
        let mut request = public_request("other");
        let pending = pending.claim(&mut request);
        assert_eq!(request.rid.client_facing(), "other");
        let mut call = harness
            .handle
            .generate_pending(request, ReceivedAs::without_headers(), pending)
            .await
            .unwrap();
        assert!(harness.intake_rx.try_recv().is_err());
        assert!(matches!(call.recv().await, Some(CoreEvent::Finished(_))));
    }

    /// A request still fetching its media when the drain begins holds the
    /// drain open, and is admitted once its media arrive.
    #[tokio::test]
    async fn drain_waits_for_a_request_in_media_prefetch() {
        use crate::message::types::TokenIds;
        use crate::multi_modality::worker::MmProcessor;

        struct SlowFetch {
            started: std::sync::Mutex<std::sync::mpsc::Sender<()>>,
            release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
        }

        impl MmProcessor for SlowFetch {
            fn process(
                &self,
                _input_ids: TokenIds,
                _mm: MmData,
            ) -> Result<crate::multi_modality::worker::MmProcessOutput, MediaError> {
                unreachable!("never encoded here")
            }

            fn fetch_media(
                &self,
                _source: &str,
                _modality: crate::multi_modality::encoded::MmModality,
                _budget: &crate::MediaByteBudget,
            ) -> Result<Option<Bytes>, MediaError> {
                self.started.lock().unwrap().send(()).unwrap();
                self.release.lock().unwrap().recv().unwrap();
                Ok(Some(Bytes::from_static(b"media")))
            }
        }

        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let harness = Harness::unbounded(8);
        assert!(harness.handle.set_mm_processor(Arc::new(SlowFetch {
            started: std::sync::Mutex::new(started_tx),
            release: std::sync::Mutex::new(release_rx),
        })));
        let request = GenerateRequest {
            rid: "fetching".into(),
            input_ids: Some(vec![1]),
            mm: Some(Box::new(MmData {
                image_data: vec![MmItem::Source("custom://slow".into())],
                ..Default::default()
            })),
            ..Default::default()
        };
        let handle = harness.handle.clone();
        let call = tokio::spawn(async move {
            handle
                .generate(request, ReceivedAs::without_headers())
                .await
        });
        tokio::task::spawn_blocking(move || started_rx.recv().unwrap())
            .await
            .unwrap();

        harness.handle.begin_drain(false);
        let ended =
            || tokio::time::timeout(Duration::from_millis(100), harness.handle.drain_ended());
        assert!(
            ended().await.is_err(),
            "the drain ignored a request in prefetch"
        );
        release_tx.send(()).unwrap();
        let call = call
            .await
            .unwrap()
            .expect("admitted after its media arrived");
        let _admitted = accept_intake(harness.intake_rx.recv_async().await.unwrap());
        assert!(ended().await.is_err());
        drop(call);
        assert_eq!(ended().await.ok(), Some(DrainEnd::Drained));
    }

    /// A request held before `/generate` ([`CoreHandle::hold_generation`])
    /// holds the drain open from the hold, through its claim, until its call
    /// ends; a hold dropped unclaimed (a client gone during the layer's work)
    /// releases it.
    #[tokio::test]
    async fn drain_waits_for_a_held_request() {
        let harness = Harness::unbounded(8);
        let held = harness.handle.hold_generation("held");
        let dropped = harness.handle.hold_generation("dropped");
        harness.handle.begin_drain(false);
        let ended =
            || tokio::time::timeout(Duration::from_millis(100), harness.handle.drain_ended());
        drop(dropped);
        assert!(ended().await.is_err(), "the drain ignored a held request");
        let mut request = public_request("held");
        let held = held.claim(&mut request);
        let handle = harness.handle.clone();
        let call = tokio::spawn(async move {
            handle
                .generate_pending(request, ReceivedAs::without_headers(), held)
                .await
        });
        let _admitted = accept_intake(harness.intake_rx.recv_async().await.unwrap());
        let call = call.await.unwrap().expect("the held request is admitted");
        assert!(ended().await.is_err());
        drop(call);
        assert_eq!(ended().await.ok(), Some(DrainEnd::Drained));
    }

    /// An `/abort_request` that ends a call before Intake claims it records
    /// no finished request: the request never ran, as for an abort the
    /// scheduler answers from its queue.
    #[tokio::test]
    async fn unstarted_abort_request_records_no_finished_request() {
        let dir = std::env::temp_dir().join(format!("core-unstarted-abort-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = crate::message::config::MetricsConfig::for_dir(&dir);
        let metrics = Arc::new(FrontendMetrics::new(&config, DisaggregationMode::Null).unwrap());
        let (intake_tx, _intake_rx) = flume::bounded(0);
        let handle = CoreHandle::new(
            intake_tx,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Vec::new(),
                multimodal: false,
                peer_endpoints: Vec::new(),
                metadata: CoreMetadata::default(),
                metrics: Some(metrics.clone()),
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let mut submit =
            Box::pin(handle.generate(public_request("blocked"), ReceivedAs::without_headers()));
        assert!(futures::poll!(submit.as_mut()).is_pending());
        assert!(handle.abort(Some("blocked"), AbortFinishReason));
        let mut call = submit.await.unwrap();
        assert!(matches!(call.recv().await, Some(CoreEvent::Finished(_))));
        drop(call);

        metrics.flush().unwrap();
        let files = crate::utils::prometheus::read_dir_files(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let text = crate::utils::prometheus::render(&crate::utils::prometheus::merge(
            files
                .iter()
                .map(|(name, data)| (name.as_str(), data.as_slice())),
        ));
        assert!(
            text.contains(r#"sglang:num_requests_total{is_streaming="false"} 0.0"#),
            "{text}"
        );
    }

    /// A call handed to the scheduler by `/abort_request` ends on a frontend
    /// abort output when the scheduler's answer cannot come: its sink closed
    /// (Intake fell back to dropping it), or the deadline passed, which also
    /// stops the scheduler as a dropped call does. The output repeats what the
    /// request last reported, its cache split included.
    #[tokio::test(start_paused = true)]
    async fn scheduler_abort_without_an_answer_ends_on_a_frontend_abort_output() {
        for sink_closes in [true, false] {
            let harness = Harness::unbounded(8);
            let mut call = harness
                .handle
                .generate(public_request("held"), ReceivedAs::without_headers())
                .await
                .unwrap();
            let request = accept_intake(harness.intake_rx.recv().unwrap());
            let details = CachedTokensDetails {
                device: 1,
                host: 2,
                storage: None,
                storage_backend: None,
            };
            request
                .sink
                .try_send(ResponseItem::Frame(ChunkEvent {
                    rid: request.rid.clone(),
                    token_ids: vec![7],
                    prompt_tokens: 5,
                    cached_tokens: 3,
                    completion_tokens: 1,
                    extras: Some(Box::new(ChunkExtras {
                        cached_tokens_details: Some(details.clone()),
                        ..Default::default()
                    })),
                    ..Default::default()
                }))
                .unwrap();
            assert!(matches!(call.recv().await, Some(CoreEvent::Delta(_))));
            assert!(harness.handle.abort(Some("held"), AbortFinishReason));
            assert!(matches!(
                harness.abort_rx.try_recv(),
                Ok(AbortSource::Request(rid)) if rid == request.rid
            ));
            let rid = request.rid.clone();
            if sink_closes {
                drop(request);
            }

            let Some(CoreEvent::Finished(output)) = call.recv().await else {
                panic!("sink_closes={sink_closes}: the call finishes on an abort output");
            };
            assert_eq!(output.finish_reason.unwrap().kind_name(), Some("abort"));
            assert_eq!((output.prompt_tokens, output.cached_tokens), (5, 3));
            let extras = output.extras.unwrap();
            assert!(extras.abort_output);
            assert_eq!(extras.cached_tokens_details, Some(details));
            if sink_closes {
                assert!(harness.abort_rx.try_recv().is_err());
            } else {
                assert!(matches!(
                    harness.abort_rx.try_recv(),
                    Ok(AbortSource::Guard(aborted)) if aborted == rid
                ));
            }
        }
    }

    #[tokio::test]
    async fn completed_and_dropped_calls_are_removed_from_abort_lookup() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(public_request("done"), ReceivedAs::without_headers())
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent::default()))
            .unwrap();
        assert!(matches!(call.recv().await, Some(CoreEvent::Finished(_))));
        assert!(!harness.handle.abort(Some("done"), CancelledError));
        drop(call);
        assert!(harness.abort_rx.try_recv().is_err());

        let call = harness
            .handle
            .generate(public_request("dropped"), ReceivedAs::without_headers())
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        drop(call);
        assert_eq!(harness.abort_rx.try_recv().unwrap().rid(), &request.rid);
        assert!(!harness.handle.abort(Some("dropped"), CancelledError));
        assert!(!harness.handle.abort(None, CancelledError));
    }

    #[tokio::test]
    async fn abort_all_excludes_detokenization_and_preserves_future_requests() {
        let harness = Harness::unbounded(8);
        let mut decode = Box::pin(harness.handle.detokenize(vec![1], true));
        assert!(futures::poll!(decode.as_mut()).is_pending());
        let decoder = accept_intake(harness.intake_rx.recv().unwrap());
        let a = harness
            .handle
            .generate(public_request("a"), ReceivedAs::without_headers())
            .await
            .unwrap();
        let b = harness
            .handle
            .generate(public_request("b"), ReceivedAs::without_headers())
            .await
            .unwrap();
        let req_a = accept_intake(harness.intake_rx.recv().unwrap());
        let req_b = accept_intake(harness.intake_rx.recv().unwrap());
        assert!(harness.handle.abort(None, CancelledError));
        let aborted: std::collections::HashSet<_> = (0..2)
            .map(|_| harness.abort_rx.try_recv().unwrap().rid().clone())
            .collect();
        assert_eq!(aborted, [req_a.rid, req_b.rid].into_iter().collect());
        decoder
            .sink
            .try_send(ResponseItem::Data(Bytes::from_static(b"text")))
            .unwrap();
        assert_eq!(decode.await.unwrap(), "text");
        drop((a, b));
        assert!(harness.abort_rx.try_recv().is_err());
        assert!(!harness.handle.abort(None, CancelledError));
        let future = harness
            .handle
            .generate(public_request("future"), ReceivedAs::without_headers())
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        drop(future);
        assert_eq!(harness.abort_rx.try_recv().unwrap().rid(), &request.rid);
    }

    #[tokio::test]
    async fn abort_is_observed_when_draining_buffered_frames() {
        let harness = Harness::unbounded(8);
        let mut call = harness
            .handle
            .generate(public_request("buffered"), ReceivedAs::without_headers())
            .await
            .unwrap();
        let request = accept_intake(harness.intake_rx.recv().unwrap());
        request
            .sink
            .try_send(ResponseItem::Frame(ChunkEvent::default()))
            .unwrap();
        assert!(harness.handle.abort(Some("buffered"), CancelledError));
        let mut events = Vec::new();
        call.drain_ready(&mut events);
        assert!(matches!(
            events.as_slice(),
            [CoreEvent::Failed(CoreError::Cancelled(_))]
        ));
        assert!(call.recv().await.is_none());
    }

    /// A processor's media failures reach adapters as Python's loader classes:
    /// a client fault is a 400, logged with its reason, a server fault a 500.
    /// Neither is admitted.
    #[tokio::test]
    async fn processor_media_failures_keep_their_status_class() {
        use crate::message::types::TokenIds;
        use crate::multi_modality::worker::MmProcessor;

        struct FailingFetch;

        impl MmProcessor for FailingFetch {
            fn process(
                &self,
                _input_ids: TokenIds,
                _mm: MmData,
            ) -> Result<crate::multi_modality::worker::MmProcessOutput, MediaError> {
                unreachable!("rejected during admission")
            }

            fn fetch_media(
                &self,
                source: &str,
                _modality: crate::multi_modality::encoded::MmModality,
                _budget: &crate::MediaByteBudget,
            ) -> Result<Option<Bytes>, MediaError> {
                Err(match source {
                    "custom://client" => MediaError::Client("bad media".into()),
                    _ => MediaError::Server("backend down".into()),
                })
            }
        }

        let harness = Harness::unbounded(8);
        assert!(harness.handle.set_mm_processor(Arc::new(FailingFetch)));
        assert!(!harness.handle.set_mm_processor(Arc::new(FailingFetch)));
        let logs = crate::utils::logging::capture_logs();
        for (source, status, message) in [
            ("custom://client", 400, "bad media"),
            ("custom://server", 500, "backend down"),
        ] {
            let request = GenerateRequest {
                mm: Some(Box::new(MmData {
                    image_data: vec![MmItem::Source(source.into())],
                    ..Default::default()
                })),
                ..Default::default()
            };
            let error = harness
                .handle
                .generate(request, ReceivedAs::without_headers())
                .await
                .err()
                .unwrap();
            assert_eq!(error.http_status().as_u16(), status, "{source}");
            assert_eq!(error.to_string(), message);
        }
        let rejections = logs.rejections();
        assert!(
            matches!(rejections.as_slice(), [line] if line.contains("WARN") && line.contains("bad media")),
            "{rejections:?}"
        );
        assert!(harness.intake_rx.try_recv().is_err());
        assert!(harness.abort_rx.try_recv().is_err());
    }

    /// A batch with one item above the server's hidden-states mode submits
    /// nothing, as Python refuses the whole request; so does a single request.
    #[tokio::test]
    async fn hidden_states_above_the_server_mode_refuse_the_whole_batch() {
        use crate::message::config::HiddenStatesMode::{Full, Last, Null};
        let handle = |server| {
            let (intake_tx, intake_rx) = flume::unbounded();
            let handle = CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Vec::new(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: CoreMetadata {
                        return_hidden_states_mode: server,
                        ..Default::default()
                    },
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            );
            (handle, intake_rx)
        };
        let request = |mode| GenerateRequest {
            return_hidden_states: mode,
            ..Default::default()
        };
        for (server, batch, message) in [
            (Last, vec![Full, Last], "exceeds the server maximum `last`"),
            (Last, vec![Null, Full], "exceeds the server maximum `last`"),
            (Null, vec![Null, Last], "not configured"),
        ] {
            let (handle, intake_rx) = handle(server);
            let error = handle
                .generate_batch(
                    batch.iter().copied().map(request).collect(),
                    ReceivedAs::without_headers(),
                )
                .await
                .err()
                .expect("refused");
            assert_eq!(error.kind(), CoreErrorKind::InvalidArgument);
            assert!(error.to_string().contains(message), "{server:?} {batch:?}");
            let above = batch.iter().copied().max().unwrap();
            let single = handle
                .generate(request(above), ReceivedAs::without_headers())
                .await
                .err()
                .expect("refused");
            assert_eq!(single.kind(), CoreErrorKind::InvalidArgument);
            assert!(single.to_string().contains(message), "{server:?} {above:?}");
            assert!(
                intake_rx.try_recv().is_err(),
                "nothing refused was submitted"
            );
        }
        // At or below the server's mode, every item is submitted.
        let (handle, intake_rx) = handle(Full);
        let calls = handle
            .generate_batch(
                vec![request(Full), request(Last)],
                ReceivedAs::without_headers(),
            )
            .await;
        assert!(calls.is_ok());
        accept_intake(intake_rx.recv_async().await.unwrap());
        accept_intake(intake_rx.recv_async().await.unwrap());
    }

    /// On a prefill server, `"last"` without a bootstrap host is refused before submission;
    /// with a bootstrap host, or for `true`, the request is submitted.
    #[tokio::test]
    async fn prefill_server_refuses_last_without_a_bootstrap_host() {
        use crate::message::config::HiddenStatesMode::{Full, Last};
        let (intake_tx, intake_rx) = flume::unbounded();
        let handle = CoreHandle::new(
            intake_tx,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: true,
                mm_limits: Vec::new(),
                multimodal: false,
                peer_endpoints: Vec::new(),
                metadata: CoreMetadata {
                    return_hidden_states_mode: Full,
                    disaggregation_mode: DisaggregationMode::Prefill,
                    ..Default::default()
                },
                metrics: None,
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let request = |mode, bootstrap_host: Option<&str>| GenerateRequest {
            return_hidden_states: mode,
            bootstrap_host: bootstrap_host.map(str::to_owned),
            ..Default::default()
        };
        let error = handle
            .generate(request(Last, None), ReceivedAs::without_headers())
            .await
            .err()
            .expect("refused");
        assert_eq!(error.kind(), CoreErrorKind::InvalidArgument);
        assert!(
            error.to_string().contains("needs a bootstrap host"),
            "{error}"
        );
        assert!(
            intake_rx.try_recv().is_err(),
            "nothing refused was submitted"
        );
        for (mode, host) in [(Last, Some("10.0.0.1")), (Full, None)] {
            let call = handle
                .generate(request(mode, host), ReceivedAs::without_headers())
                .await;
            assert!(call.is_ok(), "{mode:?} {host:?}");
            accept_intake(intake_rx.recv_async().await.unwrap());
        }
    }

    /// Python's `routed_dp_rank` check, then the listener's own: under DP a
    /// listener admits its own rank and refuses the others, single requests
    /// and batches alike; without DP rank 0 is ignored and the rest refused.
    #[tokio::test]
    async fn routed_dp_rank_admits_only_the_listener_rank() {
        let handle = |dp_size, dp_rank| {
            let (intake_tx, intake_rx) = flume::unbounded();
            let handle = CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Vec::new(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: CoreMetadata {
                        deployment_info: crate::message::config::DeploymentInfo {
                            dp_size,
                            dp_rank,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            );
            (handle, intake_rx)
        };
        let request = |rank: Option<i64>| GenerateRequest {
            routed_dp_rank: rank,
            ..Default::default()
        };
        fn refusal<T>(result: Result<T, CoreError>) -> String {
            let error = result.err().expect("refused");
            assert_eq!(error.kind(), CoreErrorKind::InvalidArgument);
            error.to_string()
        }
        for (dp_size, dp_rank, admitted, refused) in [
            // No DP: Python ignores rank 0.
            (
                0,
                None,
                vec![None, Some(0)],
                vec![(1, "out of range [0, 1)")],
            ),
            (1, Some(0), vec![Some(0)], vec![(-1, "out of range [0, 1)")]),
            (
                2,
                Some(1),
                vec![None, Some(1)],
                vec![
                    (2, "routed_dp_rank=2 out of range [0, 2)"),
                    (-1, "out of range [0, 2)"),
                    (
                        0,
                        "names DP rank 0, which this listener (DP rank 1) does not serve",
                    ),
                ],
            ),
        ] {
            let (handle, intake_rx) = handle(dp_size, dp_rank);
            for rank in admitted {
                let call = handle
                    .generate(request(rank), ReceivedAs::without_headers())
                    .await;
                assert!(call.is_ok(), "dp_size {dp_size}: {rank:?} admitted");
                accept_intake(intake_rx.recv_async().await.unwrap());
            }
            for (rank, message) in refused {
                let single = handle
                    .generate(request(Some(rank)), ReceivedAs::without_headers())
                    .await;
                assert!(
                    refusal(single).contains(message),
                    "dp_size {dp_size}: {rank}"
                );
                let batch = handle
                    .generate_batch(
                        vec![request(Some(rank)), request(Some(rank))],
                        ReceivedAs::without_headers(),
                    )
                    .await;
                assert!(
                    refusal(batch).contains(message),
                    "dp_size {dp_size}: {rank}"
                );
            }
            assert!(
                intake_rx.try_recv().is_err(),
                "nothing refused was submitted"
            );
        }
    }
}
