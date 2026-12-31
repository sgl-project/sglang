//! The shared handle: its construction, submission with admission and
//! cancellation ownership, and the runtime-call guard behind every operation.

use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use tokio::sync::{SetOnce, mpsc, watch};

use crate::message::config::{DisaggregationMode, ServerArgs};
use crate::message::finish_reason::{AbortReason, FinishKind};
use crate::message::ids::Rid;
use crate::message::request::{GenerateRequest, Request, RequestEndToken, RequestKind};
use crate::message::response::{
    CachedTokensDetails, ChunkEvent, ChunkExtras, ResponseItem, ResponseSink,
};
use crate::multi_modality::worker::MmProcessor;
use crate::tokenizer_manager::channel::PushedCounters;
use crate::tokenizer_manager::from_scheduler::ActivityCounter;
use crate::tokenizer_manager::wiring::{AbortSource, RequestAdmission, TmEvent};
use crate::utils::error::Error;
use crate::utils::fsm::RequestState;
use crate::utils::threads::ThreadPanics;

use super::control::PEER_ABORT_MAX_IN_FLIGHT;
use super::frontend_state::FrontendState;
use super::generate::{Cancellation, Generation, Generations};
use super::ownership::OwnershipFence;
use super::shutdown::ShutdownOwner;
use crate::api_server::core::fanout::{ControlTarget, RankId};
use crate::api_server::core::{
    AbortHook, CoreError, DrainEnd, DrainState, FrontendMetrics, GenerateValidator,
    RequestLogControl,
};

/// How long the listeners keep open connections after a drain's requests
/// finished: enough to flush the last responses and close idle connections.
pub(crate) const GRACEFUL_CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) struct CoreConfig {
    pub(crate) response_capacity: usize,
    pub(crate) response_activity: ActivityCounter,
    /// The runtime's thread panics, which fail health.
    pub(crate) thread_panics: Arc<ThreadPanics>,
    pub(crate) startup_ready: bool,
    pub(crate) is_disaggregation: bool,
    pub(crate) mm_limits: Vec<(String, usize)>,
    /// A multimodal model admits no generation until its MM pool's processor
    /// is installed ([`CoreHandle::set_mm_processor`]).
    pub(crate) multimodal: bool,
    pub(crate) metadata: CoreMetadata,
    /// Request metrics, when `--enable-metrics` is on.
    pub(crate) metrics: Option<Arc<FrontendMetrics>>,
    /// Request logging, crash-dump recording and request dumps.
    pub(crate) request_log: Option<Arc<RequestLogControl>>,
    /// The targets answering for the DP ranks this process does not host,
    /// which every multi-rank control operation fans out to alongside the
    /// local scheduler (see [`fanout`]). Empty means this process answers
    /// for its own rank only.
    pub(crate) peer_endpoints: Vec<Arc<dyn ControlTarget>>,
    /// A model package's admission check, run on every client generation
    /// before media prefetch.
    pub(crate) generate_validator: Option<Arc<dyn GenerateValidator>>,
    /// A model package's hook, told of every abort that names live requests
    /// ([`CoreHandle::abort`]).
    pub(crate) abort_hook: Option<Arc<dyn AbortHook>>,
}

/// Immutable, transport-independent metadata retained by the core.
/// Keeping this snapshot narrow avoids making adapters or the shared handle
/// depend on the full launch-configuration object.
#[derive(Clone, Debug, Default)]
pub(crate) struct CoreMetadata {
    pub(super) mm_queue_full_shed: bool,
    pub(super) media_policy: sglang_mm::common::fetch::MediaPolicy,
    pub(super) model_path: String,
    pub(super) served_model_name: String,
    pub(super) tokenizer_path: String,
    pub(super) preferred_sampling_params: Option<crate::message::config::PreferredSamplingParams>,
    pub(super) weight_version: Option<Arc<str>>,
    pub(super) load_format: Option<String>,
    pub(super) reasoning_parser: Option<String>,
    pub(super) tool_call_parser: Option<String>,
    pub(super) disaggregation_mode: DisaggregationMode,
    pub(super) model_type: Option<String>,
    pub(super) architectures: Option<Vec<String>>,
    pub(super) max_context_length: u64,
    pub(super) max_total_num_tokens: u64,
    pub(super) num_reserved_tokens: u64,
    pub(super) version: String,
    pub(super) host: String,
    pub(super) port: u16,
    pub(super) incremental_streaming_output: bool,
    pub(super) allow_auto_truncate: bool,
    pub(super) skip_tokenizer_init: bool,
    pub(super) external_encoder_handoff: bool,
    pub(super) deployment_info: crate::message::config::DeploymentInfo,
    pub(super) launch_server_info: Arc<serde_json::Map<String, serde_json::Value>>,
    pub(super) launch_model_info: Arc<serde_json::Map<String, serde_json::Value>>,
    /// Priority for a generation that sets none (see
    /// `ServerArgs::default_priority_value`).
    pub(super) default_priority: Option<i64>,
    /// The scheduler `internal_state` fields `/server_info` reports beyond its
    /// typed ones, which an embedding package registers (see
    /// `RuntimeConfig::server_info_state_keys`).
    pub(super) server_info_state_keys: Vec<String>,
    /// `ServerArgs::ownership_fencing`.
    pub(super) ownership_fencing: bool,
}

impl CoreMetadata {
    /// This metadata, with `/server_info` reporting `keys` beyond its typed
    /// scheduler fields.
    pub(crate) fn with_server_info_state_keys(self, keys: Vec<String>) -> Self {
        Self {
            server_info_state_keys: keys,
            ..self
        }
    }
}

impl From<&ServerArgs> for CoreMetadata {
    fn from(args: &ServerArgs) -> Self {
        Self {
            mm_queue_full_shed: args.mm_queue_full_shed,
            media_policy: args.media_policy.clone(),
            model_path: args.model_path.clone(),
            served_model_name: args.served_model_name.clone(),
            tokenizer_path: args.public_tokenizer_path.clone(),
            preferred_sampling_params: args.preferred_sampling_params.clone(),
            weight_version: args.weight_version.as_deref().map(Arc::from),
            load_format: args.load_format.clone(),
            reasoning_parser: args.reasoning_parser.clone(),
            tool_call_parser: args.tool_call_parser.clone(),
            disaggregation_mode: args.disaggregation_mode,
            model_type: args.model_config.model_type.clone(),
            architectures: args.model_config.architectures.clone(),
            max_context_length: args.model_config.context_len,
            max_total_num_tokens: args.max_total_num_tokens,
            num_reserved_tokens: args.num_reserved_tokens,
            version: args.version.clone(),
            host: args.host.clone(),
            port: args.port,
            incremental_streaming_output: args.incremental_streaming_output,
            allow_auto_truncate: args.allow_auto_truncate,
            skip_tokenizer_init: args.skip_tokenizer_init,
            external_encoder_handoff: args.external_encoder_handoff,
            deployment_info: args.deployment_info.clone(),
            launch_server_info: args.launch_server_info.0.clone(),
            launch_model_info: args.launch_model_info.0.clone(),
            default_priority: args.default_priority_value,
            server_info_state_keys: Vec::new(),
            ownership_fencing: args.ownership_fencing,
        }
    }
}

/// The MM pool's processor, with its [`MmProcessor::offload_limit`] read
/// once, as admission and the pool both use it.
pub(super) struct InstalledProcessor {
    processor: Arc<dyn MmProcessor>,
    offload_limit: Option<usize>,
}

/// Cloneable capability for submitting work to the runtime pipeline.
///
/// Only the runtime constructs this handle. Protocol adapters receive clones;
/// they cannot reach the raw stage wiring directly.
#[derive(Clone)]
pub(crate) struct CoreHandle {
    pub(super) inner: Arc<CoreInner>,
    /// The ownership grant this handle presents on a fenced listener
    /// ([`Self::with_owner_grant`]).
    pub(super) owner_grant: Option<Arc<str>>,
}

pub(super) struct CoreInner {
    pub(super) intake_tx: flume::Sender<TmEvent>,
    pub(super) abort_tx: flume::Sender<AbortSource>,
    pub(super) response_capacity: usize,
    pub(super) response_activity: ActivityCounter,
    pub(super) thread_panics: Arc<ThreadPanics>,
    pub(super) startup_ready: AtomicBool,
    /// `true` while Python runs its `--warmups` through this listener.
    pub(super) custom_warmups_pending: watch::Sender<bool>,
    pub(super) is_disaggregation: bool,
    pub(super) mm_limits: Vec<(String, usize)>,
    pub(super) multimodal: bool,
    /// The MM pool's processor, whose media hooks admission runs; set once
    /// when the pool starts (after the listeners are up), and awaited by a
    /// multimodal model's admission.
    pub(super) mm_processor: SetOnce<InstalledProcessor>,
    pub(super) metadata: CoreMetadata,
    /// Opaque owning-runtime boot identity for api.v1 `/server_info`. Minted
    /// once here; shared by every `CoreHandle` clone and protocol adapter.
    pub(super) instance_id: String,
    /// Present when ownership fencing is on (see `ownership`).
    pub(super) ownership: Option<OwnershipFence>,
    /// Configured SIGTERM policy, installed only by a launcher with a parent
    /// drain-notification channel. Absence means remote shutdown has no owner.
    pub(super) shutdown_owner: OnceLock<ShutdownOwner>,
    /// Serialize the first RPC or signal drain, including owner notification.
    pub(super) rpc_shutdown_accepted: Mutex<bool>,
    pub(super) generations: Generations,
    pub(super) metrics: Option<Arc<FrontendMetrics>>,
    pub(super) request_log: Option<Arc<RequestLogControl>>,
    /// The DP rank the local scheduler answers for, and the targets for the rest.
    pub(super) dp_rank: RankId,
    pub(super) peer_endpoints: Vec<Arc<dyn ControlTarget>>,
    pub(super) generate_validator: Option<Arc<dyn GenerateValidator>>,
    pub(super) abort_hook: Option<Arc<dyn AbortHook>>,
    /// Shared by every transport (see [`CoreHandle::begin_drain`]).
    pub(super) drain: Arc<DrainState>,
    /// Overrides [`GRACEFUL_CLOSE_TIMEOUT`] (see
    /// [`CoreHandle::set_graceful_close_timeout`]).
    pub(super) graceful_close_timeout: OnceLock<Duration>,
    /// Relayed aborts in flight at once, across every abort (see
    /// [`CoreHandle::abort_peers`]).
    pub(super) peer_abort_permits: tokio::sync::Semaphore,
    /// The pause flag and the model-facts cache; see `frontend_state`.
    pub(super) frontend: FrontendState,
    /// The generation requests this listener accepted and intake pushed to
    /// the local scheduler (see [`CoreHandle::set_pushed_counters`]).
    pub(super) pushed: OnceLock<Arc<PushedCounters>>,
}

impl CoreHandle {
    pub(crate) fn new(
        intake_tx: flume::Sender<TmEvent>,
        abort_tx: flume::Sender<AbortSource>,
        config: CoreConfig,
    ) -> Self {
        let metadata = config.metadata;
        let dp_rank = metadata.deployment_info.dp_rank.unwrap_or(0);
        let pd_shutdown_supported =
            config.is_disaggregation && metadata.deployment_info.pd_shutdown_supported;
        let ownership = metadata.ownership_fencing.then(OwnershipFence::default);
        Self {
            owner_grant: None,
            inner: Arc::new(CoreInner {
                intake_tx,
                abort_tx,
                response_capacity: config.response_capacity,
                response_activity: config.response_activity,
                thread_panics: config.thread_panics,
                startup_ready: AtomicBool::new(config.startup_ready),
                custom_warmups_pending: watch::Sender::new(false),
                is_disaggregation: config.is_disaggregation,
                mm_limits: config.mm_limits,
                multimodal: config.multimodal,
                mm_processor: SetOnce::new(),
                instance_id: uuid::Uuid::new_v4().to_string(),
                ownership,
                shutdown_owner: OnceLock::new(),
                rpc_shutdown_accepted: Mutex::new(false),
                generations: Generations::default(),
                frontend: FrontendState::new(&metadata, config.metrics.clone()),
                metrics: config.metrics,
                request_log: config.request_log,
                dp_rank,
                peer_endpoints: config.peer_endpoints,
                generate_validator: config.generate_validator,
                abort_hook: config.abort_hook,
                drain: Arc::new(DrainState::new(
                    pd_shutdown_supported,
                    metadata
                        .deployment_info
                        .pd_quiescence_timeout_ms
                        .map(Duration::from_millis)
                        .unwrap_or(crate::api_server::core::DEFAULT_PD_QUIESCENCE_TIMEOUT),
                )),
                graceful_close_timeout: OnceLock::new(),
                peer_abort_permits: tokio::sync::Semaphore::new(PEER_ABORT_MAX_IN_FLIGHT),
                metadata,
                pushed: OnceLock::new(),
            }),
        }
    }

    /// Run `processor`'s media hooks during admission. The first processor
    /// installed wins; `false` if one already was.
    pub(crate) fn set_mm_processor(&self, processor: Arc<dyn MmProcessor>) -> bool {
        let offload_limit = processor.offload_limit();
        self.inner
            .mm_processor
            .set(InstalledProcessor {
                processor,
                offload_limit,
            })
            .is_ok()
    }

    /// The installed processor, once the MM pool started.
    pub(crate) fn mm_processor(&self) -> Option<&Arc<dyn MmProcessor>> {
        self.inner
            .mm_processor
            .get()
            .map(|installed| &installed.processor)
    }

    /// The MM pool's processor, waiting for the pool to start.
    pub(crate) async fn wait_mm_processor(&self) -> &Arc<dyn MmProcessor> {
        &self.inner.mm_processor.wait().await.processor
    }

    /// The installed processor's offload limit, as read when it was installed.
    pub(crate) fn mm_offload_limit(&self) -> Option<usize> {
        self.inner
            .mm_processor
            .get()
            .and_then(|installed| installed.offload_limit)
    }

    /// Whether a multimodal model's generations wait for its MM pool.
    pub(crate) fn is_multimodal(&self) -> bool {
        self.inner.multimodal
    }

    /// Whether the installed processor offloads ([`MmProcessor::offload_limit`]).
    pub(crate) fn uses_async_offload(&self) -> bool {
        self.mm_offload_limit().is_some()
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.inner.startup_ready.load(Ordering::Acquire)
    }

    /// Whether health may answer 200: startup warmup finished (or was
    /// skipped), Python's `--warmups` finished, and, for a multimodal model,
    /// the MM pool's processor is installed, so a generation would be admitted
    /// rather than wait.
    pub(crate) fn is_serving(&self) -> bool {
        self.is_ready()
            && !*self.inner.custom_warmups_pending.borrow()
            && (!self.inner.multimodal || self.inner.mm_processor.get().is_some())
    }

    /// Hold health at 503 until [`CoreHandle::finish_custom_warmups`]; set at
    /// boot, before any listener accepts a connection.
    pub(crate) fn hold_for_custom_warmups(&self) {
        self.inner.custom_warmups_pending.send_replace(true);
    }

    /// Python's `--warmups` finished: health may answer 200 once the rest of
    /// [`CoreHandle::is_serving`] holds.
    pub(crate) fn finish_custom_warmups(&self) {
        self.inner.custom_warmups_pending.send_replace(false);
    }

    /// Wait until Python's `--warmups` finished (at once without them).
    pub(crate) async fn custom_warmups_finished(&self) {
        let mut pending = self.inner.custom_warmups_pending.subscribe();
        // Errs only once the sender is dropped, and `self` holds it.
        let _ = pending.wait_for(|pending| !*pending).await;
    }

    /// Whether a runtime thread died of a panic: health answers 503 for good.
    pub(crate) fn thread_panicked(&self) -> bool {
        self.inner.thread_panics.thread_died()
    }

    #[cfg(test)]
    pub(crate) fn record_thread_death_for_test(&self) {
        self.inner
            .thread_panics
            .record_thread_death("test-pool", &"injected panic");
    }

    /// The request metrics, when enabled.
    pub(crate) fn metrics(&self) -> Option<&Arc<FrontendMetrics>> {
        self.inner.metrics.as_ref()
    }

    /// The DP rank the local scheduler answers for.
    pub(crate) fn dp_rank(&self) -> RankId {
        self.inner.dp_rank
    }

    /// The control peers that answer only for ranks in `ranks`.
    pub(crate) fn peers_among(&self, ranks: &[RankId]) -> Vec<Arc<dyn ControlTarget>> {
        self.inner
            .peer_endpoints
            .iter()
            .filter(|peer| peer.ranks().iter().all(|rank| ranks.contains(rank)))
            .cloned()
            .collect()
    }

    /// Record successful completion of the startup warmup. The state is
    /// shared by every transport.
    pub(crate) fn mark_ready(&self) {
        self.inner.startup_ready.store(true, Ordering::Release);
    }

    /// Begin the graceful drain (idempotent): health answers 503 from now
    /// on, requests are still admitted, and [`CoreHandle::drain_ended`]
    /// resolves once none is left in flight. `force` skips that wait.
    pub(crate) fn begin_drain(&self, force: bool) {
        let _guard = self
            .inner
            .rpc_shutdown_accepted
            .lock()
            .expect("native shutdown lock");
        self.inner.drain.begin(force);
    }

    /// Prefill/Decode quiescence signal from the scheduler (see
    /// [`DrainState::report_scheduler_idle`]). No-op for unified serving.
    pub(crate) fn report_scheduler_idle(&self, idle: bool) {
        self.inner.drain.report_scheduler_idle(idle);
    }

    pub(crate) fn finish_scheduler_poll(
        &self,
        guards: impl Iterator<Item = crate::utils::inflight::InFlight>,
    ) -> Option<bool> {
        self.inner.drain.finish_scheduler_poll(guards)
    }

    /// Report `pushed`, intake's count of the generation requests it pushed
    /// to the local scheduler, in `/v1/loads`, and count there the ones this
    /// listener accepted and has not pushed yet; set once, at boot.
    pub(crate) fn set_pushed_counters(&self, pushed: Arc<PushedCounters>) {
        let _ = self.inner.pushed.set(pushed);
    }

    /// Count `request`, a generation this listener accepted, with the input
    /// ids it carries now, until intake pushes it to the local scheduler or
    /// it is dropped before that (see
    /// [`Unpushed`](crate::tokenizer_manager::channel::Unpushed)); nothing
    /// when no count is wired. A token-in request's ids already hold its
    /// media placeholders; a text request has none until it is tokenized, so
    /// its tokens count from its push.
    pub(super) fn count_unpushed(&self, request: &mut GenerateRequest) {
        let input_tokens = request.input_ids.as_ref().map_or(0, |ids| ids.len() as u64);
        request.unpushed = self
            .inner
            .pushed
            .get()
            .map(|pushed| pushed.accept(input_tokens));
    }

    /// `(requests, input tokens)` intake pushed to the local scheduler so far
    /// plus those accepted and not pushed yet; zeros when no count is wired.
    pub(crate) fn pushed(&self) -> (u64, u64) {
        self.inner
            .pushed
            .get()
            .map_or((0, 0), |pushed| pushed.get())
    }

    /// Set the graceful-close timeout once, at boot; the first value wins.
    pub(crate) fn set_graceful_close_timeout(&self, timeout: Duration) {
        let _ = self.inner.graceful_close_timeout.set(timeout);
    }

    pub(crate) fn is_draining(&self) -> bool {
        self.inner.drain.is_draining()
    }

    /// Whether a Prefill/Decode generation arriving after the drain latched
    /// must be refused. Unified serving keeps admitting on finishing
    /// connections.
    pub(crate) fn rejects_late_pd_generation(&self) -> bool {
        self.inner.is_disaggregation
            && self.inner.metadata.deployment_info.pd_shutdown_supported
            && self.inner.drain.is_latched()
    }

    /// Resolve once a drain has begun (see [`CoreHandle::begin_drain`]).
    pub(crate) async fn drain_began(&self) {
        self.inner.drain.began().await;
    }

    /// Whether the drain was begun forced (see [`DrainState::is_forced`]).
    pub(crate) fn is_drain_forced(&self) -> bool {
        self.inner.drain.is_forced()
    }

    /// Resolve once the drain has ended (see [`DrainState::ended`]); the
    /// listeners then close.
    pub(crate) async fn drain_ended(&self) -> DrainEnd {
        self.inner.drain.ended().await
    }

    /// Resolve once the drain must stop waiting for in-flight requests.
    pub(crate) async fn drain_forced(&self) {
        self.inner.drain.forced().await;
    }

    /// Resolve once the listeners must stop waiting for open connections:
    /// when the drain is forced, or the graceful-close timeout
    /// ([`GRACEFUL_CLOSE_TIMEOUT`] by default) after its requests drained. A
    /// request that raced the close, or a client that never acknowledges the
    /// HTTP/2 shutdown, must not hold the scheduler's shutdown.
    pub(crate) async fn drain_close_deadline(&self) {
        tokio::select! {
            () = self.drain_forced() => {}
            () = async {
                self.drain_ended().await;
                let timeout = self
                    .inner
                    .graceful_close_timeout
                    .get()
                    .copied()
                    .unwrap_or(GRACEFUL_CLOSE_TIMEOUT);
                tokio::time::sleep(timeout).await;
            } => {}
        }
    }

    /// Why the drain skipped its wait, in Python's words; `None` if it did not.
    pub(crate) fn drain_force_reason(&self) -> Option<&'static str> {
        self.inner.drain.force_reason()
    }

    pub(super) fn response_activity(&self) -> u64 {
        self.inner.response_activity.load(Ordering::Relaxed)
    }

    /// Submit one already-parsed in-process request.
    ///
    /// The async send preserves TokenizerManager inbox backpressure. Once the
    /// request is accepted, the returned call owns cancellation until it
    /// observes a terminal response.
    pub(super) async fn submit(&self, kind: RequestKind) -> Result<RuntimeCall, CoreError> {
        self.submit_with_generation(kind, None).await
    }

    pub(super) async fn submit_with_generation(
        &self,
        mut kind: RequestKind,
        generation: Option<Generation>,
    ) -> Result<RuntimeCall, CoreError> {
        let generation_work = matches!(kind, RequestKind::Generate(_));
        // Non-generation requests do not start generation work. Polling must
        // not move the quiescence deadline.
        let pipeline_guard = (generation_work
            && self.inner.is_disaggregation
            && self.inner.metadata.deployment_info.pd_shutdown_supported)
            .then(|| self.inner.drain.track());
        if generation_work && self.rejects_late_pd_generation() {
            return Err(CoreError::Unavailable);
        }
        let rid = request_rid(&kind);
        let request_end = match &mut kind {
            RequestKind::Generate(request) => match request.mm.as_deref_mut() {
                Some(mm) if self.uses_async_offload() => {
                    let request_end = RequestEndToken::default();
                    mm.ingress.request_end = Some(request_end.clone());
                    Some(request_end)
                }
                _ => None,
            },
            _ => None,
        };
        let expected_response = ExpectedResponse::for_request(&kind);
        let (response_tx, response_rx) = mpsc::channel(self.inner.response_capacity);
        let admission = generation
            .as_ref()
            .map(|g| g.admission.clone())
            .unwrap_or_else(RequestAdmission::pending);
        // Arm ownership before awaiting the bounded handoff. If this future is
        // cancelled after the event is queued but before the await observes
        // success, dropping `call` still cancels the request.
        let mut call = RuntimeCall {
            mm_queue_full_shed: self.inner.metadata.mm_queue_full_shed,
            rid: rid.clone(),
            response_rx,
            abort_tx: self.inner.abort_tx.clone(),
            admission: admission.clone(),
            expected_response,
            in_flight: true,
            generation,
            last_output: LastOutput::default(),
            abort_deadline: None,
            request_end,
        };
        let request = Request {
            rid: rid.clone(),
            state: RequestState::Received,
            sink: ResponseSink::Local(response_tx),
            kind,
            // Second drain guard for P/D: stays alive through Intake/Tokenizer/MM
            // and the to-scheduler ring until the scheduler pops this entry.
            pipeline_guard,
        };

        let sent = tokio::select! {
            biased;
            cancellation = async {
                match call.generation.as_mut() {
                    Some(generation) => generation.cancelled().await,
                    None => std::future::pending().await,
                }
            } => match cancellation {
                Cancellation::Error => {
                    return Err(CoreError::Cancelled("request aborted".into()));
                }
                // The request never starts; the call yields its abort output.
                Cancellation::Unstarted => {
                    call.in_flight = false;
                    return Ok(call);
                }
                // Intake took the event before the abort ran: the request is
                // sent, and the call ends on the scheduler's answer.
                Cancellation::Scheduler => Ok(()),
            },
            result = self.inner.intake_tx.send_async(TmEvent::Intake { request, admission }) => result,
        };
        if sent.is_err() {
            // The channel returned the event, so Intake cannot own this request.
            // Disarm before returning the transport-neutral rejection.
            call.in_flight = false;
            tracing::error!(%rid, "tm inbox closed; request rejected");
            return Err(CoreError::Unavailable);
        }

        Ok(call)
    }
}

pub(super) fn translate_runtime_error(error: Error) -> CoreError {
    match error {
        Error::Validation(message) => CoreError::InvalidArgument(message),
        Error::Encode(error) => error.into(),
        Error::QueueFull(_) | Error::MmOffloadFull => CoreError::Overloaded(error.to_string()),
        error @ Error::MmFamilyShed => CoreError::Shed(error.to_string()),
        Error::Disconnected => CoreError::Cancelled("client disconnected".into()),
        error => CoreError::Internal(error.to_string()),
    }
}

/// Runtime-facing request guard kept private behind [`CoreCall`].
///
/// This type is the only owner of the raw response channel and admission/abort
/// capabilities. It is also used directly by typed unary operations such as
/// detokenization and internal-state lookup.
pub(super) struct RuntimeCall {
    pub(super) mm_queue_full_shed: bool,
    pub(super) rid: Rid,
    pub(super) response_rx: mpsc::Receiver<ResponseItem>,
    pub(super) abort_tx: flume::Sender<AbortSource>,
    pub(super) admission: RequestAdmission,
    pub(super) expected_response: ExpectedResponse,
    pub(super) in_flight: bool,
    pub(super) generation: Option<Generation>,
    /// What the request's latest output reported, for a frontend abort output.
    pub(super) last_output: LastOutput,
    /// Set once the scheduler was asked to abort the request: when the call
    /// stops waiting for the scheduler's terminal output.
    pub(super) abort_deadline: Option<tokio::time::Instant>,
    /// Fired when the call is dropped, for a processor that offloads.
    pub(super) request_end: Option<RequestEndToken>,
}

/// How long a call that `/abort_request` handed to the scheduler waits for
/// the scheduler's terminal output. The scheduler answers at its next step;
/// the bound only keeps a lost answer from holding the client forever.
const SCHEDULER_ABORT_DEADLINE: Duration = Duration::from_secs(30);

/// The request-level counts and cache split every scheduler output reports
/// in full, which a frontend abort output repeats.
#[derive(Clone, Default)]
pub(super) struct LastOutput {
    prompt_tokens: u32,
    cached_tokens: u32,
    reasoning_tokens: u64,
    cached_tokens_details: Option<CachedTokensDetails>,
}

/// What woke a call waiting for its next response.
enum Wake {
    Cancelled(Cancellation),
    Item(Option<ResponseItem>),
    AbortDeadline,
}

impl RuntimeCall {
    /// Translate at the response boundary so queue and permit refusals keep
    /// their shared `mm` metric, separate from family admission.
    pub(super) fn translate_error(&self, error: Error) -> CoreError {
        match error {
            Error::QueueFull(crate::utils::error::QueueStage::Mm) if self.mm_queue_full_shed => {
                CoreError::Shed("mm queue full".into())
            }
            Error::MmOffloadFull if self.mm_queue_full_shed => {
                CoreError::Shed("mm offload permits exhausted".into())
            }
            other => translate_runtime_error(other),
        }
    }

    pub(super) async fn recv(&mut self) -> Option<ResponseItem> {
        let mut item = loop {
            let abort_deadline = self.abort_deadline;
            let wake = tokio::select! {
                biased;
                cancellation = async {
                    match self.generation.as_mut() {
                        Some(generation) => generation.cancelled().await,
                        None => std::future::pending().await,
                    }
                }, if abort_deadline.is_none() => Wake::Cancelled(cancellation),
                item = self.response_rx.recv() => Wake::Item(item),
                () = async {
                    match abort_deadline {
                        Some(deadline) => tokio::time::sleep_until(deadline).await,
                        None => std::future::pending().await,
                    }
                } => Wake::AbortDeadline,
            };
            match wake {
                Wake::Cancelled(Cancellation::Scheduler) => {
                    self.abort_deadline =
                        Some(tokio::time::Instant::now() + SCHEDULER_ABORT_DEADLINE);
                }
                Wake::Cancelled(cancellation) => break Some(self.cancelled_item(cancellation)),
                Wake::Item(Some(item)) => break Some(item),
                // A cancellation can tear the response sink down before its
                // notification is seen; it, not the closed sink, ends the call.
                Wake::Item(None) => {
                    let cancellation = self.generation.as_mut().and_then(Generation::try_cancelled);
                    break cancellation.map(|cancellation| self.cancelled_item(cancellation));
                }
                Wake::AbortDeadline => {
                    tracing::warn!(rid = %self.rid, "scheduler did not answer an abort; ending the request");
                    if self.admission.cancel_requires_abort() {
                        let _ = self.abort_tx.send(AbortSource::Guard(self.rid.clone()));
                    }
                    break Some(self.cancelled_item(Cancellation::Scheduler));
                }
            }
        };
        self.observe(item.as_ref());
        if let Some(item) = &mut item {
            self.name_client_rid(item);
        }
        item
    }

    pub(super) fn try_recv(&mut self) -> Result<ResponseItem, mpsc::error::TryRecvError> {
        let mut item = match self.generation.as_mut().and_then(Generation::try_cancelled) {
            Some(cancellation @ (Cancellation::Error | Cancellation::Unstarted)) => {
                self.cancelled_item(cancellation)
            }
            Some(Cancellation::Scheduler) | None => self.response_rx.try_recv()?,
        };
        self.observe(Some(&item));
        self.name_client_rid(&mut item);
        Ok(item)
    }

    /// The scheduler knows a request by the rid this server sent it, which
    /// carries [`Rid::from_client`]'s suffix. An abort message it writes
    /// reaches the client, so name the request there by the client's rid.
    ///
    /// The message may hold the rid raw (`{rid}`) or as Python's `repr`
    /// (`{rid=}`, `{rid!r}`), which escapes the client's part and quotes the
    /// whole. The suffix is ASCII hex after `#`, so neither form changes it
    /// or the quote `repr` picks: dropping the suffix leaves the client's rid
    /// in the form the scheduler wrote, as Python's frontend shows it.
    fn name_client_rid(&self, item: &mut ResponseItem) {
        let client_rid = self.rid.client_facing();
        if let ResponseItem::Done(output) = item
            && client_rid.len() != self.rid.len()
            && let Some(reason) = &mut output.finish_reason
        {
            reason.replace_in_abort_message(&self.rid.as_str()[client_rid.len()..], "");
        }
    }

    /// The item that ends this generation on `cancellation` without the
    /// scheduler's answer. The frontend abort output carries the plain abort
    /// finish reason Python's scheduler writes and what the request last
    /// reported, adds no tokens, and is marked as ended outside the output
    /// stream, as the scheduler marks an abort it answers from its queue.
    fn cancelled_item(&self, cancellation: Cancellation) -> ResponseItem {
        if cancellation == Cancellation::Error {
            return ResponseItem::Error(Error::Disconnected);
        }
        let last = &self.last_output;
        ResponseItem::Done(ChunkEvent {
            rid: self.rid.clone(),
            finish_reason: Some(
                FinishKind::Abort(Box::new(AbortReason {
                    message: Some("Aborted".into()),
                    status_code: None,
                    err_type: None,
                    error_frame: None,
                    extra: Default::default(),
                }))
                .into(),
            ),
            prompt_tokens: last.prompt_tokens,
            cached_tokens: last.cached_tokens,
            reasoning_tokens: last.reasoning_tokens,
            extras: Some(Box::new(ChunkExtras {
                abort_output: true,
                cached_tokens_details: last.cached_tokens_details.clone(),
                ..Default::default()
            })),
            ..Default::default()
        })
    }

    fn observe(&mut self, item: Option<&ResponseItem>) {
        if let Some(ResponseItem::Frame(output)) = item {
            let last = &mut self.last_output;
            last.prompt_tokens = output.prompt_tokens;
            last.cached_tokens = output.cached_tokens;
            last.reasoning_tokens = output.reasoning_tokens;
            if let Some(details) = output
                .extras
                .as_deref()
                .and_then(|extras| extras.cached_tokens_details.as_ref())
            {
                last.cached_tokens_details = Some(details.clone());
            }
        }
        if item.is_some_and(|item| self.expected_response.is_terminal(item)) {
            self.in_flight = false;
            if let Some(generation) = &mut self.generation {
                generation.complete();
            }
        }
    }
}

impl Drop for RuntimeCall {
    fn drop(&mut self) {
        if self.in_flight && self.generation.is_none() {
            // Pending cancellation is consumed by Intake before it starts work.
            // Once Intake has accepted the request, use the normal abort lane.
            if self.admission.cancel_requires_abort() {
                let rid = self.rid.clone();
                let source = match self.expected_response {
                    // Never at the scheduler: nothing there to abort.
                    ExpectedResponse::Tokenize
                    | ExpectedResponse::Detokenize
                    | ExpectedResponse::Processed => AbortSource::Local(rid),
                    ExpectedResponse::Generate | ExpectedResponse::Control => {
                        AbortSource::Guard(rid)
                    }
                };
                let _ = self.abort_tx.send(source);
            }
            self.in_flight = false;
        }
        if let Some(request_end) = &self.request_end {
            request_end.fire();
        }
    }
}

fn request_rid(kind: &RequestKind) -> Rid {
    match kind {
        // Generate IDs are finalized while the transport request is normalized.
        RequestKind::Generate(request) | RequestKind::ProcessMultimodal { request, .. } => {
            request.rid.clone()
        }
        RequestKind::Control(request) => request.rid().into(),
        // Internal service calls are not client-addressable.
        RequestKind::Detokenize { .. } | RequestKind::Tokenize { .. } => Rid::new(),
    }
}

#[derive(Clone, Copy)]
pub(super) enum ExpectedResponse {
    Generate,
    Control,
    Detokenize,
    Tokenize,
    Processed,
}

impl ExpectedResponse {
    fn for_request(kind: &RequestKind) -> Self {
        match kind {
            RequestKind::Generate(_) => Self::Generate,
            RequestKind::Control(_) => Self::Control,
            RequestKind::Detokenize { .. } => Self::Detokenize,
            RequestKind::Tokenize { .. } => Self::Tokenize,
            RequestKind::ProcessMultimodal { .. } => Self::Processed,
        }
    }

    fn is_terminal(self, item: &ResponseItem) -> bool {
        matches!(item, ResponseItem::Error(_))
            || matches!(
                (self, item),
                (Self::Generate, ResponseItem::Done(_))
                    | (Self::Control, ResponseItem::Control(_))
                    | (Self::Detokenize, ResponseItem::Data(_))
                    | (Self::Tokenize, ResponseItem::TokenIds(_))
                    | (Self::Processed, ResponseItem::Processed { .. })
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_server::handlers::test_utils::*;

    #[tokio::test]
    async fn cancellation_after_intake_acceptance_aborts_unobserved_handoff() {
        let (intake_tx, intake_rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = test_handle(intake_tx, abort_tx, 8);
        let mut submit = Box::pin(handle.submit(generate("accepted-before-cancel")));

        // Park the send on the rendezvous channel. Receiving the event wakes
        // `submit`, but deliberately do not poll it again to observe success.
        assert!(matches!(
            futures::poll!(submit.as_mut()),
            std::task::Poll::Pending
        ));
        let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap() else {
            panic!("expected fresh intake request");
        };
        assert!(admission.try_accept());

        drop(submit);
        drop(request);
        assert!(matches!(
            abort_rx
                .try_recv()
                .expect("accepted cancellation must emit an abort"),
            AbortSource::Guard(rid) if rid.as_str() == "accepted-before-cancel"
        ));
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn cancellation_before_intake_acceptance_suppresses_the_request() {
        let (intake_tx, intake_rx) = flume::bounded(0);
        let (abort_tx, abort_rx) = flume::unbounded();
        let handle = test_handle(intake_tx, abort_tx, 8);
        let mut submit = Box::pin(handle.submit(generate("cancelled-before-accept")));

        assert!(matches!(
            futures::poll!(submit.as_mut()),
            std::task::Poll::Pending
        ));
        let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap() else {
            panic!("expected fresh intake request");
        };

        drop(submit);
        assert!(!admission.try_accept());
        drop(request);
        assert!(abort_rx.try_recv().is_err());
    }

    /// With a processor that offloads, a media request's call fires its end
    /// token once dropped, however it ended: on its terminal output, an
    /// error, or its client leaving; a callback registered after runs at
    /// once. A processor that does not offload gets no token.
    #[tokio::test]
    async fn dropped_calls_fire_the_request_end() {
        use crate::message::request::MmData;
        use crate::multi_modality::worker::{MediaError, MmProcessOutput};

        struct Offloads(Option<usize>);
        impl MmProcessor for Offloads {
            fn process(
                &self,
                _input_ids: crate::message::types::TokenIds,
                _mm: MmData,
            ) -> Result<MmProcessOutput, MediaError> {
                unreachable!("no request is processed")
            }
            fn offload_limit(&self) -> Option<usize> {
                self.0
            }
        }
        let media = || {
            RequestKind::Generate(Box::new(GenerateRequest {
                rid: "media".into(),
                mm: Some(Box::default()),
                ..Default::default()
            }))
        };
        let request_end = |request: &Request| {
            let RequestKind::Generate(generate) = &request.kind else {
                panic!("expected a generation");
            };
            generate.mm.as_ref().unwrap().ingress.request_end().cloned()
        };

        let harness = Harness::unbounded(8);
        assert!(harness.handle.set_mm_processor(Arc::new(Offloads(Some(1)))));
        let mut ended = None;
        for terminal in [
            Some(ResponseItem::Done(ChunkEvent::default())),
            Some(ResponseItem::Error(Error::Validation("bad".into()))),
            None,
        ] {
            let mut call = harness.handle.submit(media()).await.unwrap();
            let request = accept_intake(harness.intake_rx.recv_async().await.unwrap());
            let end = request_end(&request).expect("an offloading processor's token");
            if let Some(terminal) = terminal {
                request.sink.try_send(terminal).unwrap();
                assert!(call.recv().await.is_some());
            }
            assert!(!end.is_ended());
            drop(call);
            assert!(end.is_ended());
            ended = Some(end);
        }
        let (fired_tx, fired_rx) = std::sync::mpsc::channel();
        ended.unwrap().on_end(move || fired_tx.send(()).unwrap());
        fired_rx.try_recv().expect("a late callback runs at once");

        let harness = Harness::unbounded(8);
        assert!(harness.handle.set_mm_processor(Arc::new(Offloads(None))));
        let _call = harness.handle.submit(media()).await.unwrap();
        let request = accept_intake(harness.intake_rx.recv_async().await.unwrap());
        assert!(request_end(&request).is_none());
    }

    #[test]
    fn runtime_errors_become_transport_neutral_categories() {
        assert!(matches!(
            translate_runtime_error(Error::Validation("bad input".into())),
            CoreError::InvalidArgument(message) if message == "bad input"
        ));
        assert!(matches!(
            translate_runtime_error(Error::QueueFull(crate::utils::error::QueueStage::Scheduler)),
            CoreError::Overloaded(message) if message == "to_scheduler channel full"
        ));
        assert!(matches!(
            translate_runtime_error(Error::MmFamilyShed),
            CoreError::Shed(message) if message.contains("high-water mark")
        ));
        assert!(matches!(
            translate_runtime_error(Error::Disconnected),
            CoreError::Cancelled(message) if message == "client disconnected"
        ));

        assert!(matches!(
            translate_runtime_error(Error::Internal("bug".into())),
            CoreError::Internal(message) if message == "internal error: bug"
        ));
    }
}
