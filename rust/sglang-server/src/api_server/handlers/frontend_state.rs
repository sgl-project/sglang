//! Frontend state a control call changes and the request path reads: the
//! pause flag, and a cache of the scheduler-owned model facts. One per
//! listener. A control call lands on one listener and fans out to every
//! scheduler; the peer relay (`forward_control_req`) applies the same
//! transition here on the other listeners, so the effect is deployment-wide.

use std::collections::BTreeSet;
use std::future::Future;
use std::sync::Arc;

use tokio::sync::watch;

use super::handle::CoreMetadata;
use crate::api_server::core::FrontendMetrics;
use crate::message::config::DisaggregationMode;

/// What the scheduler says about the served model. Owned by the scheduler
/// (`update_weights_from_disk`, `update_weight_version`, `pd_role_switch`
/// change it); cached here and refreshed from the local scheduler after a
/// control call that may have changed it.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub(crate) struct ModelFacts {
    pub(crate) model_path: String,
    pub(crate) served_model_name: String,
    #[serde(default)]
    pub(crate) load_format: Option<String>,
    #[serde(default)]
    pub(crate) weight_version: Option<String>,
    #[serde(default)]
    pub(crate) disaggregation_mode: DisaggregationMode,
}

impl ModelFacts {
    pub(super) fn from_launch(metadata: &CoreMetadata) -> Self {
        Self {
            model_path: metadata.model_path.clone(),
            served_model_name: metadata.served_model_name.clone(),
            load_format: metadata.load_format.clone(),
            weight_version: metadata.weight_version.as_deref().map(str::to_owned),
            disaggregation_mode: metadata.disaggregation_mode,
        }
    }
}

struct FactsCache {
    facts: Arc<ModelFacts>,
    /// Monotonic generation bumped on every `invalidate` / `note_role_switch`.
    generation: u64,
    /// Generation last stored by a completed refresh; stale iff `< generation`.
    refreshed_gen: u64,
}

pub(crate) struct FrontendState {
    /// Python's `is_pause`: generates wait here before admission.
    paused: watch::Sender<bool>,
    state_changed: watch::Sender<()>,
    /// What else keeps this rank from serving inference, for health.
    gate: watch::Sender<Gate>,
    /// Python's `model_update_lock`, writer side: one weight update at a
    /// time on this listener, and no admission while it runs (see
    /// [`FrontendState::hold_for_update`]).
    update_lock: tokio::sync::Mutex<()>,
    /// Python's `session_futures`: the session ids an `/open_session` is in
    /// flight for, so a second open of the same id is refused meanwhile.
    opening_sessions: std::sync::Mutex<std::collections::HashSet<String>>,
    /// The last facts read, always available; `generation` vs `refreshed_gen`
    /// prevents a stale refresh from overwriting a concurrent `note_role_switch`.
    cache: std::sync::Mutex<FactsCache>,
    metrics: Option<Arc<FrontendMetrics>>,
}

impl FrontendState {
    pub(super) fn new(metadata: &CoreMetadata, metrics: Option<Arc<FrontendMetrics>>) -> Self {
        Self {
            paused: watch::Sender::new(false),
            state_changed: watch::Sender::new(()),
            gate: watch::Sender::new(Gate::default()),
            update_lock: tokio::sync::Mutex::new(()),
            opening_sessions: std::sync::Mutex::new(std::collections::HashSet::new()),
            cache: std::sync::Mutex::new(FactsCache {
                facts: Arc::new(ModelFacts::from_launch(metadata)),
                generation: 0,
                refreshed_gen: 0,
            }),
            metrics,
        }
    }

    pub(crate) fn is_paused(&self) -> bool {
        *self.paused.borrow()
    }

    /// Hold the listener for a weight update: Python's
    /// `model_update_lock.writer_lock`. Updates run one at a time, and
    /// generates wait at admission until the hold drops, unless the
    /// deployment was paused already (`/pause_generation`), in which case the
    /// pause stays as it was. The cached facts are marked stale on release:
    /// an update changes what the scheduler reports.
    pub(super) async fn hold_for_update(&self) -> UpdateHold<'_> {
        let _guard = self.update_lock.lock().await;
        let pauses = !self.is_paused();
        if pauses {
            self.set_paused(true);
        }
        UpdateHold {
            state: self,
            pauses,
            _guard,
        }
    }

    pub(super) fn set_paused(&self, paused: bool) {
        self.paused.send_replace(paused);
        self.notify_state_changed();
    }

    pub(super) fn state_changes(&self) -> watch::Receiver<()> {
        self.state_changed.subscribe()
    }

    pub(super) fn notify_state_changed(&self) {
        self.state_changed.send_replace(());
    }

    /// Wait until generation is not paused.
    pub(super) async fn wait_unpaused(&self) {
        let mut rx = self.paused.subscribe();
        // `wait_for` checks the current value first, so a running listener
        // passes without yielding.
        let _ = rx.wait_for(|paused| !paused).await;
    }

    /// Mark the cached facts as possibly changed by a control call.
    pub(super) fn invalidate(&self) {
        let mut cache = self.cache.lock().unwrap();
        cache.generation = cache.generation.wrapping_add(1);
        drop(cache);
        self.notify_state_changed();
    }

    /// Record a committed `/pd_role_switch`: bump generation and sync metrics
    /// under the cache lock so a racing refresh cannot overwrite `metrics.set_prefill`
    /// or clear the stale state.
    pub(super) fn note_role_switch(&self, new_role: &str) {
        let mut cache = self.cache.lock().unwrap();
        cache.generation = cache.generation.wrapping_add(1);
        if let Some(metrics) = &self.metrics {
            metrics.set_prefill(new_role == "prefill");
        }
        drop(cache);
        self.notify_state_changed();
    }

    #[cfg(test)]
    pub(super) fn is_stale(&self) -> bool {
        let cache = self.cache.lock().unwrap();
        cache.refreshed_gen != cache.generation
    }

    /// Return the current invalidation generation when the cache is stale, or
    /// `None` when cached facts are fresh.
    pub(super) fn stale_generation(&self) -> Option<u64> {
        let cache = self.cache.lock().unwrap();
        (cache.refreshed_gen != cache.generation).then_some(cache.generation)
    }

    pub(super) fn cached(&self) -> Arc<ModelFacts> {
        self.cache.lock().unwrap().facts.clone()
    }

    /// Store freshly read facts and clear staleness only if no invalidation or
    /// role switch advanced `generation` while the refresh was in flight.
    pub(super) fn store(&self, facts: ModelFacts, expected_gen: u64) -> Arc<ModelFacts> {
        let mut cache = self.cache.lock().unwrap();
        if cache.generation != expected_gen {
            return cache.facts.clone();
        }
        if let Some(metrics) = &self.metrics {
            metrics.set_prefill(facts.disaggregation_mode == DisaggregationMode::Prefill);
        }
        let facts = Arc::new(facts);
        cache.facts = facts.clone();
        cache.refreshed_gen = expected_gen;
        facts
    }
}

impl FrontendState {
    /// Why this rank cannot serve inference on purpose right now, if it cannot.
    pub(crate) fn inference_blocker(&self) -> Option<InferenceBlocker> {
        self.gate
            .borrow()
            .blocker()
            .or(self.is_paused().then_some(InferenceBlocker::Paused))
    }

    /// Register a health probe about to send its canary, unless inference is
    /// blocked: a canary must not run on released memory, or make the
    /// scheduler busy for an operation that requires it idle.
    pub(crate) fn begin_probe(&self) -> Result<ProbeGuard<'_>, InferenceBlocker> {
        if self.is_paused() {
            return Err(InferenceBlocker::Paused);
        }
        let mut blocker = None;
        self.gate.send_if_modified(|gate| {
            blocker = gate.blocker();
            if blocker.is_none() {
                gate.probes += 1;
            }
            blocker.is_none()
        });
        match blocker {
            Some(blocker) => Err(blocker),
            None => Ok(ProbeGuard { state: self }),
        }
    }

    /// Run one control request on the local scheduler under its gate effect:
    /// a blocking operation waits out any probe in flight and blocks new
    /// ones until it answers, and a lasting state change is recorded from a
    /// successful reply.
    pub(super) async fn gated<F>(&self, effect: GateEffect, run: F) -> F::Output
    where
        F: Future<Output = Result<bytes::Bytes, crate::api_server::core::CoreError>>,
    {
        if matches!(effect, GateEffect::None) {
            return run.await;
        }
        self.gate.send_modify(|gate| gate.blocking_ops += 1);
        let _op = BlockingOp { state: self };
        let mut gate = self.gate.subscribe();
        let _ = gate.wait_for(|gate| gate.probes == 0).await;
        let reply = run.await;
        if let Ok(bytes) = &reply {
            self.gate.send_modify(|gate| gate.settle(&effect, bytes));
        }
        reply
    }

    /// Claim `session_id` for an open in flight; `false` if one already is.
    pub(super) fn begin_opening(&self, session_id: &str) -> bool {
        self.opening_sessions
            .lock()
            .unwrap()
            .insert(session_id.to_owned())
    }

    pub(super) fn end_opening(&self, session_id: &str) {
        self.opening_sessions.lock().unwrap().remove(session_id);
    }
}

/// A listener held for one weight update (see [`FrontendState::hold_for_update`]).
pub(super) struct UpdateHold<'a> {
    state: &'a FrontendState,
    pauses: bool,
    _guard: tokio::sync::MutexGuard<'a, ()>,
}

impl Drop for UpdateHold<'_> {
    fn drop(&mut self) {
        self.state.invalidate();
        if self.pauses {
            self.state.set_paused(false);
        }
    }
}

/// Why a healthy rank cannot serve inference on purpose: its health reports
/// it not ready without probing, and its liveness is unaffected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum InferenceBlocker {
    /// `/pause_generation`, or a weight update holding the listener.
    Paused,
    /// A weight, memory or cache operation is running on the scheduler.
    ControlOp,
    /// Between `BeginWeightUpdate` and `EndWeightUpdate`.
    WeightUpdateSession,
    /// Memory released by `/release_memory_occupation` and not yet resumed.
    MemoryReleased,
}

/// The scheduler's GPU memory regions, as Python's `GPU_MEMORY_ALL_TYPES`:
/// a release or resume naming no tags covers them all.
const GPU_MEMORY_ALL_TYPES: [&str; 3] = ["kv_cache", "weights", "cuda_graph"];

#[derive(Debug, Default)]
struct Gate {
    blocking_ops: usize,
    probes: usize,
    weight_session: bool,
    released: BTreeSet<String>,
}

impl Gate {
    fn blocker(&self) -> Option<InferenceBlocker> {
        if self.blocking_ops > 0 {
            Some(InferenceBlocker::ControlOp)
        } else if self.weight_session {
            Some(InferenceBlocker::WeightUpdateSession)
        } else if !self.released.is_empty() {
            Some(InferenceBlocker::MemoryReleased)
        } else {
            None
        }
    }

    /// Record what a successful `effect` left behind, as the scheduler does:
    /// a release that reports failure released nothing, a resume always
    /// succeeds, and an end closes the session whatever it reports.
    fn settle(&mut self, effect: &GateEffect, reply: &[u8]) {
        let succeeded = || {
            rmp_serde::from_slice::<Verdict>(reply)
                .map(|verdict| verdict.success)
                .unwrap_or(false)
        };
        match effect {
            GateEffect::Release(tags) if succeeded() => self.released.extend(tags.iter().cloned()),
            GateEffect::Resume(tags) => self.released.retain(|tag| !tags.contains(tag)),
            GateEffect::BeginSession if succeeded() => self.weight_session = true,
            GateEffect::EndSession => self.weight_session = false,
            _ => {}
        }
    }
}

/// The `success` a scheduler's `{success, message}` output reports.
#[derive(serde::Deserialize)]
struct Verdict {
    success: bool,
    #[serde(default, rename = "message")]
    _message: String,
}

/// How a control request bears on inference while the local scheduler runs
/// it, and after.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum GateEffect {
    None,
    /// Blocks inference only while it runs.
    Blocking,
    /// The memory tags it releases or resumes.
    Release(Vec<String>),
    Resume(Vec<String>),
    BeginSession,
    EndSession,
}

impl GateEffect {
    /// The effect of a control request with `tag`, whose wire bytes are
    /// `header()` (read only for a memory request's tags).
    pub(crate) fn for_request(tag: &str, header: impl FnOnce() -> Option<bytes::Bytes>) -> Self {
        match tag {
            "ReleaseMemoryOccupationReqInput" => Self::Release(memory_tags(header())),
            "ResumeMemoryOccupationReqInput" => Self::Resume(memory_tags(header())),
            "BeginWeightUpdateReqInput" => Self::BeginSession,
            "EndWeightUpdateReqInput" => Self::EndSession,
            "FlushCacheReqInput"
            | "ClearHiCacheReqInput"
            | "AttachHiCacheStorageReqInput"
            | "DetachHiCacheStorageReqInput"
            | "UpdateWeightFromDiskReqInput"
            | "UpdateWeightsFromDistributedReqInput"
            | "UpdateWeightsFromTensorReqInput"
            | "UpdateWeightsFromIPCReqInput"
            | "PluginWeightUpdateReqInput" => Self::Blocking,
            _ => Self::None,
        }
    }
}

/// A memory request's `tags` (position 3 of its wire array), every region
/// when it names none. Unreadable tags count as every region, so a release
/// is never missed.
fn memory_tags(header: Option<bytes::Bytes>) -> Vec<String> {
    let named: Option<Vec<String>> = header.and_then(|header| {
        let value = rmpv::decode::read_value(&mut &header[..]).ok()?;
        let tags = value.as_array()?.get(3)?.as_array()?;
        tags.iter()
            .map(|tag| tag.as_str().map(str::to_owned))
            .collect()
    });
    match named {
        Some(tags) if !tags.is_empty() => tags,
        _ => GPU_MEMORY_ALL_TYPES.map(str::to_owned).to_vec(),
    }
}

/// A health probe in flight (see [`FrontendState::begin_probe`]).
pub(crate) struct ProbeGuard<'a> {
    state: &'a FrontendState,
}

impl Drop for ProbeGuard<'_> {
    fn drop(&mut self) {
        self.state.gate.send_modify(|gate| gate.probes -= 1);
    }
}

/// A blocking control request running (see [`FrontendState::gated`]).
struct BlockingOp<'a> {
    state: &'a FrontendState,
}

impl Drop for BlockingOp<'_> {
    fn drop(&mut self) {
        self.state.gate.send_modify(|gate| gate.blocking_ops -= 1);
    }
}

/// What the relay does on a peer listener around forwarding a control
/// request of this tag to the local scheduler, so the listener's own state
/// matches what the origin listener did.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RelayedEffect {
    None,
    SetPaused(bool),
    NotifyStateChanged,
    Invalidate,
    /// Hold the listener for the update while the scheduler runs it
    /// (see [`FrontendState::hold_for_update`]).
    WeightUpdate,
    /// Apply the logging settings to this listener's own requests.
    ConfigureLogging,
}

impl RelayedEffect {
    pub(crate) fn for_tag(tag: &str) -> Self {
        match tag {
            "PauseGenerationReqInput" => Self::SetPaused(true),
            "ContinueGenerationReqInput" => Self::SetPaused(false),
            "ReleaseMemoryOccupationReqInput" | "ResumeMemoryOccupationReqInput" => {
                Self::NotifyStateChanged
            }
            "PdRoleSwitchReqInput"
            | "UpdateWeightVersionReqInput"
            | "LoadLoRAAdapterReqInput"
            | "LoadLoRAAdapterFromTensorsReqInput" => Self::Invalidate,
            "UpdateWeightFromDiskReqInput"
            | "UpdateWeightsFromDistributedReqInput"
            | "UpdateWeightsFromTensorReqInput"
            | "UpdateWeightsFromIPCReqInput"
            | "BeginWeightUpdateReqInput"
            | "EndWeightUpdateReqInput"
            | "PluginWeightUpdateReqInput" => Self::WeightUpdate,
            "ConfigureLoggingReq" => Self::ConfigureLogging,
            _ => Self::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bytes::Bytes;

    use super::*;

    /// A waiter parks while paused and wakes on continue; an unpaused
    /// listener passes straight through.
    #[tokio::test]
    async fn generates_wait_while_paused() {
        let state = FrontendState::new(&CoreMetadata::default(), None);
        state.wait_unpaused().await;
        state.set_paused(true);
        assert!(state.is_paused());
        let waiter = tokio::spawn({
            let state = Arc::new(FrontendState::new(&CoreMetadata::default(), None));
            state.set_paused(true);
            let state2 = state.clone();
            async move {
                let hold = tokio::spawn(async move { state2.wait_unpaused().await });
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                assert!(!hold.is_finished(), "parked while paused");
                state.set_paused(false);
                tokio::time::timeout(std::time::Duration::from_secs(1), hold)
                    .await
                    .expect("released on continue")
                    .unwrap();
            }
        });
        waiter.await.unwrap();
    }

    /// An invalidation or role switch that races a refresh is not lost: the
    /// stale store leaves the cache stale and does not overwrite metrics.
    #[test]
    fn invalidation_during_a_refresh_keeps_the_cache_stale() {
        let state = FrontendState::new(&CoreMetadata::default(), None);
        assert!(!state.is_stale());
        state.invalidate();
        let gen1 = state.stale_generation().expect("stale after invalidate");
        state.note_role_switch("null"); // lands mid-refresh and bumps generation
        let mut stale_facts = ModelFacts::from_launch(&CoreMetadata::default());
        stale_facts.disaggregation_mode = DisaggregationMode::Prefill;
        state.store(stale_facts, gen1);
        assert!(
            state.is_stale(),
            "racing store must not clear newer staleness"
        );
        assert_eq!(state.cached().disaggregation_mode, DisaggregationMode::Null);

        let gen2 = state.stale_generation().expect("still stale at gen2");
        let fresh_facts = ModelFacts::from_launch(&CoreMetadata::default());
        state.store(fresh_facts, gen2);
        assert!(
            !state.is_stale(),
            "matching-generation store clears staleness"
        );
    }

    #[test]
    fn relayed_effects_follow_the_tag() {
        assert_eq!(
            RelayedEffect::for_tag("PauseGenerationReqInput"),
            RelayedEffect::SetPaused(true)
        );
        assert_eq!(
            RelayedEffect::for_tag("ContinueGenerationReqInput"),
            RelayedEffect::SetPaused(false)
        );
        assert_eq!(
            RelayedEffect::for_tag("UpdateWeightVersionReqInput"),
            RelayedEffect::Invalidate
        );
        assert_eq!(
            RelayedEffect::for_tag("FlushCacheReqInput"),
            RelayedEffect::None
        );
    }

    fn effect_of(request: crate::message::io_struct::ControlRequest) -> GateEffect {
        GateEffect::for_request(request.tag(), || request.encode().ok())
    }

    fn reply(success: bool) -> bytes::Bytes {
        rmp_serde::to_vec(&(success, "")).unwrap().into()
    }

    async fn run(state: &FrontendState, effect: GateEffect, reply: bytes::Bytes) {
        state.gated(effect, async { Ok(reply) }).await.unwrap();
    }

    /// Memory stays released, and the rank blocked, until every region a
    /// successful release freed is resumed; a refused release frees nothing.
    #[tokio::test]
    async fn released_memory_blocks_inference_until_every_region_resumes() {
        use crate::message::io_struct::{
            ControlRequest, ReleaseMemoryOccupationReqInput, ResumeMemoryOccupationReqInput,
        };
        let state = FrontendState::new(&CoreMetadata::default(), None);
        let release = || {
            effect_of(ControlRequest::ReleaseMemoryOccupationReqInput(
                ReleaseMemoryOccupationReqInput::new("r".into(), None),
            ))
        };
        let resume = |tags: &[&str]| {
            effect_of(ControlRequest::ResumeMemoryOccupationReqInput(
                ResumeMemoryOccupationReqInput::new(
                    "r".into(),
                    Some(tags.iter().map(|tag| tag.to_string()).collect()),
                ),
            ))
        };
        run(&state, release(), reply(false)).await;
        assert_eq!(state.inference_blocker(), None);
        run(&state, release(), reply(true)).await;
        assert_eq!(
            state.inference_blocker(),
            Some(InferenceBlocker::MemoryReleased)
        );
        // RL frameworks resume weights first, then the KV cache.
        run(&state, resume(&["weights"]), Bytes::new()).await;
        assert_eq!(
            state.inference_blocker(),
            Some(InferenceBlocker::MemoryReleased)
        );
        run(&state, resume(&["kv_cache", "cuda_graph"]), Bytes::new()).await;
        assert_eq!(state.inference_blocker(), None);
    }

    /// A weight-update session blocks inference from a successful begin to
    /// its end, whatever the end reports; a map-encoded reply reads alike.
    #[tokio::test]
    async fn a_weight_update_session_blocks_inference_until_it_ends() {
        let state = FrontendState::new(&CoreMetadata::default(), None);
        let named = |success: bool| -> bytes::Bytes {
            #[derive(serde::Serialize)]
            struct Output {
                success: bool,
                message: &'static str,
            }
            rmp_serde::to_vec_named(&Output {
                success,
                message: "",
            })
            .unwrap()
            .into()
        };
        run(&state, GateEffect::BeginSession, named(false)).await;
        assert_eq!(state.inference_blocker(), None);
        run(&state, GateEffect::BeginSession, named(true)).await;
        assert_eq!(
            state.inference_blocker(),
            Some(InferenceBlocker::WeightUpdateSession)
        );
        run(&state, GateEffect::EndSession, reply(false)).await;
        assert_eq!(state.inference_blocker(), None);
    }

    /// A blocking operation waits for a probe in flight before it reaches
    /// the scheduler, and no probe starts while it runs.
    #[tokio::test]
    async fn a_blocking_operation_waits_out_a_probe_and_blocks_new_ones() {
        let state = Arc::new(FrontendState::new(&CoreMetadata::default(), None));
        let probe = state.begin_probe().unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (finish_tx, finish_rx) = tokio::sync::oneshot::channel::<()>();
        let op = tokio::spawn({
            let state = state.clone();
            async move {
                state
                    .gated(GateEffect::Blocking, async move {
                        started_tx.send(()).unwrap();
                        finish_rx.await.unwrap();
                        Ok(Bytes::new())
                    })
                    .await
            }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(state.inference_blocker(), Some(InferenceBlocker::ControlOp));
        let mut started_rx = started_rx;
        assert!(
            started_rx.try_recv().is_err(),
            "waits for the probe in flight"
        );
        drop(probe);
        started_rx.await.unwrap();
        assert_eq!(state.begin_probe().err(), Some(InferenceBlocker::ControlOp));
        finish_tx.send(()).unwrap();
        op.await.unwrap().unwrap();
        assert_eq!(state.inference_blocker(), None);
        assert!(state.begin_probe().is_ok());
    }

    #[test]
    fn gate_effects_follow_the_request() {
        use crate::message::io_struct::{ControlRequest, FlushCacheReqInput};
        assert_eq!(
            effect_of(ControlRequest::FlushCacheReqInput(FlushCacheReqInput::new(
                "r".into(),
                None
            ))),
            GateEffect::Blocking
        );
        assert_eq!(
            GateEffect::for_request("GetInternalStateReq", || None),
            GateEffect::None
        );
        assert_eq!(
            GateEffect::for_request("ReleaseMemoryOccupationReqInput", || None),
            GateEffect::Release(GPU_MEMORY_ALL_TYPES.map(str::to_owned).to_vec())
        );
    }
}
