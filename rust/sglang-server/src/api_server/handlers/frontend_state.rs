//! Frontend state a control call changes and the request path reads: the
//! pause flag, and a cache of the scheduler-owned model facts. One per
//! listener. A control call lands on one listener and fans out to every
//! scheduler; the peer relay (`forward_control_req`) applies the same
//! transition here on the other listeners, so the effect is deployment-wide.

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
            _ => Self::None,
        }
    }
}

#[cfg(test)]
mod tests {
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
}
