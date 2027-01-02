// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::discovery::{ModelId, WorkerId, WorkerMode};
use crate::health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
use sglang_api_types::api::v1::sglang_service_client::SglangServiceClient;
use sglang_processor::openai::OpenAiSettings;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// How long a prefill stays unroutable, after joining its model pool, while
/// `/server_info` has not reported its bootstrap port. Afterwards the router sends
/// a null port, which the engine resolves to its own configured default, and keeps
/// re-introspecting at the reconcile interval in case a port is reported later.
pub const BOOTSTRAP_PORT_GRACE: Duration = Duration::from_secs(30);

/// Which forwarding client the proxy uses for a worker.
///
/// Fixed for the worker's lifetime: it is derived by `manager::resolve_protocol`
/// from the engine's `--enable-http2` launch flag and the dialed URL scheme,
/// neither of which changes while the process runs. The asymmetry that drives
/// the default: the negotiating client is accepted by every engine, while h2c
/// is prior-knowledge only and fails outright against an engine that does not
/// serve it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WireProtocol {
    /// The negotiating client. Safe for every engine, so it is also the
    /// fallback.
    ///
    /// HTTP/1.1 in cleartext, ALPN-negotiated over TLS: this crate enables
    /// reqwest's `http2` feature (see `Cargo.toml`), so the client advertises
    /// `h2, http/1.1` and a TLS engine running `--enable-http2` reaches HTTP/2
    /// on its own. Dropping that feature silently reduces this variant to
    /// HTTP/1.1 everywhere.
    #[default]
    Http1,
    /// Cleartext HTTP/2 with prior knowledge (h2c). Used only when a worker
    /// reports `--enable-http2` on a cleartext URL.
    H2c,
}

/// Engine launch facts from `/server_info`; a bare [`WireProtocol`] means one DP rank.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineProfile {
    pub protocol: WireProtocol,
    /// `dp_size * attn_dp_size`; 0 is treated as 1.
    pub dp_ranks: u32,
    /// The engine's OpenAI-layer server args; `None` if unread.
    pub openai: Option<Arc<OpenAiSettings>>,
    /// The engine's native gRPC port; `None` means gRPC clients cannot reach it.
    pub grpc_port: Option<u16>,
    /// The engine's chat template renders a system message after the first.
    pub supports_inline_system: bool,
    /// A prefill engine answers a request for at most one token with no decode.
    pub prefill_answers_alone: bool,
    pub media_url_policy: Option<MediaUrlPolicy>,
    pub modality_support: ModalitySupport,
    pub server_info_missing: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct MediaUrlPolicy {
    pub allowed_domains: Vec<String>,
    pub allow_private: bool,
    pub max_file_bytes: Option<u64>,
}

/// Which media modalities the engine's model reads, from `/model_info`'s
/// `has_image_understanding` / `has_audio_understanding` /
/// `has_video_understanding`. `None` is "no claim" (an engine that predates
/// a field, or whose `/model_info` did not answer) and never gates a request.
/// Only `video` gates today; `image`/`audio` wait on an engine-side flag
/// audit (see `unsupported_modality` in `server/routes/chat.rs`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModalitySupport {
    pub image: Option<bool>,
    pub audio: Option<bool>,
    pub video: Option<bool>,
}

impl From<WireProtocol> for EngineProfile {
    fn from(protocol: WireProtocol) -> Self {
        Self {
            protocol,
            dp_ranks: 1,
            openai: None,
            grpc_port: None,
            supports_inline_system: false,
            prefill_answers_alone: false,
            media_url_policy: None,
            modality_support: ModalitySupport::default(),
            server_info_missing: false,
        }
    }
}

/// The engine's own default message cap (`DEFAULT_GRPC_MAX_MESSAGE_SIZE` in
/// rust/sglang-server/src/api_server/grpc/app.rs).
pub const GRPC_MAX_MESSAGE_BYTES: usize = 64 << 20;

/// A client that dials on first use; only an unparsable address yields `None`.
fn grpc_client(host: &str, port: u16) -> Option<SglangServiceClient<tonic::transport::Channel>> {
    let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{host}:{port}"))
        .map_err(|error| tracing::warn!(host, port, %error, "invalid engine gRPC address"))
        .ok()?
        .connect_timeout(Duration::from_secs(5))
        .http2_keep_alive_interval(Duration::from_secs(30))
        .keep_alive_while_idle(true);
    Some(
        SglangServiceClient::new(endpoint.connect_lazy())
            .max_decoding_message_size(GRPC_MAX_MESSAGE_BYTES)
            .max_encoding_message_size(GRPC_MAX_MESSAGE_BYTES),
    )
}

/// Holds one router in-flight slot on a DP rank; see [`Worker::dp_rank_guard`].
#[must_use = "dropping a DpRankGuard releases the rank slot"]
pub struct DpRankGuard {
    inflight: Arc<[AtomicUsize]>,
    rank: usize,
    stamp: Option<(Arc<[SlotRegistry]>, u64)>,
}

impl Drop for DpRankGuard {
    fn drop(&mut self) {
        self.inflight[self.rank].fetch_sub(1, Ordering::Relaxed);
        if let Some((slots, id)) = &self.stamp {
            slots[self.rank].release(*id);
        }
    }
}

/// Falls back to `"localhost"` rather than panicking: one bad config entry must
/// not crash the router.
fn parse_bootstrap_host(url: &str) -> String {
    if let Ok(parsed) = url::Url::parse(url) {
        if let Some(h) = parsed.host_str() {
            return h.to_string();
        }
    }
    if !url.contains("://") {
        if let Ok(parsed) = url::Url::parse(&format!("http://{url}")) {
            if let Some(h) = parsed.host_str() {
                return h.to_string();
            }
        }
    }
    tracing::warn!(
        worker_url = %url,
        "Failed to parse worker URL for bootstrap_host; defaulting to 'localhost'"
    );
    "localhost".to_string()
}

/// Retention window for recently released slot timestamps. Must exceed the
/// live-decode freshness TTL (1,500 ms) so completion credits cover the full
/// inter-snapshot interval while bounding per-rank history to O(QPS * 2s).
const RELEASE_RETENTION: Duration = Duration::from_secs(2);

/// Tracks each in-flight slot with an acquisition timestamp so a routing
/// policy can ask how many slots were claimed recently
/// ([`count_acquired_since`](SlotRegistry::count_acquired_since)) or completed
/// recently ([`count_released_since`](SlotRegistry::count_released_since)). The
/// registry is separate from [`Worker::active_requests`]: ordinary load
/// tracking stays lock-free, while policies that correct an engine snapshot
/// explicitly opt into timestamp tracking.
#[derive(Debug, Clone, Copy)]
struct SlotClaim {
    at: Instant,
    prompt_tokens: u64,
    dp_rank: Option<u32>,
    dispatched: bool,
}

#[derive(Debug, Default)]
pub struct SlotRegistry {
    slots: Mutex<HashMap<u64, SlotClaim>>,
    /// `(acquired_at, released_at)` for slots released within [`RELEASE_RETENTION`].
    released: Mutex<VecDeque<(Instant, Instant)>>,
    next_id: AtomicU64,
}

impl SlotRegistry {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Records one timestamped slot and returns its identity.
    fn claim(&self) -> u64 {
        self.claim_at(Instant::now(), 0)
    }

    fn claim_at(&self, at: Instant, prompt_tokens: u64) -> u64 {
        self.claim_entry(SlotClaim {
            at,
            prompt_tokens,
            dp_rank: None,
            dispatched: true,
        })
    }

    fn claim_pending(&self, at: Instant) -> u64 {
        self.claim_entry(SlotClaim {
            at,
            prompt_tokens: 0,
            dp_rank: None,
            dispatched: false,
        })
    }

    fn claim_entry(&self, claim: SlotClaim) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.slots.lock().unwrap().insert(id, claim);
        id
    }

    fn record_dispatch(&self, id: u64, dp_rank: Option<u32>, at: Instant) {
        if let Some(slot) = self.slots.lock().unwrap().get_mut(&id) {
            slot.at = at;
            slot.dp_rank = dp_rank;
            slot.dispatched = true;
        }
    }

    /// Releases timestamped slot `id` and records its completion timestamp.
    fn release(&self, id: u64) {
        let Some(claim) = self.slots.lock().unwrap().remove(&id) else {
            return;
        };
        let mut released = self.released.lock().unwrap();
        Self::record_release(&mut released, claim.at, Instant::now());
    }

    fn record_release(
        released: &mut VecDeque<(Instant, Instant)>,
        acquired_at: Instant,
        now: Instant,
    ) {
        if let Some(cutoff) = now.checked_sub(RELEASE_RETENTION) {
            while released.front().is_some_and(|&(_, rel)| rel < cutoff) {
                released.pop_front();
            }
        }
        released.push_back((acquired_at, now));
    }

    /// Partitions claimed slots relative to `reading_at`:
    /// - `sent`: sum of `prompt_tokens.max(per_req)` for slots with `t >= reading_at`,
    /// - `grace`: per-slot `prompt_tokens.max(per_req)` for slots in
    ///   `[reading_at - grace, reading_at)`.
    pub fn partition_charges(
        &self,
        reading_at: Instant,
        grace: Duration,
        per_req: u64,
    ) -> (u64, Vec<u64>) {
        let cutoff = reading_at.checked_sub(grace);
        let slots = self.slots.lock().unwrap();
        let mut sent = 0u64;
        let mut in_grace = Vec::new();
        for claim in slots.values() {
            if claim.at >= reading_at {
                sent = sent.saturating_add(claim.prompt_tokens.max(per_req));
            } else if cutoff.is_none_or(|start| claim.at >= start) {
                in_grace.push(claim.prompt_tokens.max(per_req));
            }
        }
        (sent, in_grace)
    }

    pub fn count_recent(&self, reading_at: Instant, grace: Duration) -> (u64, u64) {
        let cutoff = reading_at.checked_sub(grace);
        let slots = self.slots.lock().unwrap();
        let mut sent = 0u64;
        let mut in_grace = 0u64;
        for claim in slots.values() {
            if claim.at >= reading_at {
                sent += 1;
            } else if cutoff.is_none_or(|start| claim.at >= start) {
                in_grace += 1;
            }
        }
        (sent, in_grace)
    }

    pub(crate) fn reconcile_decode(&self, ranks: &[(u32, u64, Instant)], grace: Duration) -> u64 {
        let Some(oldest_at) = ranks.iter().map(|&(_, _, at)| at).min() else {
            return 0;
        };
        let unranked_cutoff = oldest_at.checked_sub(grace);
        let slots = self.slots.lock().unwrap();
        let mut rank_counts = vec![(0u64, 0u64); ranks.len()];
        let mut pending_admission = 0u64;
        let mut unranked = Vec::new();
        for claim in slots.values() {
            if !claim.dispatched {
                pending_admission += 1;
                continue;
            }
            if let Some(idx) = claim
                .dp_rank
                .and_then(|r| ranks.iter().position(|&(rank, _, _)| rank == r))
            {
                let rank_at = ranks[idx].2;
                if claim.at >= rank_at {
                    rank_counts[idx].0 += 1;
                } else if rank_at
                    .checked_sub(grace)
                    .is_none_or(|start| claim.at >= start)
                {
                    rank_counts[idx].1 += 1;
                }
            } else if unranked_cutoff.is_none_or(|start| claim.at >= start) {
                unranked.push(claim.at);
            }
        }
        drop(slots);

        let mut rank_sum = 0u64;
        let mut readings: Vec<(Instant, u64)> = Vec::with_capacity(ranks.len());
        for (&(_, reported, at), &(sent, in_grace)) in ranks.iter().zip(&rank_counts) {
            rank_sum = rank_sum.saturating_add(reported.max(in_grace).saturating_add(sent));
            let spare = reported.saturating_sub(in_grace);
            if spare > 0 {
                readings.push((at, spare));
            }
        }
        if unranked.is_empty() {
            return rank_sum.saturating_add(pending_admission);
        }
        readings.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        unranked.sort_unstable_by(|a, b| b.cmp(a));

        let mut reading_idx = 0;
        let mut remaining_cover = 0u64;
        let mut unmatched = 0u64;
        for dispatch_at in unranked {
            while reading_idx < readings.len() && readings[reading_idx].0 > dispatch_at {
                remaining_cover = remaining_cover.saturating_add(readings[reading_idx].1);
                reading_idx += 1;
            }
            if remaining_cover > 0 {
                remaining_cover -= 1;
            } else {
                unmatched += 1;
            }
        }
        rank_sum
            .saturating_add(unmatched)
            .saturating_add(pending_admission)
    }

    /// Count of currently-claimed slots acquired at or after `since`. Used to
    /// bound how many of this worker's in-flight requests are dispatches the
    /// engine hasn't reported back on yet, rather than adding the full
    /// in-flight count — which would also include long-held
    /// slots from slow-draining streaming responses (see
    /// `crate::proxy::Proxy::forward_streaming_to`'s `stream_guards` doc)
    /// that the engine's own last report likely already accounts for.
    pub fn count_acquired_since(&self, since: Instant) -> usize {
        self.slots
            .lock()
            .unwrap()
            .values()
            .filter(|claim| claim.at >= since)
            .count()
    }

    /// Count of slots acquired before `since` that were released at or after
    /// `since`. Pairs with [`Self::count_acquired_since`] when adjusting an
    /// engine snapshot captured at `since`: requests already in flight before
    /// `since` that finished afterward have left the engine since the snapshot,
    /// whereas requests both acquired and released after `since` were never in
    /// the snapshot (and are already absent from `count_acquired_since`).
    pub fn count_released_since(&self, since: Instant) -> usize {
        let released = self.released.lock().unwrap();
        released
            .iter()
            .rev()
            .take_while(|&&(_, rel)| rel >= since)
            .filter(|&&(acq, _)| acq < since)
            .count()
    }
}

/// RAII guard that increments `active_requests` on construction and decrements
/// on drop. Obtain via [`Worker::load_guard`]. Policies that need to correct
/// an engine snapshot use the crate-private timestamped variant.
///
/// `#[must_use]`: a statement-form call like `worker.load_guard();` would
/// drop the guard on the same line, so the counter would never see the
/// in-flight request.  The compile-time warning catches that misuse.
#[must_use = "LoadGuard must be held for the request's lifetime; dropping it immediately decrements active_requests"]
pub struct LoadGuard {
    active_requests: Arc<AtomicUsize>,
    tracked_slot: Option<(Arc<SlotRegistry>, u64)>,
}

impl LoadGuard {
    pub(crate) fn record_decode_dispatch(&self, dp_rank: Option<u32>) {
        if let Some((registry, id)) = &self.tracked_slot {
            registry.record_dispatch(*id, dp_rank, Instant::now());
        }
    }
}

impl Drop for LoadGuard {
    fn drop(&mut self) {
        if let Some((registry, id)) = &self.tracked_slot {
            registry.release(*id);
        }
        self.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

impl WorkerMode {
    fn as_u8(self) -> u8 {
        match self {
            WorkerMode::Plain => 0,
            WorkerMode::Prefill => 1,
            WorkerMode::Decode => 2,
        }
    }

    /// Inverse of [`Self::as_u8`].  The only writers of the underlying
    /// `AtomicU8` are `as_u8`-derived values, so any out-of-range byte
    /// indicates memory corruption or a stale store from an
    /// incompatible build — fail loudly rather than silently mislabel
    /// the worker as `Decode`.
    fn from_u8(v: u8) -> Self {
        match v {
            0 => WorkerMode::Plain,
            1 => WorkerMode::Prefill,
            2 => WorkerMode::Decode,
            other => unreachable!("invalid WorkerMode discriminant {other}"),
        }
    }
}

pub struct Worker {
    pub id: WorkerId,
    pub url: String,
    /// Interior-mutable mode so `ModeChanged` can update in place without
    /// dropping the Worker (which would reset `active_requests` + breaker).
    mode: AtomicU8,
    /// Forwarding wire protocol, resolved from `/server_info` before this
    /// worker was constructed. Immutable: see [`WireProtocol`].
    protocol: WireProtocol,
    /// Reaches the engine's native gRPC server, for requests that arrived over gRPC.
    grpc: Option<SglangServiceClient<tonic::transport::Channel>>,
    /// The port `grpc` dials, as the engine reported it.
    grpc_port: Option<u16>,
    pub model_ids: Vec<ModelId>,
    pub breaker: Arc<CircuitBreaker>,
    pub active_requests: Arc<AtomicUsize>,
    /// Timestamped ledger for requests whose policy reads Engine Load;
    /// answers [`Worker::slots_acquired_since`].
    slots: Arc<SlotRegistry>,
    last_prefill_spill: Arc<parking_lot::Mutex<Option<Instant>>>,
    /// Hostname parsed from `url` at construction time and cached.
    /// Used as the `bootstrap_host` field on PD-disagg requests so the
    /// prefill engine can match incoming KV-transfer requests from
    /// decode peers. Falls back to `"localhost"` if the URL fails to
    /// parse — a misconfigured worker will fail the prefill request
    /// downstream rather than panic here.
    bootstrap_host: String,
    /// SGLang bootstrap server port for prefill workers (`None` for
    /// decode and plain). Set via `--disaggregation-bootstrap-port` at
    /// worker startup; carried from `WorkerSpec`.
    bootstrap_port: Option<u16>,
    /// When this worker joined its current model pools, starting the grace of
    /// [`Self::awaiting_bootstrap_port`]. Tokio's clock so tests can advance it.
    pub(crate) pooled_at: tokio::time::Instant,
    /// PD pairing scope; carried from `WorkerSpec`. See
    /// [`crate::discovery::WorkerSpec`].
    version_group: Option<String>,
    services: RwLock<BTreeSet<String>>,
    /// Router in-flight requests per DP rank; one slot per rank.
    dp_rank_inflight: Arc<[AtomicUsize]>,
    /// Timestamped dispatches per DP rank, claimed only by
    /// [`Worker::dp_rank_timestamped_guard`].
    dp_rank_slots: Arc<[SlotRegistry]>,
    /// Round-robin position over this worker's DP ranks, randomly seeded so
    /// fresh router replicas do not synchronize onto the same starting rank.
    dp_rank_turn: AtomicUsize,
    /// Randomly seeded tie-break position for load-based DP-rank policies so
    /// fresh router replicas do not synchronize onto rank 0 at startup.
    dp_rank_tie_turn: AtomicUsize,
    /// Serializes the in-memory DP-rank scan + guard reservation so concurrent
    /// burst arrivals never reserve the same tied rank from a stale scan.
    dp_rank_select_lock: Mutex<()>,
    openai: Option<Arc<OpenAiSettings>>,
    supports_inline_system: bool,
    prefill_answers_alone: bool,
    media_url_policy: Option<MediaUrlPolicy>,
    modality_support: ModalitySupport,
    server_info_missing: bool,
}

impl Worker {
    pub fn new(spec: crate::discovery::WorkerSpec) -> Self {
        Self::with_cb_config(spec, None, WireProtocol::default())
    }

    /// Construct a worker with an explicit circuit-breaker configuration and
    /// engine profile (a bare [`WireProtocol`] means one DP rank). Pass `None`,
    /// as under `--disable-circuit-breaker`, for a breaker that never opens.
    pub fn with_cb_config(
        spec: crate::discovery::WorkerSpec,
        cb: Option<CircuitBreakerConfig>,
        profile: impl Into<EngineProfile>,
    ) -> Self {
        let EngineProfile {
            protocol,
            dp_ranks,
            openai,
            grpc_port,
            supports_inline_system,
            prefill_answers_alone,
            media_url_policy,
            modality_support,
            server_info_missing,
        } = profile.into();
        let breaker = match cb {
            Some(cfg) => Arc::new(CircuitBreaker::with_config(cfg)),
            None => Arc::new(CircuitBreaker::disabled()),
        };
        let bootstrap_host = parse_bootstrap_host(&spec.url);
        let grpc = grpc_port.and_then(|port| grpc_client(&bootstrap_host, port));
        let active_requests = Arc::new(AtomicUsize::new(0));
        let slots = SlotRegistry::new();
        Self {
            id: spec.id,
            url: spec.url,
            mode: AtomicU8::new(spec.mode.as_u8()),
            protocol,
            grpc,
            grpc_port,
            model_ids: spec.model_ids,
            breaker,
            active_requests,
            slots,
            last_prefill_spill: Arc::default(),
            bootstrap_host,
            bootstrap_port: spec.bootstrap_port,
            pooled_at: tokio::time::Instant::now(),
            version_group: spec.version_group,
            services: RwLock::new(spec.services),
            dp_rank_inflight: (0..dp_ranks.max(1)).map(|_| AtomicUsize::new(0)).collect(),
            dp_rank_slots: (0..dp_ranks.max(1))
                .map(|_| SlotRegistry::default())
                .collect(),
            dp_rank_turn: AtomicUsize::new(rand::random()),
            dp_rank_tie_turn: AtomicUsize::new(rand::random::<usize>()),
            dp_rank_select_lock: Mutex::new(()),
            openai,
            supports_inline_system,
            prefill_answers_alone,
            media_url_policy,
            modality_support,
            server_info_missing,
        }
    }

    pub fn openai_settings(&self) -> Option<&Arc<OpenAiSettings>> {
        self.openai.as_ref()
    }

    pub(crate) fn all_support_mistral_common_thinking(workers: &[Arc<Worker>]) -> bool {
        !workers.is_empty()
            && workers.iter().all(|w| {
                w.openai_settings()
                    .is_some_and(|s| s.supports_mistral_common_thinking)
            })
    }

    pub fn supports_inline_system(&self) -> bool {
        self.supports_inline_system
    }

    pub fn media_url_policy(&self) -> Option<&MediaUrlPolicy> {
        self.media_url_policy.as_ref()
    }

    pub fn modality_support(&self) -> ModalitySupport {
        self.modality_support
    }

    pub(crate) fn server_info_missing(&self) -> bool {
        self.server_info_missing
    }

    /// Whether this prefill engine answers a request for at most one token by
    /// itself, as reported by its `/server_info`.
    pub fn prefill_answers_alone(&self) -> bool {
        self.prefill_answers_alone
    }

    pub fn services(&self) -> BTreeSet<String> {
        self.services.read().unwrap().clone()
    }

    pub fn matches_services(&self, services: &HashSet<String>) -> bool {
        self.services
            .read()
            .unwrap()
            .iter()
            .any(|s| services.contains(s))
    }

    pub(crate) fn set_services(&self, services: BTreeSet<String>) {
        *self.services.write().unwrap() = services;
    }

    /// Hostname carried on PD-disagg request bodies as `bootstrap_host`.
    pub fn bootstrap_host(&self) -> &str {
        &self.bootstrap_host
    }

    /// SGLang bootstrap server port. `None` for decode / plain workers.
    pub fn bootstrap_port(&self) -> Option<u16> {
        self.bootstrap_port
    }

    /// Continue `prev`'s identity on re-registration: its load counters and
    /// DP-rank tracking (which in-flight guards still hold, when the DP rank
    /// count is unchanged), its breaker unless the config changed, and its
    /// grace clock unless it joined a new pool.
    pub(crate) fn inherit(&mut self, prev: &Worker) {
        if (&prev.model_ids, prev.mode()) == (&self.model_ids, self.mode()) {
            self.pooled_at = prev.pooled_at;
        }
        if prev.breaker.config() == self.breaker.config() {
            self.breaker = Arc::clone(&prev.breaker);
        }
        self.active_requests = Arc::clone(&prev.active_requests);
        self.slots = Arc::clone(&prev.slots);
        self.last_prefill_spill = Arc::clone(&prev.last_prefill_spill);
        // Per-rank counters too, while the engine has as many ranks: rank
        // guards still in flight release into these arrays, and carrying the
        // turn cursor forward keeps round-robin continuity across upserts.
        if prev.dp_ranks() == self.dp_ranks() {
            self.dp_rank_inflight = Arc::clone(&prev.dp_rank_inflight);
            self.dp_rank_slots = Arc::clone(&prev.dp_rank_slots);
            self.dp_rank_turn = AtomicUsize::new(prev.dp_rank_turn.load(Ordering::Relaxed));
        }
    }

    /// A prefill whose bootstrap port `/server_info` has not reported.
    pub(crate) fn lacks_bootstrap_port(&self) -> bool {
        self.mode() == WorkerMode::Prefill && self.bootstrap_port.is_none()
    }

    /// A portless prefill still within [`BOOTSTRAP_PORT_GRACE`], and so unroutable.
    pub(crate) fn awaiting_bootstrap_port(&self) -> bool {
        self.lacks_bootstrap_port() && self.pooled_at.elapsed() < BOOTSTRAP_PORT_GRACE
    }

    /// PD version group. A prefill worker pairs only with decode workers
    /// of the same group; `None` is a group of its own.
    pub fn version_group(&self) -> Option<&str> {
        self.version_group.as_deref()
    }

    /// Returns the current [`WorkerMode`] of this worker.
    ///
    /// Uses `Relaxed` ordering: mode changes are rare discovery events and do
    /// not need to synchronise with any other memory access.
    pub fn mode(&self) -> WorkerMode {
        WorkerMode::from_u8(self.mode.load(Ordering::Relaxed))
    }

    /// Update the worker's mode in place.
    ///
    /// Preserves `active_requests` and `breaker` state — the same `Arc<Worker>`
    /// identity survives the mode transition.
    pub fn set_mode(&self, m: WorkerMode) {
        self.mode.store(m.as_u8(), Ordering::Relaxed);
    }

    /// The wire protocol the proxy uses when forwarding to this worker.
    pub fn protocol(&self) -> WireProtocol {
        self.protocol
    }

    pub fn grpc(&self) -> Option<SglangServiceClient<tonic::transport::Channel>> {
        self.grpc.clone()
    }

    /// The engine's native gRPC port, when it reported one.
    pub fn grpc_port(&self) -> Option<u16> {
        self.grpc_port
    }

    pub fn dp_ranks(&self) -> u32 {
        self.dp_rank_inflight.len() as u32
    }

    pub fn dp_rank_inflight(&self, rank: u32) -> usize {
        self.dp_rank_inflight[rank as usize].load(Ordering::Relaxed)
    }

    /// Advances the round-robin DP-rank position and returns the previous one.
    pub fn next_dp_rank_turn(&self) -> usize {
        self.dp_rank_turn.fetch_add(1, Ordering::Relaxed)
    }

    /// Advances the randomly seeded tie-break position for load-based DP-rank policies.
    pub fn next_dp_rank_tie_turn(&self) -> usize {
        self.dp_rank_tie_turn.fetch_add(1, Ordering::Relaxed)
    }

    /// Serializes in-memory DP-rank selection with its guard reservation.
    /// Must never be held across `.await` or I/O.
    pub(crate) fn lock_dp_rank_selection(&self) -> std::sync::MutexGuard<'_, ()> {
        self.dp_rank_select_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn dp_rank_guard(&self, rank: u32) -> DpRankGuard {
        self.guard_rank(rank, None)
    }

    /// [`Self::dp_rank_guard`] that also stamps the dispatch, so
    /// [`Self::dp_rank_dispatched_since`] can correct an engine reading.
    pub fn dp_rank_timestamped_guard(&self, rank: u32) -> DpRankGuard {
        self.guard_rank(rank, Some((Instant::now(), 0)))
    }

    /// [`Self::dp_rank_timestamped_guard`] carrying the request's prompt token
    /// count so cold-burst dispatches charge their own KV before the engine reports them.
    pub fn dp_rank_timestamped_guard_with_tokens(
        &self,
        rank: u32,
        prompt_tokens: u64,
    ) -> DpRankGuard {
        self.guard_rank(rank, Some((Instant::now(), prompt_tokens)))
    }

    #[cfg(test)]
    pub(crate) fn dp_rank_timestamped_guard_at(
        &self,
        rank: u32,
        prompt_tokens: u64,
        at: Instant,
    ) -> DpRankGuard {
        self.guard_rank(rank, Some((at, prompt_tokens)))
    }

    fn guard_rank(&self, rank: u32, stamped: Option<(Instant, u64)>) -> DpRankGuard {
        let rank = rank as usize;
        self.dp_rank_inflight[rank].fetch_add(1, Ordering::Relaxed);
        let stamp = stamped.map(|(at, prompt_tokens)| {
            let id = self.dp_rank_slots[rank].claim_at(at, prompt_tokens);
            (Arc::clone(&self.dp_rank_slots), id)
        });
        DpRankGuard {
            inflight: Arc::clone(&self.dp_rank_inflight),
            rank,
            stamp,
        }
    }

    /// Stamped requests still in flight on `rank` that were dispatched at or
    /// after `since`.
    pub fn dp_rank_dispatched_since(&self, rank: u32, since: Instant) -> usize {
        self.dp_rank_slots[rank as usize].count_acquired_since(since)
    }

    /// Stamped requests on `rank` that were already in flight before `since`
    /// and completed at or after `since`; 0 for a rank this worker does not
    /// have. Pairs with [`Self::dp_rank_dispatched_since`] to credit local
    /// completions not yet reflected in an engine snapshot.
    pub fn dp_rank_completed_since(&self, rank: u32, since: Instant) -> usize {
        self.dp_rank_slots
            .get(rank as usize)
            .map_or(0, |slots| slots.count_released_since(since))
    }

    /// Reserve at selection time so concurrent picks cannot all spill onto
    /// the same queue before dispatch. Wait for every rank to report again.
    pub(crate) fn try_prefill_spill(&self, captured_at: Instant) -> bool {
        let mut last = self.last_prefill_spill.lock();
        if last.is_some_and(|at| at >= captured_at) {
            return false;
        }
        *last = Some(Instant::now());
        true
    }

    /// Partitions stamped dispatches on `rank` relative to `reading_at` into
    /// post-reading charge sum and grace-window per-slot charges.
    pub fn dp_rank_dispatched_charges(
        &self,
        rank: u32,
        reading_at: Instant,
        grace: Duration,
        per_req: u64,
    ) -> (u64, Vec<u64>) {
        self.dp_rank_slots[rank as usize].partition_charges(reading_at, grace, per_req)
    }

    pub fn router_inflight_load(&self) -> usize {
        self.active_requests.load(Ordering::Relaxed)
    }

    /// Number of this worker's currently in-flight requests dispatched at or
    /// after `since`. See [`SlotRegistry::count_acquired_since`].
    pub fn slots_acquired_since(&self, since: Instant) -> usize {
        self.slots.count_acquired_since(since)
    }

    pub(crate) fn slots_dispatched_around(
        &self,
        reading_at: Instant,
        grace: Duration,
    ) -> (u64, u64) {
        self.slots.count_recent(reading_at, grace)
    }

    pub(crate) fn reconcile_decode_slots(
        &self,
        ranks: &[(u32, u64, Instant)],
        grace: Duration,
    ) -> u64 {
        self.slots.reconcile_decode(ranks, grace)
    }

    /// Returns a RAII guard that increments `active_requests` now and
    /// decrements when the guard is dropped.
    pub fn load_guard(&self) -> LoadGuard {
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        LoadGuard {
            active_requests: Arc::clone(&self.active_requests),
            tracked_slot: None,
        }
    }

    /// Returns a load guard that also records when the request was dispatched.
    pub(crate) fn timestamped_load_guard(&self) -> LoadGuard {
        let slot_id = self.slots.claim();
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        LoadGuard {
            active_requests: Arc::clone(&self.active_requests),
            tracked_slot: Some((Arc::clone(&self.slots), slot_id)),
        }
    }

    pub(crate) fn pending_decode_load_guard(&self) -> LoadGuard {
        let slot_id = self.slots.claim_pending(Instant::now());
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        LoadGuard {
            active_requests: Arc::clone(&self.active_requests),
            tracked_slot: Some((Arc::clone(&self.slots), slot_id)),
        }
    }

    #[cfg(test)]
    pub(crate) fn timestamped_load_guard_at(&self, at: Instant) -> LoadGuard {
        let slot_id = self.slots.claim_at(at, 0);
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        LoadGuard {
            active_requests: Arc::clone(&self.active_requests),
            tracked_slot: Some((Arc::clone(&self.slots), slot_id)),
        }
    }

    #[cfg(test)]
    pub(crate) fn decode_dispatch_guard_at(&self, dp_rank: Option<u32>, at: Instant) -> LoadGuard {
        let slot_id = self.slots.claim_entry(SlotClaim {
            at,
            prompt_tokens: 0,
            dp_rank,
            dispatched: true,
        });
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        LoadGuard {
            active_requests: Arc::clone(&self.active_requests),
            tracked_slot: Some((Arc::clone(&self.slots), slot_id)),
        }
    }
}

/// Prefills whose version group has a decode in `decoders` to receive their KV.
pub fn paired_prefills(
    mut prefills: Vec<Arc<Worker>>,
    decoders: &[Arc<Worker>],
) -> Vec<Arc<Worker>> {
    let groups: HashSet<_> = decoders.iter().map(|d| d.version_group()).collect();
    prefills.retain(|p| groups.contains(&p.version_group()));
    prefills
}

impl std::fmt::Debug for Worker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Worker")
            .field("id", &self.id)
            .field("url", &self.url)
            .field("mode", &self.mode())
            .field("protocol", &self.protocol)
            .field("version_group", &self.version_group)
            .field("dp_ranks", &self.dp_ranks())
            .field("router_inflight_load", &self.router_inflight_load())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
    use std::time::Duration;

    #[test]
    fn load_guard_increments_and_decrements() {
        let w = Worker::new(WorkerSpec {
            id: WorkerId("w".into()),
            url: "http://x".into(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        });
        assert_eq!(w.router_inflight_load(), 0);
        let g = w.load_guard();
        assert_eq!(w.router_inflight_load(), 1);
        let g2 = w.load_guard();
        assert_eq!(w.router_inflight_load(), 2);
        drop(g);
        assert_eq!(w.router_inflight_load(), 1);
        drop(g2);
        assert_eq!(w.router_inflight_load(), 0);
    }

    #[test]
    fn plain_load_guard_does_not_track_a_timestamped_slot() {
        let w = test_worker();
        let cutoff = Instant::now() - Duration::from_secs(1);
        let guard = w.load_guard();

        assert_eq!(w.router_inflight_load(), 1);
        assert_eq!(w.slots_acquired_since(cutoff), 0);

        drop(guard);
        assert_eq!(w.router_inflight_load(), 0);
    }

    #[test]
    fn timestamped_load_guard_tracks_and_releases_its_slot() {
        let w = test_worker();
        let cutoff = Instant::now() - Duration::from_secs(1);
        let guard = w.timestamped_load_guard();

        assert_eq!(w.router_inflight_load(), 1);
        assert_eq!(w.slots_acquired_since(cutoff), 1);

        drop(guard);
        assert_eq!(w.router_inflight_load(), 0);
        assert_eq!(w.slots_acquired_since(cutoff), 0);
    }

    #[test]
    fn mode_accessor_round_trips_all_variants() {
        for m in [WorkerMode::Plain, WorkerMode::Prefill, WorkerMode::Decode] {
            let w = Worker::new(WorkerSpec {
                id: WorkerId("w".into()),
                url: "http://x".into(),
                mode: m,
                model_ids: vec![],
                ..Default::default()
            });
            assert_eq!(w.mode(), m);
        }
    }

    #[test]
    fn set_mode_updates_in_place() {
        let w = Worker::new(WorkerSpec {
            id: WorkerId("w".into()),
            url: "http://x".into(),
            mode: WorkerMode::Prefill,
            model_ids: vec![],
            ..Default::default()
        });
        assert_eq!(w.mode(), WorkerMode::Prefill);
        w.set_mode(WorkerMode::Decode);
        assert_eq!(w.mode(), WorkerMode::Decode);
        w.set_mode(WorkerMode::Plain);
        assert_eq!(w.mode(), WorkerMode::Plain);
    }

    #[test]
    fn protocol_is_carried_from_construction() {
        let spec = || WorkerSpec {
            id: WorkerId("w".into()),
            url: "http://x".into(),
            mode: WorkerMode::Plain,
            model_ids: vec![],
            ..Default::default()
        };
        // `new` takes the always-safe default; the resolved protocol reaches a
        // worker only through the constructor the registry uses.
        assert_eq!(Worker::new(spec()).protocol(), WireProtocol::Http1);
        assert_eq!(
            Worker::with_cb_config(spec(), None, WireProtocol::H2c).protocol(),
            WireProtocol::H2c,
        );
    }

    #[test]
    fn bootstrap_port_returns_spec_value_for_prefill() {
        let w = Worker::new(WorkerSpec {
            id: WorkerId("p1".into()),
            url: "http://10.0.0.1:30000".into(),
            mode: WorkerMode::Prefill,
            model_ids: vec![ModelId("m".into())],
            bootstrap_port: Some(8997),
            ..Default::default()
        });
        assert_eq!(w.bootstrap_port(), Some(8997));
    }

    #[test]
    fn bootstrap_port_defaults_to_none() {
        let w = Worker::new(WorkerSpec {
            id: WorkerId("w".into()),
            url: "http://10.0.0.1:30000".into(),
            mode: WorkerMode::Plain,
            model_ids: vec![],
            ..Default::default()
        });
        assert_eq!(w.bootstrap_port(), None);
    }

    #[tokio::test(start_paused = true)]
    async fn portless_prefill_grace_runs_from_joining_its_pool() {
        let prefill = |models: &[&str]| {
            Worker::new(WorkerSpec {
                id: WorkerId("p".into()),
                url: "http://10.0.0.1:30000".into(),
                mode: WorkerMode::Prefill,
                model_ids: models.iter().map(|m| ModelId((*m).into())).collect(),
                ..Default::default()
            })
        };
        let model_less = prefill(&[]);
        tokio::time::advance(BOOTSTRAP_PORT_GRACE).await;
        assert!(!model_less.awaiting_bootstrap_port());
        let mut pooled = prefill(&["m"]);
        pooled.inherit(&model_less);
        assert!(pooled.awaiting_bootstrap_port());
        tokio::time::advance(BOOTSTRAP_PORT_GRACE).await;
        let mut repaired = prefill(&["m"]);
        repaired.inherit(&pooled);
        assert!(!repaired.awaiting_bootstrap_port());
        assert!(repaired.lacks_bootstrap_port());
    }

    #[test]
    fn bootstrap_host_parses_ipv4_from_url() {
        let w = Worker::new(WorkerSpec {
            id: WorkerId("p1".into()),
            url: "http://10.0.0.1:30000".into(),
            mode: WorkerMode::Prefill,
            model_ids: vec![],
            bootstrap_port: Some(8997),
            ..Default::default()
        });
        assert_eq!(w.bootstrap_host(), "10.0.0.1");
    }

    #[test]
    fn bootstrap_host_parses_dns_name_from_url() {
        let w = Worker::new(WorkerSpec {
            id: WorkerId("p1".into()),
            url: "http://prefill-0.svc.cluster.local:30000".into(),
            mode: WorkerMode::Prefill,
            model_ids: vec![],
            bootstrap_port: Some(8997),
            ..Default::default()
        });
        assert_eq!(w.bootstrap_host(), "prefill-0.svc.cluster.local");
    }

    #[test]
    fn bootstrap_host_falls_back_to_localhost_for_unparsable_url() {
        // An empty / invalid URL is not expected from discovery, but the
        // accessor must return a usable string rather than panic — the
        // prefill worker will reject the request body-side if the host
        // really is unreachable.
        let w = Worker::new(WorkerSpec {
            id: WorkerId("p1".into()),
            url: "not a url".into(),
            mode: WorkerMode::Prefill,
            model_ids: vec![],
            bootstrap_port: Some(8997),
            ..Default::default()
        });
        assert_eq!(w.bootstrap_host(), "localhost");
    }

    fn test_worker() -> Worker {
        Worker::new(WorkerSpec {
            id: WorkerId("w".into()),
            url: "http://x".into(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        })
    }

    #[test]
    fn dp_rank_turn_starts_independently_per_worker() {
        let first = test_worker().next_dp_rank_turn();
        assert!((0..4).any(|_| test_worker().next_dp_rank_turn() != first));
    }

    #[test]
    fn slots_acquired_since_excludes_earlier_slots() {
        let w = test_worker();
        let _g_old = w.timestamped_load_guard();
        // A real (small) sleep, not a synthetic `Instant` offset: the slot's
        // acquisition time is captured internally by `claim()`, not
        // injectable, so the ordering guarantee has to come from wall-clock
        // separation wide enough to beat any platform's monotonic-clock
        // resolution.
        std::thread::sleep(Duration::from_millis(5));
        let cutoff = Instant::now();
        let _g_new1 = w.timestamped_load_guard();
        let _g_new2 = w.timestamped_load_guard();
        assert_eq!(w.router_inflight_load(), 3);
        assert_eq!(
            w.slots_acquired_since(cutoff),
            2,
            "only slots claimed at/after cutoff should count"
        );
    }

    #[test]
    fn slots_acquired_since_counts_all_slots_for_a_cutoff_before_every_claim() {
        let w = test_worker();
        let long_ago = Instant::now() - Duration::from_secs(3600);
        let _g1 = w.timestamped_load_guard();
        let _g2 = w.timestamped_load_guard();
        assert_eq!(w.slots_acquired_since(long_ago), 2);
    }

    #[test]
    fn slots_acquired_since_is_zero_for_a_cutoff_after_every_claim() {
        let w = test_worker();
        let _g = w.timestamped_load_guard();
        std::thread::sleep(Duration::from_millis(5));
        let cutoff = Instant::now();
        assert_eq!(w.slots_acquired_since(cutoff), 0);
    }

    #[test]
    fn slot_registry_prunes_old_releases() {
        let reg = SlotRegistry::default();
        let t0 = Instant::now();
        let since = t0 + Duration::from_millis(500);
        {
            let mut released = reg.released.lock().unwrap();
            // Released before `since`: excluded from `count_released_since(since)`.
            SlotRegistry::record_release(&mut released, t0, t0 + Duration::from_millis(200));
            // Acquired before `since` and released after `since`: counted.
            SlotRegistry::record_release(&mut released, t0, t0 + Duration::from_millis(800));
            // Both acquired and released after `since`: excluded to avoid double-subtraction.
            SlotRegistry::record_release(
                &mut released,
                t0 + Duration::from_millis(600),
                t0 + Duration::from_millis(900),
            );
        }
        assert_eq!(reg.count_released_since(since), 1);
        assert_eq!(reg.released.lock().unwrap().len(), 3);

        // Recording a release past the retention window prunes all three older entries.
        {
            let mut released = reg.released.lock().unwrap();
            SlotRegistry::record_release(&mut released, t0, t0 + Duration::from_secs(3));
        }
        assert_eq!(reg.released.lock().unwrap().len(), 1);
        assert_eq!(reg.count_released_since(since), 1);
        assert_eq!(reg.count_released_since(t0 + Duration::from_secs(4)), 0);
    }

    #[test]
    fn reconcile_decode_matches_unranked_dispatches_only_against_later_readings() {
        let grace = Duration::from_millis(500);
        let t0 = Instant::now() + Duration::from_secs(5);
        let t10 = t0 + Duration::from_millis(10);
        let t30 = t0 + Duration::from_millis(30);
        let t40 = t0 + Duration::from_millis(40);

        let w = test_worker();
        let u1 = w.timestamped_load_guard_at(t10);
        let u2 = w.timestamped_load_guard_at(t10);
        assert_eq!(
            w.reconcile_decode_slots(&[(0, 2, t0), (1, 0, t30)], grace),
            4
        );
        assert_eq!(
            w.reconcile_decode_slots(&[(0, 0, t0), (1, 2, t30)], grace),
            2
        );
        drop((u1, u2));

        let d_mid = w.timestamped_load_guard_at(t10);
        let d_post = w.timestamped_load_guard_at(t40);
        assert_eq!(
            w.reconcile_decode_slots(&[(0, 2, t0), (1, 1, t30)], grace),
            4
        );
        drop((d_mid, d_post));

        let old_drain = w.timestamped_load_guard_at(t0 - Duration::from_secs(2));
        let pre1 = w.timestamped_load_guard_at(t0 - Duration::from_millis(10));
        let pre2 = w.timestamped_load_guard_at(t0 - Duration::from_millis(5));
        let pre3 = w.timestamped_load_guard_at(t0 - Duration::from_millis(1));
        let eq = w.timestamped_load_guard_at(t0);
        let post = w.timestamped_load_guard_at(t10);
        assert_eq!(
            w.reconcile_decode_slots(&[(0, 1, t0), (1, 1, t0)], grace),
            5
        );
        drop((old_drain, pre1, pre2, pre3, eq, post));

        let r1 = w.decode_dispatch_guard_at(Some(1), t10);
        let ua = w.timestamped_load_guard_at(t10);
        let ub = w.timestamped_load_guard_at(t10);
        assert_eq!(
            w.reconcile_decode_slots(&[(0, 0, t0), (1, 2, t30)], grace),
            3
        );
        let pending = w.pending_decode_load_guard();
        assert_eq!(
            w.reconcile_decode_slots(&[(0, 0, t0), (1, 2, t30)], grace),
            4
        );
        drop((r1, ua, ub, pending));
    }

    fn worker_with_dp_ranks(dp_ranks: u32) -> Worker {
        let profile = EngineProfile {
            dp_ranks,
            ..WireProtocol::default().into()
        };
        Worker::with_cb_config(
            WorkerSpec {
                id: WorkerId("w".into()),
                url: "http://x".into(),
                mode: WorkerMode::Decode,
                model_ids: vec![ModelId("m".into())],
                ..Default::default()
            },
            None,
            profile,
        )
    }

    #[test]
    fn inherit_preserves_dp_rank_tracking_when_rank_count_matches() {
        let prev = worker_with_dp_ranks(4);
        let cutoff = Instant::now() - Duration::from_secs(1);
        let g1 = prev.dp_rank_guard(1);
        let g2 = prev.dp_rank_timestamped_guard(2);
        let t0 = prev.next_dp_rank_turn();
        assert_eq!(prev.next_dp_rank_turn(), t0.wrapping_add(1));
        assert!(prev.try_prefill_spill(cutoff));
        std::thread::sleep(Duration::from_millis(2));
        let snap = Instant::now();

        let mut next = worker_with_dp_ranks(4);
        next.inherit(&prev);

        assert_eq!(next.dp_ranks(), 4);
        assert_eq!(next.dp_rank_inflight(1), 1);
        assert_eq!(next.dp_rank_inflight(2), 1);
        assert_eq!(next.dp_rank_dispatched_since(2, cutoff), 1);
        assert_eq!(next.next_dp_rank_turn(), t0.wrapping_add(2));
        assert!(!next.try_prefill_spill(cutoff));

        drop(g1);
        drop(g2);
        assert_eq!(next.dp_rank_inflight(1), 0);
        assert_eq!(next.dp_rank_inflight(2), 0);
        assert_eq!(next.dp_rank_dispatched_since(2, cutoff), 0);
        assert_eq!(next.dp_rank_completed_since(2, snap), 1);
    }

    #[test]
    fn inherit_resets_dp_rank_tracking_when_rank_count_changes() {
        let prev = worker_with_dp_ranks(2);
        let _load = prev.load_guard();
        let _rank = prev.dp_rank_guard(0);

        let mut next = worker_with_dp_ranks(4);
        let next_initial_turn = next.dp_rank_turn.load(Ordering::Relaxed);
        prev.dp_rank_turn
            .store(next_initial_turn.wrapping_add(10), Ordering::Relaxed);
        next.inherit(&prev);

        assert_eq!(next.dp_ranks(), 4);
        assert_eq!(next.router_inflight_load(), 1);
        assert_eq!(next.dp_rank_inflight(0), 0);
        assert_eq!(next.dp_rank_inflight(3), 0);
        assert_eq!(next.next_dp_rank_turn(), next_initial_turn);
    }
}
