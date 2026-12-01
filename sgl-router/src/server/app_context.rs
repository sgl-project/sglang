// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::buckets_reorg::BucketResolver;
use crate::config::Config;
use crate::discovery::ModelId;

use crate::policies::buckets::BucketSelector;
use crate::policies::PolicyRegistry;
use crate::proxy::Proxy;
use crate::server::inflight::InflightHttp;
use crate::server::metrics::MetricsRegistry;
use crate::server::routes::chat::Preprocessor;
use crate::state::kv_events::{
    BlockSizeOracle, KvEventIndex, KvIndexMetrics, RadixTreePrefixProvider,
};
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadTable;
use crate::state::load_monitor::router_inflight_load::RouterInflightLoadRegistry;
use crate::tokenizer::TokenizerRegistry;
use crate::workers::control::WorkerControlService;
use crate::workers::{DecodeGate, WorkerRegistry};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// `/readyz` readiness as a one-way door: `NOT_READY -> READY -> DRAINING`,
/// and never backwards. One atomic rather than a pair of bools so the latch is
/// the transition itself — `mark_ready`'s compare-exchange simply cannot
/// succeed from `DRAINING` — instead of an invariant stated in a doc comment
/// and enforced by nobody.
const READINESS_NOT_READY: u8 = 0;
const READINESS_READY: u8 = 1;
const READINESS_DRAINING: u8 = 2;

/// Routing implementation used by the standard chat-completions endpoint.
/// `--chat-routing reorg` builds resolvers with the selected reorg policy.
#[derive(Debug, Default)]
pub enum ChatRouting {
    #[default]
    Legacy,
    Reorg(HashMap<ModelId, BucketResolver>),
}

impl ChatRouting {
    /// Whether the built routing reads request tokens; `legacy` holds the legacy policies.
    pub fn needs_request_tokens(&self, legacy: &PolicyRegistry) -> bool {
        match self {
            Self::Legacy => legacy.needs_request_tokens(),
            Self::Reorg(resolvers) => resolvers.values().any(BucketResolver::needs_request_tokens),
        }
    }
}

pub struct AppContext {
    pub weighted_queue: Option<Arc<crate::server::weighted_queue::WeightedQueue>>,
    pub backend_capacity: Option<Arc<crate::server::backend_capacity::BackendCapacity>>,
    pub config: Config,
    pub preprocessor: Preprocessor,
    pub proxy: Arc<Proxy>,
    pub registry: Arc<WorkerRegistry>,
    pub worker_control: Option<Arc<WorkerControlService>>,
    pub policies: Arc<PolicyRegistry>,
    /// Converts static Bucket configuration into request candidate domains.
    pub bucket_selector: Arc<BucketSelector>,
    /// Select legacy policies or model-specific bucket-first routing.
    pub chat_routing: ChatRouting,
    /// Per-worker active-load bookkeeping shared by the proxy, policies,
    /// timeout janitor, and metrics.
    pub router_inflight_load: Arc<RouterInflightLoadRegistry>,
    pub decode_gate: DecodeGate,
    /// Lightweight Prometheus-format metrics registry served via
    /// `/metrics`. Shared with the edge middleware (requests_total /
    /// responses_total), the chat handler (worker_requests_total), the
    /// active-load registry, policy-specific counters, and PD dispatch.
    pub metrics: Arc<MetricsRegistry>,
    /// Shared Engine LoadStat table; ingress captures one immutable snapshot per request.
    pub engine_reported_load: Arc<EngineReportedLoadTable>,
    pub prefix_index: Option<Arc<dyn sgl_kv_indexer::PrefixIndex>>,
    pub radix_tree_prefix_provider: Option<RadixTreePrefixProvider>,
    /// Local KV tree for `--dp-aware` rank selection, under any policy.
    pub dp_rank_prefix_provider: Option<RadixTreePrefixProvider>,
    pub block_size_oracle: Arc<BlockSizeOracle>,
    /// Read-only handles `/metrics` pulls the KV storage-tier series from on
    /// scrape. `None` when this router maintains no local tree (external
    /// Indexer), where those series would all be a structural zero — see
    /// [`crate::state::kv_events::KvEventIndex::metrics_source`].
    pub kv_metrics: Option<KvIndexMetrics>,
    /// Open HTTP exchanges, on every route. What axum's graceful shutdown
    /// is actually waiting on during the drain — `router_inflight_load` sees only the
    /// proxied subset.
    pub inflight_http: Arc<InflightHttp>,
    /// The local KV-event index; `None` in metadata-only mode, which makes
    /// `/internal/kv_snapshot` a 404. See [`KvEventIndex::snapshot_source`].
    pub kv_index: Option<Arc<KvEventIndex>>,
    readiness: AtomicU8,
}

impl AppContext {
    pub fn new(
        config: Config,
        tokenizers: Arc<TokenizerRegistry>,
        proxy: Arc<Proxy>,
        registry: Arc<WorkerRegistry>,
        policies: Arc<PolicyRegistry>,
    ) -> Self {
        Self::with_router_inflight_load(
            config,
            tokenizers,
            proxy,
            registry,
            policies,
            RouterInflightLoadRegistry::with_defaults(),
        )
    }

    /// Construct an [`AppContext`] with an explicit [`RouterInflightLoadRegistry`].
    /// Production wires the default (5-minute timeout, SystemTimeClock)
    /// via [`Self::new`]; tests that exercise the janitor pass a registry
    /// built with a `MockClock`.
    pub fn with_router_inflight_load(
        config: Config,
        tokenizers: Arc<TokenizerRegistry>,
        proxy: Arc<Proxy>,
        registry: Arc<WorkerRegistry>,
        policies: Arc<PolicyRegistry>,
        router_inflight_load: Arc<RouterInflightLoadRegistry>,
    ) -> Self {
        let metrics = MetricsRegistry::new();
        // Wire the per-worker active-load gauge so `sgl_router_active_load`
        // mirrors the live counter on every register / drop / sweep.
        // Without this, the metric is permanently 0 in production even
        // though the chat handler is faithfully calling `register`.
        router_inflight_load.attach_metrics(Arc::clone(&metrics));
        // The metrics registry is built after the policy registry, so attach
        // it here for policies that emit their own counters.
        policies.attach_metrics(Arc::clone(&metrics));
        let bucket_selector = Arc::new(BucketSelector::new(config.model.bucket_config.clone()));
        let decode_gate = DecodeGate::new(config.proxy.decode_dispatch_limit);
        let queue_config = config
            .server
            .weighted_queue
            .clone()
            .filter(|config| config.mode != crate::server::weighted_queue::QueueMode::Off);
        let engine_reported_load = EngineReportedLoadTable::new();
        let weighted_queue = queue_config.map(|config| {
            crate::server::weighted_queue::WeightedQueue::new(config)
                .expect("validated weighted queue configuration")
        });
        let mut context = Self {
            weighted_queue,
            backend_capacity: None,
            preprocessor: Preprocessor::new(&config.model, tokenizers, Arc::clone(&metrics)),
            config,
            proxy,
            registry,
            worker_control: None,
            policies,
            bucket_selector,
            chat_routing: ChatRouting::Legacy,
            router_inflight_load,
            decode_gate,
            metrics,
            prefix_index: None,
            radix_tree_prefix_provider: None,
            dp_rank_prefix_provider: None,
            block_size_oracle: BlockSizeOracle::new(),
            kv_metrics: None,
            kv_index: None,
            engine_reported_load: Arc::clone(&engine_reported_load),
            inflight_http: InflightHttp::new(),
            readiness: AtomicU8::new(READINESS_NOT_READY),
        };
        context.set_engine_reported_load(engine_reported_load);
        context
    }

    /// Attach the load feed used by worker selection and queued dispatch.
    pub fn set_engine_reported_load(&mut self, load: Arc<EngineReportedLoadTable>) {
        self.engine_reported_load = load;
        self.backend_capacity = self
            .weighted_queue
            .as_ref()
            .and_then(|_| self.config.server.weighted_queue.as_ref()?.backend.clone())
            .map(|config| {
                crate::server::backend_capacity::BackendCapacity::new(
                    config,
                    Arc::clone(&self.registry),
                    Arc::clone(&self.engine_reported_load),
                )
            });
    }

    /// Include ingress queueing in every admission, retry, and dispatch wait.
    /// Without weighted admission, retain the existing stale-request budget.
    pub(crate) fn request_budget(&self) -> std::time::Duration {
        let stale = self.router_inflight_load.stale_request_timeout();
        if self.weighted_queue.is_some() {
            self.proxy.request_timeout.min(stale)
        } else {
            stale
        }
    }

    /// Readiness conditions 3 and 4, via
    /// [`BootstrapTracker::admit_ready`](crate::state::kv_events::BootstrapTracker::admit_ready).
    /// Always true when this router holds no KV index.
    pub fn kv_bootstrap_admit_ready(&self) -> bool {
        self.kv_index
            .as_ref()
            .is_none_or(|idx| idx.bootstrap().admit_ready())
    }

    /// Report bootstrap as finished, unless the pod has already begun draining.
    /// The `DRAINING` state is a one-way door (see [`Self::mark_not_ready`]),
    /// and a compare-exchange is what enforces it: a plain store would let any
    /// later caller — a re-initialization path, a discovery-recovery hook —
    /// flip `/readyz` back to 200 seconds before the listener closes, re-arming
    /// the rolling-update race the drain exists to close.
    pub fn mark_ready(&self) {
        // Relaxed: this flag does not synchronize other state; readers only
        // care about eventual visibility, not happens-before with surrounding
        // ops. Failure means the state was already READY or is DRAINING —
        // correct in both cases, so the result is deliberately discarded.
        let _ = self.readiness.compare_exchange(
            READINESS_NOT_READY,
            READINESS_READY,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }

    /// Flip `/readyz` to 503, permanently. Called at the start of the SIGTERM
    /// drain so probes and any probe-driven load balancer see this pod as
    /// not-ready while the endpoint removal (triggered by the pod's
    /// `deletionTimestamp`, not by this flip) propagates. See
    /// [`crate::server::shutdown::drain_for_termination`] for which mechanism
    /// the pause is sized for.
    ///
    /// Not the inverse of [`mark_ready`](Self::mark_ready): this transition
    /// cannot be undone, because the process it announces cannot be either.
    pub fn mark_not_ready(&self) {
        if let Some(queue) = &self.weighted_queue {
            queue.close();
        }
        self.readiness.store(READINESS_DRAINING, Ordering::Relaxed);
    }

    /// Whether bootstrap finished — only ONE term of the `/readyz` predicate,
    /// which also requires a non-empty worker registry (see
    /// `server::routes::health::readyz`).
    pub fn is_ready(&self) -> bool {
        self.readiness.load(Ordering::Relaxed) == READINESS_READY
    }

    #[cfg(test)]
    pub fn stub() -> Self {
        let config = Config {
            server: crate::config::ServerConfig {
                host: "x".into(),
                port: 0,
                ..Default::default()
            },
            observability: Default::default(),
            model: crate::config::ModelConfig {
                aliases: Vec::new(),
                id: "stub-model".into(),
                tokenizer_path: Some("stub".into()),
                disable_input_ids_forwarding: false,
                tokenizer: Default::default(),
                policy: crate::config::PolicyKind::RoundRobin,
                decode_policy: Default::default(),
                dp_aware: false,
                dp_rank_policy: Default::default(),
                decode_dp_rank_policy: None,
                bucket_config: None,
                reorg_buckets: None,
                reorg_admission: Default::default(),
                circuit_breaker: None,
                cache_aware: None,
                sticky: None,
                affinity: None,
                fused: None,
                eligibility: None,
                sampling_overrides: Default::default(),
                default_chat_template_kwargs: Default::default(),
            },
            discovery: crate::config::DiscoveryBackend::StaticUrls(
                crate::config::StaticUrlsDiscoveryConfig {
                    urls: vec!["http://placeholder:0".into()],
                },
            ),
            proxy: crate::config::ProxyConfig::default(),
            router_inflight_load: crate::config::InflightLoadConfig::default(),
        };
        let metrics = MetricsRegistry::new();
        Self {
            weighted_queue: None,
            backend_capacity: None,
            preprocessor: Preprocessor::new(
                &config.model,
                Arc::new(TokenizerRegistry::default()),
                Arc::clone(&metrics),
            ),
            config,
            proxy: Arc::new(Proxy::new(std::time::Duration::from_secs(60)).expect("stub proxy")),
            registry: Arc::new(WorkerRegistry::default()),
            worker_control: None,
            policies: Arc::new(PolicyRegistry::default()),
            bucket_selector: Arc::new(BucketSelector::new(None)),
            chat_routing: ChatRouting::Legacy,
            router_inflight_load: RouterInflightLoadRegistry::with_defaults(),
            decode_gate: DecodeGate::new(None),
            metrics,
            prefix_index: None,
            radix_tree_prefix_provider: None,
            dp_rank_prefix_provider: None,
            block_size_oracle: BlockSizeOracle::new(),
            kv_metrics: None,
            kv_index: None,
            engine_reported_load: EngineReportedLoadTable::new(),
            inflight_http: InflightHttp::new(),
            readiness: AtomicU8::new(READINESS_NOT_READY),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_not_ready_flips_readiness_back_off() {
        let ctx = AppContext::stub();
        // stub starts not-ready; mark_ready is the readiness on-switch.
        ctx.mark_ready();
        assert!(ctx.is_ready(), "mark_ready must report ready");
        // The SIGTERM drain path needs the inverse so /readyz can flip to 503
        // before the server stops accepting.
        ctx.mark_not_ready();
        assert!(
            !ctx.is_ready(),
            "mark_not_ready must flip readiness back off",
        );
    }

    /// The safety-critical direction. A `mark_ready` reaching a draining pod
    /// would put `/readyz` back to 200 with the listener seconds from closing,
    /// silently re-arming the rolling-update race — so the latch is tested,
    /// not just documented.
    #[test]
    fn readiness_does_not_come_back_once_draining() {
        let ctx = AppContext::stub();
        ctx.mark_ready();
        ctx.mark_not_ready();

        ctx.mark_ready();
        assert!(
            !ctx.is_ready(),
            "mark_ready must not re-ready a pod that has begun draining",
        );
    }

    /// `mark_ready` is idempotent: the compare-exchange failing because the
    /// state is already READY must not be mistaken for the draining case.
    #[test]
    fn mark_ready_is_idempotent() {
        let ctx = AppContext::stub();
        ctx.mark_ready();
        ctx.mark_ready();
        assert!(
            ctx.is_ready(),
            "a second mark_ready must keep the pod ready"
        );
    }
}
