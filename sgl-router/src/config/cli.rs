// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Grouped CLI options and conversion into a validated [`Config`].

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::Parser;
use reqwest::header::HeaderValue;
use std::num::NonZeroU32;

use crate::config::sampling::{parse_sampling_overrides, ConflictPolicy};
use crate::config::types::is_selector_empty;
use crate::config::{
    default_cb_cool_down, default_cb_threshold, default_host, default_port,
    default_proxy_request_timeout_secs, default_shutdown_drain_secs,
    default_stale_request_timeout_secs, resolve_mode, AffinityConfig, AffinityMode, BalancedBy,
    CacheAwareConfig, CachePrefixProvider, ChatRoutingKind, CircuitBreakerConfig, Config,
    DecodePolicyKind, DiscoveryBackend, DpRankPolicy, EligibilityConfig, FilterKind, FusedTerm,
    InflightLoadConfig, K8sDiscoveryConfig, K8sDiscoveryMode, KvIndexerEndpointConfig, LogFormat,
    MmPrefetchConfig, ModelConfig, ObservabilityConfig, OtlpProtocol, PolicyKind, ProxyConfig,
    ServerConfig, SessionAffinityMode, StaticUrlsDiscoveryConfig, StickyConfig, StickyFallbackKind,
    TokenizerBackend, TokenizerConfig, TraceConfig, TraceLevel, DEFAULT_FUSE,
    DEFAULT_KV_BOOTSTRAP_FETCH_TIMEOUT_CAP_MS, DEFAULT_KV_BOOTSTRAP_TIMEOUT_MS,
};
use crate::policies_reorg::admission::AdmissionLimits;
use crate::policies_reorg::factory::AffinitySpec;

const DEFAULT_KV_INDEXER_QUERY_TIMEOUT_MS: u64 = 100;
const DEFAULT_KV_INDEXER_QUERY_MAX_INFLIGHT: usize = sgl_kv_indexer::DEFAULT_QUERY_MAX_INFLIGHT;

#[derive(Parser, Debug)]
#[command(
    name = "sgl-router",
    version,
    about = "Slim KV-aware OpenAI-compatible router for SGLang workers",
    after_help = "Examples:\n  sgl-router --model-id Qwen/Qwen3-0.6B --worker-urls http://localhost:30001\n  sgl-router --model-id Qwen/Qwen3-0.6B --service-discovery --selector app=sglang\n\nWorker URLs are optional; omit discovery options to manage workers through the Worker API. Policy-specific options name their required policy in the descriptions."
)]
pub struct Cli {
    #[command(flatten, next_help_heading = "Model, tokenizer and sampling")]
    pub model: ModelArgs,
    #[command(flatten, next_help_heading = "Server, timeouts and logging")]
    pub server: ServerArgs,
    #[command(
        flatten,
        next_help_heading = "Worker discovery (static URLs or Kubernetes)"
    )]
    pub discovery: DiscoveryArgs,
    #[command(
        flatten,
        next_help_heading = "Routing policies, admission and circuit breaker"
    )]
    pub routing: RoutingArgs,
    #[command(
        flatten,
        next_help_heading = "Cache-aware routing (--policy cache_aware)"
    )]
    pub cache: CacheArgs,
    #[command(
        flatten,
        next_help_heading = "Session affinity, sticky routing and pressure guards"
    )]
    pub affinity: AffinityArgs,
}

#[derive(clap::Args, Debug)]
pub struct ModelArgs {
    /// Model id this router serves (the OpenAI `model` field).
    #[arg(long)]
    pub model_id: String,

    /// Extra `model` value rewritten to --model-id in the forwarded body (repeatable),
    /// preserving a LoRA suffix. /v1/models lists only --model-id.
    #[arg(long = "model-alias", value_name = "MODEL")]
    pub model_alias: Vec<String>,

    /// Local tokenizer.json or HuggingFace repo id. Defaults to --model-id; honors HF_TOKEN / HF_HOME.
    #[arg(long)]
    pub tokenizer_path: Option<String>,

    /// Skip loading a tokenizer; workers tokenize requests. Load-only policies only:
    /// cache-aware routing, prefix-cache terms or filters, and length buckets require one.
    #[arg(long, conflicts_with = "tokenizer_path")]
    pub no_tokenizer: bool,

    /// Disable generated input_ids; workers tokenize messages, while routing still renders locally.
    /// Use for worker parser/template overrides or template stop strings.
    #[arg(long)]
    pub disable_input_ids_forwarding: bool,

    /// Encode backend for router tokenization. fast uses fastokens for encoding and HF for
    /// decoding, falling back to hf when fastokens cannot load the tokenizer.
    #[arg(long, value_enum, default_value = "hf", value_name = "BACKEND")]
    pub tokenizer_backend: TokenizerBackend,

    /// L1 prefix-tokenization cache budget in MiB; 0 disables it. Reuses the tokens of a
    /// previously encoded prompt up to its deepest shared special-token boundary, so a
    /// multi-turn chat encodes only its new turns.
    #[arg(long, default_value_t = 0, value_name = "MB")]
    pub tokenizer_l1_cache_mb: usize,

    /// Same as SGLang's --default-chat-template-kwargs; must match the workers.
    #[arg(long, value_name = "JSON")]
    pub default_chat_template_kwargs: Option<String>,

    /// Fleet sampling defaults as JSON, e.g. {"temperature": 1, "top_p": 0.95}.
    /// Accepts temperature, top_p, top_k, min_p, repetition_penalty,
    /// frequency_penalty, presence_penalty, and n. Numeric values fill absent
    /// fields; {"min": LO, "max": HI} bands only constrain supplied values
    /// and require reject mode. See REFERENCE.md for domains and null handling.
    #[arg(long, value_name = "JSON")]
    pub override_sampling_params: Option<String>,

    /// How to handle sampling values that differ from configured defaults:
    /// reject returns 400 before admission; allow forwards the client value.
    /// Defaults to reject. Requires --override-sampling-params.
    #[arg(
        long,
        value_enum,
        value_name = "MODE",
        requires = "override_sampling_params"
    )]
    pub sampling_param_conflict: Option<ConflictPolicy>,
}

#[derive(clap::Args, Debug)]
pub struct ServerArgs {
    /// Address to bind the HTTP server to.
    #[arg(long, default_value_t = default_host())]
    pub host: String,

    /// Port to bind the HTTP server to.
    #[arg(long, default_value_t = default_port())]
    pub port: u16,

    /// Port for the native gRPC server (`sglang.api.v1.SglangService`, which
    /// engines serve with `--grpc-port`); requests reach engines over their gRPC port.
    #[arg(long)]
    pub grpc_port: Option<u16>,

    /// Require the router to lower OpenAI generation requests to /generate locally.
    /// Reject requests that would otherwise be sent to a worker's OpenAI route.
    #[arg(long)]
    pub strict_openai_lowering: bool,

    /// Keep serving after SIGTERM with /readyz returning 503 before stopping accepts.
    /// Leave time in the pod grace period for in-flight requests; cover readiness
    /// probe failureThreshold * periodSeconds when probe-driven. 0 disables the pause.
    #[arg(long, default_value_t = default_shutdown_drain_secs())]
    pub shutdown_drain_secs: u64,

    /// Pod terminationGracePeriodSeconds for the startup drain-budget check.
    /// Omitting this assumes 30 seconds; this flag does not change the pod spec.
    #[arg(long)]
    pub termination_grace_secs: Option<u64>,

    /// API key the router sends on its own requests to workers (`/server_info`,
    /// `/model_info`). Set it to the engines' `--api-key`.
    #[arg(long)]
    pub worker_api_key: Option<String>,

    /// API key required by Worker management mutation endpoints.
    #[arg(long)]
    pub worker_management_api_key: Option<String>,

    /// Upstream timeout in seconds: the whole response of a non-streaming request,
    /// the response headers of a streaming one. SGLang's chat endpoint sends those
    /// headers with the first token, so for streaming chat this bounds time to
    /// first token, queueing included. Must be greater than zero.
    #[arg(long, default_value_t = default_proxy_request_timeout_secs())]
    pub request_timeout_secs: u64,
    /// Maximum silence between upstream stream chunks, in seconds.
    #[arg(long, default_value_t = ProxyConfig::default().stream_idle_timeout_secs)]
    pub stream_idle_timeout_secs: u64,

    /// Dispatch attempts per request, including the first. A request that fails
    /// before any response reaches the client (transport error, 5xx, 429) is
    /// retried on a worker it has not tried yet. 1 disables retries.
    #[arg(long, default_value_t = ProxyConfig::default().max_attempts)]
    pub retry_max_attempts: NonZeroU32,
    /// Backoff before the first retry, in milliseconds; doubles per retry, with
    /// jitter. 0 retries immediately.
    #[arg(long, default_value_t = ProxyConfig::default().initial_backoff_ms)]
    pub retry_initial_backoff_ms: u64,
    /// Upper bound on the backoff between retries, in milliseconds.
    #[arg(long, default_value_t = ProxyConfig::default().max_backoff_ms)]
    pub retry_max_backoff_ms: u64,
    /// PD: return decode's stream only once prefill completes.
    #[arg(long)]
    pub pd_stream_after_prefill: bool,

    /// PD: answer a chat, completions or generate request for at most one
    /// token (one sample, one prompt) on the prefill engine alone, with no
    /// decode and no KV transfer. A prefill whose /server_info does not report
    /// `prefill_answers_alone` keeps the normal prefill and decode path.
    #[arg(long)]
    pub pd_one_token_on_prefill_only: bool,

    /// PD: at most N requests per prefill DP rank go to decode before their
    /// first token; the rest wait and get their decode DP rank when sent.
    /// Needs prefill engines with --optimistic-prefill-attempts above 0 or
    /// --disaggregation-decode-allocation-policy set to prefill_complete, prefill_start
    /// or just_in_time.
    #[arg(long)]
    pub decode_dispatch_limit: Option<NonZeroU32>,

    /// Do not prefetch chat images in the router. By default the router
    /// downloads every http(s) `image_url` of a chat request once, rewrites it
    /// to a `data:` URL and sends that body to every engine (prefill and decode
    /// in PD), so the engines do not download it themselves. It applies the
    /// media URL policy that every engine of the model reports, and prefetches
    /// nothing while they report none or disagree. An image that cannot be
    /// loaded answers the request 400 before dispatch.
    #[arg(long)]
    pub disable_mm_prefetch: bool,
    /// Seconds for one image download attempt: connect, headers and body.
    #[arg(long, default_value_t = MmPrefetchConfig::default().timeout_secs)]
    pub mm_prefetch_timeout_secs: u64,
    /// Extra download attempts after the first, each on a new connection, for
    /// connection, timeout and body errors and HTTP 5xx, 408 and 429.
    #[arg(long, default_value_t = MmPrefetchConfig::default().retries)]
    pub mm_prefetch_retries: u32,
    /// Largest image, in bytes, the router downloads; a larger one answers 400.
    #[arg(long, default_value_t = MmPrefetchConfig::default().max_image_bytes)]
    pub mm_prefetch_max_image_bytes: u64,
    /// Largest total of image bytes in one request, counted once per
    /// reference; a larger total answers 400.
    #[arg(long, default_value_t = MmPrefetchConfig::default().max_request_bytes)]
    pub mm_prefetch_max_request_bytes: u64,
    /// Most images one request may make the router download (cache hits do
    /// not count); more answers 400.
    #[arg(long, default_value_t = MmPrefetchConfig::default().max_images)]
    pub mm_prefetch_max_images: usize,
    /// Parallel image downloads per request.
    #[arg(long, default_value_t = MmPrefetchConfig::default().concurrency)]
    pub mm_prefetch_concurrency: usize,
    /// Image downloads in flight across the router. One image host may hold at
    /// most a quarter of them, so a slow host cannot stall the others.
    #[arg(long, default_value_t = MmPrefetchConfig::default().global_concurrency)]
    pub mm_prefetch_global_concurrency: usize,
    /// Seconds for the whole prefetch of one request: waiting for download
    /// slots, every attempt and backoff. Past it the request answers 400.
    #[arg(long, default_value_t = MmPrefetchConfig::default().total_timeout_secs)]
    pub mm_prefetch_total_timeout_secs: u64,
    /// Byte budget for cached base64 data URLs and keys. Leave extra memory
    /// for cache metadata, concurrent downloads and rewritten request bodies.
    /// Set to 0 to disable caching while keeping prefetch enabled.
    #[arg(long, default_value_t = MmPrefetchConfig::default().cache_bytes)]
    pub mm_prefetch_cache_bytes: u64,
    /// Seconds a cached image is served.
    #[arg(long, default_value_t = MmPrefetchConfig::default().cache_ttl_secs)]
    pub mm_prefetch_cache_ttl_secs: u64,

    /// Maximum in-flight request lifetime in seconds, including streaming responses.
    /// Expiry returns 504 `stale_request_expired` before response headers are sent;
    /// after streaming starts, it aborts the body without changing the HTTP status.
    #[arg(long, default_value_t = default_stale_request_timeout_secs())]
    pub stale_request_timeout_secs: u64,

    /// Default tracing level (overridden by `RUST_LOG`).
    #[arg(long, default_value = "info")]
    pub log_level: String,

    /// Log output format.
    #[arg(long, value_enum, default_value = "text")]
    pub log_format: LogFormat,

    /// Export the router's request spans to an OpenTelemetry collector over
    /// OTLP gRPC or OTLP/HTTP, continuing the W3C trace context of inbound
    /// requests.
    #[arg(long)]
    pub enable_trace: bool,

    /// OTLP endpoint for exported spans, e.g. `http://otel-collector:4317` for
    /// gRPC or `http://otel-collector:4318/v1/traces` for OTLP/HTTP. An
    /// `https://` endpoint is TLS. Unset, the exporter reads
    /// `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, then `OTEL_EXPORTER_OTLP_ENDPOINT`,
    /// then defaults to `http://localhost:4317` for gRPC and
    /// `http://localhost:4318/v1/traces` for OTLP/HTTP.
    #[arg(long)]
    pub otlp_traces_endpoint: Option<String>,

    /// Fraction of requests whose spans are exported, from 0.0 to 1.0. A request
    /// whose inbound trace context was sampled is always exported. Unset, the
    /// sampler comes from `OTEL_TRACES_SAMPLER` / `OTEL_TRACES_SAMPLER_ARG`.
    #[arg(long)]
    pub trace_sampler_ratio: Option<f64>,

    /// How much of a request's handling is traced, from 0 to 3: 0 traces
    /// nothing; 1 the request and its calls to the workers; 2 the routing stages
    /// as well, which are preparing the request, selecting the workers, looking
    /// up the cached prefix and aborting a request; 3 the conversions between
    /// API formats as well. Unset, the level comes from `SGLANG_TRACE_LEVEL`
    /// (blank or invalid values are taken as unset, as the engine takes them)
    /// and then defaults to 3.
    #[arg(long, value_parser = parse_trace_level)]
    pub trace_level: Option<TraceLevel>,

    /// Transport for exported spans. Unset, it comes from
    /// `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`, then
    /// `OTEL_EXPORTER_OTLP_PROTOCOL`, and defaults to `grpc`.
    #[arg(long, value_enum)]
    pub otlp_traces_protocol: Option<OtlpProtocol>,
}

fn parse_trace_level(raw: &str) -> Result<TraceLevel, String> {
    TraceLevel::parse(raw)
        .ok_or_else(|| format!("invalid trace level '{raw}': expected 0, 1, 2 or 3"))
}

/// `SGLANG_TRACE_LEVEL`, read as the engine reads it: a blank or invalid
/// value is taken as unset, so an environment the engine tolerates never
/// stops the router from starting. `--trace-level` stays strict, because a
/// flag is typed on purpose.
fn trace_level_from_env() -> Option<TraceLevel> {
    env_trace_level(std::env::var(TraceLevel::ENV).ok()?)
}

fn env_trace_level(raw: String) -> Option<TraceLevel> {
    if raw.trim().is_empty() {
        return None;
    }
    let level = TraceLevel::parse(&raw);
    if level.is_none() {
        eprintln!(
            "warning: ignoring {}='{raw}': expected 0, 1, 2 or 3",
            TraceLevel::ENV
        );
    }
    level
}

impl ServerArgs {
    pub fn trace_config(&self) -> TraceConfig {
        TraceConfig {
            enable_trace: self.enable_trace,
            otlp_traces_endpoint: self.otlp_traces_endpoint.clone(),
            trace_sampler_ratio: self.trace_sampler_ratio,
            trace_level: self.trace_level.or_else(trace_level_from_env),
            otlp_traces_protocol: self.otlp_traces_protocol,
        }
    }
}

#[derive(clap::Args, Debug)]
pub struct DiscoveryArgs {
    /// Static worker URLs, space-separated or repeated. Conflicts with --service-discovery.
    #[arg(long, num_args = 1..)]
    pub worker_urls: Vec<String>,

    /// Enable Kubernetes EndpointSlice discovery.
    #[arg(long)]
    pub service_discovery: bool,

    /// Namespace to watch. Unset/empty watches all namespaces (requires
    /// cluster-wide RBAC).
    #[arg(long)]
    pub service_discovery_namespace: Option<String>,

    /// Name of the Service port that carries the worker API, e.g. `http`.
    /// A slice with a single port uses it whatever its name; a slice with
    /// several ports and none of this name registers no workers. Unset takes
    /// the first port of each EndpointSlice (30000 if it has none); the
    /// EndpointSlice controller orders ports by hash, so set this when a
    /// worker Service has more than one port.
    #[arg(long)]
    pub service_discovery_port_name: Option<String>,

    /// Plain-mode label selector terms, AND-joined; Kubernetes selector grammar.
    /// Mutually exclusive with --prefill-selector and --decode-selector.
    #[arg(long, num_args = 1..)]
    pub selector: Vec<String>,

    /// Prefill equality selector terms (key=value or key==value). Requires --decode-selector.
    #[arg(long, num_args = 1..)]
    pub prefill_selector: Vec<String>,

    /// Decode equality selector terms (key=value or key==value). Requires --prefill-selector.
    #[arg(long, num_args = 1..)]
    pub decode_selector: Vec<String>,

    /// Label selector matching the EndpointSlices of this router's OWN Service
    /// (the Service's labels, not the pods'), so a booting replica can find
    /// siblings to pull a cache-aware tree snapshot from, e.g.
    /// `kubernetes.io/service-name=sgl-router`. Unset disables peer bootstrap
    /// and every replica starts cold.
    #[arg(long)]
    pub kv_peer_selector: Option<String>,
    /// EndpointSlice label key whose value is a worker's PD version group; a
    /// prefill worker is paired only with decode workers of the same group.
    /// Requires --prefill-selector and --decode-selector.
    #[arg(long)]
    pub pd_version_group_label: Option<String>,
}

#[derive(clap::Args, Debug)]
pub struct RoutingArgs {
    /// Worker selection path. The default is the bucket routing ARCHITECTURE.md
    /// describes; `legacy` keeps the pre-bucket policies (round_robin, random,
    /// load_based, fused_score, score_policy, sticky) and their flags.
    #[arg(long, value_enum, default_value = "reorg")]
    pub chat_routing: ChatRoutingKind,

    /// Routing policy; defaults to power_of_two (round_robin with --chat-routing legacy).
    #[arg(
        long,
        value_enum,
        default_value = "power_of_two",
        default_value_if("chat_routing", "legacy", "round_robin")
    )]
    pub policy: PolicyKind,

    /// Policy used to select decode workers for PD requests.
    #[arg(long, value_enum, default_value = "power_of_two")]
    pub decode_policy: DecodePolicyKind,

    /// Also pick the DP rank inside each selected multi-rank worker.
    #[arg(long)]
    pub dp_aware: bool,

    /// How --dp-aware picks a rank that no routing key or cached prefix decides.
    /// Defaults to least_in_flight; least_tokens needs the engine's
    /// --load-publish-endpoint feed. In PD mode this is the prefill rank; the
    /// decode rank follows --decode-dp-rank-policy.
    #[arg(long, value_enum, requires = "dp_aware")]
    pub dp_rank_policy: Option<DpRankPolicy>,

    /// How --dp-aware picks the PD decode rank, which no routing key or cached
    /// prefix ever decides. Defaults to --dp-rank-policy.
    #[arg(long, value_enum, requires = "dp_aware")]
    pub decode_dp_rank_policy: Option<DpRankPolicy>,

    /// Static bucket configuration JSON in the ARCHITECTURE.md schema; the
    /// legacy schema with --chat-routing legacy. Omit for the default buckets.
    #[arg(long)]
    pub bucket_config: Option<String>,

    /// Weighted scoring terms, e.g. prefix_cache=2.0,load_based=0.3.
    /// Defaults to prefix_cache,load_based for score_policy or fused_score.
    /// Requires --policy score_policy or fused_score. Omitted weights use each term's default.
    #[arg(long, value_delimiter = ',')]
    pub fuse: Vec<FusedTerm>,

    /// Ordered hard constraints applied before policy selection.
    #[arg(long, value_delimiter = ',')]
    pub filter: Vec<FilterKind>,

    /// Router-local in-flight limit: for `--filter overloaded`, or reorg admission.
    /// `--max-in-flight` is still accepted as an alias.
    #[arg(long, visible_alias = "max-in-flight")]
    pub max_inflight_requests: Option<usize>,

    /// Reorg admission: reject an engine whose KV tokens have reached this share
    /// of its reported capacity, in (0, 1].
    #[arg(long)]
    pub max_kv_usage: Option<f64>,

    /// Reorg admission: reject an engine whose running requests have reached this
    /// share of its reported capacity, in (0, 1].
    #[arg(long)]
    pub max_running_usage: Option<f64>,

    /// Reorg admission: reject an engine reporting this many waiting requests.
    #[arg(long)]
    pub max_waiting_requests: Option<u64>,

    /// Reorg admission: reject an engine reporting this many waiting uncached tokens.
    #[arg(long)]
    pub max_pending_prefill_tokens: Option<u64>,

    /// Minimum cached prompt share for `--filter prefix_cache`.
    #[arg(long)]
    pub prefix_cache_min_share: Option<f32>,

    /// Consecutive upstream failures before a worker's circuit breaker opens; must be positive.
    #[arg(long, default_value_t = default_cb_threshold())]
    pub cb_threshold: NonZeroU32,

    /// Seconds an open circuit breaker waits before letting a probe request through.
    #[arg(long, default_value_t = default_cb_cool_down())]
    pub cb_cool_down_secs: u64,

    /// Turn off the per-worker circuit breaker. Under `--worker-urls` nothing else takes
    /// a dead or hung worker out of routing.
    #[arg(long, conflicts_with_all = ["cb_threshold", "cb_cool_down_secs"])]
    pub disable_circuit_breaker: bool,
}

#[derive(clap::Args, Debug)]
pub struct CacheArgs {
    /// Prefix-match source: indexer when --kv-indexer-endpoint is set, otherwise radix_tree.
    #[arg(long, value_enum)]
    pub cache_prefix_provider: Option<CachePrefixProvider>,

    /// Credit a worker with a prompt's prefix for this many milliseconds after
    /// routing it there, before the engine's KV events confirm it, so a burst
    /// sharing a cold prefix lands together. Requires the radix_tree provider.
    #[arg(long)]
    pub cache_pending_prefix_ttl_ms: Option<u64>,

    /// Max requests one pending stake may attract within its TTL. Past the
    /// cap the stake is ignored: the request is routed as if it did not
    /// exist, by its confirmed KV-event matches or else by the load policy,
    /// so a burst sharing a cold prefix stops piling onto one worker.
    /// 0 (default) leaves it unbounded. Requires --cache-pending-prefix-ttl-ms.
    #[arg(long)]
    pub cache_pending_prefix_max_followers: Option<u64>,

    /// Remember where each chat with images was routed, and on its next turns
    /// prefer that worker and DP rank, for this many milliseconds after its last
    /// turn. KV events confirm such a chat only up to its first image (the engine
    /// derives image token ids from pixels the router never sees), so without
    /// this its later turns tie on the shared prefix and scatter by load. A
    /// remembered placement counts only where it is deeper than every confirmed
    /// match. Without one (another replica routed the previous turn), the tied
    /// workers are ordered by a rendezvous hash of the conversation, so every
    /// replica picks the same one; that preference is worth one block, within
    /// --cache-switch-margin-tokens, so the pressure guard still overrides it
    /// for a materially more loaded worker. A chat with a remembered placement
    /// is exempt from --cache-affinity-min-matched-tokens (it counts prompt
    /// tokens only, none of the image's KV), its tied peers included, so short
    /// image chats keep their worker and the pressure guard keeps an
    /// alternative; the match-ratio floor still applies. Under --dp-aware the
    /// remembered rank is preferred the same way, and the rendezvous rank only
    /// breaks a tie among equally loaded ranks. 0 or unset disables it.
    /// Requires the radix_tree provider.
    #[arg(long)]
    pub cache_media_affinity_ttl_ms: Option<u64>,

    /// Confirmed-first pending prefixes: a stake counts only where it is
    /// strictly deeper than the confirmed KV-event match, and the pending
    /// store is consulted and staked only while the confirmed match covers
    /// less than this share of the prompt (above 0, at most 1; 1 = always
    /// consult; to switch the tier off, unset the TTL instead). A
    /// warm turn routes on its confirmed history and pays nothing for the
    /// tier. Unset keeps the original behavior: pending depths merge with the
    /// confirmed ones by maximum on every request. Requires
    /// --cache-pending-prefix-ttl-ms; 0.5 is a good starting point.
    #[arg(long)]
    pub cache_pending_prefix_consult_below: Option<f64>,

    /// External KV indexer gRPC endpoint used as the authoritative cache signal.
    /// Needs an explicit scheme, e.g. `http://10.0.0.1:50051`.
    #[arg(long)]
    pub kv_indexer_endpoint: Option<String>,

    /// KV Indexer query timeout in milliseconds. Requires
    /// `--kv-indexer-endpoint`; defaults to 100.
    #[arg(long)]
    pub kv_indexer_query_timeout_ms: Option<u64>,

    /// Maximum concurrent KV Indexer queries issued by this Router. Requires
    /// `--kv-indexer-endpoint`; defaults to 32.
    #[arg(long)]
    pub kv_indexer_query_max_inflight: Option<usize>,

    /// Peer-bootstrap deadline in milliseconds. Requires --kv-peer-selector.
    /// Defaults to 600000 (10 minutes).
    #[arg(long)]
    pub kv_bootstrap_timeout_ms: Option<u64>,

    /// Cap on one peer-snapshot fetch in milliseconds; raise it when one
    /// snapshot transfer + decode outgrows it. Requires --kv-peer-selector.
    /// Defaults to 300000; at least 30000.
    #[arg(long)]
    pub kv_bootstrap_fetch_timeout_cap_ms: Option<u64>,

    /// Hold `/readyz` at 503 when siblings were found but their tree could not
    /// be pulled. The hold is bounded at max(3x --kv-bootstrap-timeout-ms,
    /// 60s) and nothing re-sweeps during it, so it delays a failed seed's
    /// replica rather than keeping it out for good. Requires --kv-peer-selector.
    #[arg(long)]
    pub kv_bootstrap_seed_required: bool,

    /// Minimum cache-hit tokens for a candidate. Defaults to 1024.
    #[arg(long)]
    pub cache_affinity_min_matched_tokens: Option<u64>,

    /// Minimum cache-hit ratio for a candidate. Unset by default.
    #[arg(long)]
    pub cache_affinity_min_match_ratio: Option<f64>,

    /// Minimum number of cache candidates to try. Defaults to 8.
    #[arg(long)]
    pub cache_candidate_min_workers: Option<usize>,

    /// Fraction of healthy prefill workers considered as cache candidates. Defaults to 0.05.
    #[arg(long)]
    pub cache_candidate_ratio: Option<f64>,

    /// Maximum number of cache candidates to try. Defaults to 32.
    #[arg(long)]
    pub cache_candidate_max_workers: Option<usize>,

    /// Maximum uncached-work difference that pressure may override. Defaults to 1024 tokens.
    #[arg(long)]
    pub cache_switch_margin_tokens: Option<u64>,

    /// Divert cache-affine requests when an engine queue reaches this limit.
    /// Prefer another prefix owner, then the least-loaded worker. Missing fresh
    /// queue data leaves affinity intact. Unset disables; scale with engine --dp-size.
    #[arg(long)]
    pub worker_queue_limit: Option<u64>,

    /// Keep the least-pressured prefix owner when the queue gate rejects all
    /// admitted cache candidates and no worker has a fresh queue below this floor.
    /// Requires --worker-queue-limit; must be positive and at most that limit.
    /// Unset disables; scale with engine --dp-size.
    #[arg(long)]
    pub saturation_queue_floor: Option<u64>,

    /// Min-load fallback sample size. Defaults to 2; requires --policy cache_aware.
    /// Values at least the pool size choose the exact minimum with random ties.
    /// A value of 1 draws uniformly with no backup for admission or pressure guards.
    /// Unlike --cache-candidate-* (prefix owners), this bounds the fallback sample.
    #[arg(long)]
    pub min_load_choices: Option<usize>,
}

#[derive(clap::Args, Debug)]
pub struct AffinityArgs {
    /// Header carrying the session ID for `--policy session_aware`.
    #[arg(long)]
    pub session_id_header: Option<String>,

    /// Session idle timeout in seconds (--policy session_aware). Defaults to 600.
    #[arg(long)]
    pub session_idle_secs: Option<u64>,

    /// Session eviction interval in seconds (--policy session_aware). Defaults to 60.
    #[arg(long)]
    pub session_eviction_interval_secs: Option<u64>,

    /// Use a deterministic session backup (--policy session_aware).
    #[arg(long)]
    pub stable_pair: bool,

    /// Affinity mode: reorg prefer (default) or balanced; legacy session strict or soft.
    #[arg(long, value_enum)]
    pub affinity_mode: Option<AffinityMode>,

    /// Reorg balanced affinity: load compared against the alternative
    /// (default prefill-tokens).
    #[arg(long, value_enum)]
    pub affinity_balanced_by: Option<BalancedBy>,

    /// Reorg balanced affinity: switch only above this load ratio (>= 1, default 4).
    /// The alternative's load includes the whole prompt, so the bar scales with
    /// prompt length; long-prompt or agentic traffic wants a higher value.
    #[arg(long)]
    pub affinity_load_factor: Option<f64>,

    /// Reorg balanced affinity: minimum load difference (default 1024 tokens, 4 requests or 1500 ms).
    #[arg(long)]
    pub affinity_load_gap: Option<u64>,

    /// This router replica's 0-based position among --replica-count identical
    /// replicas. Cold prefill dispatch then stripes across workers from an
    /// offset of replica-index * pool / replica-count on Router-local load
    /// alone, so independent replicas spread a cold burst deterministically
    /// instead of colliding on the same workers.
    #[arg(long, requires = "replica_count")]
    pub replica_index: Option<usize>,

    /// How many identical router replicas share this fleet; see --replica-index.
    #[arg(long, requires = "replica_index")]
    pub replica_count: Option<usize>,

    /// Session lookup mode (--policy session_aware). Defaults to bucket (search the target bucket).
    #[arg(long, value_enum)]
    pub session_affinity_mode: Option<SessionAffinityMode>,

    /// Routing-key header (--policy sticky). Defaults to x-sgl-routing-key.
    #[arg(long)]
    pub routing_key_header: Option<String>,

    /// Policy for new or missing routing keys (--policy sticky). Defaults to round_robin.
    #[arg(long, value_enum)]
    pub sticky_fallback_policy: Option<StickyFallbackKind>,

    /// Idle timeout in seconds (--policy sticky). Defaults to 600.
    #[arg(long)]
    pub sticky_idle_secs: Option<u64>,

    /// Eviction sweep interval in seconds (--policy sticky).
    /// Defaults to 60.
    #[arg(long)]
    pub sticky_eviction_interval_secs: Option<u64>,

    /// Disable the pressure guard (--policy session_aware or cache_aware).
    #[arg(long)]
    pub disable_pressure_guard: bool,

    /// Match prefill buckets on uncached tokens (--policy cache_aware with --bucket-config).
    #[arg(long)]
    pub route_by_uncached_tokens: bool,

    /// Pressure-guard token gap (session_aware or cache_aware). Defaults to 1024.
    #[arg(long)]
    pub pressure_abs_threshold_tokens: Option<u64>,

    /// Pressure-guard gap in ms (session_aware or cache_aware), when a queue estimate exists. Unset by default.
    #[arg(long)]
    pub pressure_abs_threshold_ms: Option<f64>,

    /// Pressure-guard token multiplier (session_aware or cache_aware). Defaults to 1.5.
    #[arg(long)]
    pub pressure_rel_threshold: Option<f64>,
}

impl Cli {
    /// Resolve CLI options and validate the resulting configuration.
    pub fn into_config(mut self) -> Result<Config> {
        let reorg = self.routing.chat_routing == ChatRoutingKind::Reorg;
        if reorg {
            ensure!(
                self.affinity.affinity_mode.is_none_or(|mode| matches!(
                    mode,
                    AffinityMode::Prefer | AffinityMode::Balanced
                )),
                "--affinity-mode strict and soft require --chat-routing legacy; use prefer or balanced"
            );
            ensure!(
                self.affinity.pressure_abs_threshold_tokens.is_none()
                    && self.affinity.pressure_abs_threshold_ms.is_none()
                    && self.affinity.pressure_rel_threshold.is_none()
                    && !self.affinity.disable_pressure_guard
                    && self.cache.worker_queue_limit.is_none()
                    && self.cache.saturation_queue_floor.is_none()
                    && self.cache.cache_switch_margin_tokens.is_none(),
                "pressure guards and cache queue gates require --chat-routing legacy; \
                 use --affinity-mode and --affinity-load-* instead"
            );
            ensure!(
                !self.affinity.route_by_uncached_tokens,
                "--route-by-uncached-tokens requires --chat-routing legacy; the default \
                 routing matches prefill buckets on total input length"
            );
            if matches!(
                self.routing.policy,
                PolicyKind::SessionAware | PolicyKind::CacheAware
            ) {
                self.affinity
                    .affinity_mode
                    .get_or_insert(AffinityMode::Prefer);
            }
        } else {
            ensure!(
                self.affinity
                    .affinity_mode
                    .is_none_or(|mode| matches!(mode, AffinityMode::Strict | AffinityMode::Soft))
                    && self.affinity.affinity_balanced_by.is_none()
                    && self.affinity.affinity_load_factor.is_none()
                    && self.affinity.affinity_load_gap.is_none(),
                "prefer, balanced, --affinity-balanced-by and --affinity-load-* are not \
                 available with --chat-routing legacy"
            );
            ensure!(
                self.affinity.replica_index.is_none(),
                "--replica-index/--replica-count stripe cold prefill in the default \
                 routing and are not available with --chat-routing legacy"
            );
            ensure!(
                self.routing.max_kv_usage.is_none()
                    && self.routing.max_running_usage.is_none()
                    && self.routing.max_waiting_requests.is_none()
                    && self.routing.max_pending_prefill_tokens.is_none(),
                "--max-kv-usage, --max-running-usage, --max-waiting-requests and \
                 --max-pending-prefill-tokens are not available with --chat-routing legacy"
            );
            ensure!(
                self.affinity.affinity_mode.is_none()
                    || self.routing.policy == PolicyKind::SessionAware,
                "legacy --affinity-mode requires --policy session_aware"
            );
        }
        let balanced = AffinitySpec {
            mode: None,
            balanced_by: self.affinity.affinity_balanced_by,
            load_factor: self.affinity.affinity_load_factor,
            load_gap: self.affinity.affinity_load_gap,
        };
        balanced.validate(self.affinity.affinity_mode.unwrap_or_default())?;
        let affinity = self
            .affinity
            .build_config(&self.cache, self.routing.policy)?;
        let discovery = self.discovery.into_config()?;
        let path = self.routing.bucket_config.as_deref();
        let (bucket_config, reorg_buckets) = match path {
            Some(path) if reorg => (None, Some(load_bucket_config(path)?)),
            Some(path) => (Some(load_bucket_config(path)?), None),
            None => (None, None),
        };
        let circuit_breaker = self.routing.build_circuit_breaker();
        let kv_bootstrap_timeout_ms = self.cache.kv_bootstrap_timeout_ms;
        let kv_bootstrap_fetch_timeout_cap_ms = self.cache.kv_bootstrap_fetch_timeout_cap_ms;
        let kv_bootstrap_seed_required = self.cache.kv_bootstrap_seed_required;
        let cache_aware = self.cache.into_config(self.routing.policy)?;
        // Peer bootstrap grafts into this router's own radix tree, so it needs
        // cache-aware over a local tree; checked here because it spans groups.
        let has_peer_selector = discovery.peer_selector().is_some();
        ensure!(
            has_peer_selector
                || (kv_bootstrap_timeout_ms.is_none()
                    && kv_bootstrap_fetch_timeout_cap_ms.is_none()
                    && !kv_bootstrap_seed_required),
            "--kv-bootstrap-timeout-ms / --kv-bootstrap-fetch-timeout-cap-ms / \
             --kv-bootstrap-seed-required require --kv-peer-selector, which is \
             what enables peer bootstrap"
        );
        if has_peer_selector {
            match cache_aware.as_ref().map(|c| c.prefix_provider) {
                None => bail!("--kv-peer-selector requires --policy cache_aware"),
                Some(p) if p != CachePrefixProvider::RadixTree => bail!(
                    "--kv-peer-selector requires --cache-prefix-provider radix_tree \
                     (there is no local tree to bootstrap when an external Indexer is \
                     the prefix source)"
                ),
                _ => {}
            }
        }
        let fused = self.routing.build_fused()?;
        let eligibility = self.routing.build_eligibility(reorg)?;
        let reorg_admission = self.routing.build_reorg_admission()?;
        let sticky = self.affinity.into_sticky_config(self.routing.policy)?;
        let sampling_overrides = self
            .model
            .override_sampling_params
            .as_deref()
            .map(|raw| {
                parse_sampling_overrides(
                    raw,
                    self.model.sampling_param_conflict.unwrap_or_default(),
                )
            })
            .transpose()?
            .unwrap_or_default();
        let default_chat_template_kwargs = self
            .model
            .default_chat_template_kwargs
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .context("--default-chat-template-kwargs must be a JSON object")?
            .unwrap_or_default();

        let worker_auth = self
            .server
            .worker_api_key
            .as_deref()
            .map(|key| bearer(key, "--worker-api-key"))
            .transpose()?;
        let worker_management_auth = self
            .server
            .worker_management_api_key
            .as_deref()
            .map(|key| bearer(key, "--worker-management-api-key"))
            .transpose()?;
        let trace = self.server.trace_config();
        let config = Config {
            server: ServerConfig {
                host: self.server.host,
                port: self.server.port,
                grpc_port: self.server.grpc_port,
                strict_openai_lowering: self.server.strict_openai_lowering,
                shutdown_drain_secs: self.server.shutdown_drain_secs,
                termination_grace_secs: self.server.termination_grace_secs,
                worker_auth,
                worker_management_auth,
            },
            observability: ObservabilityConfig {
                trace,
                log_level: self.server.log_level,
                log_format: self.server.log_format,
            },
            model: ModelConfig {
                tokenizer_path: (!self.model.no_tokenizer).then(|| {
                    self.model
                        .tokenizer_path
                        .unwrap_or_else(|| self.model.model_id.clone())
                }),
                id: self.model.model_id,
                aliases: self.model.model_alias,
                disable_input_ids_forwarding: self.model.disable_input_ids_forwarding,
                tokenizer: TokenizerConfig {
                    backend: self.model.tokenizer_backend,
                    l1_cache_mb: self.model.tokenizer_l1_cache_mb,
                },
                policy: self.routing.policy,
                decode_policy: self.routing.decode_policy,
                dp_aware: self.routing.dp_aware,
                dp_rank_policy: self.routing.dp_rank_policy.unwrap_or_default(),
                decode_dp_rank_policy: self.routing.decode_dp_rank_policy,
                bucket_config,
                reorg_buckets,
                reorg_admission,
                circuit_breaker,
                cache_aware,
                sticky,
                affinity,
                fused,
                eligibility,
                sampling_overrides,
                default_chat_template_kwargs,
            },
            discovery,
            proxy: ProxyConfig {
                request_timeout_secs: self.server.request_timeout_secs,
                stream_idle_timeout_secs: self.server.stream_idle_timeout_secs,
                max_attempts: self.server.retry_max_attempts,
                initial_backoff_ms: self.server.retry_initial_backoff_ms,
                max_backoff_ms: self.server.retry_max_backoff_ms,
                decode_dispatch_limit: self.server.decode_dispatch_limit,
                stream_after_prefill: self.server.pd_stream_after_prefill,
                one_token_on_prefill_only: self.server.pd_one_token_on_prefill_only,
                mm_prefetch: MmPrefetchConfig {
                    enabled: !self.server.disable_mm_prefetch,
                    timeout_secs: self.server.mm_prefetch_timeout_secs,
                    retries: self.server.mm_prefetch_retries,
                    max_image_bytes: self.server.mm_prefetch_max_image_bytes,
                    max_request_bytes: self.server.mm_prefetch_max_request_bytes,
                    max_images: self.server.mm_prefetch_max_images,
                    concurrency: self.server.mm_prefetch_concurrency,
                    global_concurrency: self.server.mm_prefetch_global_concurrency,
                    total_timeout_secs: self.server.mm_prefetch_total_timeout_secs,
                    cache_bytes: self.server.mm_prefetch_cache_bytes,
                    cache_ttl_secs: self.server.mm_prefetch_cache_ttl_secs,
                },
            },
            router_inflight_load: InflightLoadConfig {
                stale_request_timeout_secs: self.server.stale_request_timeout_secs,
            },
        };
        config.validate()?;
        if self.routing.chat_routing == ChatRoutingKind::Reorg {
            crate::policies_reorg::factory::validate(&config.model)?;
        }
        Ok(config)
    }
}

impl DiscoveryArgs {
    fn into_config(self) -> Result<DiscoveryBackend> {
        let has_static = !self.worker_urls.is_empty();
        let backend = match (has_static, self.service_discovery) {
            (true, true) => {
                return Err(anyhow!(
                    "--worker-urls and --service-discovery are mutually exclusive; pass exactly one"
                ));
            }
            (_, false) => {
                ensure!(
                    self.service_discovery_namespace.is_none()
                        && self.service_discovery_port_name.is_none()
                        && self.selector.is_empty()
                        && self.prefill_selector.is_empty()
                        && self.decode_selector.is_empty()
                        && self.pd_version_group_label.is_none(),
                    "--service-discovery-namespace / --service-discovery-port-name / --selector / \
                         --prefill-selector / --decode-selector / --pd-version-group-label \
                         require --service-discovery"
                );
                // Peer replicas are found through EndpointSlices too, so with
                // any other backend the flag would be accepted and then
                // silently ignored.
                ensure!(
                    self.kv_peer_selector.is_none(),
                    "--kv-peer-selector requires --service-discovery (peer replicas are \
                     found via Kubernetes EndpointSlices)"
                );
                DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
                    urls: self.worker_urls,
                })
            }
            (false, true) => {
                let mode = resolve_mode(
                    join_selector(&self.selector).as_deref(),
                    join_selector(&self.prefill_selector).as_deref(),
                    join_selector(&self.decode_selector).as_deref(),
                )?;
                let version_group_label = self.pd_version_group_label;
                if let Some(label) = &version_group_label {
                    ensure!(
                        matches!(mode, K8sDiscoveryMode::PdDisaggregation { .. }),
                        "--pd-version-group-label requires --prefill-selector and --decode-selector"
                    );
                    ensure!(
                        !label.trim().is_empty(),
                        "--pd-version-group-label must not be empty"
                    );
                }
                // An empty selector matches every EndpointSlice in the watched
                // namespace(s), turning unrelated Services into "siblings".
                ensure!(
                    self.kv_peer_selector
                        .as_deref()
                        .is_none_or(|s| !is_selector_empty(s)),
                    "--kv-peer-selector must not be empty: an empty selector matches \
                     every EndpointSlice in the watched namespace"
                );
                if let Some(name) = &self.service_discovery_port_name {
                    // All digits is a legal name but almost certainly a port number.
                    ensure!(
                        !name.is_empty() && !name.bytes().all(|b| b.is_ascii_digit()),
                        "--service-discovery-port-name takes a port name (the Service \
                         port's `name`), not a number"
                    );
                    ensure!(
                        is_port_name(name),
                        "--service-discovery-port-name {name:?} is not a valid Service port \
                         name (a DNS-1123 label: up to 63 lowercase letters, digits and '-', \
                         starting and ending with a letter or digit)"
                    );
                }
                DiscoveryBackend::K8s(K8sDiscoveryConfig {
                    namespace: self.service_discovery_namespace.unwrap_or_default(),
                    mode,
                    peer_selector: self.kv_peer_selector,
                    version_group_label,
                    port_name: self.service_discovery_port_name,
                })
            }
        };
        Ok(backend)
    }
}

impl RoutingArgs {
    fn build_circuit_breaker(&self) -> Option<CircuitBreakerConfig> {
        (!self.disable_circuit_breaker).then_some(CircuitBreakerConfig {
            threshold: self.cb_threshold,
            cool_down_secs: self.cb_cool_down_secs,
        })
    }

    fn build_fused(&self) -> Result<Option<Vec<FusedTerm>>> {
        let is_score_composition = matches!(
            self.policy,
            PolicyKind::FusedScore | PolicyKind::ScorePolicy
        );
        ensure!(
            self.fuse.is_empty() || is_score_composition,
            "--fuse requires --policy score_policy or fused_score"
        );
        if !is_score_composition {
            return Ok(None);
        }
        let terms = if self.fuse.is_empty() {
            DEFAULT_FUSE
                .iter()
                .map(|&kind| FusedTerm { kind, weight: None })
                .collect()
        } else {
            self.fuse.clone()
        };
        for (i, t) in terms.iter().enumerate() {
            ensure!(
                !terms[..i].iter().any(|p| p.kind == t.kind),
                "--fuse: `{}` is listed more than once",
                t.kind
            );
        }
        Ok(Some(terms))
    }

    fn build_eligibility(&self, reorg: bool) -> Result<Option<EligibilityConfig>> {
        for (i, kind) in self.filter.iter().enumerate() {
            ensure!(
                !self.filter[..i].contains(kind),
                "--filter: `{kind}` is listed more than once"
            );
        }
        let has = |k: FilterKind| self.filter.contains(&k);
        ensure!(
            !has(FilterKind::Overloaded) || self.max_inflight_requests.is_some(),
            "`--filter overloaded` requires --max-inflight-requests"
        );
        // Reorg applies --max-inflight-requests as admission; legacy only through the filter.
        ensure!(
            reorg || self.max_inflight_requests.is_none() || has(FilterKind::Overloaded),
            "--max-inflight-requests requires `--filter overloaded` with --chat-routing legacy"
        );
        ensure!(
            self.max_inflight_requests != Some(0),
            "--max-inflight-requests must be greater than 0"
        );
        ensure!(
            (self.prefix_cache_min_share.is_some() == has(FilterKind::PrefixCache)),
            "--prefix-cache-min-share and `--filter prefix_cache` require each other"
        );
        ensure!(
            self.prefix_cache_min_share
                .is_none_or(|s| s > 0.0 && s <= 1.0),
            "--prefix-cache-min-share must be in (0, 1]"
        );
        ensure!(
            self.policy != PolicyKind::Sticky || self.filter.is_empty(),
            "--filter cannot be combined with --policy sticky"
        );
        let eligibility = (!self.filter.is_empty()).then_some(EligibilityConfig {
            filters: self.filter.clone(),
            max_in_flight: self.max_inflight_requests,
            min_prefix_share: self.prefix_cache_min_share,
        });

        Ok(eligibility)
    }

    /// Reorg admission for groups without their own limits.
    fn build_reorg_admission(&self) -> Result<AdmissionLimits> {
        let limits = AdmissionLimits {
            max_running_usage: self.max_running_usage,
            max_kv_usage: self.max_kv_usage,
            max_waiting_requests: self.max_waiting_requests,
            max_pending_prefill_tokens: self.max_pending_prefill_tokens,
            max_inflight_requests: self.max_inflight_requests.map(|n| n as u64),
        };
        limits
            .validate()
            .map_err(|error| anyhow!("reorg admission flags: {error}"))?;
        Ok(limits)
    }
}

impl CacheArgs {
    fn into_config(self, policy: PolicyKind) -> Result<Option<CacheAwareConfig>> {
        let cache_prefix_provider = self.cache_prefix_provider.unwrap_or_else(|| {
            if self.kv_indexer_endpoint.is_some() {
                CachePrefixProvider::Indexer
            } else {
                CachePrefixProvider::RadixTree
            }
        });
        ensure!(
            self.cache_prefix_provider.is_none() || policy == PolicyKind::CacheAware,
            "--cache-prefix-provider requires --policy cache_aware"
        );
        ensure!(
            self.kv_indexer_query_timeout_ms != Some(0),
            "--kv-indexer-query-timeout-ms must be greater than zero"
        );
        ensure!(
            self.kv_indexer_query_timeout_ms.is_none() || self.kv_indexer_endpoint.is_some(),
            "--kv-indexer-query-timeout-ms requires --kv-indexer-endpoint"
        );
        ensure!(
            self.kv_indexer_query_max_inflight != Some(0),
            "--kv-indexer-query-max-inflight must be greater than zero"
        );
        ensure!(
            self.kv_indexer_query_max_inflight.is_none() || self.kv_indexer_endpoint.is_some(),
            "--kv-indexer-query-max-inflight requires --kv-indexer-endpoint"
        );
        ensure!(
            self.cache_pending_prefix_ttl_ms != Some(0),
            "--cache-pending-prefix-ttl-ms must be greater than zero"
        );
        ensure!(
            self.cache_pending_prefix_ttl_ms.is_none()
                || (policy == PolicyKind::CacheAware
                    && cache_prefix_provider == CachePrefixProvider::RadixTree),
            "--cache-pending-prefix-ttl-ms requires --policy cache_aware with the radix_tree prefix provider"
        );
        ensure!(
            self.cache_media_affinity_ttl_ms.is_none_or(|ttl| ttl == 0)
                || (policy == PolicyKind::CacheAware
                    && cache_prefix_provider == CachePrefixProvider::RadixTree),
            "--cache-media-affinity-ttl-ms requires --policy cache_aware with the radix_tree prefix provider"
        );
        ensure!(
            self.cache_pending_prefix_max_followers.is_none()
                || self.cache_pending_prefix_ttl_ms.is_some(),
            "--cache-pending-prefix-max-followers requires --cache-pending-prefix-ttl-ms"
        );
        ensure!(
            self.cache_pending_prefix_consult_below.is_none()
                || self.cache_pending_prefix_ttl_ms.is_some(),
            "--cache-pending-prefix-consult-below requires --cache-pending-prefix-ttl-ms"
        );
        ensure!(
            self.cache_pending_prefix_consult_below
                .is_none_or(|r| r > 0.0 && r <= 1.0),
            "--cache-pending-prefix-consult-below must be above 0 and at most 1 (0 would never consult the tier; unset --cache-pending-prefix-ttl-ms to switch it off)"
        );
        let cache_aware_uses_indexer = policy == PolicyKind::CacheAware
            && cache_prefix_provider == CachePrefixProvider::Indexer;
        if self.kv_indexer_endpoint.is_some() && !cache_aware_uses_indexer {
            return Err(if policy == PolicyKind::CacheAware {
                anyhow!("--kv-indexer-endpoint requires --cache-prefix-provider indexer")
            } else {
                anyhow!("--kv-indexer-endpoint requires --policy cache_aware")
            });
        }
        ensure!(
            !cache_aware_uses_indexer || self.kv_indexer_endpoint.is_some(),
            "--cache-prefix-provider indexer requires --kv-indexer-endpoint"
        );
        let kv_indexer_query_timeout_ms = self
            .kv_indexer_query_timeout_ms
            .unwrap_or(DEFAULT_KV_INDEXER_QUERY_TIMEOUT_MS);
        let kv_indexer_query_max_inflight = self
            .kv_indexer_query_max_inflight
            .unwrap_or(DEFAULT_KV_INDEXER_QUERY_MAX_INFLIGHT);
        if policy != PolicyKind::CacheAware {
            return Ok(None);
        }
        let kv_indexer_endpoint = self.kv_indexer_endpoint.map(|url| KvIndexerEndpointConfig {
            url,
            query_timeout_ms: kv_indexer_query_timeout_ms,
            query_max_inflight: kv_indexer_query_max_inflight,
        });
        Ok(Some(CacheAwareConfig {
            prefix_provider: cache_prefix_provider,
            kv_indexer_endpoint,
            bootstrap_timeout_ms: self
                .kv_bootstrap_timeout_ms
                .unwrap_or(DEFAULT_KV_BOOTSTRAP_TIMEOUT_MS),
            bootstrap_fetch_timeout_cap_ms: self
                .kv_bootstrap_fetch_timeout_cap_ms
                .unwrap_or(DEFAULT_KV_BOOTSTRAP_FETCH_TIMEOUT_CAP_MS),
            bootstrap_seed_required: self.kv_bootstrap_seed_required,
            pending_prefix_ttl_ms: self.cache_pending_prefix_ttl_ms.unwrap_or(0),
            pending_prefix_max_followers: self.cache_pending_prefix_max_followers.unwrap_or(0),
            media_affinity_ttl_ms: self.cache_media_affinity_ttl_ms.unwrap_or(0),
            pending_prefix_consult_below: self.cache_pending_prefix_consult_below,
        }))
    }
}

impl AffinityArgs {
    fn build_config(
        &self,
        cache: &CacheArgs,
        policy: PolicyKind,
    ) -> Result<Option<AffinityConfig>> {
        let affinity_policy = matches!(policy, PolicyKind::SessionAware | PolicyKind::CacheAware);
        let tuned_session_affinity = self.session_id_header.is_some()
            || self.session_idle_secs.is_some()
            || self.session_eviction_interval_secs.is_some()
            || self.stable_pair
            || self.session_affinity_mode.is_some();
        ensure!(
            !tuned_session_affinity || policy == PolicyKind::SessionAware,
            "--session-id-header, --session-*-secs, --stable-pair, and \
                 --session-affinity-mode require --policy session_aware"
        );
        ensure!(
            self.affinity_mode.is_none() || affinity_policy,
            "--affinity-mode requires --policy session_aware or cache_aware"
        );
        ensure!(
            !self.disable_pressure_guard || affinity_policy,
            "--disable-pressure-guard requires --policy session_aware or cache_aware"
        );
        let tuned_cache_candidates = cache.cache_affinity_min_matched_tokens.is_some()
            || cache.cache_affinity_min_match_ratio.is_some()
            || cache.cache_candidate_min_workers.is_some()
            || cache.cache_candidate_ratio.is_some()
            || cache.cache_candidate_max_workers.is_some()
            || cache.cache_switch_margin_tokens.is_some()
            || cache.worker_queue_limit.is_some()
            || cache.saturation_queue_floor.is_some()
            || cache.min_load_choices.is_some()
            || self.route_by_uncached_tokens;
        // Value checks before the policy check: a value that is wrong under
        // every policy should say so, rather than pointing at --policy.
        ensure!(
            cache.worker_queue_limit != Some(0),
            "--worker-queue-limit must be at least 1"
        );
        if let Some(floor) = cache.saturation_queue_floor {
            // The floor modifies the gate's diversion; without the gate
            // there is no diversion to cancel and the knob would sit dead.
            let Some(limit) = cache.worker_queue_limit else {
                return Err(anyhow!(
                    "--saturation-queue-floor requires --worker-queue-limit (there is no \
                     diversion to cancel without it)"
                ));
            };
            ensure!(floor != 0, "--saturation-queue-floor must be at least 1");
            ensure!(
                floor <= limit,
                "--saturation-queue-floor ({floor}) must be at most --worker-queue-limit \
                     ({limit})"
            );
        }
        ensure!(
            cache.min_load_choices != Some(0),
            "--min-load-choices must be at least 1"
        );
        ensure!(
            !tuned_cache_candidates || policy == PolicyKind::CacheAware,
            "cache candidate tuning flags require --policy cache_aware"
        );
        ensure!(
            self.replica_index.is_none() || policy == PolicyKind::CacheAware,
            "--replica-index/--replica-count stripe cold prefill and require \
             --policy cache_aware"
        );
        ensure!(
            affinity_policy
                || (self.pressure_abs_threshold_tokens.is_none()
                    && self.pressure_abs_threshold_ms.is_none()
                    && self.pressure_rel_threshold.is_none()),
            "pressure guard tuning requires --policy session_aware or cache_aware"
        );
        if !affinity_policy {
            return Ok(None);
        }
        let defaults = AffinityConfig::default();
        ensure!(
            self.replica_index
                .zip(self.replica_count)
                .is_none_or(|(index, count)| index < count),
            "--replica-index must be less than --replica-count"
        );
        let load_factor = self.affinity_load_factor.unwrap_or(defaults.load_factor);
        let session_id_header = self
            .session_id_header
            .clone()
            .unwrap_or(defaults.session_id_header);
        axum::http::HeaderName::try_from(session_id_header.as_str()).map_err(|e| {
            anyhow!(
                "--session-id-header {session_id_header:?} is not a valid HTTP header name: {e}"
            )
        })?;
        let pressure_rel_threshold = self
            .pressure_rel_threshold
            .unwrap_or(defaults.pressure_rel_threshold);
        ensure!(
            pressure_rel_threshold.is_finite() && pressure_rel_threshold > 1.0,
            "--pressure-rel-threshold must be finite and greater than 1"
        );
        ensure!(
            self.pressure_abs_threshold_ms
                .is_none_or(|threshold| threshold.is_finite() && threshold >= 0.0),
            "--pressure-abs-threshold-ms must be finite and non-negative"
        );
        let cache_affinity_min_match_ratio = cache
            .cache_affinity_min_match_ratio
            .or(defaults.cache_affinity_min_match_ratio);
        ensure!(
            cache_affinity_min_match_ratio
                .is_none_or(|ratio| ratio.is_finite() && (0.0..=1.0).contains(&ratio)),
            "--cache-affinity-min-match-ratio must be finite and in [0, 1]"
        );
        let cache_candidate_ratio = cache
            .cache_candidate_ratio
            .unwrap_or(defaults.cache_candidate_ratio);
        ensure!(
            cache_candidate_ratio.is_finite() && (0.0..=1.0).contains(&cache_candidate_ratio),
            "--cache-candidate-ratio must be finite and in [0, 1]"
        );
        let cache_candidate_min_workers = cache
            .cache_candidate_min_workers
            .unwrap_or(defaults.cache_candidate_min_workers);
        let cache_candidate_max_workers = cache
            .cache_candidate_max_workers
            .unwrap_or(defaults.cache_candidate_max_workers);
        ensure!(
            cache_candidate_min_workers > 0
                && cache_candidate_max_workers > 0
                && cache_candidate_min_workers <= cache_candidate_max_workers,
            "--cache-candidate-min-workers and --cache-candidate-max-workers must be \
                 positive and min must not exceed max"
        );
        let session_idle_secs = self.session_idle_secs.unwrap_or(defaults.session_idle_secs);
        let session_eviction_interval_secs = self
            .session_eviction_interval_secs
            .unwrap_or(defaults.session_eviction_interval_secs);
        ensure!(
            session_idle_secs != 0,
            "--session-idle-secs must be greater than 0"
        );
        ensure!(
            session_eviction_interval_secs != 0,
            "--session-eviction-interval-secs must be greater than 0"
        );
        Ok(Some(AffinityConfig {
            session_id_header,
            session_idle_secs,
            session_eviction_interval_secs,
            stable_pair: self.stable_pair,
            mode: self.affinity_mode.unwrap_or(defaults.mode),
            balanced_by: self.affinity_balanced_by.unwrap_or(defaults.balanced_by),
            load_factor,
            load_gap: self.affinity_load_gap,
            session_affinity_mode: self
                .session_affinity_mode
                .unwrap_or(defaults.session_affinity_mode),
            pressure_guard: !self.disable_pressure_guard && defaults.pressure_guard,
            pressure_abs_threshold_tokens: self
                .pressure_abs_threshold_tokens
                .unwrap_or(defaults.pressure_abs_threshold_tokens),
            pressure_abs_threshold_ms: self
                .pressure_abs_threshold_ms
                .or(defaults.pressure_abs_threshold_ms),
            pressure_rel_threshold,
            cache_affinity_min_matched_tokens: cache
                .cache_affinity_min_matched_tokens
                .or(defaults.cache_affinity_min_matched_tokens),
            cache_affinity_min_match_ratio,
            cache_candidate_min_workers,
            cache_candidate_ratio,
            cache_candidate_max_workers,
            cache_switch_margin_tokens: cache
                .cache_switch_margin_tokens
                .unwrap_or(defaults.cache_switch_margin_tokens),
            worker_queue_limit: cache.worker_queue_limit.or(defaults.worker_queue_limit),
            saturation_queue_floor: cache
                .saturation_queue_floor
                .or(defaults.saturation_queue_floor),
            min_load_choices: cache.min_load_choices.unwrap_or(defaults.min_load_choices),
            route_by_uncached_tokens: self.route_by_uncached_tokens,
            replica_index: self.replica_index,
            replica_count: self.replica_count,
        }))
    }

    fn into_sticky_config(self, policy: PolicyKind) -> Result<Option<StickyConfig>> {
        let tuned_sticky = self.routing_key_header.is_some()
            || self.sticky_fallback_policy.is_some()
            || self.sticky_idle_secs.is_some()
            || self.sticky_eviction_interval_secs.is_some();
        ensure!(
            !tuned_sticky || policy == PolicyKind::Sticky,
            "--routing-key-header / --sticky-fallback-policy / --sticky-idle-secs / \
                 --sticky-eviction-interval-secs require --policy sticky"
        );

        if policy != PolicyKind::Sticky {
            return Ok(None);
        }
        let defaults = StickyConfig::default();
        let header_name = self.routing_key_header.unwrap_or(defaults.header_name);
        axum::http::HeaderName::try_from(header_name.as_str()).map_err(|e| {
            anyhow!("--routing-key-header {header_name:?} is not a valid HTTP header name: {e}")
        })?;
        let fallback_policy = self
            .sticky_fallback_policy
            .unwrap_or(defaults.fallback_policy);
        let idle_secs = self.sticky_idle_secs.unwrap_or(defaults.idle_secs);
        let eviction_interval_secs = self
            .sticky_eviction_interval_secs
            .unwrap_or(defaults.eviction_interval_secs);
        ensure!(
            eviction_interval_secs != 0,
            "--sticky-eviction-interval-secs must be greater than 0"
        );
        ensure!(
            idle_secs != 0,
            "--sticky-idle-secs must be greater than 0 (0 would evict every \
                 assignment immediately, defeating sticky routing)"
        );
        Ok(Some(StickyConfig {
            header_name,
            fallback_policy,
            idle_secs,
            eviction_interval_secs,
        }))
    }
}

fn load_bucket_config<T: serde::de::DeserializeOwned>(path: &str) -> Result<T> {
    let raw = std::fs::read_to_string(path)
        .map_err(|error| anyhow!("--bucket-config cannot read {path:?}: {error}"))?;
    serde_json::from_str(&raw)
        .map_err(|error| anyhow!("--bucket-config {path:?} is not valid JSON: {error}"))
}

/// A DNS-1123 label, the format Kubernetes enforces for a Service port `name`.
fn is_port_name(name: &str) -> bool {
    (1..=63).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !name.starts_with('-')
        && !name.ends_with('-')
}

fn join_selector(terms: &[String]) -> Option<String> {
    (!terms.is_empty()).then(|| terms.join(","))
}

/// `Bearer <key>`, marked sensitive so it stays out of `Debug` output.
fn bearer(key: &str, option: &str) -> Result<HeaderValue> {
    let mut value = HeaderValue::from_str(&format!("Bearer {key}"))
        .with_context(|| format!("{option} is not a valid HTTP header value"))?;
    value.set_sensitive(true);
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        DiscoveryBackend, ScoreTermKind, MAX_KV_BOOTSTRAP_TIMEOUT_MS,
        MIN_KV_BOOTSTRAP_FETCH_TIMEOUT_CAP_MS,
    };

    #[test]
    fn a_blank_or_invalid_trace_level_env_is_taken_as_unset() {
        for raw in ["", "  ", "bogus", "4"] {
            assert_eq!(env_trace_level(raw.into()), None, "{raw:?}");
        }
        assert_eq!(env_trace_level("2".into()), Some(TraceLevel::Stages));
    }

    #[test]
    fn an_invalid_trace_level_flag_is_still_rejected() {
        assert!(parse_trace_level("bogus").is_err());
        assert!(parse_trace_level("4").is_err());
        assert!(parse_trace_level("").is_err());
    }

    #[test]
    fn chat_routing_selects_policy_implementation_without_another_config() {
        let base = [
            "router",
            "--model-id",
            "tiny",
            "--worker-urls",
            "http://localhost:30000",
        ];
        let bare = Cli::try_parse_from(base).unwrap();
        assert_eq!(bare.routing.chat_routing, ChatRoutingKind::Reorg);
        assert_eq!(
            bare.into_config().unwrap().model.policy,
            PolicyKind::PowerOfTwo
        );
        let legacy =
            Cli::try_parse_from(base.iter().chain(["--chat-routing", "legacy"].iter())).unwrap();
        assert_eq!(legacy.routing.chat_routing, ChatRoutingKind::Legacy);
        assert_eq!(
            legacy.into_config().unwrap().model.policy,
            PolicyKind::RoundRobin
        );
        let parse = |args: &[&str]| {
            Cli::try_parse_from(base.iter().chain(args))
                .unwrap()
                .into_config()
        };
        let cache = parse(&[
            "--policy",
            "cache_aware",
            "--affinity-mode",
            "balanced",
            "--kv-indexer-endpoint",
            "http://localhost:50051",
        ])
        .unwrap();
        assert_eq!(cache.model.affinity.unwrap().mode, AffinityMode::Balanced);
        assert!(cache
            .model
            .cache_aware
            .unwrap()
            .kv_indexer_endpoint
            .is_some());
        let session = parse(&[
            "--policy",
            "session_aware",
            "--session-id-header",
            "x-session",
        ])
        .unwrap();
        assert_eq!(
            session.model.affinity.unwrap().session_id_header,
            "x-session"
        );
        let overloaded = parse(&["--filter", "overloaded", "--max-inflight-requests", "2"])
            .unwrap()
            .model;
        assert_eq!(overloaded.eligibility.unwrap().max_in_flight, Some(2));
        assert_eq!(overloaded.reorg_admission.max_inflight_requests, Some(2));
        let alias = parse(&["--filter", "overloaded", "--max-in-flight", "2"])
            .unwrap()
            .model;
        assert_eq!(
            alias.reorg_admission.max_inflight_requests,
            Some(2),
            "--max-in-flight stays an alias of --max-inflight-requests"
        );
        let kv = parse(&["--max-kv-usage", "0.9"]).unwrap().model;
        assert_eq!(kv.reorg_admission.max_kv_usage, Some(0.9));
        assert!(kv.eligibility.is_none());
        let admission = parse(&[
            "--max-inflight-requests",
            "96",
            "--max-running-usage",
            "0.9",
            "--max-waiting-requests",
            "48",
            "--max-pending-prefill-tokens",
            "32768",
        ])
        .unwrap()
        .model;
        assert!(admission.eligibility.is_none());
        assert_eq!(
            admission.reorg_admission,
            AdmissionLimits {
                max_running_usage: Some(0.9),
                max_kv_usage: None,
                max_waiting_requests: Some(48),
                max_pending_prefill_tokens: Some(32768),
                max_inflight_requests: Some(96),
            }
        );
        for args in [
            ["--max-kv-usage", "0.9"],
            ["--max-running-usage", "0.9"],
            ["--max-waiting-requests", "48"],
            ["--max-pending-prefill-tokens", "32768"],
            ["--max-inflight-requests", "96"],
        ] {
            let legacy = Cli::try_parse_from(
                base.iter()
                    .chain(["--chat-routing", "legacy"].iter())
                    .chain(&args),
            );
            assert!(
                legacy.unwrap().into_config().is_err(),
                "legacy accepted {args:?}"
            );
        }
        for args in [
            vec!["--max-kv-usage", "1.5"],
            vec!["--max-running-usage", "0"],
            vec!["--max-waiting-requests", "0"],
            vec!["--filter", "overloaded"],
            vec!["--policy", "round_robin"],
            vec!["--decode-policy", "legacy_host_affinity"],
            vec!["--policy", "session_aware", "--stable-pair"],
            vec!["--policy", "session_aware", "--affinity-mode", "soft"],
            vec!["--policy", "session_aware", "--pressure-rel-threshold", "2"],
            vec!["--policy", "cache_aware", "--worker-queue-limit", "3"],
            vec![
                "--filter",
                "prefix_cache",
                "--prefix-cache-min-share",
                "0.2",
            ],
        ] {
            assert!(parse(&args).is_err(), "accepted {args:?}");
        }
    }

    #[test]
    fn reorg_affinity_modes_share_validated_load_settings() {
        for policy in ["session_aware", "cache_aware"] {
            let base = format!("--chat-routing reorg --policy {policy}");
            assert_eq!(
                cfg_of(&base).unwrap().model.affinity.unwrap().mode,
                AffinityMode::Prefer
            );
            for factor in ["1", "2", "0.5", "NaN", "inf"] {
                let result = cfg_of(&format!("{base} --affinity-mode balanced --affinity-load-factor {factor} --affinity-load-gap 10"));
                assert_eq!(result.is_ok(), matches!(factor, "1" | "2"));
                if let Ok(config) = result {
                    let affinity = config.model.affinity.unwrap();
                    assert_eq!(affinity.load_factor, factor.parse::<f64>().unwrap());
                    assert_eq!(affinity.load_gap(), 10);
                }
            }
            for (metric, balanced_by, gap) in [
                ("", BalancedBy::PrefillTokens, 1_024),
                (
                    "--affinity-balanced-by queue-ms",
                    BalancedBy::QueueMs,
                    1_500,
                ),
                (
                    "--affinity-balanced-by running-requests",
                    BalancedBy::RunningRequests,
                    4,
                ),
            ] {
                let config = cfg_of(&format!("{base} --affinity-mode balanced {metric}")).unwrap();
                let affinity = config.model.affinity.unwrap();
                assert_eq!(
                    (affinity.balanced_by, affinity.load_gap()),
                    (balanced_by, gap)
                );
            }
            assert!(cfg_of(&format!("{base} --affinity-load-gap 10")).is_err());
            assert!(cfg_of(&format!("{base} --affinity-balanced-by running-requests")).is_err());
            assert!(legacy_cfg_of(&format!(
                "--policy {policy} --affinity-balanced-by running-requests"
            ))
            .is_err());
            assert!(legacy_cfg_of(&format!("--policy {policy} --affinity-mode balanced")).is_err());
        }
    }

    /// Parse argv (without the leading binary name) into a `Config`.
    fn into_config(args: &[&str]) -> Result<Config> {
        let argv = std::iter::once("sgl-router").chain(args.iter().copied());
        let cli = Cli::try_parse_from(argv).map_err(|e| anyhow!("{e}"))?;
        cli.into_config()
    }

    const MODEL_ARGS: &[&str] = &[
        "--model-id",
        "qwen3-0.6b",
        "--tokenizer-path",
        "/tmp/qwen.json",
    ];

    fn with_model(extra: &[&str]) -> Vec<String> {
        MODEL_ARGS
            .iter()
            .chain(extra.iter())
            .map(|s| s.to_string())
            .collect()
    }

    fn into_config_owned(args: Vec<String>) -> Result<Config> {
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        into_config(&refs)
    }

    #[test]
    fn help_groups_options_by_purpose() {
        use clap::CommandFactory;

        Cli::command().debug_assert();
        for long in [false, true] {
            let mut command = Cli::command();
            let help = if long {
                command.render_long_help()
            } else {
                command.render_help()
            }
            .to_string();
            let headings: std::collections::HashSet<_> = command
                .get_arguments()
                .filter_map(|arg| arg.get_help_heading())
                .collect();
            assert_eq!(
                headings.len(),
                6,
                "keep related options in six broad groups"
            );
            for arg in command
                .get_arguments()
                .filter(|arg| !matches!(arg.get_id().as_str(), "help" | "version"))
            {
                let heading = arg.get_help_heading().expect("every option has a group");
                assert!(
                    arg.get_help().is_some(),
                    "missing help for {}",
                    arg.get_id()
                );
                let section = help
                    .split_once(&format!("{heading}:\n"))
                    .unwrap_or_else(|| panic!("missing help section: {heading}"))
                    .1
                    .split("\n\n")
                    .next()
                    .unwrap();
                // Long help separates individual options with blank lines.
                if !long {
                    assert!(
                        section.contains(&format!("--{}", arg.get_long().unwrap())),
                        "{} is outside {heading}",
                        arg.get_id()
                    );
                }
            }
            assert!(help.contains("Examples:"));
            assert!(help.contains("Worker URLs are optional"));
        }
    }

    #[test]
    fn defaults_host_port_and_policy() {
        let c = into_config_owned(with_model(&["--worker-urls", "http://10.0.0.1:30000"])).unwrap();
        assert_eq!(c.server.host, "127.0.0.1");
        assert_eq!(c.server.port, 30000);
        assert_eq!(c.model.policy, PolicyKind::PowerOfTwo);
        assert_eq!(c.model.id, "qwen3-0.6b");
        assert_eq!(c.proxy.request_timeout_secs, 300);
        assert_eq!(c.proxy.max_attempts.get(), 2);
        assert_eq!(c.router_inflight_load.stale_request_timeout_secs, 600);
        assert_eq!(c.server.shutdown_drain_secs, 30);
        assert!(c.server.worker_management_auth.is_none());
    }

    #[test]
    fn route_by_uncached_tokens_requires_the_legacy_path() {
        let err = cfg_of("--policy cache_aware --route-by-uncached-tokens")
            .expect_err("the default buckets match on total input length")
            .to_string();
        assert!(
            err.contains("--route-by-uncached-tokens requires --chat-routing legacy"),
            "got: {err}"
        );
        legacy_cfg_of("--policy cache_aware --route-by-uncached-tokens").unwrap();
    }

    #[test]
    fn worker_management_api_key_maps_to_sensitive_bearer_header() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://10.0.0.1:30000",
            "--worker-management-api-key",
            "management-secret",
        ]))
        .unwrap();
        let auth = c.server.worker_management_auth.unwrap();
        assert_eq!(auth, "Bearer management-secret");
        assert!(auth.is_sensitive());
    }

    /// Several values, not just the default: a clamp or a rescale in the
    /// mapping satisfies any single-value assertion.
    #[test]
    fn shutdown_drain_secs_maps_into_config() {
        for secs in ["0", "17", "1800"] {
            let c = into_config_owned(with_model(&[
                "--worker-urls",
                "http://10.0.0.1:30000",
                "--shutdown-drain-secs",
                secs,
            ]))
            .unwrap();
            let expected: u64 = secs.parse().unwrap();
            assert_eq!(
                c.server.shutdown_drain_secs, expected,
                "--shutdown-drain-secs {secs} must map through unchanged",
            );
            assert_eq!(
                c.server.shutdown_drain(),
                std::time::Duration::from_secs(expected),
                "the Duration accessor must agree with the configured seconds",
            );
        }
    }

    #[test]
    fn shutdown_drain_secs_past_the_ceiling_is_rejected() {
        let error = into_config_owned(with_model(&[
            "--worker-urls",
            "http://10.0.0.1:30000",
            "--shutdown-drain-secs",
            "18000",
        ]))
        .expect_err("a drain past the ceiling must not start")
        .to_string();
        assert!(
            error.contains("shutdown_drain_secs"),
            "the error must name the flag to fix: {error}"
        );
    }

    #[test]
    fn termination_grace_secs_maps_into_config_and_defaults_to_none() {
        let c = into_config_owned(with_model(&["--worker-urls", "http://10.0.0.1:30000"])).unwrap();
        assert_eq!(c.server.termination_grace_secs, None);

        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://10.0.0.1:30000",
            "--termination-grace-secs",
            "120",
        ]))
        .unwrap();
        assert_eq!(c.server.termination_grace_secs, Some(120));
    }

    /// With `--tokenizer-path` omitted, the tokenizer source defaults to the
    /// model id (treated as an HF repo id at load time).
    #[test]
    fn tokenizer_path_defaults_to_model_id_when_omitted() {
        let c = into_config(&[
            "--model-id",
            "Qwen/Qwen3-0.6B",
            "--worker-urls",
            "http://x:30000",
        ])
        .unwrap();
        assert_eq!(c.model.id, "Qwen/Qwen3-0.6B");
        assert_eq!(c.model.tokenizer_path.as_deref(), Some("Qwen/Qwen3-0.6B"));
        assert!(c.model.aliases.is_empty());
    }

    #[test]
    fn model_alias_is_repeatable() {
        let c = into_config(&[
            "--model-id",
            "org/repo",
            "--model-alias",
            "/weights-repo/snapshots/abc",
            "--model-alias",
            "repo",
            "--worker-urls",
            "http://x:30000",
        ])
        .unwrap();
        assert_eq!(c.model.aliases, ["/weights-repo/snapshots/abc", "repo"]);
    }

    #[test]
    fn explicit_tokenizer_path_is_used() {
        let c = into_config(&[
            "--model-id",
            "qwen3",
            "--tokenizer-path",
            "/models/qwen3/tokenizer.json",
            "--worker-urls",
            "http://x:30000",
        ])
        .unwrap();
        assert_eq!(
            c.model.tokenizer_path.as_deref(),
            Some("/models/qwen3/tokenizer.json")
        );
    }

    #[test]
    fn no_tokenizer_disables_loading_and_conflicts_with_a_path() {
        let base = ["--model-id", "qwen3", "--worker-urls", "http://x:30000"];
        let c = into_config(&[&base[..], &["--no-tokenizer"]].concat()).unwrap();
        assert_eq!(c.model.tokenizer_path, None);
        assert!(into_config(
            &[
                &base[..],
                &["--no-tokenizer", "--tokenizer-path", "/t.json"]
            ]
            .concat()
        )
        .is_err());
    }

    #[test]
    fn static_urls_backend() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://10.0.0.1:30000",
            "http://10.0.0.2:30000",
        ]))
        .unwrap();
        match &c.discovery {
            DiscoveryBackend::StaticUrls(s) => assert_eq!(
                s.urls,
                vec![
                    "http://10.0.0.1:30000".to_string(),
                    "http://10.0.0.2:30000".to_string()
                ]
            ),
            _ => panic!("expected static_urls backend"),
        }
    }

    #[test]
    fn defaults_to_empty_static_discovery() {
        let config = into_config_owned(with_model(&[])).unwrap();
        let DiscoveryBackend::StaticUrls(static_urls) = config.discovery else {
            panic!("expected static discovery");
        };
        assert!(static_urls.urls.is_empty());
    }

    #[test]
    fn rejects_both_discovery_backends() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--service-discovery",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("mutually exclusive"), "got: {err}");
    }

    #[test]
    fn rejects_k8s_flags_without_service_discovery() {
        for args in [
            vec![
                "--worker-urls",
                "http://x:30000",
                "--selector",
                "app=sglang",
            ],
            vec!["--selector", "app=sglang"],
        ] {
            let err = into_config_owned(with_model(&args))
                .unwrap_err()
                .to_string();
            assert!(err.contains("require --service-discovery"), "got: {err}");
        }
    }

    // ---- peer bootstrap ----

    /// k8s discovery + cache-aware, the base every peer-bootstrap config needs.
    fn peer_cfg(extra: &[&str]) -> Result<Config> {
        let mut args = vec![
            "--service-discovery",
            "--selector",
            "app=sglang",
            "--policy",
            "cache_aware",
        ];
        args.extend_from_slice(extra);
        into_config_owned(with_model(&args))
    }

    /// The resolved cache config of a peer-bootstrap-enabled `peer_cfg`.
    fn bootstrap_cache_cfg(extra: &[&str]) -> CacheAwareConfig {
        let mut args = vec!["--kv-peer-selector", "app=sgl-router"];
        args.extend_from_slice(extra);
        peer_cfg(&args).unwrap().model.cache_aware.unwrap()
    }

    #[test]
    fn peer_selector_rides_on_the_k8s_backend() {
        let c = peer_cfg(&[
            "--kv-peer-selector",
            "app=sgl-router",
            "--kv-bootstrap-timeout-ms",
            "12000",
        ])
        .unwrap();
        match &c.discovery {
            DiscoveryBackend::K8s(k) => {
                assert_eq!(k.peer_selector.as_deref(), Some("app=sgl-router"))
            }
            _ => panic!("expected k8s backend"),
        }
        assert_eq!(
            c.model.cache_aware.as_ref().unwrap().bootstrap_timeout_ms,
            12_000,
        );
    }

    #[test]
    fn peer_bootstrap_is_off_by_default() {
        let c = peer_cfg(&[]).unwrap();
        match &c.discovery {
            DiscoveryBackend::K8s(k) => assert!(k.peer_selector.is_none()),
            _ => panic!("expected k8s backend"),
        }
        assert_eq!(
            c.model.cache_aware.as_ref().unwrap().bootstrap_timeout_ms,
            DEFAULT_KV_BOOTSTRAP_TIMEOUT_MS,
        );
    }

    /// Peers are found through EndpointSlices, so without k8s discovery the
    /// flag would be accepted and then silently ignored.
    #[test]
    fn rejects_peer_selector_without_service_discovery() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://w:30000",
            "--policy",
            "cache_aware",
            "--kv-peer-selector",
            "app=sgl-router",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("requires --service-discovery"), "got: {err}");
    }

    #[test]
    fn rejects_peer_selector_without_cache_aware_policy() {
        let err = into_config_owned(with_model(&[
            "--service-discovery",
            "--selector",
            "app=sglang",
            "--kv-peer-selector",
            "app=sgl-router",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("--policy cache_aware"), "got: {err}");
    }

    /// With an external Indexer there is no local tree to graft into, so the
    /// flag would be accepted and then do nothing.
    #[test]
    fn rejects_peer_selector_with_an_external_indexer() {
        let err = peer_cfg(&[
            "--cache-prefix-provider",
            "indexer",
            "--kv-indexer-endpoint",
            "http://indexer:50051",
            "--kv-peer-selector",
            "app=sgl-router",
        ])
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("--cache-prefix-provider radix_tree"),
            "got: {err}",
        );
    }

    #[test]
    fn kv_bootstrap_timeout_bounds() {
        let parse = |ms: u64| {
            peer_cfg(&[
                "--kv-peer-selector",
                "app=sgl-router",
                "--kv-bootstrap-timeout-ms",
                &ms.to_string(),
            ])
        };
        assert!(parse(MAX_KV_BOOTSTRAP_TIMEOUT_MS).is_ok());
        let err = parse(MAX_KV_BOOTSTRAP_TIMEOUT_MS + 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("ceiling"), "got: {err}");
        let err = parse(0).unwrap_err().to_string();
        assert!(err.contains("greater than zero"), "got: {err}");
    }

    /// An empty selector matches every EndpointSlice in the namespace.
    #[test]
    fn rejects_an_empty_peer_selector() {
        for selector in ["", " , "] {
            let err = peer_cfg(&["--kv-peer-selector", selector])
                .unwrap_err()
                .to_string();
            assert!(err.contains("must not be empty"), "{selector:?} got: {err}");
        }
    }

    /// Without a selector these tune a bootstrap that never runs.
    #[test]
    fn rejects_bootstrap_tuning_without_a_peer_selector() {
        for flag in [
            vec!["--kv-bootstrap-seed-required"],
            vec!["--kv-bootstrap-timeout-ms", "20000"],
            vec!["--kv-bootstrap-fetch-timeout-cap-ms", "60000"],
        ] {
            let err = peer_cfg(&flag).unwrap_err().to_string();
            assert!(
                err.contains("require --kv-peer-selector"),
                "{flag:?} got: {err}"
            );
        }
    }

    #[test]
    fn kv_bootstrap_fetch_timeout_cap_bounds() {
        let parse = |ms: u64| {
            peer_cfg(&[
                "--kv-peer-selector",
                "app=sgl-router",
                "--kv-bootstrap-fetch-timeout-cap-ms",
                &ms.to_string(),
            ])
        };
        let plumbed = |ms: u64| {
            bootstrap_cache_cfg(&["--kv-bootstrap-fetch-timeout-cap-ms", &ms.to_string()])
                .bootstrap_fetch_timeout_cap_ms
        };
        assert_eq!(
            plumbed(MIN_KV_BOOTSTRAP_FETCH_TIMEOUT_CAP_MS),
            MIN_KV_BOOTSTRAP_FETCH_TIMEOUT_CAP_MS
        );
        assert_eq!(
            plumbed(MAX_KV_BOOTSTRAP_TIMEOUT_MS),
            MAX_KV_BOOTSTRAP_TIMEOUT_MS
        );
        for ms in [
            MIN_KV_BOOTSTRAP_FETCH_TIMEOUT_CAP_MS - 1,
            MAX_KV_BOOTSTRAP_TIMEOUT_MS + 1,
        ] {
            let err = parse(ms).unwrap_err().to_string();
            assert!(err.contains("out of range"), "{ms} got: {err}");
        }
    }

    #[test]
    fn seed_required_is_off_by_default_and_opt_in() {
        assert!(!bootstrap_cache_cfg(&[]).bootstrap_seed_required);
        assert!(bootstrap_cache_cfg(&["--kv-bootstrap-seed-required"]).bootstrap_seed_required);
    }

    #[test]
    fn rejects_static_urls_duplicate() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "http://x:30000",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("duplicate"), "got: {err}");
    }

    #[test]
    fn rejects_static_urls_schemeless() {
        let err = into_config_owned(with_model(&["--worker-urls", "10.0.0.1:30000"]))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("not a valid URL") || err.contains("unsupported scheme"),
            "got: {err}"
        );
    }

    #[test]
    fn rejects_static_urls_non_http_scheme() {
        let err = into_config_owned(with_model(&["--worker-urls", "ws://x:30000"]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsupported scheme"), "got: {err}");
    }

    #[test]
    fn k8s_plain_backend() {
        let c = into_config_owned(with_model(&[
            "--service-discovery",
            "--service-discovery-namespace",
            "prod",
            "--selector",
            "app=engines-qwen3",
        ]))
        .unwrap();
        match &c.discovery {
            DiscoveryBackend::K8s(k) => {
                assert_eq!(k.namespace, "prod");
                assert_eq!(
                    k.mode,
                    K8sDiscoveryMode::Plain {
                        label_selector: "app=engines-qwen3".to_string()
                    }
                );
            }
            _ => panic!("expected k8s backend"),
        }
    }

    /// Multiple `--selector` terms AND-join into one comma-separated
    /// label selector.
    #[test]
    fn k8s_plain_selector_joins_multiple_terms() {
        let c = into_config_owned(with_model(&[
            "--service-discovery",
            "--selector",
            "app=sglang",
            "zone=us-east",
        ]))
        .unwrap();
        match &c.discovery {
            DiscoveryBackend::K8s(k) => assert_eq!(
                k.mode,
                K8sDiscoveryMode::Plain {
                    label_selector: "app=sglang,zone=us-east".to_string()
                }
            ),
            _ => panic!("expected k8s backend"),
        }
    }

    /// Empty namespace is intentional — it triggers a cluster-wide watch.
    #[test]
    fn k8s_empty_namespace_watches_all() {
        let c = into_config_owned(with_model(&[
            "--service-discovery",
            "--selector",
            "app=sglang",
        ]))
        .unwrap();
        match &c.discovery {
            DiscoveryBackend::K8s(k) => assert_eq!(k.namespace, ""),
            _ => panic!("expected k8s backend"),
        }
    }

    #[test]
    fn k8s_pd_backend() {
        let c = into_config_owned(with_model(&[
            "--service-discovery",
            "--service-discovery-namespace",
            "default",
            "--prefill-selector",
            "app=sglang,role=prefill",
            "--decode-selector",
            "app=sglang,role=decode",
        ]))
        .unwrap();
        match &c.discovery {
            DiscoveryBackend::K8s(k) => assert_eq!(
                k.mode,
                K8sDiscoveryMode::PdDisaggregation {
                    prefill_selector: "app=sglang,role=prefill".to_string(),
                    decode_selector: "app=sglang,role=decode".to_string(),
                }
            ),
            _ => panic!("expected k8s backend"),
        }
    }

    const PD_K8S: [&str; 5] = [
        "--service-discovery",
        "--prefill-selector",
        "app=sglang,role=prefill",
        "--decode-selector",
        "app=sglang,role=decode",
    ];

    #[test]
    fn pd_version_group_label_reaches_k8s_config() {
        let args: Vec<_> = PD_K8S
            .iter()
            .copied()
            .chain(["--pd-version-group-label", "sglang.ai/version-group"])
            .collect();
        let config = into_config_owned(with_model(&args)).unwrap();
        let DiscoveryBackend::K8s(discovery) = config.discovery else {
            panic!("expected k8s")
        };
        assert_eq!(
            discovery.version_group_label.as_deref(),
            Some("sglang.ai/version-group")
        );
    }

    #[test]
    fn service_discovery_port_name_reaches_k8s_config() {
        let config = into_config_owned(with_model(&[
            "--service-discovery",
            "--selector",
            "app=sglang",
            "--service-discovery-port-name",
            "http",
        ]))
        .unwrap();
        let DiscoveryBackend::K8s(discovery) = config.discovery else {
            panic!("expected k8s")
        };
        assert_eq!(discovery.port_name.as_deref(), Some("http"));
    }

    #[test]
    fn accepts_a_long_service_port_name() {
        // Service port names are DNS-1123 labels, so longer than 15 is fine.
        let config = into_config_owned(with_model(&[
            "--service-discovery",
            "--selector",
            "app=sglang",
            "--service-discovery-port-name",
            "sglang-http-server",
        ]))
        .unwrap();
        let DiscoveryBackend::K8s(discovery) = config.discovery else {
            panic!("expected k8s")
        };
        assert_eq!(discovery.port_name.as_deref(), Some("sglang-http-server"));
    }

    #[test]
    fn rejects_a_bad_service_discovery_port_name() {
        for (args, expected) in [
            (
                vec![
                    "--worker-urls",
                    "http://x:30000",
                    "--service-discovery-port-name",
                    "http",
                ],
                "require --service-discovery",
            ),
            (
                vec![
                    "--service-discovery",
                    "--selector",
                    "app=sglang",
                    "--service-discovery-port-name",
                    "30000",
                ],
                "not a number",
            ),
            (
                vec![
                    "--service-discovery",
                    "--selector",
                    "app=sglang",
                    "--service-discovery-port-name",
                    " http",
                ],
                "not a valid Service port name",
            ),
            (
                vec![
                    "--service-discovery",
                    "--selector",
                    "app=sglang",
                    "--service-discovery-port-name",
                    "HTTP",
                ],
                "not a valid Service port name",
            ),
        ] {
            let err = into_config_owned(with_model(&args))
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "args={args:?} got: {err}");
        }
    }

    #[test]
    fn rejects_pd_version_group_label_outside_k8s_pd() {
        for (args, expected) in [
            (
                vec![
                    "--worker-urls",
                    "http://x:30000",
                    "--pd-version-group-label",
                    "v",
                ],
                "require --service-discovery",
            ),
            (
                vec![
                    "--service-discovery",
                    "--selector",
                    "app=sglang",
                    "--pd-version-group-label",
                    "v",
                ],
                "requires --prefill-selector and --decode-selector",
            ),
            (
                PD_K8S
                    .iter()
                    .copied()
                    .chain(["--pd-version-group-label", " "])
                    .collect(),
                "must not be empty",
            ),
        ] {
            let err = into_config_owned(with_model(&args))
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "args={args:?} got: {err}");
        }
    }

    /// `--service-discovery` with no selector at all fails `resolve_mode`
    /// validation with the `NoSelector` wording.
    #[test]
    fn rejects_k8s_without_selector() {
        let err = into_config_owned(with_model(&["--service-discovery"]))
            .unwrap_err()
            .to_string()
            .to_lowercase();
        assert!(err.contains("none were set"), "got: {err}");
    }

    #[test]
    fn rejects_k8s_partial_pd_selectors() {
        let err = into_config_owned(with_model(&[
            "--service-discovery",
            "--prefill-selector",
            "app=sglang,role=prefill",
        ]))
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("PD mode requires BOTH"),
            "expected PartialPdSelectors wording, got: {err}"
        );
    }

    /// Identical prefill/decode selectors are rejected through the full CLI
    /// path (would silently leave the decode pool empty at runtime).
    #[test]
    fn rejects_k8s_identical_pd_selectors() {
        let err = into_config_owned(with_model(&[
            "--service-discovery",
            "--prefill-selector",
            "app=sglang",
            "--decode-selector",
            "app=sglang",
        ]))
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("must differ"),
            "expected IdenticalPdSelectors wording, got: {err}"
        );
    }

    /// clap rejects an unknown `--policy` value at parse time.
    #[test]
    fn rejects_unknown_policy() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "bogus_policy",
        ]))
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("bogus_policy") || err.contains("policy"),
            "got: {err}"
        );
    }

    #[test]
    fn rejects_removed_cache_aware_zmq_policy() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "cache_aware_zmq",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("cache_aware_zmq"), "got: {err}");
    }

    #[test]
    fn policy_accepts_only_routing_strategies() {
        for value in ["prefix_cache", "overloaded"] {
            let err = into_config_owned(with_model(&[
                "--worker-urls",
                "http://x:30000",
                "--policy",
                value,
            ]))
            .expect_err("score terms and filters are not top-level policies")
            .to_string();
            assert!(err.contains(value), "{value}: {err}");
        }
    }

    #[test]
    fn filters_and_fuse_terms_reject_non_members() {
        let cases = [
            (vec!["--filter", "load_based"], "load_based"),
            (
                vec!["--policy", "fused_score", "--fuse", "sticky"],
                "sticky",
            ),
        ];
        for (args, value) in cases {
            let err = into_config_owned(with_model(
                &[&["--worker-urls", "http://x:30000"], &args[..]].concat(),
            ))
            .expect_err("the option must reject a kind from another layer")
            .to_string();
            assert!(err.contains(value), "{value}: {err}");
        }
    }

    /// `--policy load_based` parses to the load-based selector.
    #[test]
    fn parses_load_based_policy() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://10.0.0.1:30000",
            "--chat-routing",
            "legacy",
            "--policy",
            "load_based",
        ]))
        .unwrap();
        assert_eq!(c.model.policy, PolicyKind::LoadBased);
    }

    /// clap rejects `--cb-threshold 0` because the field is `NonZeroU32`.
    #[test]
    fn rejects_zero_cb_threshold() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--cb-threshold",
            "0",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("cb-threshold"), "got: {err}");
    }

    #[test]
    fn circuit_breaker_is_on_by_default() {
        let c = into_config_owned(with_model(&["--worker-urls", "http://x:30000"])).unwrap();
        let cb = c.model.circuit_breaker.expect("cb enabled");
        assert_eq!(cb.threshold.get(), 3);
        assert_eq!(cb.cool_down_secs, 30);
    }

    #[test]
    fn cb_threshold_keeps_default_cool_down() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--cb-threshold",
            "5",
        ]))
        .unwrap();
        let cb = c.model.circuit_breaker.expect("cb enabled");
        assert_eq!(cb.threshold.get(), 5);
        assert_eq!(cb.cool_down_secs, 30);
    }

    #[test]
    fn cb_cool_down_honors_explicit_override() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--cb-cool-down-secs",
            "10",
        ]))
        .unwrap();
        let cb = c.model.circuit_breaker.expect("cb enabled");
        assert_eq!(cb.threshold.get(), 3);
        assert_eq!(cb.cool_down_secs, 10);
    }

    #[test]
    fn disable_circuit_breaker_turns_it_off() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--disable-circuit-breaker",
        ]))
        .unwrap();
        assert!(c.model.circuit_breaker.is_none());
    }

    #[test]
    fn disable_circuit_breaker_rejects_breaker_settings() {
        for flag in ["--cb-threshold", "--cb-cool-down-secs"] {
            let err = into_config_owned(with_model(&[
                "--worker-urls",
                "http://x:30000",
                "--disable-circuit-breaker",
                flag,
                "5",
            ]))
            .unwrap_err()
            .to_string();
            assert!(err.contains("cannot be used with"), "{flag}: {err}");
        }
    }

    #[test]
    fn kv_indexer_reuses_cache_aware_policy_config() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "cache_aware",
            "--kv-indexer-endpoint",
            "http://indexer:50051",
            "--kv-indexer-query-timeout-ms",
            "75",
            "--kv-indexer-query-max-inflight",
            "17",
        ]))
        .unwrap();
        let cache = c.model.cache_aware.expect("cache-aware config");
        let indexer = cache.kv_indexer_endpoint.expect("Indexer config");
        assert_eq!(indexer.url, "http://indexer:50051");
        assert_eq!(indexer.query_timeout_ms, 75);
        assert_eq!(indexer.query_max_inflight, 17);
    }

    #[test]
    fn kv_indexer_uses_safe_query_defaults() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "cache_aware",
            "--kv-indexer-endpoint",
            "http://indexer:50051",
        ]))
        .unwrap();
        let indexer = c
            .model
            .cache_aware
            .expect("cache-aware config")
            .kv_indexer_endpoint
            .expect("Indexer config");
        assert_eq!(
            indexer.query_timeout_ms,
            DEFAULT_KV_INDEXER_QUERY_TIMEOUT_MS
        );
        assert_eq!(indexer.query_max_inflight, 32);
    }

    #[test]
    fn kv_indexer_requires_cache_aware_policy() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--kv-indexer-endpoint",
            "http://indexer:50051",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("requires --policy cache_aware"), "got: {err}");
    }

    #[test]
    fn kv_indexer_timeout_requires_endpoint() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "cache_aware",
            "--kv-indexer-query-timeout-ms",
            "75",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("requires --kv-indexer-endpoint"));
    }

    #[test]
    fn kv_indexer_max_inflight_requires_endpoint() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "cache_aware",
            "--kv-indexer-query-max-inflight",
            "17",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("requires --kv-indexer-endpoint"));
    }

    #[test]
    fn kv_indexer_max_inflight_must_be_positive() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "cache_aware",
            "--kv-indexer-endpoint",
            "http://indexer:50051",
            "--kv-indexer-query-max-inflight",
            "0",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("must be greater than zero"));
    }

    #[test]
    fn log_format_parses_json() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--log-format",
            "json",
        ]))
        .unwrap();
        assert_eq!(c.observability.log_format, LogFormat::Json);
    }

    #[test]
    fn trace_flags_land_in_the_observability_config() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--enable-trace",
            "--otlp-traces-endpoint",
            "http://otel-collector:4317",
            "--trace-sampler-ratio",
            "0.25",
        ]))
        .unwrap();
        let trace = &c.observability.trace;
        assert!(trace.enable_trace);
        assert_eq!(
            trace.otlp_traces_endpoint.as_deref(),
            Some("http://otel-collector:4317")
        );
        assert_eq!(trace.trace_sampler_ratio, Some(0.25));
    }

    #[test]
    fn trace_level_and_protocol_flags_land_in_the_observability_config() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--trace-level",
            "1",
            "--otlp-traces-protocol",
            "http/protobuf",
        ]))
        .unwrap();
        let trace = &c.observability.trace;
        assert_eq!(trace.trace_level, Some(TraceLevel::WorkerCalls));
        assert_eq!(trace.otlp_traces_protocol, Some(OtlpProtocol::HttpProtobuf));
    }

    #[test]
    fn trace_level_out_of_range_is_rejected() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--trace-level",
            "4",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("--trace-level"), "got: {err}");
    }

    #[test]
    fn trace_is_off_unless_enabled() {
        let c = into_config_owned(with_model(&["--worker-urls", "http://x:30000"])).unwrap();
        assert_eq!(
            c.observability.trace,
            TraceConfig::default(),
            "nothing may be exported until the operator opts in"
        );
    }

    #[test]
    fn trace_sampler_ratio_must_be_a_fraction() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--trace-sampler-ratio",
            "1.5",
        ]))
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("--trace-sampler-ratio must be between 0.0 and 1.0"),
            "got: {err}"
        );
    }

    #[test]
    fn timeout_overrides_land_in_distinct_fields() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--request-timeout-secs",
            "120",
            "--stale-request-timeout-secs",
            "240",
        ]))
        .unwrap();
        assert_eq!(c.proxy.request_timeout_secs, 120);
        assert_eq!(c.router_inflight_load.stale_request_timeout_secs, 240);
    }

    #[test]
    fn sticky_policy_defaults_header_and_tuning() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--chat-routing",
            "legacy",
            "--policy",
            "sticky",
        ]))
        .unwrap();
        assert_eq!(c.model.policy, PolicyKind::Sticky);
        let s = c.model.sticky.expect("sticky config built");
        assert_eq!(s.header_name, "x-sgl-routing-key");
        assert_eq!(s.fallback_policy, StickyFallbackKind::RoundRobin);
        assert_eq!(s.idle_secs, 600);
        assert_eq!(s.eviction_interval_secs, 60);
    }

    #[test]
    fn sticky_fallback_help_lists_only_dependency_free_policies() {
        use clap::CommandFactory;

        let mut command = Cli::command();
        let mut help = Vec::new();
        command.write_long_help(&mut help).unwrap();
        let help = String::from_utf8(help).unwrap();
        let (_, after) = help
            .split_once("--sticky-fallback-policy <STICKY_FALLBACK_POLICY>")
            .expect("sticky fallback option is documented");
        let choices = after
            .split_once("[possible values:")
            .expect("sticky fallback lists its choices")
            .1
            .split_once(']')
            .unwrap()
            .0;

        for value in ["round_robin", "random", "power_of_two", "load_based"] {
            assert!(choices.contains(value), "missing {value}: {choices}");
        }
        for value in [
            "fused_score",
            "score_policy",
            "session_aware",
            "cache_aware",
            "sticky",
        ] {
            assert!(!choices.contains(value), "unexpected {value}: {choices}");
        }
    }

    #[test]
    fn sticky_flags_override_defaults() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--chat-routing",
            "legacy",
            "--policy",
            "sticky",
            "--routing-key-header",
            "x-session-id",
            "--sticky-fallback-policy",
            "load_based",
            "--sticky-idle-secs",
            "120",
            "--sticky-eviction-interval-secs",
            "15",
        ]))
        .unwrap();
        let s = c.model.sticky.expect("sticky config built");
        assert_eq!(s.header_name, "x-session-id");
        assert_eq!(s.fallback_policy, StickyFallbackKind::LoadBased);
        assert_eq!(s.idle_secs, 120);
        assert_eq!(s.eviction_interval_secs, 15);
    }

    #[test]
    fn filter_builds_the_eligibility_config_in_order_and_is_off_by_default() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--chat-routing",
            "legacy",
            "--policy",
            "round_robin",
            "--filter",
            "overloaded,prefix_cache",
            "--max-inflight-requests",
            "64",
            "--prefix-cache-min-share",
            "0.6",
        ]))
        .unwrap();
        let e = c.model.eligibility.expect("--filter must build the config");
        assert_eq!(
            e.filters,
            vec![FilterKind::Overloaded, FilterKind::PrefixCache],
            "order is priority, so it must survive parsing",
        );
        assert_eq!((e.max_in_flight, e.min_prefix_share), (Some(64), Some(0.6)));
        assert_eq!(
            c.model.policy,
            PolicyKind::RoundRobin,
            "not gated on --policy"
        );

        let bare = into_config_owned(with_model(&["--worker-urls", "http://x:30000"])).unwrap();
        assert!(bare.model.eligibility.is_none(), "no --filter, no layer");
    }

    #[test]
    fn filter_misconfigurations_fail_at_startup() {
        let cases: [(&[&str], &str); 8] = [
            (
                &["--filter", "overloaded"],
                "requires --max-inflight-requests",
            ),
            (
                &["--max-inflight-requests", "64"],
                "with --chat-routing legacy",
            ),
            (&["--filter", "prefix_cache"], "require each other"),
            (&["--prefix-cache-min-share", "0.6"], "require each other"),
            (
                &[
                    "--filter",
                    "overloaded,overloaded",
                    "--max-inflight-requests",
                    "64",
                ],
                "listed more than once",
            ),
            (
                &[
                    "--filter",
                    "prefix_cache",
                    "--prefix-cache-min-share",
                    "0.0",
                ],
                "must be in (0, 1]",
            ),
            (
                &["--filter", "overloaded", "--max-inflight-requests", "0"],
                "must be greater than 0",
            ),
            (
                &[
                    "--policy",
                    "sticky",
                    "--filter",
                    "overloaded",
                    "--max-inflight-requests",
                    "1",
                ],
                "cannot be combined with --policy sticky",
            ),
        ];
        for (extra, want) in cases {
            let mut args = vec![
                "--worker-urls",
                "http://x:30000",
                "--chat-routing",
                "legacy",
            ];
            args.extend_from_slice(extra);
            let err = into_config_owned(with_model(&args))
                .unwrap_err()
                .to_string();
            assert!(err.contains(want), "for {extra:?} got: {err}");
        }
    }

    #[test]
    fn non_sticky_policy_leaves_sticky_none() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--chat-routing",
            "legacy",
            "--policy",
            "round_robin",
        ]))
        .unwrap();
        assert!(c.model.sticky.is_none());
    }

    #[test]
    fn rejects_sticky_flags_without_sticky_policy() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--routing-key-header",
            "x-session-id",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("require --policy sticky"), "got: {err}");
    }

    #[test]
    fn rejects_invalid_routing_key_header() {
        // A space is not a legal HTTP header-name character.
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "sticky",
            "--routing-key-header",
            "bad header",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("not a valid HTTP header name"), "got: {err}");
    }

    #[test]
    fn rejects_cache_aware_as_sticky_fallback() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "sticky",
            "--sticky-fallback-policy",
            "cache_aware",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("invalid value"), "got: {err}");
    }

    #[test]
    fn rejects_sticky_as_sticky_fallback() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "sticky",
            "--sticky-fallback-policy",
            "sticky",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("invalid value"), "got: {err}");
    }

    /// A zero eviction interval would panic `tokio::time::interval` at
    /// startup — reject it at config-build time with a clear message.
    #[test]
    fn rejects_zero_sticky_eviction_interval() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "sticky",
            "--sticky-eviction-interval-secs",
            "0",
        ]))
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("--sticky-eviction-interval-secs must be greater than 0"),
            "got: {err}"
        );
    }

    #[test]
    fn rejects_zero_sticky_idle() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--policy",
            "sticky",
            "--sticky-idle-secs",
            "0",
        ]))
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("--sticky-idle-secs must be greater than 0"),
            "got: {err}"
        );
    }

    /// `argv` is space-split, so a case reads as the command line an operator
    /// would type. Model + worker URL are supplied.
    fn cfg_of(argv: &str) -> Result<Config> {
        let extra: Vec<&str> = argv.split_whitespace().collect();
        into_config_owned(with_model(
            &[&["--worker-urls", "http://10.0.0.1:30000"], &extra[..]].concat(),
        ))
    }

    /// `cfg_of` on the legacy routing path, for flags only it accepts.
    fn legacy_cfg_of(argv: &str) -> Result<Config> {
        cfg_of(&format!("--chat-routing legacy {argv}"))
    }

    fn fuse_err(argv: &str) -> String {
        legacy_cfg_of(argv).unwrap_err().to_string()
    }

    /// Resolved terms as `(kind, weight)` pairs; `None` when the policy is
    /// not `fused_score` and so builds no term list at all.
    fn fused_of(argv: &str) -> Option<Vec<(ScoreTermKind, Option<f32>)>> {
        let ts = legacy_cfg_of(argv).unwrap().model.fused?;
        Some(ts.iter().map(|t| (t.kind, t.weight)).collect())
    }

    fn fuse_ok(argv: &str) -> Vec<(ScoreTermKind, Option<f32>)> {
        fused_of(argv).expect("fused_score builds a term list")
    }

    /// `score_policy` is an independent top-level policy.
    #[test]
    fn score_policy_is_a_top_level_policy_with_its_own_cli_spelling() {
        use PolicyKind::ScorePolicy;
        use ScoreTermKind::{LoadBased, PrefixCache};
        let pair = [(PrefixCache, None), (LoadBased, None)];
        let config = legacy_cfg_of("--policy score_policy").unwrap();
        assert_eq!(config.model.policy, ScorePolicy);
        assert_eq!(
            config
                .model
                .fused
                .expect("score_policy must resolve its score terms")
                .iter()
                .map(|t| (t.kind, t.weight))
                .collect::<Vec<_>>(),
            pair,
        );
        assert_eq!(
            fuse_ok("--policy score_policy --fuse prefix_cache=2.0,load_based=0.3"),
            [(PrefixCache, Some(2.0)), (LoadBased, Some(0.3))],
        );
    }

    /// `fused_score` keeps the compatibility entry point.
    #[test]
    fn fuse_defaults_to_the_useful_pair_and_parses_weights() {
        use ScoreTermKind::{LoadBased, PrefixCache, Random};
        let pair = [(PrefixCache, None), (LoadBased, None)];
        assert_eq!(fuse_ok("--policy fused_score"), pair);
        // Comma-separated, order preserved, weight optional per term.
        assert_eq!(
            fuse_ok("--policy fused_score --fuse load_based=0.3,random"),
            [(LoadBased, Some(0.3)), (Random, None)],
        );
        assert!(fused_of("").is_none(), "round_robin builds no term list");
    }

    #[test]
    fn fuse_rejects_non_finite_and_negative_weights() {
        for bad in ["nan", "NaN", "inf", "-inf", "-0.5", "banana"] {
            let err = fuse_err(&format!("--policy fused_score --fuse load_based={bad}"));
            assert!(err.contains("load_based"), "{bad}: names the term: {err}");
            assert!(
                err.contains("must be finite and >= 0") || err.contains("is not a number"),
                "{bad}: {err}",
            );
        }
        for good in ["0", "0.3", "2", "1e3"] {
            let got = fuse_ok(&format!("--policy fused_score --fuse load_based={good}"))[0].1;
            assert_eq!(got, Some(good.parse::<f32>().unwrap()));
        }
    }

    #[test]
    fn fuse_rejects_malformed_compositions() {
        let cases: [(&str, &[&str]); 6] = [
            ("--fuse load_based", &["--fuse requires", "fused_score"]),
            (
                "--policy fused_score --fuse fused_score,load_based",
                &["fused_score", "not a score term"],
            ),
            (
                "--policy fused_score --fuse load_based,load_based",
                &["load_based", "listed more than once"],
            ),
            (
                "--policy score_policy --fuse score_policy,load_based",
                &["score_policy", "not a score term"],
            ),
            (
                "--policy fused_score --fuse not_a_policy",
                &["not_a_policy", "is not a score term"],
            ),
            (
                "--policy sticky --sticky-fallback-policy prefix_cache",
                &["prefix_cache", "invalid value"],
            ),
        ];
        for (argv, wants) in cases {
            let err = fuse_err(argv);
            for want in wants {
                assert!(err.contains(want), "{argv}: want {want:?}, got: {err}");
            }
        }
    }

    #[test]
    fn session_aware_builds_affinity_config_from_its_cli_knobs() {
        let config = legacy_cfg_of(
            "--policy session_aware --session-id-header x-agent-session --stable-pair \
             --affinity-mode strict --session-affinity-mode global-rebind",
        )
        .unwrap();
        let affinity = config
            .model
            .affinity
            .expect("session policy needs affinity config");

        assert_eq!(config.model.policy, PolicyKind::SessionAware);
        assert_eq!(affinity.session_id_header, "x-agent-session");
        assert!(affinity.stable_pair);
        assert_eq!(affinity.mode, AffinityMode::Strict);
        assert_eq!(
            affinity.session_affinity_mode,
            SessionAffinityMode::GlobalRebind
        );
    }

    #[test]
    fn native_cache_pressure_flags_build_the_guard_contract() {
        let config = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
             --disable-pressure-guard --pressure-abs-threshold-tokens 2048 \
             --pressure-abs-threshold-ms 3.5 --pressure-rel-threshold 2.0",
        )
        .unwrap();
        let affinity = config
            .model
            .affinity
            .expect("cache-aware needs affinity config");
        assert!(!affinity.pressure_guard);
        assert_eq!(affinity.pressure_abs_threshold_tokens, 2_048);
        assert_eq!(affinity.pressure_abs_threshold_ms, Some(3.5));
        assert_eq!(affinity.pressure_rel_threshold, 2.0);
    }

    #[test]
    fn rejects_removed_affinity_aware_range_flag() {
        let error = cfg_of("--policy session_aware --affinity-aware-range global-first")
            .unwrap_err()
            .to_string();
        assert!(error.contains("unexpected argument '--affinity-aware-range'"));
    }

    #[test]
    fn session_affinity_mode_accepts_all_new_values() {
        for (value, expected) in [
            ("bucket", SessionAffinityMode::Bucket),
            ("global-rebind", SessionAffinityMode::GlobalRebind),
            ("global-preserve", SessionAffinityMode::GlobalPreserve),
        ] {
            let config = legacy_cfg_of(&format!(
                "--policy session_aware --session-affinity-mode {value}"
            ))
            .unwrap();
            assert_eq!(
                config.model.affinity.unwrap().session_affinity_mode,
                expected
            );
        }
    }

    #[test]
    fn session_aware_configures_bounded_assignment_lifetime() {
        let config = cfg_of(
            "--policy session_aware --session-idle-secs 120 \
             --session-eviction-interval-secs 15",
        )
        .unwrap();
        let affinity = config.model.affinity.expect("session affinity config");
        assert_eq!(affinity.session_idle_secs, 120);
        assert_eq!(affinity.session_eviction_interval_secs, 15);
    }

    #[test]
    fn cache_aware_accepts_indexer_endpoint_and_rejects_affinity_knobs_elsewhere() {
        let config = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
             --kv-indexer-query-timeout-ms 40 \
             --cache-affinity-min-matched-tokens 512 --cache-affinity-min-match-ratio 0.25 \
             --cache-candidate-min-workers 4 --cache-candidate-ratio 0.1 \
             --cache-candidate-max-workers 16 --cache-switch-margin-tokens 128",
        )
        .unwrap();
        assert_eq!(config.model.policy, PolicyKind::CacheAware);
        assert_eq!(
            config
                .model
                .cache_aware
                .as_ref()
                .expect("cache-aware needs indexer config")
                .kv_indexer_endpoint
                .as_ref()
                .map(|indexer| indexer.url.as_str()),
            Some("http://indexer:50051"),
        );
        let indexer_timeout_ms = config
            .model
            .cache_aware
            .as_ref()
            .and_then(|cache| cache.kv_indexer_endpoint.as_ref())
            .expect("cache-aware needs indexer config")
            .query_timeout_ms;
        let affinity = config
            .model
            .affinity
            .expect("cache-aware needs candidate config");
        assert_eq!(affinity.cache_affinity_min_matched_tokens, Some(512));
        assert_eq!(affinity.cache_affinity_min_match_ratio, Some(0.25));
        assert_eq!(affinity.cache_candidate_min_workers, 4);
        assert_eq!(affinity.cache_candidate_ratio, 0.1);
        assert_eq!(affinity.cache_candidate_max_workers, 16);
        assert_eq!(affinity.cache_switch_margin_tokens, 128);
        assert_eq!(indexer_timeout_ms, 40);

        let defaults =
            legacy_cfg_of("--policy cache_aware --kv-indexer-endpoint http://indexer:50051")
                .unwrap();
        let defaults_indexer_timeout_ms = defaults
            .model
            .cache_aware
            .as_ref()
            .and_then(|cache| cache.kv_indexer_endpoint.as_ref())
            .expect("default indexer config")
            .query_timeout_ms;
        let defaults_affinity = defaults
            .model
            .affinity
            .expect("default cache candidate config");
        assert_eq!(
            defaults_affinity.cache_affinity_min_matched_tokens,
            Some(1_024)
        );
        assert_eq!(defaults_affinity.cache_affinity_min_match_ratio, None);
        assert_eq!(
            defaults_indexer_timeout_ms,
            DEFAULT_KV_INDEXER_QUERY_TIMEOUT_MS
        );

        let err = legacy_cfg_of("--policy power_of_two --stable-pair")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("--stable-pair") && err.contains("session_aware"),
            "got: {err}"
        );

        let err = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 --stable-pair",
        )
        .expect_err("Cache-Aware has no stable backup")
        .to_string();
        assert!(err.contains("--stable-pair"), "got: {err}");
    }

    #[test]
    fn worker_queue_limit_requires_cache_aware_and_a_positive_value() {
        let config = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
             --worker-queue-limit 4",
        )
        .unwrap();
        assert_eq!(
            config
                .model
                .affinity
                .expect("cache-aware needs affinity config")
                .worker_queue_limit,
            Some(4)
        );

        // Unset, the gate is disabled.
        let defaults =
            legacy_cfg_of("--policy cache_aware --kv-indexer-endpoint http://indexer:50051")
                .unwrap();
        assert_eq!(
            defaults
                .model
                .affinity
                .expect("default affinity config")
                .worker_queue_limit,
            None
        );

        let err = legacy_cfg_of("--policy power_of_two --worker-queue-limit 4")
            .expect_err("the gate only governs cache-affinity selection")
            .to_string();
        assert!(
            err.contains("cache candidate tuning flags require --policy cache_aware"),
            "got: {err}"
        );
        let err = legacy_cfg_of("--policy session_aware --route-by-uncached-tokens")
            .expect_err("bucket matching on E only runs under cache_aware")
            .to_string();
        assert!(
            err.contains("cache candidate tuning flags require --policy cache_aware"),
            "got: {err}"
        );

        let err = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
             --worker-queue-limit 0",
        )
        .expect_err("a zero limit would reject every queue reading")
        .to_string();
        assert!(err.contains("--worker-queue-limit"), "got: {err}");

        // A zero limit is wrong under every policy, so the value error must
        // win over the policy error rather than being masked by it.
        let err = legacy_cfg_of("--policy power_of_two --worker-queue-limit 0")
            .expect_err("a zero limit is rejected regardless of policy")
            .to_string();
        assert!(err.contains("--worker-queue-limit"), "got: {err}");
    }

    #[test]
    fn saturation_queue_floor_requires_the_queue_gate_and_stays_below_it() {
        let config = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
             --worker-queue-limit 4 --saturation-queue-floor 2",
        )
        .unwrap();
        assert_eq!(
            config
                .model
                .affinity
                .expect("cache-aware needs affinity config")
                .saturation_queue_floor,
            Some(2)
        );

        // Unset, the pin is disabled and the gate behaves as before.
        let defaults = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
             --worker-queue-limit 4",
        )
        .unwrap();
        assert_eq!(
            defaults
                .model
                .affinity
                .expect("default affinity config")
                .saturation_queue_floor,
            None
        );

        // Without the gate there is no diversion to cancel.
        let err = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
             --saturation-queue-floor 2",
        )
        .expect_err("the floor modifies the gate's diversion")
        .to_string();
        assert!(err.contains("--saturation-queue-floor"), "got: {err}");
        assert!(err.contains("--worker-queue-limit"), "got: {err}");

        // A floor above the limit would declare saturation while workers
        // the gate still admits exist.
        let err = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
             --worker-queue-limit 4 --saturation-queue-floor 5",
        )
        .expect_err("floor must not exceed the limit")
        .to_string();
        assert!(err.contains("at most"), "got: {err}");

        let err = legacy_cfg_of(
            "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
             --worker-queue-limit 4 --saturation-queue-floor 0",
        )
        .expect_err("a zero floor would reject every queue reading")
        .to_string();
        assert!(err.contains("--saturation-queue-floor"), "got: {err}");

        let err = legacy_cfg_of(
            "--policy power_of_two --worker-queue-limit 4 --saturation-queue-floor 2",
        )
        .expect_err("the pin only governs cache-affinity selection")
        .to_string();
        assert!(
            err.contains("cache candidate tuning flags require --policy cache_aware"),
            "got: {err}"
        );
    }

    #[test]
    fn cache_candidate_cli_rejects_invalid_bounds() {
        for (args, expected) in [
            (
                "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
                 --cache-affinity-min-match-ratio 1.1",
                "--cache-affinity-min-match-ratio",
            ),
            (
                "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
                 --cache-candidate-min-workers 9 --cache-candidate-max-workers 8",
                "--cache-candidate-min-workers",
            ),
            (
                "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
                 --cache-candidate-ratio=-0.1",
                "--cache-candidate-ratio",
            ),
            (
                "--policy cache_aware --kv-indexer-endpoint http://indexer:50051 \
                 --kv-indexer-query-timeout-ms 0",
                "--kv-indexer-query-timeout-ms",
            ),
        ] {
            let err = cfg_of(args)
                .expect_err("invalid candidate bound")
                .to_string();
            assert!(err.contains(expected), "got: {err}");
        }
    }

    #[test]
    fn cache_aware_defaults_to_router_radix_tree() {
        let config = cfg_of("--policy cache_aware")
            .expect("native cache-aware should not require an Indexer endpoint");
        let cache = config
            .model
            .cache_aware
            .expect("native cache-aware needs its default configuration");
        assert_eq!(cache.prefix_provider, CachePrefixProvider::RadixTree);
        assert!(cache.kv_indexer_endpoint.is_none());
    }

    #[test]
    fn pending_prefix_consult_below_defaults_and_validates() {
        let cache = cfg_of("--policy cache_aware --cache-pending-prefix-ttl-ms 500")
            .unwrap()
            .model
            .cache_aware
            .unwrap();
        assert_eq!(
            cache.pending_prefix_consult_below, None,
            "off unless asked for"
        );
        let cache = cfg_of(
            "--policy cache_aware --cache-pending-prefix-ttl-ms 500 \
             --cache-pending-prefix-consult-below 1",
        )
        .unwrap()
        .model
        .cache_aware
        .unwrap();
        assert_eq!(cache.pending_prefix_consult_below, Some(1.0));
        for args in [
            "--policy cache_aware --cache-pending-prefix-consult-below 0.5",
            "--policy cache_aware --cache-pending-prefix-ttl-ms 500 --cache-pending-prefix-consult-below 1.5",
            "--policy cache_aware --cache-pending-prefix-ttl-ms 500 --cache-pending-prefix-consult-below 0",
            "--policy cache_aware --cache-pending-prefix-ttl-ms 500 --cache-pending-prefix-consult-below NaN",
        ] {
            let err = cfg_of(args).unwrap_err().to_string();
            assert!(err.contains("--cache-pending-prefix-consult-below"), "{args}: {err}");
        }
    }

    #[test]
    fn pending_prefix_max_followers_rides_on_the_ttl() {
        let cache = cfg_of(
            "--policy cache_aware --cache-pending-prefix-ttl-ms 500 \
             --cache-pending-prefix-max-followers 8",
        )
        .unwrap()
        .model
        .cache_aware
        .unwrap();
        assert_eq!(cache.pending_prefix_max_followers, 8);
        let unset = cfg_of("--policy cache_aware --cache-pending-prefix-ttl-ms 500")
            .unwrap()
            .model
            .cache_aware
            .unwrap();
        assert_eq!(
            unset.pending_prefix_max_followers, 0,
            "unbounded by default"
        );
        let err = cfg_of("--policy cache_aware --cache-pending-prefix-max-followers 8")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("--cache-pending-prefix-max-followers"),
            "{err}"
        );
    }

    /// Reorg's cache-aware groups build their own prefix provider; it must honor
    /// --cache-pending-prefix-consult-below like the other routing path does.
    #[tokio::test]
    async fn reorg_prefix_provider_honors_pending_consult_below() {
        let state = crate::state::kv_events::KvEventIndex::new();
        let provider = |argv: &str| {
            let config = cfg_of(argv).unwrap();
            crate::policies_reorg::factory::local_prefix_provider(&config.model, &state)
        };
        let set = provider(
            "--chat-routing reorg --policy cache_aware --cache-pending-prefix-ttl-ms 60000 \
             --cache-pending-prefix-consult-below 0.8",
        );
        assert_eq!(set.pending_consult_below(), Some(0.8));
        let unset = provider(
            "--chat-routing reorg --policy cache_aware --cache-pending-prefix-ttl-ms 60000",
        );
        assert_eq!(unset.pending_consult_below(), None);
    }

    #[test]
    fn pending_prefix_ttl_needs_the_local_radix_tree() {
        let cache = cfg_of("--policy cache_aware --cache-pending-prefix-ttl-ms 500")
            .unwrap()
            .model
            .cache_aware
            .unwrap();
        assert_eq!(cache.pending_prefix_ttl_ms, 500);
        for args in [
            "--policy cache_aware --cache-pending-prefix-ttl-ms 0",
            "--policy power_of_two --cache-pending-prefix-ttl-ms 500",
            "--policy cache_aware --kv-indexer-endpoint http://i:1 --cache-pending-prefix-ttl-ms 500",
        ] {
            let err = cfg_of(args).unwrap_err().to_string();
            assert!(err.contains("--cache-pending-prefix-ttl-ms"), "{args}: {err}");
        }
    }

    #[test]
    fn decode_policy_defaults_to_p2_and_accepts_legacy_compatibility_mode() {
        let default_config = cfg_of("--policy power_of_two").unwrap();
        assert_eq!(
            default_config.model.decode_policy,
            DecodePolicyKind::PowerOfTwo
        );

        let legacy_config = legacy_cfg_of("--decode-policy legacy_host_affinity").unwrap();
        assert_eq!(
            legacy_config.model.decode_policy,
            DecodePolicyKind::LegacyHostAffinity
        );
    }

    #[test]
    fn dp_rank_policy_requires_dp_aware_and_accepts_least_tokens() {
        assert_eq!(
            cfg_of("--policy power_of_two --dp-aware")
                .unwrap()
                .model
                .dp_rank_policy,
            DpRankPolicy::LeastInFlight
        );
        assert_eq!(
            cfg_of("--policy power_of_two --dp-aware --dp-rank-policy least_tokens")
                .unwrap()
                .model
                .dp_rank_policy,
            DpRankPolicy::LeastTokens
        );
        assert!(cfg_of("--policy power_of_two --dp-rank-policy least_tokens").is_err());
    }

    #[test]
    fn decode_dp_rank_policy_defaults_to_dp_rank_policy_and_can_differ() {
        let model = |args: &str| cfg_of(args).unwrap().model;
        let inherited = model("--policy power_of_two --dp-aware --dp-rank-policy least_tokens");
        assert_eq!(inherited.decode_dp_rank_policy(), DpRankPolicy::LeastTokens);
        let split = model("--policy power_of_two --dp-aware --decode-dp-rank-policy least_tokens");
        assert_eq!(split.dp_rank_policy, DpRankPolicy::LeastInFlight);
        assert_eq!(split.decode_dp_rank_policy(), DpRankPolicy::LeastTokens);
        let both = model(
            "--policy power_of_two --dp-aware --dp-rank-policy round_robin \
             --decode-dp-rank-policy least_in_flight",
        );
        assert_eq!(both.dp_rank_policy, DpRankPolicy::RoundRobin);
        assert_eq!(both.decode_dp_rank_policy(), DpRankPolicy::LeastInFlight);
        assert!(cfg_of("--policy power_of_two --decode-dp-rank-policy least_tokens").is_err());
    }

    #[test]
    fn bucket_config_json_is_loaded_and_validated_at_startup() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            file.path(),
            r#"{
                "ttft_slo_policy": "slo_first",
                "tps_slo_policy": "best_effort",
                "buckets": [
                    {
                        "id": "p-fast",
                        "stage": "prefill",
                        "rank": 10,
                        "worker_ids": ["http://worker:30000"],
                        "max_extend_tokens": 4096,
                        "max_context_tokens": 8192,
                        "ttft_p95_at_capacity_ms": 120
                    }
                ]
            }"#,
        )
        .unwrap();
        let path = file.path().to_str().unwrap().to_string();
        let config = into_config_owned(with_model(&[
            "--worker-urls",
            "http://worker:30000",
            "--chat-routing",
            "legacy",
            "--bucket-config",
            &path,
        ]))
        .unwrap();

        let buckets = config
            .model
            .bucket_config
            .expect("Bucket config must be retained");
        assert_eq!(buckets.buckets.len(), 1);
        assert_eq!(buckets.buckets[0].id, "p-fast");
        assert_eq!(
            buckets.ttft_slo_policy,
            crate::config::SloBucketPolicy::SloFirst
        );
        assert_eq!(
            buckets.tps_slo_policy,
            crate::config::SloBucketPolicy::BestEffort
        );
    }

    #[tokio::test]
    async fn reorg_bucket_config_builds_complete_buckets_and_rejects_invalid_ones() {
        use crate::buckets_reorg::{BucketResolver, SloPreference};
        use serde_json::json;
        fn build(buckets: &serde_json::Value) -> Result<BucketResolver> {
            let file = tempfile::NamedTempFile::new()?;
            std::fs::write(file.path(), buckets.to_string())?;
            let config = into_config_owned(with_model(&[
                "--worker-urls",
                "http://worker:30000",
                "--chat-routing",
                "reorg",
                "--policy",
                "session_aware",
                "--bucket-config",
                file.path().to_str().unwrap(),
            ]))?;
            let state = crate::state::kv_events::KvEventIndex::new();
            let (resolver, _) =
                crate::policies_reorg::factory::build_resolver(&config.model, &state, None)?;
            Ok(resolver)
        }
        let resolver = build(&json!({
            "ttft_slo": "slo_first",
            "buckets": [
                {"id": "short", "max_input_tokens": 4096, "plain": {
                    "worker_ids": ["a"], "admission": {"max_kv_usage": 0.9},
                    "affinity": {"mode": "balanced", "balanced_by": "running_requests"}
                }},
                {"id": "long", "rank": 1, "prefill": {}, "decode": {"policy": "power_of_two", "worker_services": ["ns/decode"]}}
            ]
        }))
        .unwrap();
        assert_eq!(resolver.ttft_slo, SloPreference::SloFirst);
        let shape: Vec<_> = (resolver.buckets.iter())
            .map(|b| (b.id.as_str(), b.rank, b.limits.max))
            .collect();
        assert_eq!(shape, [("short", 0, Some(4096)), ("long", 1, None)]);
        let crate::buckets_reorg::BucketGroups::Pd { decode, .. } = &resolver.buckets[1].groups
        else {
            panic!("expected PD bucket");
        };
        assert_eq!(
            decode.worker_services.as_ref().unwrap(),
            &["ns/decode".into()].into()
        );
        for bad in [
            json!({"buckets": []}),
            json!({"buckets": [{"id": "x", "plain": {}, "prefill": {}}]}),
            json!({"buckets": [{"id": "x", "prefill": {}}]}),
            json!({"buckets": [{"id": "x", "plain": {}}, {"id": "x", "plain": {}}]}),
            json!({"buckets": [{"id": "x", "plain": {"policy": "cache_aware"}}]}),
            json!({"buckets": [{"id": "x", "plain": {"admission": {"max_kv_usage": 2.0}}}]}),
            json!({"buckets": [{"id": "x", "plain": {"admission": {"max_kv_tokens": 1}}}]}),
            json!({"buckets": [{"id": "x", "plain": {"admission": {"max_running_usage": 0}}}]}),
            json!({"buckets": [{"id": "x", "plain": {"admission": {"max_waiting_requests": 0}}}]}),
            json!({"buckets": [{"id": "", "plain": {}}]}),
            json!({"buckets": [{"id": "x", "min_input_tokens": 9, "max_input_tokens": 8, "plain": {}}]}),
            json!({"buckets": [{"id": "x", "min_input_tokens": 9, "max_context_tokens": 8, "plain": {}}]}),
            json!({"buckets": [{"id": "x", "max_context_tokens": 0, "plain": {}}]}),
            json!({"buckets": [{"id": "x", "ttft_ms": 0, "plain": {}}]}),
            json!({"buckets": [{"id": "x", "tokens_per_second": 0.0, "plain": {}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_ids": []}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_ids": [""]}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_ids": [" \t"]}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_services": []}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_services": ["short"]}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_services": ["ns/"]}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_services": ["/short"]}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_services": ["ns/short/extra"]}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_services": ["ns/ short"]}}]}),
            json!({"buckets": [{"id": "x", "plain": {"worker_ids": ["a"], "worker_services": ["ns/short"]}}]}),
            json!({"buckets": [{"id": "x", "plain": {"affinity": {"mode": "strict"}}}]}),
            json!({"buckets": [{"id": "x", "plain": {"affinity": {"balanced_by": "running_requests"}}}]}),
            json!({"buckets": [{"id": "x", "plain": {"affinity": {"mode": "balanced", "load_factor": 0.5}}}]}),
            json!({"buckets": [{"id": "x", "plain": {"affinity": {"load_gap": 1, "mode": "balanced", "extra": 1}}}]}),
            json!({"buckets": [{"id": "x", "plain": {"policy": "power_of_two", "affinity": {"mode": "balanced"}}}]}),
        ] {
            assert!(build(&bad).is_err(), "accepted {bad}");
        }
    }

    /// The flag reaches `ModelConfig`, and is opt-in: unset leaves the model
    /// with an empty sampling contract, so no request is ever checked.
    #[test]
    fn override_sampling_params_reaches_the_model_config() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--override-sampling-params",
            r#"{"temperature": 1, "top_p": 0.95}"#,
        ]))
        .unwrap();
        assert_eq!(c.model.sampling_overrides.params.len(), 2);
        // `reject` is the default mode: declaring a contract is the usual
        // reason to declare one.
        assert_eq!(c.model.sampling_overrides.conflict, ConflictPolicy::Reject);

        let c = into_config_owned(with_model(&["--worker-urls", "http://x:30000"])).unwrap();
        assert!(c.model.sampling_overrides.params.is_empty());
    }

    #[test]
    fn sampling_param_conflict_selects_the_mode() {
        let c = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--override-sampling-params",
            r#"{"temperature": 1}"#,
            "--sampling-param-conflict",
            "allow",
        ]))
        .unwrap();
        assert_eq!(c.model.sampling_overrides.conflict, ConflictPolicy::Allow);

        // The mode alone governs nothing, so clap rejects it (`requires`).
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--sampling-param-conflict",
            "reject",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("--override-sampling-params"), "got: {err}");
    }

    /// A malformed contract fails the launch with the parser's own message,
    /// rather than starting a router that 400s every request at the engine.
    #[test]
    fn malformed_override_sampling_params_fails_the_launch() {
        let err = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--override-sampling-params",
            r#"{"temp": 1}"#,
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown parameter"), "got: {err}");
    }

    #[test]
    fn default_chat_template_kwargs_reaches_the_model_config() {
        let kwargs = serde_json::json!({"thinking": true, "reasoning_effort": "high"});
        let config = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--default-chat-template-kwargs",
            &kwargs.to_string(),
        ]))
        .unwrap();
        assert_eq!(
            serde_json::to_value(config.model.default_chat_template_kwargs).unwrap(),
            kwargs
        );

        let defaults = into_config_owned(with_model(&["--worker-urls", "http://x:30000"])).unwrap();
        assert!(defaults.model.default_chat_template_kwargs.is_empty());
    }

    #[test]
    fn malformed_default_chat_template_kwargs_fails_the_launch() {
        for kwargs in [
            r#"{"thinking": true"#,
            "[]",
            "null",
            "true",
            "42",
            r#""high""#,
        ] {
            let err = into_config_owned(with_model(&[
                "--worker-urls",
                "http://x:30000",
                "--default-chat-template-kwargs",
                kwargs,
            ]))
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("--default-chat-template-kwargs must be a JSON object"),
                "kwargs={kwargs}, got: {err}"
            );
        }
    }

    #[test]
    fn input_ids_forwarding_can_be_disabled_for_the_model() {
        let defaults = into_config_owned(with_model(&["--worker-urls", "http://x:30000"])).unwrap();
        assert!(!defaults.model.disable_input_ids_forwarding);
        let disabled = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--disable-input-ids-forwarding",
        ]))
        .unwrap();
        assert!(disabled.model.disable_input_ids_forwarding);
    }

    #[test]
    fn tokenizer_backend_and_l1_cache_are_plumbed() {
        let defaults = into_config_owned(with_model(&["--worker-urls", "http://x:30000"])).unwrap();
        assert_eq!(defaults.model.tokenizer, TokenizerConfig::default());
        assert_eq!(defaults.model.tokenizer.backend, TokenizerBackend::Hf);
        let fast = into_config_owned(with_model(&[
            "--worker-urls",
            "http://x:30000",
            "--tokenizer-backend",
            "fast",
            "--tokenizer-l1-cache-mb",
            "4096",
        ]))
        .unwrap();
        assert_eq!(
            fast.model.tokenizer,
            TokenizerConfig {
                backend: TokenizerBackend::Fast,
                l1_cache_mb: 4096,
            }
        );
    }

    #[test]
    fn replica_coordinates_are_plumbed_and_validated() {
        let affinity = cfg_of("--policy cache_aware --replica-index 1 --replica-count 3")
            .unwrap()
            .model
            .affinity
            .expect("cache-aware needs affinity config");
        assert_eq!(affinity.replica_index, Some(1));
        assert_eq!(affinity.replica_count, Some(3));

        // Unset keeps the sampled fallback (unless peer discovery positions it).
        let defaults = cfg_of("--policy cache_aware").unwrap();
        let affinity = defaults.model.affinity.expect("default affinity config");
        assert_eq!(affinity.replica_index, None);
        assert_eq!(affinity.replica_count, None);

        let err = cfg_of("--policy cache_aware --replica-index 3 --replica-count 3")
            .expect_err("an index at the count has no stripe")
            .to_string();
        assert!(err.contains("--replica-index"), "got: {err}");

        let err = cfg_of("--policy power_of_two --replica-index 0 --replica-count 2")
            .expect_err("replica coordinates require cache_aware")
            .to_string();
        assert!(err.contains("--policy cache_aware"), "got: {err}");

        // Either flag alone is refused by clap.
        for flags in [
            "--policy cache_aware --replica-index 0",
            "--policy cache_aware --replica-count 3",
        ] {
            cfg_of(flags).expect_err("the flags require each other");
        }

        // Only the default (reorg) routing implements the stripe: legacy
        // routing must refuse the flags rather than accept-and-ignore them.
        let err = legacy_cfg_of("--policy cache_aware --replica-index 1 --replica-count 3")
            .expect_err("legacy routing never reads the replica coordinates")
            .to_string();
        assert!(err.contains("--chat-routing legacy"), "got: {err}");
    }

    #[test]
    fn min_load_choices_is_plumbed_and_validated() {
        let reorg = cfg_of("--policy cache_aware --min-load-choices 8").unwrap();
        assert_eq!(
            reorg
                .model
                .affinity
                .expect("reorg cache-aware needs affinity config")
                .min_load_choices,
            8
        );

        let config = legacy_cfg_of("--policy cache_aware --min-load-choices 5").unwrap();
        assert_eq!(
            config
                .model
                .affinity
                .expect("cache-aware needs affinity config")
                .min_load_choices,
            5
        );

        // Unset keeps the pre-existing power-of-2 behavior.
        let defaults = legacy_cfg_of("--policy cache_aware").unwrap();
        assert_eq!(
            defaults
                .model
                .affinity
                .expect("default affinity config")
                .min_load_choices,
            2
        );

        let err = legacy_cfg_of("--policy cache_aware --min-load-choices 0")
            .expect_err("a zero sample size would select nothing")
            .to_string();
        assert!(err.contains("--min-load-choices"), "got: {err}");

        let err = legacy_cfg_of("--policy power_of_two --min-load-choices 3")
            .expect_err("the knob only tunes the cache-aware fallback")
            .to_string();
        assert!(
            err.contains("cache candidate tuning flags require --policy cache_aware"),
            "got: {err}"
        );
    }
}
