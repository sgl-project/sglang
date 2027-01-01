pub const DEFAULT_SESSION_END_HEADER: &str = "x-session-end";
pub const DEFAULT_SESSION_ADMISSION_WAIT_MS: u64 = 30_000;
use crate::config::sampling::SamplingOverrides;
use reqwest::header::HeaderValue;
use serde::Deserialize;
use std::num::NonZeroU32;

/// Single-model configuration built and validated by [`crate::config::Cli::into_config`].
#[derive(Debug, Clone)]
pub struct Config {
    pub server: ServerConfig,
    pub observability: ObservabilityConfig,
    pub model: ModelConfig,
    /// Discovery mode resolved from CLI options; static URLs are checked by [`Config::validate`].
    pub discovery: DiscoveryBackend,
    pub proxy: ProxyConfig,
    pub router_inflight_load: InflightLoadConfig,
}

/// Outbound request timeout and retry settings.
#[derive(Debug, Clone)]
pub struct ProxyConfig {
    /// Timeout for upstream response headers, and for a non-streaming body.
    /// SGLang's chat endpoint sends streaming headers with the first token.
    /// Counts as a circuit-breaker failure.
    pub request_timeout_secs: u64,
    /// Maximum silence between streamed upstream chunks before the stream fails.
    pub stream_idle_timeout_secs: u64,
    /// Dispatch attempts per request, including the first; 1 disables retries.
    /// Defaults to 2: one retry on a worker the request has not tried.
    pub max_attempts: NonZeroU32,
    /// Backoff before the first retry, doubling per retry up to `max_backoff_ms`.
    pub initial_backoff_ms: u64,
    /// Upper bound on any one backoff.
    pub max_backoff_ms: u64,
    /// PD: requests per prefill DP rank sent to decode before their first token.
    pub decode_dispatch_limit: Option<NonZeroU32>,
    /// PD: return decode's response only once prefill completes.
    pub stream_after_prefill: bool,
    /// PD: send a request for at most one token to prefill alone, skipping
    /// decode, when the prefill engine reports it can answer one.
    pub one_token_on_prefill_only: bool,
    pub mm_prefetch: MmPrefetchConfig,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmPrefetchConfig {
    pub enabled: bool,
    pub timeout_secs: u64,
    pub retries: u32,
    pub max_image_bytes: u64,
    pub max_request_bytes: u64,
    pub max_images: usize,
    pub concurrency: usize,
    pub global_concurrency: usize,
    pub total_timeout_secs: u64,
    pub cache_bytes: u64,
    pub cache_ttl_secs: u64,
}

impl Default for MmPrefetchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            timeout_secs: 20,
            retries: 3,
            max_image_bytes: 64 << 20,
            max_request_bytes: 64 << 20,
            max_images: 256,
            concurrency: 8,
            global_concurrency: 256,
            total_timeout_secs: 90,
            cache_bytes: 512 << 20,
            cache_ttl_secs: 3600,
        }
    }
}

impl ProxyConfig {
    /// Delay before retry `retry` (1-based): a random wait in `[d/2, d]`, where
    /// `d = min(initial_backoff_ms * 2^(retry-1), max_backoff_ms)`. The jitter
    /// keeps clients that failed together from retrying in lockstep.
    pub fn backoff(&self, retry: u32) -> std::time::Duration {
        use rand::Rng;
        let factor = 1u64
            .checked_shl(retry.saturating_sub(1))
            .unwrap_or(u64::MAX);
        let ms = self
            .initial_backoff_ms
            .saturating_mul(factor)
            .min(self.max_backoff_ms);
        std::time::Duration::from_millis(rand::thread_rng().gen_range(ms / 2..=ms))
    }
}

pub fn default_proxy_request_timeout_secs() -> u64 {
    300
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            request_timeout_secs: default_proxy_request_timeout_secs(),
            stream_idle_timeout_secs: 180,
            max_attempts: NonZeroU32::new(2).unwrap(),
            initial_backoff_ms: 50,
            max_backoff_ms: 2000,
            decode_dispatch_limit: None,
            stream_after_prefill: false,
            one_token_on_prefill_only: false,
            mm_prefetch: MmPrefetchConfig::default(),
        }
    }
}

/// Request-tracking timeout; defaults above the proxy timeout.
#[derive(Debug, Clone, Copy)]
pub struct InflightLoadConfig {
    /// Maximum request-entry lifetime before cancellation with 504 `stale_request_expired`.
    pub stale_request_timeout_secs: u64,
}

pub fn default_stale_request_timeout_secs() -> u64 {
    600
}

impl Default for InflightLoadConfig {
    fn default() -> Self {
        Self {
            stale_request_timeout_secs: default_stale_request_timeout_secs(),
        }
    }
}

/// Worker selection path. `Reorg` is the bucket engine ARCHITECTURE.md
/// describes; `Legacy` keeps the pre-bucket policies for one more release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum ChatRoutingKind {
    Legacy,
    #[default]
    Reorg,
}

/// Encode backend accepted by `--tokenizer-backend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum TokenizerBackend {
    /// Hugging Face `tokenizers`.
    #[default]
    #[value(name = "hf")]
    Hf,
    /// `fastokens` BPE encoding with Hugging Face decoding.
    #[value(name = "fast")]
    Fast,
}

/// Router tokenizer encode settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TokenizerConfig {
    pub backend: TokenizerBackend,
    /// L1 prefix-tokenization cache budget in MiB; 0 disables the cache.
    pub l1_cache_mb: usize,
}

/// Routing strategies accepted by `--policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyKind {
    #[default]
    #[value(name = "round_robin")]
    RoundRobin,
    #[value(name = "random")]
    Random,
    #[value(name = "power_of_two")]
    PowerOfTwo,
    /// Selects the currently least-loaded worker.
    #[value(name = "load_based")]
    LoadBased,
    /// Weighted sum of `--fuse` terms.
    #[value(name = "fused_score")]
    FusedScore,
    /// Composes compatible scoring terms into a single routing policy.
    #[value(name = "score_policy")]
    ScorePolicy,
    /// Selects a worker from session affinity.
    #[value(name = "session_aware")]
    SessionAware,
    /// Selects cache-affine prefill candidates from the configured prefix provider.
    #[value(name = "cache_aware")]
    CacheAware,
    /// Pin a request-header routing key to a worker.
    #[value(name = "sticky")]
    Sticky,
}

/// Policy used to select decode workers for PD requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum DecodePolicyKind {
    #[default]
    #[value(name = "power_of_two")]
    PowerOfTwo,
    #[value(name = "legacy_host_affinity")]
    LegacyHostAffinity,
}

/// How `--dp-aware` picks a DP rank that no routing key or cached prefix decides,
/// which in PD mode is every decode rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum DpRankPolicy {
    /// Fewest local in-flight requests. For PD decode with fresh reports from
    /// all ranks, scan every rank and minimize reported requests plus
    /// replica-scaled unreported dispatches minus local completions, with a
    /// replica-staggered tie-break.
    #[default]
    #[value(name = "least_in_flight")]
    LeastInFlight,
    /// The worker's ranks in turn from a random starting rank.
    #[value(name = "round_robin")]
    RoundRobin,
    /// The rank expected to hold the fewest KV tokens by the engine's
    /// `--load-publish-endpoint` feed: tokens in use plus queued, with every
    /// request the rank holds charged a typical request's KV. Ties,
    /// and a worker without a fresh reading for every rank, fall back to
    /// local in-flight counts.
    #[value(name = "least_tokens")]
    LeastTokens,
}

/// Role served by a static bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BucketStage {
    Prefill,
    Decode,
}

/// SLO matching rules for a bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SloBucketPolicy {
    #[default]
    Disabled,
    BestEffort,
    SloFirst,
}

/// Static bucket configuration loaded at Router startup.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BucketConfig {
    pub buckets: Vec<BucketSpec>,
    #[serde(default)]
    pub ttft_slo_policy: SloBucketPolicy,
    #[serde(default)]
    pub tps_slo_policy: SloBucketPolicy,
}

/// Runtime capacity assigned to one role. Lower ranks have higher priority.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BucketSpec {
    pub id: String,
    pub stage: BucketStage,
    pub rank: u32,
    pub worker_ids: Vec<String>,
    #[serde(default)]
    pub min_extend_tokens: Option<u64>,
    #[serde(default)]
    pub max_extend_tokens: Option<u64>,
    #[serde(default)]
    pub min_sequence_tokens: Option<u64>,
    #[serde(default)]
    pub max_sequence_tokens: Option<u64>,
    #[serde(default)]
    pub max_context_tokens: Option<u64>,
    #[serde(default)]
    pub ttft_p95_at_capacity_ms: Option<u64>,
    #[serde(default)]
    pub tps_p05_at_capacity: Option<f64>,
    #[serde(default)]
    pub max_pending_prefill_tokens: Option<u64>,
}

impl std::fmt::Display for PolicyKind {
    /// The CLI spelling for this policy kind.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = <Self as clap::ValueEnum>::to_possible_value(self)
            .expect("PolicyKind skips no variants");
        f.write_str(v.get_name())
    }
}

/// A hard admission constraint accepted by `--filter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum FilterKind {
    /// Router-local in-flight capacity limit.
    #[value(name = "overloaded")]
    Overloaded,
    /// Requires a minimum share of cached prompt blocks.
    #[value(name = "prefix_cache")]
    PrefixCache,
}

impl std::fmt::Display for FilterKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = <Self as clap::ValueEnum>::to_possible_value(self)
            .expect("FilterKind skips no variants");
        f.write_str(v.get_name())
    }
}

/// A soft scoring term accepted by `--fuse`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ScoreTermKind {
    /// Independent uniform-random preference.
    #[value(name = "random")]
    Random,
    /// Prefers the least router-local active load.
    #[value(name = "load_based")]
    LoadBased,
    /// Prefers the largest local prefix-cache overlap.
    #[value(name = "prefix_cache")]
    PrefixCache,
}

impl std::fmt::Display for ScoreTermKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = <Self as clap::ValueEnum>::to_possible_value(self)
            .expect("ScoreTermKind skips no variants");
        f.write_str(v.get_name())
    }
}

/// Policy choices that can initialize or handle a keyless sticky request.
/// These policies have no request-scoped cache or sticky-state dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum StickyFallbackKind {
    #[value(name = "round_robin")]
    RoundRobin,
    #[value(name = "random")]
    Random,
    #[value(name = "power_of_two")]
    PowerOfTwo,
    #[value(name = "load_based")]
    LoadBased,
}

impl std::fmt::Display for StickyFallbackKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = <Self as clap::ValueEnum>::to_possible_value(self)
            .expect("StickyFallbackKind skips no variants");
        f.write_str(v.get_name())
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    /// Native gRPC listener on `host`; `None` disables it.
    pub grpc_port: Option<u16>,
    /// Require local lowering for HTTP requests served through OpenAI chat or completions.
    pub strict_openai_lowering: bool,
    /// Pause after SIGTERM with `/readyz` returning 503 before stopping accepts.
    /// Allows endpoint removal or readiness-probe failures to reach load balancers.
    /// Leave time in the pod grace period for in-flight draining; 0 disables the pause.
    pub shutdown_drain_secs: u64,
    /// Declared pod termination grace period; `None` uses the Kubernetes default for advisories.
    pub termination_grace_secs: Option<u64>,
    /// `Authorization` for the router's own requests to workers, from `--worker-api-key`.
    pub worker_auth: Option<HeaderValue>,
    /// `Authorization` required by Worker management mutation endpoints.
    pub worker_management_auth: Option<HeaderValue>,
}

impl ServerConfig {
    /// Shutdown pause as a duration.
    pub fn shutdown_drain(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.shutdown_drain_secs)
    }
}

pub fn default_host() -> String {
    "127.0.0.1".into()
}

pub fn default_port() -> u16 {
    30000
}

pub fn default_shutdown_drain_secs() -> u64 {
    30
}

/// Defaults for config construction; the CLI mapping remains exhaustive.
impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            grpc_port: None,
            strict_openai_lowering: false,
            shutdown_drain_secs: default_shutdown_drain_secs(),
            termination_grace_secs: None,
            worker_auth: None,
            worker_management_auth: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ObservabilityConfig {
    pub log_level: String,
    /// Tracing output format.
    pub log_format: LogFormat,
    pub trace: TraceConfig,
}

/// Export of the router's `tracing` spans as OpenTelemetry spans over OTLP.
/// Off unless `--enable-trace` is passed.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TraceConfig {
    pub enable_trace: bool,
    /// OTLP endpoint. `None` defers to `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`
    /// and then `OTEL_EXPORTER_OTLP_ENDPOINT` (default `http://localhost:4317`
    /// for gRPC, `http://localhost:4318/v1/traces` for HTTP).
    pub otlp_traces_endpoint: Option<String>,
    /// Fraction of root spans to sample. `None` defers to `OTEL_TRACES_SAMPLER`
    /// and `OTEL_TRACES_SAMPLER_ARG`, which sample every span when unset.
    pub trace_sampler_ratio: Option<f64>,
    /// How much of a request's handling becomes spans; see [`TraceLevel`].
    /// Unset when neither the flag nor `SGLANG_TRACE_LEVEL` gave a value, in
    /// which case [`TraceLevel::DEFAULT`] applies.
    pub trace_level: Option<TraceLevel>,
    /// The OTLP transport. `None` defers to `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`
    /// and then `OTEL_EXPORTER_OTLP_PROTOCOL` (default gRPC).
    pub otlp_traces_protocol: Option<OtlpProtocol>,
}

/// How much of a request's handling is traced. Each stage of the handling has
/// a level and is traced when the configured level is at least as high, so a
/// higher level traces more of the handling. The numbers mean what they mean
/// for the engine's `SGLANG_TRACE_LEVEL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[repr(u8)]
pub enum TraceLevel {
    /// Nothing.
    Off,
    /// The request's root span, and the calls and waits that reach a worker:
    /// `router.dispatch`, `router.prefill` and `router.decode_admit`.
    WorkerCalls,
    /// Level 1, plus the stages around them: `router.prepare`,
    /// `router.select`, `router.prefix_lookup` and `router.abort`.
    Stages,
    /// Level 2, plus the router's own conversions between API formats:
    /// `router.convert`.
    #[default]
    All,
}

impl TraceLevel {
    /// `SGLANG_TRACE_LEVEL`, as the engine reads it.
    pub const ENV: &str = "SGLANG_TRACE_LEVEL";
    pub const DEFAULT: Self = Self::All;

    /// The level `raw` names: `0` to `3`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "0" => Some(Self::Off),
            "1" => Some(Self::WorkerCalls),
            "2" => Some(Self::Stages),
            "3" => Some(Self::All),
            _ => None,
        }
    }
}

/// The transport the spans leave on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum OtlpProtocol {
    /// OTLP over gRPC.
    #[default]
    Grpc,
    /// OTLP over HTTP with a protobuf body.
    #[clap(name = "http/protobuf")]
    HttpProtobuf,
}

impl OtlpProtocol {
    /// The name the flag and the `OTEL_EXPORTER_OTLP_PROTOCOL` variables use.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "grpc" => Some(Self::Grpc),
            "http/protobuf" => Some(Self::HttpProtobuf),
            _ => None,
        }
    }
}

/// `text` for human-readable dev output, `json` for one-line-per-record
/// JSON suitable for k8s log aggregators (fluent-bit / vector / Loki).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum LogFormat {
    #[default]
    #[value(name = "text")]
    Text,
    #[value(name = "json")]
    Json,
}

fn default_log_level() -> String {
    "info".to_string()
}

impl Default for ObservabilityConfig {
    fn default() -> Self {
        Self {
            log_level: default_log_level(),
            log_format: LogFormat::default(),
            trace: TraceConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub id: String,
    /// Extra `model` values rewritten to `id` in the forwarded body (`--model-alias`);
    /// only `id` is advertised.
    pub aliases: Vec<String>,
    /// Local tokenizer.json or HuggingFace repo id; defaults to `id`.
    /// Resolved by [`crate::tokenizer::adapter::load`]; `None` (`--no-tokenizer`) disables it.
    pub tokenizer_path: Option<String>,
    /// Disable router-generated input IDs for this model; keep routing tokenization.
    /// Use when workers have rendering defaults or template stops the router cannot see.
    pub disable_input_ids_forwarding: bool,
    /// Encode backend and L1 cache for router tokenization.
    pub tokenizer: TokenizerConfig,
    pub policy: PolicyKind,
    /// Selection policy for the decode pool.
    pub decode_policy: DecodePolicyKind,
    /// Send a DP rank as `X-Data-Parallel-Rank`; see [`crate::policies::dp_rank`].
    pub dp_aware: bool,
    /// Rank choice under `dp_aware` when no routing key or cached prefix decides it;
    /// in PD mode, the prefill rank.
    pub dp_rank_policy: DpRankPolicy,
    /// Rank choice under `dp_aware` for the PD decode rank, which no routing key
    /// or cached prefix ever decides; `None` follows `dp_rank_policy`.
    pub decode_dp_rank_policy: Option<DpRankPolicy>,
    /// Optional static bucket configuration. `None` uses the global domain.
    pub bucket_config: Option<BucketConfig>,
    /// Reorg `--bucket-config`; `None` builds the default plain and P/D buckets.
    pub reorg_buckets: Option<crate::policies_reorg::factory::BucketsConfig>,
    /// Reorg admission for groups that leave a limit unset: `--max-inflight-requests`
    /// and `--max-kv-usage`.
    pub reorg_admission: crate::policies_reorg::admission::AdmissionLimits,
    /// Per-worker circuit breaker; `None` under `--disable-circuit-breaker`.
    pub circuit_breaker: Option<CircuitBreakerConfig>,
    /// Cache-Aware prefix configuration.
    pub cache_aware: Option<CacheAwareConfig>,
    /// Present only for the sticky policy; the header supplies the request routing key.
    pub sticky: Option<StickyConfig>,
    /// Session and cache-affinity tuning.
    pub affinity: Option<AffinityConfig>,
    /// Terms for `fused_score` or `score_policy`; defaults to [`DEFAULT_FUSE`].
    pub fused: Option<Vec<FusedTerm>>,
    /// Hard constraints applied before policy selection.
    pub eligibility: Option<EligibilityConfig>,
    /// Fleet sampling defaults and conflict behavior. See [`SamplingOverrides`].
    pub sampling_overrides: SamplingOverrides,
    /// Worker `--default-chat-template-kwargs`, applied when rendering.
    pub default_chat_template_kwargs: crate::tokenizer::chat_formatter::ChatTemplateKwargs,
}

impl ModelConfig {
    /// The PD decode rank policy: `--decode-dp-rank-policy`, else `--dp-rank-policy`.
    pub fn decode_dp_rank_policy(&self) -> DpRankPolicy {
        self.decode_dp_rank_policy.unwrap_or(self.dp_rank_policy)
    }
}

impl ModelConfig {
    /// Canonicalize an alias, preserving an optional LoRA suffix. Match whole
    /// names before suffixes, then the longest name, so URI colons and aliases
    /// that extend another alias are not mistaken for adapter separators.
    pub fn canonical_alias(&self, model: &str) -> Option<String> {
        if model == self.id {
            return None;
        }
        if self.aliases.iter().any(|alias| alias == model) {
            return Some(self.id.clone());
        }
        let (name, adapter) = std::iter::once(&self.id)
            .chain(&self.aliases)
            .filter_map(|name| {
                model
                    .strip_prefix(name.as_str())?
                    .strip_prefix(':')
                    .map(|adapter| (name, adapter))
            })
            .max_by_key(|(name, _)| name.len())?;
        (name != &self.id).then(|| format!("{}:{adapter}", self.id))
    }
}

/// External KV Indexer client settings.
#[derive(Debug, Clone)]
pub struct KvIndexerEndpointConfig {
    pub url: String,
    pub query_timeout_ms: u64,
    pub query_max_inflight: usize,
}

/// Eligibility filter configuration.
#[derive(Debug, Clone, Default)]
pub struct EligibilityConfig {
    /// Filters in priority order.
    pub filters: Vec<FilterKind>,
    /// `overloaded`: in-flight count at which a worker stops being eligible.
    pub max_in_flight: Option<usize>,
    /// `prefix_cache` minimum cached prompt share.
    pub min_prefix_share: Option<f32>,
}

/// Default `--policy fused_score` terms.
pub const DEFAULT_FUSE: [ScoreTermKind; 2] = [ScoreTermKind::PrefixCache, ScoreTermKind::LoadBased];

/// One `--fuse` policy and optional weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusedTerm {
    pub kind: ScoreTermKind,
    /// Weight override; `None` keeps the term's own `Criterion::weight()`.
    pub weight: Option<f32>,
}

impl std::str::FromStr for FusedTerm {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let (name, weight) = match s.split_once('=') {
            Some((n, w)) => (n, Some(parse_fuse_weight(n, w)?)),
            None => (s, None),
        };
        let kind = <ScoreTermKind as clap::ValueEnum>::from_str(name, false)
            .map_err(|_| format!("--fuse: `{name}` is not a score term"))?;
        Ok(FusedTerm { kind, weight })
    }
}

/// Parses a finite, non-negative term weight.
fn parse_fuse_weight(name: &str, raw: &str) -> Result<f32, String> {
    let w: f32 = raw
        .parse()
        .map_err(|_| format!("--fuse: `{name}` weight `{raw}` is not a number"))?;
    if !w.is_finite() || w < 0.0 {
        return Err(format!(
            "--fuse: `{name}` weight `{raw}` must be finite and >= 0"
        ));
    }
    Ok(w)
}

/// Cache-Aware prefix-match source.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CachePrefixProvider {
    #[default]
    #[value(name = "radix_tree")]
    RadixTree,
    #[value(name = "indexer")]
    Indexer,
}

/// Per-model Cache-Aware configuration.
#[derive(Debug, Clone)]
pub struct CacheAwareConfig {
    /// Prefix-match source for native Cache-Aware.
    pub prefix_provider: CachePrefixProvider,
    /// External Indexer configuration when `prefix_provider = indexer`.
    pub kv_indexer_endpoint: Option<KvIndexerEndpointConfig>,
    /// Deadline for peer bootstrap, validated by `Config::validate`. Only
    /// meaningful when a peer selector is set; see
    /// [`K8sDiscoveryConfig::peer_selector`].
    pub bootstrap_timeout_ms: u64,
    /// Upper bound on the per-fetch timeout derived from `bootstrap_timeout_ms`;
    /// see `snapshot_fetch_timeout`. Validated by `Config::validate`.
    pub bootstrap_fetch_timeout_cap_ms: u64,
    /// Hold `/readyz` at 503 when a sweep over a non-empty candidate set timed
    /// out. Bounded at max(3x `bootstrap_timeout_ms`, 60s), after which the
    /// replica serves cache-blind; nothing re-sweeps during the hold, so this
    /// delays a failed seed's replica and a fleet-wide restart is a delay, not
    /// an outage.
    pub bootstrap_seed_required: bool,
    /// How long a routed prompt credits its worker before KV events confirm
    /// it; 0 disables.
    pub pending_prefix_ttl_ms: u64,
    /// Max requests one pending stake may attract before later requests fall
    /// through to the confirmed tree and the load policy; 0 = unlimited.
    pub pending_prefix_max_followers: u64,
    /// `--cache-media-affinity-ttl-ms`; 0 disables media affinity.
    pub media_affinity_ttl_ms: u64,
    /// Confirmed-first mode when set: consult and stake pending prefixes only
    /// where a stake is strictly deeper than the confirmed match and while that
    /// match covers less than this share of the prompt. `None` keeps the
    /// original always-merge behavior.
    pub pending_prefix_consult_below: Option<f64>,
}

impl Default for CacheAwareConfig {
    fn default() -> Self {
        Self {
            prefix_provider: CachePrefixProvider::default(),
            kv_indexer_endpoint: None,
            bootstrap_timeout_ms: DEFAULT_KV_BOOTSTRAP_TIMEOUT_MS,
            bootstrap_fetch_timeout_cap_ms: DEFAULT_KV_BOOTSTRAP_FETCH_TIMEOUT_CAP_MS,
            bootstrap_seed_required: false,
            pending_prefix_ttl_ms: 0,
            pending_prefix_max_followers: 0,
            media_affinity_ttl_ms: 0,
            pending_prefix_consult_below: None,
        }
    }
}

/// Budget for the whole peer-bootstrap sweep: 10 minutes, room for several
/// attempts at a fleet-sized snapshot (the producer's export build, the
/// transfer and the graft). Readiness waits on it, so a pod's startup or
/// readiness probe must tolerate a replica that stays unready this long.
pub const DEFAULT_KV_BOOTSTRAP_TIMEOUT_MS: u64 = 600_000;

/// Default cap on one peer-snapshot fetch: past the producer's export build
/// plus one gzipped transfer + decode of a warm fleet's snapshot body (tens of
/// MB gzipped, hundreds inflated).
/// Connect and read timeouts bound a hung peer; this bounds only a transfer
/// that is progressing. Must agree with
/// [`crate::state::kv_events::bootstrap::DEFAULT_SNAPSHOT_FETCH_TIMEOUT_CAP`];
/// a test pins the two.
pub const DEFAULT_KV_BOOTSTRAP_FETCH_TIMEOUT_CAP_MS: u64 = 300_000;

/// Floor for `--kv-bootstrap-fetch-timeout-cap-ms`; below it the cap would cut
/// every fetch short of a body transfer. Equals `SNAPSHOT_FETCH_TIMEOUT_FLOOR`
/// in `state::kv_events::index::sweep`; a test pins the two.
pub const MIN_KV_BOOTSTRAP_FETCH_TIMEOUT_CAP_MS: u64 = 30_000;

/// Ceiling on `--kv-bootstrap-timeout-ms` (1 hour); past it, `Instant +
/// Duration` can overflow and panic.
pub const MAX_KV_BOOTSTRAP_TIMEOUT_MS: u64 = 3_600_000;

/// Default request header for sticky routing: the one the engine reads its
/// routing key from.
pub const DEFAULT_STICKY_HEADER: &str = sglang_processor::openai::ROUTING_KEY_HEADER;

/// Default request header for session-aware routing.
pub const DEFAULT_SESSION_ID_HEADER: &str = "x-session-id";

/// Default external-indexer request limits.
pub const DEFAULT_KV_INDEXER_QUERY_MAX_INFLIGHT: usize = 32;

/// Default min-load sample size: the pre-existing power-of-2 behavior.
/// Every code path that has no `AffinityConfig` to read must fall back to
/// this, so the no-affinity path never drifts from the configured default.
pub const DEFAULT_MIN_LOAD_CHOICES: usize = 2;

/// Affinity preference; legacy routing uses Strict/Soft, reorg uses Prefer/Balanced.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AffinityMode {
    /// Reorg: retain admissible affinity, otherwise fall back and rebind.
    Prefer,
    /// Reorg: allow a sufficiently less-loaded alternative.
    Balanced,
    /// Keep the primary after it passes admission.
    #[value(name = "strict")]
    Strict,
    /// Allow the admitted backup to relieve pressure.
    #[default]
    #[value(name = "soft")]
    Soft,
}

/// Engine load that reorg balanced affinity compares against the alternative.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BalancedBy {
    /// Engine-reported waiting uncached tokens plus this request's uncached
    /// tokens on that engine; needs native load reports.
    #[default]
    PrefillTokens,
    /// Engine-reported running requests.
    RunningRequests,
    /// Estimated prefill queue time in milliseconds. Requires fresh estimates.
    QueueMs,
}

impl BalancedBy {
    /// Minimum difference when `--affinity-load-gap` is unset, in this metric's unit.
    pub fn default_gap(self) -> u64 {
        match self {
            Self::PrefillTokens => 1_024,
            Self::RunningRequests => 4,
            Self::QueueMs => 1_500,
        }
    }
}

/// Controls the session-affinity lookup and fallback behavior.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum SessionAffinityMode {
    /// Search only within the target bucket.
    #[default]
    #[value(name = "bucket")]
    Bucket,
    /// Rebind to a target-bucket fallback when the global primary is unavailable.
    #[value(name = "global-rebind")]
    GlobalRebind,
    /// Keep a valid global assignment when a bucket fallback is used.
    #[value(name = "global-preserve")]
    GlobalPreserve,
}

/// Shared session-aware and cache-aware settings.
#[derive(Debug, Clone)]
pub struct AffinityConfig {
    pub session_id_header: String,
    pub session_idle_secs: u64,
    pub session_eviction_interval_secs: u64,
    pub stable_pair: bool,
    pub mode: AffinityMode,
    pub balanced_by: BalancedBy,
    /// Reorg balanced affinity: move a request off its prefix owner only when
    /// the owner's load exceeds `load_factor` times the alternative's.
    ///
    /// With [`BalancedBy::PrefillTokens`] each side also carries this request's
    /// own uncached tokens, which on the alternative is the whole prompt, so the
    /// bar is roughly `load_factor * (alternative_waiting + prompt_tokens)` and
    /// scales with prompt length, as does the cost of a wrong move: one full
    /// re-prefill. The alternative comes from power-of-two, already the lighter
    /// of two samples, so a low factor fires on ordinary variance rather than on
    /// a hotspot. Tuning guidance lives in the DP/DPA router guide.
    pub load_factor: f64,
    /// `None` uses [`BalancedBy::default_gap`]; read through [`Self::load_gap`].
    pub load_gap: Option<u64>,
    pub session_affinity_mode: SessionAffinityMode,
    pub pressure_guard: bool,
    pub pressure_abs_threshold_tokens: u64,
    pub pressure_abs_threshold_ms: Option<f64>,
    pub pressure_rel_threshold: f64,
    pub cache_affinity_min_matched_tokens: Option<u64>,
    pub cache_affinity_min_match_ratio: Option<f64>,
    pub cache_candidate_min_workers: usize,
    pub cache_candidate_ratio: f64,
    pub cache_candidate_max_workers: usize,
    pub cache_switch_margin_tokens: u64,
    /// Waiting-request limit for cache affinity; `None` disables.
    /// Gates on the engine-published *waiting* count rather than total depth because
    /// waiting is the question the request cares about — will it sit behind other work —
    /// while depth proxies it badly (an engine can queue far below its running cap on
    /// long-prompt traffic). Fails open without a fresh sample: the router-side
    /// in-flight counter cannot separate running from waiting requests.
    /// Counts sum across DP ranks, so scale the limit with `dp_size`.
    pub worker_queue_limit: Option<u64>,
    /// Keep the least-pressured prefix owner when the queue gate rejects all admitted
    /// cache candidates and no fresh fleet queue is below this floor. Unknown queues
    /// do not count as idle — the opposite of the gate's fail-open, deliberately: the
    /// pin asks whether a provably better destination exists, and an unknown queue is
    /// not proof. Requires `floor <= worker_queue_limit`; scale with `dp_size`.
    pub saturation_queue_floor: Option<u64>,
    /// Min-load fallback sample size; defaults to power-of-two. At least the pool
    /// size chooses the exact minimum with random ties; 1 draws uniformly without
    /// a backup for admission or pressure guards. Separate from cache-owner limits.
    pub min_load_choices: usize,
    /// Match prefill buckets on uncached tokens E instead of the input length. A
    /// request with a reusable prefix uses E's buckets, and spills to a worker
    /// with an idle DP rank when every rank in them has pending prefill; a
    /// request without one uses every prefill worker whose bucket admits its
    /// context.
    pub route_by_uncached_tokens: bool,
    /// Optional per-worker cap on active bound sessions (including tool-wait
    /// sessions) for `--policy session_aware`. `None` disables the cap.
    pub max_active_sessions_per_worker: Option<usize>,
    /// Maximum time (ms) a new session waits for a per-worker session slot
    /// before failing admission when `max_active_sessions_per_worker` is set.
    pub session_admission_wait_ms: u64,
    /// Request header signalling that the session ends after this request,
    /// reclaiming its active-session slot immediately.
    pub session_end_header: String,
    /// This replica's 0-based position among `replica_count` identically
    /// configured router replicas. With both set, cold prefill dispatch reads
    /// only Router-local in-flight load and breaks ties with a rotating cursor
    /// offset by `replica_index * pool_len / replica_count` over a URL-stable
    /// order, so independent replicas stripe a cold burst deterministically
    /// instead of colliding on the same workers.
    pub replica_index: Option<usize>,
    /// See `replica_index`; `None` on either falls back to peer-discovered
    /// replica coordinates when available, else keeps the sampled fallback.
    pub replica_count: Option<usize>,
}

impl Default for AffinityConfig {
    fn default() -> Self {
        Self {
            session_id_header: DEFAULT_SESSION_ID_HEADER.to_string(),
            session_idle_secs: default_sticky_idle_secs(),
            session_eviction_interval_secs: default_sticky_eviction_interval_secs(),
            stable_pair: false,
            mode: AffinityMode::Soft,
            balanced_by: BalancedBy::PrefillTokens,
            load_factor: 4.0,
            load_gap: None,
            session_affinity_mode: SessionAffinityMode::Bucket,
            pressure_guard: true,
            pressure_abs_threshold_tokens: 1_024,
            pressure_abs_threshold_ms: None,
            pressure_rel_threshold: 1.5,
            // Indexer prefix scans are truncated, so use an absolute token floor.
            cache_affinity_min_matched_tokens: Some(1_024),
            cache_affinity_min_match_ratio: None,
            cache_candidate_min_workers: 8,
            cache_candidate_ratio: 0.05,
            cache_candidate_max_workers: 32,
            cache_switch_margin_tokens: 1_024,
            worker_queue_limit: None,
            saturation_queue_floor: None,
            min_load_choices: DEFAULT_MIN_LOAD_CHOICES,
            route_by_uncached_tokens: false,
            max_active_sessions_per_worker: None,
            session_admission_wait_ms: DEFAULT_SESSION_ADMISSION_WAIT_MS,
            session_end_header: DEFAULT_SESSION_END_HEADER.to_string(),
            replica_index: None,
            replica_count: None,
        }
    }
}

impl AffinityConfig {
    /// Balanced-mode minimum difference, in the `balanced_by` metric's unit.
    pub fn load_gap(&self) -> u64 {
        self.load_gap.unwrap_or(self.balanced_by.default_gap())
    }

    /// Whether a prefix match of `matched_tokens` against a prompt of
    /// `input_tokens` passes the cache-affinity hit thresholds. A match backed
    /// by a remembered media placement (`remembered`) is exempt from the
    /// absolute token floor, which counts routing tokens and none of the image
    /// KV and vision encoding the placement stands for; the ratio floor still
    /// applies.
    pub fn is_cache_hit(&self, input_tokens: u64, matched_tokens: u64, remembered: bool) -> bool {
        let ratio = matched_tokens as f64 / input_tokens.max(1) as f64;
        matched_tokens > 0
            && (remembered
                || self
                    .cache_affinity_min_matched_tokens
                    .is_none_or(|min| matched_tokens >= min))
            && self
                .cache_affinity_min_match_ratio
                .is_none_or(|min| ratio >= min)
    }
}

/// Sticky routing settings; the CLI validates the header name and positive durations.
#[derive(Debug, Clone)]
pub struct StickyConfig {
    /// Request header carrying the routing key. Validated to parse as a
    /// `http::HeaderName` at config-build time.
    pub header_name: String,
    /// Fallback for new or missing routing keys.
    pub fallback_policy: StickyFallbackKind,
    /// Evict an assignment after it has been idle (unreferenced) this many
    /// seconds. Bounds the map against unbounded routing-key cardinality.
    pub idle_secs: u64,
    /// Wall-clock cadence of the background eviction sweep.
    pub eviction_interval_secs: u64,
}

pub fn default_sticky_idle_secs() -> u64 {
    600
}
pub fn default_sticky_eviction_interval_secs() -> u64 {
    60
}

impl Default for StickyConfig {
    fn default() -> Self {
        Self {
            header_name: DEFAULT_STICKY_HEADER.to_string(),
            fallback_policy: StickyFallbackKind::RoundRobin,
            idle_secs: default_sticky_idle_secs(),
            eviction_interval_secs: default_sticky_eviction_interval_secs(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CircuitBreakerConfig {
    /// Consecutive failures before opening the breaker; zero is invalid.
    pub threshold: NonZeroU32,
    pub cool_down_secs: u64,
}

/// Default circuit-breaker threshold, without `--cb-threshold`.
pub fn default_cb_threshold() -> NonZeroU32 {
    NonZeroU32::new(3).expect("3 is non-zero")
}

/// Default circuit-breaker cool-down, without `--cb-cool-down-secs`.
pub fn default_cb_cool_down() -> u64 {
    30
}

#[derive(Debug, Clone)]
pub enum DiscoveryBackend {
    StaticUrls(StaticUrlsDiscoveryConfig),
    K8s(K8sDiscoveryConfig),
}

impl DiscoveryBackend {
    /// The peer-bootstrap selector, which only the Kubernetes backend carries.
    /// `Some` is what enables peer bootstrap.
    pub fn peer_selector(&self) -> Option<&str> {
        match self {
            Self::K8s(k) => k.peer_selector.as_deref(),
            Self::StaticUrls(_) => None,
        }
    }
}

/// Workers registered at startup. Roles, models, and bootstrap ports come from
/// `/server_info`; topology changes require a restart.
#[derive(Debug, Clone)]
pub struct StaticUrlsDiscoveryConfig {
    pub urls: Vec<String>,
}

/// Kubernetes EndpointSlice discovery. Selectors classify slices; worker roles
/// and bootstrap ports come from `/server_info` introspection.
#[derive(Debug, Clone)]
pub struct K8sDiscoveryConfig {
    pub namespace: String,
    /// Resolved + validated selector mode (plain vs PD).
    pub mode: K8sDiscoveryMode,
    /// Label selector matching the EndpointSlices of this router's OWN
    /// Service, so a booting replica can find sibling replicas to pull a
    /// cache-aware tree snapshot from.
    ///
    /// Matched against EndpointSlice labels, exactly like the worker
    /// selectors: those are the Service's labels plus
    /// `kubernetes.io/service-name`, never the pods' labels. A pod-template
    /// label matches nothing, which reads as "no siblings" and boots every
    /// replica cold; `kubernetes.io/service-name=<router-service>` is the
    /// unambiguous choice.
    ///
    /// `None` disables peer bootstrap. Scoped to the same namespace as
    /// `namespace` (so an empty `namespace` means every namespace), which is
    /// why this lives here rather than on [`crate::config::CacheAwareConfig`].
    ///
    /// Requires the router's ServiceAccount to have `list`/`watch` on
    /// EndpointSlices in that namespace.
    pub peer_selector: Option<String>,
    /// EndpointSlice label key whose value is a worker's PD version group.
    /// Set only in PD mode.
    pub version_group_label: Option<String>,
}

/// Validated selector mode. Plain selectors run server-side; PD selectors
/// classify EndpointSlices client-side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum K8sDiscoveryMode {
    /// One global label selector; every matched EndpointSlice becomes a
    /// `WorkerMode::Plain` worker.
    Plain { label_selector: String },
    /// Two label selectors; an EndpointSlice's labels are matched against
    /// each to classify it as `WorkerMode::Prefill` or `WorkerMode::Decode`.
    PdDisaggregation {
        prefill_selector: String,
        decode_selector: String,
    },
}

/// Error returned by [`resolve_mode`] when the selector combination is
/// invalid.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error(
        "discovery.k8s requires either `label_selector` (plain) or both `prefill_selector` and `decode_selector` (PD); none were set"
    )]
    NoSelector,
    #[error(
        "discovery.k8s: `label_selector` (plain) and `prefill_selector`/`decode_selector` (PD) are mutually exclusive — set one or the other, not both"
    )]
    MixedModes,
    #[error("discovery.k8s: PD mode requires BOTH `prefill_selector` and `decode_selector`")]
    PartialPdSelectors,
    #[error(
        "discovery.k8s: {selector}_selector `{value}` uses unsupported syntax — \
         only equality terms (`key=value` or `key==value`) joined by `,` are accepted. \
         Set-based operators (`in`, `notin`), presence tests, and `!=` silently match \
         zero endpoints at runtime and are rejected at startup."
    )]
    UnsupportedSelectorGrammar {
        selector: &'static str,
        value: String,
    },
    #[error(
        "discovery.k8s: PD `{selector}_selector` is empty (or only whitespace/commas) — \
         it would match every EndpointSlice, and since classify_mode checks prefill before \
         decode, the opposite role's pool would stay empty. Set non-empty equality terms \
         distinguishing the two roles."
    )]
    EmptyPdSelector { selector: &'static str },
    #[error(
        "discovery.k8s: `prefill_selector` and `decode_selector` resolve to the same set \
         of equality terms — classify_mode would tag every matching slice as Prefill and \
         leave the decode pool empty. The two selectors must differ."
    )]
    IdenticalPdSelectors,
    #[error(
        "discovery.k8s: `{selector}_selector` requires label `{key}` to equal two \
         different values at once — equality terms are ANDed, so it can never match \
         an EndpointSlice and the {selector} pool would stay empty. Remove or fix \
         the conflicting term."
    )]
    UnsatisfiablePdSelector { selector: &'static str, key: String },
    #[error(
        "discovery.k8s: `prefill_selector`'s equality terms are a subset of \
         `decode_selector`'s, so every slice matching decode also matches prefill — \
         classify_mode checks prefill first, and the decode pool would stay empty. \
         Add a term to `prefill_selector` that decode slices do not carry."
    )]
    PrefillSelectorCoversDecode,
}

/// An empty selector matches every slice, which is invalid for a PD role.
pub(crate) fn is_selector_empty(selector: &str) -> bool {
    selector.split(',').all(|t| t.trim().is_empty())
}

/// Normalize validated equality terms for comparison, matching runtime whitespace
/// and `=`/`==` handling. Term order and repetition do not affect matching.
fn canonical_selector(selector: &str) -> Vec<(&str, &str)> {
    let mut terms: Vec<_> = selector
        .split(',')
        .filter_map(|raw| {
            let term = raw.trim();
            if term.is_empty() {
                return None;
            }
            // Prefer `==` so its second equals sign does not become part of the value.
            let (k, v) = term.split_once("==").or_else(|| term.split_once('='))?;
            Some((k.trim(), v.trim()))
        })
        .collect();
    terms.sort_unstable();
    terms.dedup();
    terms
}

/// A key demanded at two different values can never match: equality terms are
/// ANDed at runtime. Takes `canonical_selector` output; sorted and deduped, a
/// repeated key sits adjacent and only with differing values.
fn conflicting_key<'a>(terms: &[(&'a str, &'a str)]) -> Option<&'a str> {
    terms.windows(2).find(|w| w[0].0 == w[1].0).map(|w| w[0].0)
}

/// Check the equality-only grammar supported by client-side PD matching.
fn is_equality_selector(selector: &str) -> bool {
    for term in selector.split(',') {
        let term = term.trim();
        if term.is_empty() {
            // Treat lone trailing commas / whitespace as fine; the runtime
            // splitter ignores empty terms.
            continue;
        }
        if let Some((k, _)) = term.split_once("==") {
            if k.trim().is_empty() {
                return false;
            }
            continue;
        }
        if let Some((k, _value)) = term.split_once('=') {
            // Reject `!=`; empty label values are valid.
            if k.trim().is_empty() || k.trim().ends_with('!') {
                return false;
            }
            continue;
        }
        // No `=` at all → set-based operator, presence test, or garbage.
        return false;
    }
    true
}

/// Resolve and validate the plain or prefill/decode selector combination.
pub fn resolve_mode(
    label_selector: Option<&str>,
    prefill_selector: Option<&str>,
    decode_selector: Option<&str>,
) -> Result<K8sDiscoveryMode, ConfigError> {
    match (label_selector, prefill_selector, decode_selector) {
        (Some(label), None, None) => {
            // Plain selectors run on the Kubernetes API, which supports the full grammar.
            // PD selectors are checked client-side and only support equality.
            Ok(K8sDiscoveryMode::Plain {
                label_selector: label.to_string(),
            })
        }
        (None, Some(prefill), Some(decode)) => {
            // Validate both grammars before checking for empty or identical selectors.
            let selectors = [("prefill", prefill), ("decode", decode)];
            for (selector, value) in selectors {
                if !is_equality_selector(value) {
                    return Err(ConfigError::UnsupportedSelectorGrammar {
                        selector,
                        value: value.to_string(),
                    });
                }
            }
            // Empty PD selectors match everything and starve the opposite role.
            for (selector, value) in selectors {
                if is_selector_empty(value) {
                    return Err(ConfigError::EmptyPdSelector { selector });
                }
            }
            let prefill_terms = canonical_selector(prefill);
            let decode_terms = canonical_selector(decode);
            for (selector, terms) in [("prefill", &prefill_terms), ("decode", &decode_terms)] {
                if let Some(key) = conflicting_key(terms) {
                    return Err(ConfigError::UnsatisfiablePdSelector {
                        selector,
                        key: key.to_string(),
                    });
                }
            }
            // Prefill wins when both selectors match, leaving decode empty.
            if prefill_terms == decode_terms {
                return Err(ConfigError::IdenticalPdSelectors);
            }
            // Fewer terms match more slices, so prefill terms being a subset of
            // decode's means every decode match is also a prefill match.
            if prefill_terms
                .iter()
                .all(|t| decode_terms.binary_search(t).is_ok())
            {
                return Err(ConfigError::PrefillSelectorCoversDecode);
            }
            Ok(K8sDiscoveryMode::PdDisaggregation {
                prefill_selector: prefill.to_string(),
                decode_selector: decode.to_string(),
            })
        }
        (None, None, None) => Err(ConfigError::NoSelector),
        (None, Some(_), None) | (None, None, Some(_)) => Err(ConfigError::PartialPdSelectors),
        (Some(_), _, _) => Err(ConfigError::MixedModes),
    }
}

#[cfg(test)]
mod k8s_discovery_config_tests {
    use super::*;

    #[test]
    fn mode_constructs_pd_disaggregation_from_prefill_and_decode_selectors() {
        let m = resolve_mode(None, Some("app=sglang,role=p"), Some("app=sglang,role=d"))
            .expect("PD mode is now valid");
        assert_eq!(
            m,
            K8sDiscoveryMode::PdDisaggregation {
                prefill_selector: "app=sglang,role=p".to_string(),
                decode_selector: "app=sglang,role=d".to_string(),
            }
        );
    }

    #[test]
    fn mode_pd_rejects_set_based_prefill_selector() {
        let err =
            resolve_mode(None, Some("app in (sglang, vllm)"), Some("app=sglang")).unwrap_err();
        assert!(
            matches!(
                err,
                ConfigError::UnsupportedSelectorGrammar {
                    selector: "prefill",
                    ..
                },
            ),
            "expected UnsupportedSelectorGrammar(prefill), got {err:?}",
        );
    }

    #[test]
    fn mode_pd_rejects_set_based_decode_selector() {
        let err =
            resolve_mode(None, Some("app=sglang"), Some("app in (sglang, vllm)")).unwrap_err();
        assert!(
            matches!(
                err,
                ConfigError::UnsupportedSelectorGrammar {
                    selector: "decode",
                    ..
                },
            ),
            "expected UnsupportedSelectorGrammar(decode), got {err:?}",
        );
    }

    #[test]
    fn mode_accepts_plain_with_equality_selector() {
        let m = resolve_mode(Some("app=sglang"), None, None).unwrap();
        assert_eq!(
            m,
            K8sDiscoveryMode::Plain {
                label_selector: "app=sglang".to_string()
            }
        );
    }

    /// Plain selectors run on the Kubernetes API, which supports the full grammar.
    /// PD selectors are checked client-side and only support equality.
    #[test]
    fn mode_accepts_set_based_selector_in_plain_mode() {
        let m = resolve_mode(Some("app in (sglang,sglang-small)"), None, None)
            .expect("plain mode must accept set-based selectors");
        assert_eq!(
            m,
            K8sDiscoveryMode::Plain {
                label_selector: "app in (sglang,sglang-small)".to_string(),
            }
        );
    }

    #[test]
    fn mode_accepts_other_set_based_forms_in_plain_mode() {
        for raw in [
            "app notin (vllm,trtllm)",
            "tier",
            "!deprecated",
            "tier!=canary",
        ] {
            let m = resolve_mode(Some(raw), None, None)
                .unwrap_or_else(|e| panic!("plain mode must accept `{raw}`, got {e:?}"));
            assert_eq!(
                m,
                K8sDiscoveryMode::Plain {
                    label_selector: raw.to_string(),
                },
                "selector roundtrip mismatch for `{raw}`",
            );
        }
    }

    #[test]
    fn mode_pd_rejects_notin_prefill_selector() {
        let err =
            resolve_mode(None, Some("app notin (vllm, trtllm)"), Some("app=sglang")).unwrap_err();
        assert!(
            matches!(
                err,
                ConfigError::UnsupportedSelectorGrammar {
                    selector: "prefill",
                    ..
                },
            ),
            "expected UnsupportedSelectorGrammar(prefill), got {err:?}",
        );
    }

    #[test]
    fn mode_accepts_comma_separated_equality_terms() {
        // The canonical Plain-mode selector form: `key1=v1,key2=v2`.
        let m = resolve_mode(Some("app=sglang,zone=us-east"), None, None).unwrap();
        assert_eq!(
            m,
            K8sDiscoveryMode::Plain {
                label_selector: "app=sglang,zone=us-east".to_string()
            }
        );
    }

    #[test]
    fn mode_rejects_when_no_selector_is_set() {
        let err = resolve_mode(None, None, None).unwrap_err();
        assert!(matches!(err, ConfigError::NoSelector), "got {err:?}");
    }

    #[test]
    fn mode_rejects_mixed_plain_and_pd_selectors() {
        let err = resolve_mode(
            Some("app=sglang"),
            Some("role=prefill"),
            Some("role=decode"),
        )
        .unwrap_err();
        assert!(matches!(err, ConfigError::MixedModes), "got {err:?}");
    }

    #[test]
    fn mode_rejects_partial_pd_selectors() {
        let err = resolve_mode(None, Some("role=prefill"), None).unwrap_err();
        assert!(
            matches!(err, ConfigError::PartialPdSelectors),
            "got {err:?}"
        );
        let err = resolve_mode(None, None, Some("role=decode")).unwrap_err();
        assert!(
            matches!(err, ConfigError::PartialPdSelectors),
            "got {err:?}"
        );
    }

    #[test]
    fn mode_accepts_empty_plain_label_selector() {
        let m = resolve_mode(Some(""), None, None).unwrap();
        assert_eq!(
            m,
            K8sDiscoveryMode::Plain {
                label_selector: String::new()
            }
        );
    }

    #[test]
    fn mode_pd_rejects_empty_prefill_selector() {
        let err = resolve_mode(None, Some(""), Some("role=decode")).unwrap_err();
        assert!(
            matches!(
                err,
                ConfigError::EmptyPdSelector {
                    selector: "prefill"
                },
            ),
            "expected EmptyPdSelector(prefill), got {err:?}",
        );
    }

    #[test]
    fn mode_pd_rejects_empty_decode_selector() {
        let err = resolve_mode(None, Some("role=prefill"), Some("")).unwrap_err();
        assert!(
            matches!(err, ConfigError::EmptyPdSelector { selector: "decode" },),
            "expected EmptyPdSelector(decode), got {err:?}",
        );
    }

    #[test]
    fn mode_pd_rejects_whitespace_only_prefill_selector() {
        let err = resolve_mode(None, Some("  ,  "), Some("role=decode")).unwrap_err();
        assert!(
            matches!(
                err,
                ConfigError::EmptyPdSelector {
                    selector: "prefill"
                },
            ),
            "expected EmptyPdSelector(prefill), got {err:?}",
        );
    }

    #[test]
    fn mode_pd_rejects_identical_prefill_and_decode_selectors() {
        let err = resolve_mode(None, Some("app=sglang"), Some("app=sglang")).unwrap_err();
        assert!(
            matches!(err, ConfigError::IdenticalPdSelectors),
            "expected IdenticalPdSelectors, got {err:?}",
        );
    }

    /// Trailing whitespace must not be a loophole that bypasses the
    /// identical-selector check.
    #[test]
    fn mode_pd_rejects_identical_selectors_under_whitespace_normalization() {
        let err = resolve_mode(None, Some("app=sglang"), Some("  app=sglang  ")).unwrap_err();
        assert!(
            matches!(err, ConfigError::IdenticalPdSelectors),
            "expected IdenticalPdSelectors, got {err:?}",
        );
    }

    #[test]
    fn mode_pd_rejects_identical_selectors_under_eq_alias() {
        let err = resolve_mode(None, Some("app=sglang"), Some("app==sglang")).unwrap_err();
        assert!(
            matches!(err, ConfigError::IdenticalPdSelectors),
            "expected IdenticalPdSelectors, got {err:?}",
        );
    }

    #[test]
    fn mode_pd_rejects_identical_selectors_under_inner_whitespace() {
        let err = resolve_mode(None, Some("app=sglang"), Some("app =  sglang")).unwrap_err();
        assert!(
            matches!(err, ConfigError::IdenticalPdSelectors),
            "expected IdenticalPdSelectors, got {err:?}",
        );
    }

    #[test]
    fn mode_pd_rejects_identical_selectors_under_term_order_permutation() {
        let err =
            resolve_mode(None, Some("role=p,app=sglang"), Some("app=sglang,role=p")).unwrap_err();
        assert!(
            matches!(err, ConfigError::IdenticalPdSelectors),
            "expected IdenticalPdSelectors, got {err:?}",
        );
    }

    #[test]
    fn mode_pd_rejects_identical_selectors_with_repeated_terms() {
        let err = resolve_mode(
            None,
            Some("app=sglang,role=prefill,app==sglang"),
            Some("app=sglang,role=prefill"),
        )
        .unwrap_err();
        assert!(
            matches!(err, ConfigError::IdenticalPdSelectors),
            "got {err:?}"
        );
    }

    #[test]
    fn mode_pd_rejects_prefill_selector_covering_decode() {
        // Prefill's terms are a strict subset of decode's: every decode slice
        // also matches prefill and is classified Prefill, starving decode.
        let err =
            resolve_mode(None, Some("app=sglang"), Some("app=sglang,role=decode")).unwrap_err();
        assert!(
            matches!(err, ConfigError::PrefillSelectorCoversDecode),
            "got {err:?}"
        );
    }

    #[test]
    fn mode_pd_rejects_covering_prefill_despite_alias_and_whitespace() {
        let err = resolve_mode(
            None,
            Some(" app == sglang "),
            Some("app=sglang, role=decode"),
        )
        .unwrap_err();
        assert!(
            matches!(err, ConfigError::PrefillSelectorCoversDecode),
            "got {err:?}"
        );
    }

    #[test]
    fn mode_pd_accepts_decode_selector_subset_of_prefill() {
        // The reverse direction works: prefill-labeled slices are taken first,
        // and slices matching only the broader decode selector reach Decode.
        let m = resolve_mode(None, Some("app=sglang,role=prefill"), Some("app=sglang"))
            .expect("decode subset of prefill is a working config");
        assert_eq!(
            m,
            K8sDiscoveryMode::PdDisaggregation {
                prefill_selector: "app=sglang,role=prefill".to_string(),
                decode_selector: "app=sglang".to_string(),
            }
        );
    }

    #[test]
    fn mode_pd_rejects_unsatisfiable_prefill_selector() {
        // app=a AND app=b can never hold, so the prefill pool would stay empty.
        let err = resolve_mode(None, Some("app=a,app=b"), Some("app=a")).unwrap_err();
        assert!(
            matches!(
                err,
                ConfigError::UnsatisfiablePdSelector {
                    selector: "prefill",
                    ref key,
                } if key == "app"
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn mode_pd_rejects_unsatisfiable_decode_selector() {
        let err = resolve_mode(None, Some("zone=east"), Some("app=a,app=b")).unwrap_err();
        assert!(
            matches!(
                err,
                ConfigError::UnsatisfiablePdSelector {
                    selector: "decode",
                    ref key,
                } if key == "app"
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn mode_pd_accepts_truly_distinct_selectors() {
        let m = resolve_mode(
            None,
            Some("app=sglang,role=prefill"),
            Some("app=sglang,role=decode"),
        )
        .expect("distinct selectors must validate");
        assert!(matches!(m, K8sDiscoveryMode::PdDisaggregation { .. }));
    }
}

#[cfg(test)]
mod backoff_tests {
    use super::*;
    use std::time::Duration;

    fn proxy(initial_backoff_ms: u64, max_backoff_ms: u64) -> ProxyConfig {
        ProxyConfig {
            initial_backoff_ms,
            max_backoff_ms,
            ..Default::default()
        }
    }

    #[test]
    fn backoff_doubles_with_jitter_up_to_the_cap() {
        let config = proxy(100, 1000);
        for (retry, ceiling) in [
            (1, 100),
            (2, 200),
            (3, 400),
            (4, 800),
            (5, 1000),
            (u32::MAX, 1000),
        ] {
            for _ in 0..100 {
                let delay = config.backoff(retry);
                assert!(
                    delay >= Duration::from_millis(ceiling / 2)
                        && delay <= Duration::from_millis(ceiling),
                    "retry {retry}: {delay:?} outside [{}, {ceiling}] ms",
                    ceiling / 2
                );
            }
        }
    }

    #[test]
    fn zero_initial_backoff_retries_immediately() {
        assert_eq!(proxy(0, 1000).backoff(3), Duration::ZERO);
    }
}
