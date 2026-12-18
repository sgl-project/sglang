//! Runtime configuration: the rust-server boot knobs
//! ([`RustServerServerArgs`]), the scheduler's typed `server_args` handoff
//! ([`ServerArgs`] / [`ModelConfig`] / [`MetricsConfig`]), the
//! [`RuntimeConfig`] pairing them for `runtime::start`, and the Rust MM
//! pipeline handoff ([`MmSpec`]).
//!
//! [`ServerArgs`] / [`ModelConfig`] / [`MetricsConfig`] / [`RequestLogConfig`] /
//! [`Http2Config`] / [`DefaultSamplingParams`] / [`DisaggregationMode`] / [`MmSpec`] /
//! [`MmFamily`] / [`MmResample`] are
//! also `#[pyclass]`es: the Python scheduler (`RustServer._build_server_args`
//! / `_build_mm_spec`) constructs them directly by keyword and hands them to
//! `Server`. There is one schema — this file — and
//! pyo3 enforces it at construction: every field is a required, typed
//! constructor argument, so a drifted caller fails at boot rather than running
//! on a silently-defaulted knob. The `#[pyo3::pymethods]` constructors below
//! each struct — plus the hand-written extractions,
//! [`PreferredSamplingParams`] and [`JsonObject`] — are the only
//! Python-facing code in this file;
//! the rest is pure Rust.

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sglang_mm::common::fetch::MediaPolicy;

/// Python's `--grpc-response-timeout-secs` default.
pub const DEFAULT_GRPC_RESPONSE_TIMEOUT_SECS: u64 = 300;

/// Boot knobs specific to the embedded rust server — none of these exist in
/// the Python-built [`ServerArgs`]; they arrive as explicit
/// `Server::start` parameters.
#[derive(Clone, Debug)]
pub struct RustServerServerArgs {
    pub http_addr: SocketAddr,
    /// The `--ssl-port` listener's address; `None` keeps it disabled.
    pub tls_addr: Option<SocketAddr>,
    /// The gRPC transport's listen address; `None` keeps it disabled.
    pub grpc_addr: Option<SocketAddr>,
    pub http_api_worker_num: usize,
    pub to_scheduler_cap: usize,
    pub from_scheduler_cap: usize,
    pub stage_channel_cap: usize,
    /// CPU core ids every frontend thread is pinned to, as one shared set (e.g.
    /// this rank's NUMA-local cores minus the scheduler's reserved launch
    /// cores). `None` → run unpinned.
    pub cores: Option<Vec<usize>>,
    /// This listener serves the node's `/metrics` (when metrics are on). Only
    /// the base port does: every listener would render the same node-wide
    /// files, so a scraper of each DP rank's port would count them N times.
    pub metrics_listener: bool,
    /// How long a drain's listeners keep open connections once its requests
    /// finished (see `CoreHandle::drain_close_deadline`).
    pub graceful_close_timeout: std::time::Duration,
}

impl Default for RustServerServerArgs {
    fn default() -> Self {
        Self {
            http_addr: "127.0.0.1:30000".parse().unwrap(),
            tls_addr: None,
            grpc_addr: None,
            http_api_worker_num: 2,
            to_scheduler_cap: 8192,
            from_scheduler_cap: 8192,
            stage_channel_cap: 8192,
            cores: None,
            metrics_listener: true,
            graceful_close_timeout: crate::api_server::handlers::GRACEFUL_CLOSE_TIMEOUT,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    /// Rust-server-only boot knobs (listen address, pool/ring sizes, pinning).
    pub rust_server_args: RustServerServerArgs,
    /// The scheduler's [`ServerArgs`] (worker counts, tokenizer source,
    /// config-endpoint metadata). `Arc` so cloning the config (and, downstream,
    /// each `AppState`) is cheap; immutable after construction.
    pub server_args: Arc<ServerArgs>,
    /// A model package's keys for native `/generate` frames.
    pub generate_hook: Option<Arc<dyn crate::GenerateHook>>,
    /// A model package's check or edit of native `/generate` bodies.
    pub generate_body_hook: Option<Arc<dyn crate::GenerateBodyHook>>,
    /// A model package's admission check on every client generation.
    pub generate_validator: Option<Arc<dyn crate::GenerateValidator>>,
    /// A model package's hook on every abort that names live requests.
    pub abort_hook: Option<Arc<dyn crate::AbortHook>>,
    /// A model package's own scheduler `internal_state` fields, which
    /// `/server_info` reports by name after its typed ones. No other
    /// scheduler field is reported: the state also carries the launch
    /// arguments, credentials included.
    pub server_info_state_keys: Vec<String>,
    /// Keep native `/generate` bodies as received for the MM processor that
    /// asks for them (`MmProcessor::keeps_received_body`).
    pub keep_received_body: bool,
    /// A model package's reader of TLS client identities; `None` reads URI
    /// SANs (`UriSanIdentities`).
    pub client_identity_extractor: Option<Arc<dyn crate::ClientIdentityExtractor>>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            rust_server_args: RustServerServerArgs::default(),
            server_args: Arc::new(ServerArgs::default()),
            generate_hook: None,
            generate_body_hook: None,
            generate_validator: None,
            abort_hook: None,
            server_info_state_keys: Vec::new(),
            keep_received_body: false,
            client_identity_extractor: None,
        }
    }
}

/// The scheduler's launch-time handoff (`RustServer._build_server_args`):
/// the `server_args` fields the rust server reads, the resolved
/// [`ModelConfig`], and launch-time stamps. Values are post-`__post_init__`
/// (all paths and names resolved). Constructed from Python via the `#[new]` in
/// `lib.rs`, whose keyword parameters are exactly these fields.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct ServerArgs {
    /// HF repo id / local dir of the model, reported by `/model_info`.
    pub model_path: String,
    /// Model name reported by `/v1/models` and `/server_info`.
    pub served_model_name: String,
    /// Tokenizer source this server loads (model dir / `tokenizer.json` / HF
    /// repo id). A model package may point it at a process-local copy of
    /// `--tokenizer-path`, which is why the info endpoints report
    /// [`Self::public_tokenizer_path`] instead. Empty only in standalone (test)
    /// configs — then boot requires `skip_tokenizer_init`.
    pub tokenizer_path: String,
    /// `--tokenizer-path` as launched, reported by `/model_info` and
    /// `/server_info`.
    pub public_tokenizer_path: String,
    /// HF revision, used only when `tokenizer_path` is a repo id. `None` → main.
    pub revision: Option<String>,
    /// Weight format selected by `--load-format`, reported by `/model_info`.
    /// The blob carries the post-`__post_init__` value (`auto` is already
    /// narrowed to `gguf` / `mistral` / `runai_streamer` / `remote` where the
    /// checkpoint demands it). Not consumed for loading -- the scheduler owns
    /// that; `None` only when the blob omits the key.
    pub load_format: Option<String>,
    /// Operator-supplied weight version, reported by `/model_info`. Defaults to
    /// `"default"` on the Python side, so it is present in every blob; `None`
    /// only when the blob omits the key.
    pub weight_version: Option<String>,
    /// HiCache storage backend configured at startup.
    pub hicache_storage_backend: Option<String>,
    /// Backend-specific configuration as a JSON string.
    pub hicache_storage_backend_extra_config: Option<String>,
    /// Policy for prefetching cached entries from HiCache storage.
    pub hicache_storage_prefetch_policy: Option<String>,
    /// Write policy for the hierarchical cache.
    pub hicache_write_policy: Option<String>,
    /// HTTP bind address (see [`Self::bind`]).
    pub host: String,
    pub port: u16,
    /// `--enable-http2`: the HTTP listener also serves HTTP/2 over cleartext
    /// (h2c) on the same port; `None` serves HTTP/1.1 only.
    pub http2: Option<Http2Config>,
    /// `--ssl-port`: the same app also served over TLS, beside the
    /// plaintext `port`; `None` serves plaintext only.
    pub tls: Option<TlsConfig>,
    /// `--plaintext-listener-routes`: which routes the plaintext listener
    /// serves to peers on other hosts.
    pub plaintext_listener_routes: PlaintextListenerRoutes,
    /// Optional gRPC base port. The same per-rank offset as HTTP is applied at
    /// the Python→Rust startup boundary; `None` keeps gRPC disabled.
    pub grpc_port: Option<u16>,
    /// `--grpc-response-timeout-secs`: the longest a gRPC call waits for its
    /// next response event before ending with DEADLINE_EXCEEDED. `0` keeps
    /// the default, as the legacy gRPC bridge does.
    pub grpc_response_timeout_secs: u64,
    /// `--api-key` / `--admin-api-key`, enforced on the HTTP routes as
    /// Python's `add_api_key_middleware` enforces them.
    pub api_keys: ApiKeys,
    /// Log levels driving the access log — uvicorn runs at
    /// `log_level_http or log_level` (see [`Self::http_access_log_enabled`]).
    pub log_level: String,
    pub log_level_http: Option<String>,
    /// Optional built-in chat-template name or path to a Jinja/legacy JSON
    /// template file. Without an override, uses the tokenizer config template.
    pub chat_template: Option<String>,
    /// `--default-chat-template-kwargs`, under each request's own.
    pub default_chat_template_kwargs: HashMap<String, serde_json::Value>,
    /// Parser selected by `--tool-call-parser`.
    pub tool_call_parser: Option<String>,
    /// Reasoning splitter selected by `--reasoning-parser` (e.g. deepseek-r1).
    /// When set, chat completions strip the model's reasoning markers out of
    /// `content` into `reasoning_content` — both unary and streaming.
    pub reasoning_parser: Option<String>,
    /// Python's global default for whether an SSE stream ends with a usage chunk.
    pub stream_response_default_include_usage: bool,
    /// `--enable-cache-report`: OpenAI responses report the prompt's cached
    /// tokens in `usage.prompt_tokens_details`.
    pub enable_cache_report: bool,
    /// Pinned tokenizer threads / detok shards (Python asserts both ≥ 1).
    pub tokenizer_worker_num: usize,
    pub detokenizer_worker_num: usize,
    /// `--tokenizer-backend`: `huggingface` or `fastokens`.
    pub tokenizer_backend: String,
    /// Token-ids-in / token-ids-out mode: no tokenizer load, raw `output_ids`
    /// frames.
    pub skip_tokenizer_init: bool,
    /// Start accepting health checks immediately instead of waiting for the
    /// main process's startup warmup request to finish.
    pub skip_server_warmup: bool,
    /// The image Python's startup warmup sends a VLM, as base64 PNG data
    /// (`_execute_server_warmup`): the warmup then generates from it and a
    /// chat prompt instead of from text. `None` warms with text.
    pub vlm_warmup_image_base64: Option<String>,
    /// That warmup's prompt, rendered by the launcher for a chat template
    /// this server cannot render; `None` renders it with the served one.
    pub vlm_warmup_prompt: Option<String>,
    /// `--gc-threshold`: the thresholds the scheduler ranks set when they
    /// freeze their garbage collectors after startup; `None` keeps Python's.
    pub gc_threshold: Option<Vec<i64>>,
    /// Keep health at 503 until Python reports that its `--warmups` finished
    /// ([`crate::Server::finish_custom_warmups`]).
    pub custom_warmups_pending: bool,
    /// Extra headers on a successful `/health_generate` response, for a router
    /// that reads deployment metadata off the deep health probe.
    pub health_generate_headers: BTreeMap<String, String>,
    /// Priority given to a generation request that sets none; `None` unless
    /// priority scheduling is on (Python `_set_default_priority`).
    pub default_priority_value: Option<i64>,
    /// Apply the router's `x-override-*` headers to `/generate` bodies
    /// (`SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES`).
    pub enable_request_header_overrides: bool,
    /// Decompress request bodies tagged with `x-body-compressed`
    /// (`SGLANG_ENABLE_REQUEST_DECOMPRESSION`).
    pub enable_request_decompression: bool,
    /// Family-consistent admission at the MM pool's queue: its high-water
    /// mark as a fraction of the queue's capacity
    /// (`SGLANG_MM_FAMILY_ADMISSION_HIGH_WATER`). From that depth up, the queue
    /// takes only requests whose media it admitted in the last minute (a
    /// video's sibling prompts), so its top slots go to media already in
    /// progress; new media is turned away there with a 429, while a full queue
    /// answers 503 by default. 0 keeps per-request admission; any other value
    /// outside (0, 1) fails startup.
    pub mm_family_admission_high_water: f64,
    /// Capacity of the MM pool's queue (`SGLANG_MM_QUEUE_CAPACITY`); 0 keeps
    /// the capacity every stage queue shares (`stage_channel_cap`). A negative
    /// value fails startup.
    pub mm_queue_capacity: i64,
    /// Return 429 instead of 503 for a full MM queue or exhausted offload permits.
    pub mm_queue_full_shed: bool,
    /// Streamed `/generate` frames carry per-step deltas instead of cumulative
    /// text. Matches the Python `TokenizerManager`.
    pub incremental_streaming_output: bool,
    /// PD-disaggregation role. (On prefill, the KV bootstrap registry is mounted
    /// on the api router — see [`Self::enable_pd_bootstrap`].)
    pub disaggregation_mode: DisaggregationMode,
    /// The resolved Python `ModelConfig`, attached at handoff time.
    pub model_config: ModelConfig,
    /// Launch-time sampling defaults merged beneath per-request values and
    /// advertised by `/model_info`.
    pub preferred_sampling_params: Option<PreferredSamplingParams>,
    /// What a `/generate` request that sends no `max_new_tokens` (and gets
    /// none from `preferred_sampling_params`) asks for: Python's
    /// `SamplingParams` default unless the launcher overrides it. `None` is
    /// no limit, which the scheduler clamps to the context window.
    pub default_max_new_tokens: Option<i64>,
    /// Native-generation launch policy normally applied by Python ingress.
    pub lora_ids: BTreeMap<String, String>,
    pub enable_strict_thinking: bool,
    /// Per-modality media-count limits from `--limit-mm-data-per-request`, in
    /// configured order: Python checks them in that order and reports the first
    /// one exceeded. Empty means no per-modality limit.
    pub limit_mm_data_per_request: Vec<(String, usize)>,
    pub media_policy: MediaPolicy,
    /// Over-long inputs are truncated to fit the context instead of 400ing, and
    /// `max_new_tokens` is clamped rather than rejected (Python
    /// `TokenizerManager._validate_one_request`).
    pub allow_auto_truncate: bool,
    /// An external router picks the encoder; this worker runs no media pipeline.
    pub external_encoder_handoff: bool,
    /// The resolved `--enable-return-hidden-states`;
    /// decides the mode only when `return_hidden_states_mode` is unset.
    pub enable_return_hidden_states: bool,
    /// The resolved `--return-hidden-states-mode` (`None`, `"last"` or `"full"`):
    /// the most a request's `return_hidden_states` may ask for.
    pub return_hidden_states_mode: Option<String>,
    /// Output slots reserved per request on top of its input (eagle stores draft
    /// tokens there). Not a `server_args` field — `TokenizerManager` derives it and
    /// `RustServer._build_server_args` stamps it in, so both sides count alike.
    pub num_reserved_tokens: u64,
    /// `/v1/tokenize`'s `max_model_len`: the Python tokenizer's
    /// `model_max_length` (`-1` when it has none), or the context length when
    /// that is not a 64-bit integer.
    pub tokenizer_model_max_length: i64,
    /// Launch-time stamps (not `server_args` fields): sglang package version
    /// and the scheduler-derived KV token capacity, reported by `/server_info`.
    pub version: String,
    pub max_total_num_tokens: u64,
    /// The scheduler's request length limits (`get_request_length_limits`).
    pub max_req_len: u64,
    pub max_req_input_len: u64,
    /// Resolved deployment metadata used by out-of-process orchestrators.
    pub deployment_info: DeploymentInfo,
    /// Python's `/server_info` fields that are fixed at launch, which
    /// `/server_info` reports beneath its runtime fields.
    pub launch_server_info: JsonObject,
    /// Python's `/model_info` fields that are fixed at launch (the model's
    /// modalities, `model_type`, `architectures`, its embedding plan), which
    /// `/model_info` reports after its typed fields.
    pub launch_model_info: JsonObject,
    /// The scheduler's shared-memory load snapshot file, its DP rank count and
    /// this listener's own slot, which `/v1/loads` reads (`None` when snapshots
    /// go over ZMQ instead), plus the accelerator name and per-rank count that
    /// endpoint reports.
    pub load_snapshot_path: Option<String>,
    pub load_snapshot_dp_size: usize,
    pub load_snapshot_dp_rank: usize,
    pub accelerator: Option<String>,
    pub num_accelerators: u32,
    /// Prometheus metrics (`--enable-metrics`); `None` serves no `/metrics`.
    pub metrics: Option<MetricsConfig>,
    /// Request logging (`--log-requests`); `None` logs no requests.
    pub request_log: Option<RequestLogConfig>,
    /// What `/configure_logging` changes the request log and turns on the
    /// request dumps from; `None` refuses those changes.
    pub runtime_logging: Option<RuntimeLoggingConfig>,
    /// `--crash-dump-folder` is set: keep the requests a crash dump writes
    /// (Python owns the folder and the file; see `Server::crash_dump_snapshot`).
    pub crash_dump: bool,
    /// `sampling_params.custom_params` keys the server itself adds to a
    /// request (none from a client); request logs and crash dumps leave them out.
    pub server_added_custom_params: Vec<String>,
}

#[pyo3::pymethods]
impl ServerArgs {
    #[new]
    #[pyo3(signature = (*,
        model_path,
        served_model_name,
        tokenizer_path,
        public_tokenizer_path,
        revision,
        load_format,
        weight_version,
        hicache_storage_backend,
        hicache_storage_backend_extra_config,
        hicache_storage_prefetch_policy,
        hicache_write_policy,
        host,
        port,
        http2,
        tls,
        plaintext_listener_routes,
        grpc_port,
        grpc_response_timeout_secs,
        api_key,
        admin_api_key,
        log_level,
        log_level_http,
        chat_template,
        default_chat_template_kwargs,
        tool_call_parser,
        reasoning_parser,
        stream_response_default_include_usage,
        enable_cache_report,
        tokenizer_worker_num,
        detokenizer_worker_num,
        tokenizer_backend,
        skip_tokenizer_init,
        skip_server_warmup,
        vlm_warmup_image_base64,
        vlm_warmup_prompt,
        gc_threshold,
        custom_warmups_pending,
        health_generate_headers,
        default_priority_value,
        enable_request_header_overrides,
        enable_request_decompression,
        mm_family_admission_high_water,
        mm_queue_capacity,
        mm_queue_full_shed,
        incremental_streaming_output,
        disaggregation_mode,
        model_config,
        preferred_sampling_params,
        default_max_new_tokens,
        lora_ids,
        enable_strict_thinking,
        limit_mm_data_per_request,
        allowed_media_domains, allow_private_media_hosts, allow_local_media_files, media_max_file_bytes, media_url_timeout,
        allow_auto_truncate,
        external_encoder_handoff,
        enable_return_hidden_states,
        return_hidden_states_mode,
        num_reserved_tokens,
        tokenizer_model_max_length,
        version,
        max_total_num_tokens,
        max_req_len,
        max_req_input_len,
        deployment_info,
        launch_server_info,
        launch_model_info,
        load_snapshot_path,
        load_snapshot_dp_size,
        load_snapshot_dp_rank,
        accelerator,
        num_accelerators,
        metrics,
        request_log,
        runtime_logging,
        crash_dump,
        server_added_custom_params,
    ))]
    // The parameter list IS the schema; one keyword per field, all required.
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        model_path: String,
        served_model_name: String,
        tokenizer_path: String,
        public_tokenizer_path: String,
        revision: Option<String>,
        load_format: Option<String>,
        weight_version: Option<String>,
        hicache_storage_backend: Option<String>,
        hicache_storage_backend_extra_config: Option<String>,
        hicache_storage_prefetch_policy: Option<String>,
        hicache_write_policy: Option<String>,
        host: String,
        port: u16,
        http2: Option<Http2Config>,
        tls: Option<TlsConfig>,
        plaintext_listener_routes: PlaintextListenerRoutes,
        grpc_port: Option<u16>,
        grpc_response_timeout_secs: u64,
        api_key: Option<String>,
        admin_api_key: Option<String>,
        log_level: String,
        log_level_http: Option<String>,
        chat_template: Option<String>,
        default_chat_template_kwargs: String,
        tool_call_parser: Option<String>,
        reasoning_parser: Option<String>,
        stream_response_default_include_usage: bool,
        enable_cache_report: bool,
        tokenizer_worker_num: usize,
        detokenizer_worker_num: usize,
        tokenizer_backend: String,
        skip_tokenizer_init: bool,
        skip_server_warmup: bool,
        vlm_warmup_image_base64: Option<String>,
        vlm_warmup_prompt: Option<String>,
        gc_threshold: Option<Vec<i64>>,
        custom_warmups_pending: bool,
        health_generate_headers: BTreeMap<String, String>,
        default_priority_value: Option<i64>,
        enable_request_header_overrides: bool,
        enable_request_decompression: bool,
        mm_family_admission_high_water: f64,
        mm_queue_capacity: i64,
        mm_queue_full_shed: bool,
        incremental_streaming_output: bool,
        disaggregation_mode: DisaggregationMode,
        model_config: ModelConfig,
        preferred_sampling_params: Option<PreferredSamplingParams>,
        default_max_new_tokens: Option<i64>,
        lora_ids: BTreeMap<String, String>,
        enable_strict_thinking: bool,
        limit_mm_data_per_request: Vec<(String, usize)>,
        allowed_media_domains: Vec<String>,
        allow_private_media_hosts: bool,
        allow_local_media_files: bool,
        media_max_file_bytes: u64,
        media_url_timeout: Option<std::time::Duration>,
        allow_auto_truncate: bool,
        external_encoder_handoff: bool,
        enable_return_hidden_states: bool,
        return_hidden_states_mode: Option<String>,
        num_reserved_tokens: u64,
        tokenizer_model_max_length: i64,
        version: String,
        max_total_num_tokens: u64,
        max_req_len: u64,
        max_req_input_len: u64,
        deployment_info: DeploymentInfo,
        launch_server_info: JsonObject,
        launch_model_info: JsonObject,
        load_snapshot_path: Option<String>,
        load_snapshot_dp_size: usize,
        load_snapshot_dp_rank: usize,
        accelerator: Option<String>,
        num_accelerators: u32,
        metrics: Option<MetricsConfig>,
        request_log: Option<RequestLogConfig>,
        runtime_logging: Option<RuntimeLoggingConfig>,
        crash_dump: bool,
        server_added_custom_params: Vec<String>,
    ) -> Self {
        Self {
            model_path,
            served_model_name,
            tokenizer_path,
            public_tokenizer_path,
            revision,
            load_format,
            weight_version,
            hicache_storage_backend,
            hicache_storage_backend_extra_config,
            hicache_storage_prefetch_policy,
            hicache_write_policy,
            host,
            port,
            http2,
            tls,
            plaintext_listener_routes,
            grpc_port,
            grpc_response_timeout_secs,
            api_keys: ApiKeys::new(api_key, admin_api_key),
            log_level,
            log_level_http,
            chat_template,
            default_chat_template_kwargs: serde_json::from_str(&default_chat_template_kwargs)
                .expect("default_chat_template_kwargs is a JSON object"),
            tool_call_parser,
            reasoning_parser,
            stream_response_default_include_usage,
            enable_cache_report,
            tokenizer_worker_num,
            detokenizer_worker_num,
            tokenizer_backend,
            skip_tokenizer_init,
            skip_server_warmup,
            vlm_warmup_image_base64,
            vlm_warmup_prompt,
            gc_threshold,
            custom_warmups_pending,
            health_generate_headers,
            default_priority_value,
            enable_request_header_overrides,
            enable_request_decompression,
            mm_family_admission_high_water,
            mm_queue_capacity,
            mm_queue_full_shed,
            incremental_streaming_output,
            disaggregation_mode,
            model_config,
            preferred_sampling_params,
            default_max_new_tokens,
            lora_ids,
            enable_strict_thinking,
            limit_mm_data_per_request,
            media_policy: MediaPolicy {
                domains: allowed_media_domains,
                allow_private: allow_private_media_hosts,
                allow_local: allow_local_media_files,
                max_file_bytes: media_max_file_bytes,
                timeout: media_url_timeout,
            },
            allow_auto_truncate,
            external_encoder_handoff,
            enable_return_hidden_states,
            return_hidden_states_mode,
            num_reserved_tokens,
            tokenizer_model_max_length,
            version,
            max_total_num_tokens,
            max_req_len,
            max_req_input_len,
            deployment_info,
            launch_server_info,
            launch_model_info,
            load_snapshot_path,
            load_snapshot_dp_size,
            load_snapshot_dp_rank,
            accelerator,
            num_accelerators,
            metrics,
            request_log,
            runtime_logging,
            crash_dump,
            server_added_custom_params,
        }
    }
}

impl Default for ServerArgs {
    /// A standalone (test) config: no model, no tokenizer, unified role, but a
    /// complete `model_config` so the runtime boots. Real launches never use
    /// this — Python supplies every field.
    fn default() -> Self {
        let model_config = ModelConfig::default();
        // `get_request_length_limits` for an unbounded KV pool, no dLLM block, nothing reserved.
        let max_req_len = model_config.context_len;
        Self {
            model_path: String::new(),
            served_model_name: String::new(),
            tokenizer_path: String::new(),
            public_tokenizer_path: String::new(),
            revision: None,
            load_format: None,
            weight_version: None,
            hicache_storage_backend: None,
            hicache_storage_backend_extra_config: None,
            hicache_storage_prefetch_policy: None,
            hicache_write_policy: None,
            host: "127.0.0.1".into(),
            port: 30000,
            http2: None,
            tls: None,
            plaintext_listener_routes: PlaintextListenerRoutes::All,
            grpc_port: None,
            grpc_response_timeout_secs: DEFAULT_GRPC_RESPONSE_TIMEOUT_SECS,
            api_keys: ApiKeys::default(),
            log_level: "info".into(),
            log_level_http: None,
            chat_template: None,
            default_chat_template_kwargs: HashMap::new(),
            tool_call_parser: None,
            reasoning_parser: None,
            stream_response_default_include_usage: false,
            enable_cache_report: false,
            tokenizer_worker_num: 1,
            detokenizer_worker_num: 1,
            tokenizer_backend: "huggingface".into(),
            skip_tokenizer_init: false,
            skip_server_warmup: false,
            vlm_warmup_image_base64: None,
            vlm_warmup_prompt: None,
            gc_threshold: None,
            custom_warmups_pending: false,
            health_generate_headers: BTreeMap::new(),
            default_priority_value: None,
            enable_request_header_overrides: false,
            enable_request_decompression: false,
            mm_family_admission_high_water: 0.0,
            mm_queue_capacity: 0,
            mm_queue_full_shed: false,
            incremental_streaming_output: false,
            disaggregation_mode: DisaggregationMode::Null,
            model_config,
            preferred_sampling_params: None,
            default_max_new_tokens: Some(128),
            lora_ids: BTreeMap::new(),
            enable_strict_thinking: false,
            limit_mm_data_per_request: Vec::new(),
            media_policy: Default::default(),
            allow_auto_truncate: false,
            external_encoder_handoff: false,
            enable_return_hidden_states: false,
            return_hidden_states_mode: None,
            num_reserved_tokens: 0,
            tokenizer_model_max_length: -1,
            version: String::new(),
            max_total_num_tokens: 0,
            max_req_len,
            max_req_input_len: max_req_len - 1 - 5,
            deployment_info: DeploymentInfo::default(),
            launch_server_info: JsonObject::default(),
            launch_model_info: JsonObject::default(),
            load_snapshot_path: None,
            load_snapshot_dp_size: 0,
            load_snapshot_dp_rank: 0,
            accelerator: None,
            num_accelerators: 0,
            metrics: None,
            request_log: None,
            runtime_logging: None,
            crash_dump: false,
            server_added_custom_params: Vec::new(),
        }
    }
}

/// A route's auth level, Python's `AuthLevel` (`sglang.srt.utils.auth`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthLevel {
    Normal,
    AdminOptional,
    AdminForce,
}

/// The server's API keys. An empty key is no key, as in Python, whose checks
/// test the keys' truthiness. `Debug` does not print them.
///
/// `declared_levels` are an embedding package's own declarations of a route's
/// auth level (`Server::start_with_extensions`), by the route's path. A
/// declared level wins over the route's entry in `auth_levels.json`, as a
/// level that a package writes to Python's `AUTH_LEVELS` at install does.
#[derive(Clone, Default)]
pub struct ApiKeys {
    pub api_key: Option<String>,
    pub admin_api_key: Option<String>,
    pub declared_levels: HashMap<String, AuthLevel>,
}

impl ApiKeys {
    pub fn new(api_key: Option<String>, admin_api_key: Option<String>) -> Self {
        let non_empty = |key: Option<String>| key.filter(|key| !key.is_empty());
        Self {
            api_key: non_empty(api_key),
            admin_api_key: non_empty(admin_api_key),
            declared_levels: HashMap::new(),
        }
    }
}

impl std::fmt::Debug for ApiKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKeys")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "admin_api_key",
                &self.admin_api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("declared_levels", &self.declared_levels)
            .finish()
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct DeploymentInfo {
    pub disaggregation_bootstrap_port: Option<u16>,
    pub node_rank: u32,
    pub nnodes: u32,
    pub dp_size: u32,
    pub dp_rank: Option<u32>,
    pub dist_init_addr: Option<String>,
    pub base_gpu_id: u32,
    pub page_size: Option<u32>,
    pub dcp_size: u32,
    pub max_running_requests: Option<u64>,
    pub max_prefill_tokens: u64,
    pub enable_dp_attention: bool,
    pub speculative_algorithm: Option<String>,
    /// `--speculative-ngram-external-corpus-max-tokens`; 0 when the launcher
    /// did not pass it.
    pub speculative_ngram_external_corpus_max_tokens: u64,
    /// `--gc-threshold`, which `/freeze_gc` forwards to every scheduler.
    pub gc_threshold: Option<Vec<i64>>,
    /// `--enable-pd-role-switch`.
    pub enable_pd_role_switch: bool,
    /// `--elastic-ep-backend`; `None` when elastic EP is off, which is what
    /// `/scale_elastic_ep` and `/is_scaling_elastic_ep` report.
    pub elastic_ep_backend: Option<String>,
    /// `--enable-streaming-session`, which `/open_session` needs for a
    /// streaming session.
    pub enable_streaming_session: bool,
    /// The engine-info bootstrap server (`--engine-info-bootstrap-port`), as
    /// the base URL Python's `ServerArgs.engine_info_bootstrap_url` builds.
    pub engine_info_bootstrap_url: Option<String>,
    pub enable_hierarchical_cache: bool,
    pub hicache_ratio: Option<f64>,
    pub hicache_size: u64,
    pub hicache_write_policy: Option<String>,
    pub hicache_host_total_tokens: Option<u64>,
    pub kv_event_sources: Vec<KvEventSource>,
    /// The scheduler publisher's private PUB socket this listener relays as
    /// `sglang.api.v1.KvEvents`; set only when it publishes and gRPC is on. Reported
    /// only as gRPC's `grpc_kv_events_block_size`.
    #[serde(skip_serializing)]
    pub kv_event_relay: Option<KvEventRelaySource>,
    pub rust_server_endpoints: Vec<RustServerEndpoint>,
    /// Every Rust listener of this launch on this node; the same table on each.
    pub node_listeners: Vec<NodeRustListener>,
}

impl DeploymentInfo {
    /// What Python reports as `meta_info.dp_rank`: the scheduler's DP rank,
    /// `None` without DP. `dp_rank` is the listener and KV-publisher index, so
    /// it is 0 without DP. The two agree with more than one DP rank, whether
    /// attention-DP groups or replicas. A rank set only by `SGLANG_DP_RANK`
    /// with one DP rank reports `None` here, where Python reports it.
    pub fn reported_dp_rank(&self) -> Option<u32> {
        self.dp_rank.filter(|_| self.dp_size > 1)
    }
}

/// One DP rank's listener, as a base URL (`http://host:port`).
#[derive(Clone, Default, Deserialize, Serialize)]
pub struct RustServerEndpoint {
    pub dp_rank: u32,
    pub endpoint: String,
    /// The listener's `--ssl-port` twin (`https://host:port`), when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls_endpoint: Option<String>,
    /// The secret this listener's control relay route requires (see
    /// `api_server::core::peer`), drawn at launch by the rank that hosts the
    /// listener and shared with the other ranks only through their startup
    /// all-gather. Never serialized, so `/server_info` does not publish it.
    #[serde(default, skip_serializing)]
    pub peer_token: Option<String>,
}

impl std::fmt::Debug for RustServerEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RustServerEndpoint")
            .field("dp_rank", &self.dp_rank)
            .field("endpoint", &self.endpoint)
            .field("tls_endpoint", &self.tls_endpoint)
            .field(
                "peer_token",
                &self.peer_token.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct KvEventSource {
    pub dp_rank: u32,
    pub endpoint: String,
    pub topic: String,
    pub block_size: u32,
}

/// The private socket the listener relays, and its events' block size, which
/// Python computes as for `kv_event_sources`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct KvEventRelaySource {
    pub endpoint: String,
    pub block_size: u32,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct NodeRustListener {
    pub port_offset: u16,
    pub dp_rank: u32,
    pub http_port: u16,
    pub grpc_port: Option<u16>,
}

impl<'py> pyo3::FromPyObject<'_, 'py> for DeploymentInfo {
    type Error = pyo3::PyErr;

    fn extract(obj: pyo3::Borrowed<'_, 'py, pyo3::PyAny>) -> pyo3::PyResult<Self> {
        let text = obj.extract::<String>()?;
        serde_json::from_str(&text).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "deployment_info is not valid JSON: {e}"
            ))
        })
    }
}

/// HTTP/2 settings, as Python's server (Granian) takes them with
/// `--enable-http2`.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct Http2Config {
    /// `--http2-max-concurrent-streams`: the streams one connection may open.
    pub max_concurrent_streams: u32,
    /// `--http2-initial-connection-window-size`: the connection-level receive
    /// window, in bytes.
    pub initial_connection_window_size: u32,
}

#[pyo3::pymethods]
impl Http2Config {
    #[new]
    #[pyo3(signature = (*, max_concurrent_streams, initial_connection_window_size))]
    fn py_new(max_concurrent_streams: u32, initial_connection_window_size: u32) -> Self {
        Self {
            max_concurrent_streams,
            initial_connection_window_size,
        }
    }
}

/// The TLS listener (`--ssl-port`): TLS 1.3, beside the plaintext `--port`,
/// which stays plaintext. Every `--ssl-*` flag configures this listener.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct TlsConfig {
    /// `--ssl-port`: the TLS listener's base port. Like the plaintext
    /// `--port`, a DP rank's listener adds its port offset.
    pub port: u16,
    /// `--ssl-certfile`: the server's certificate chain, PEM.
    pub certfile: String,
    /// `--ssl-keyfile`: the server's private key, PEM. It may name the same
    /// file as `certfile`.
    pub keyfile: String,
    /// `--ssl-client-auth required`: the client certificate every connection
    /// must present. `None` (`--ssl-client-auth none`) requests none.
    pub client_auth: Option<TlsClientAuth>,
    /// `--enable-ssl-refresh`: read `certfile` and `keyfile` every 10 s in
    /// the background, and serve their pair once their content changed and
    /// it validates.
    pub refresh: bool,
}

#[pyo3::pymethods]
impl TlsConfig {
    #[new]
    #[pyo3(signature = (*, port, certfile, keyfile, client_auth, refresh))]
    fn py_new(
        port: u16,
        certfile: String,
        keyfile: String,
        client_auth: Option<TlsClientAuth>,
        refresh: bool,
    ) -> Self {
        Self {
            port,
            certfile,
            keyfile,
            client_auth,
            refresh,
        }
    }
}

/// `--ssl-client-auth required`: a client certificate that chains to
/// `ca_certs` and carries an allowed identity.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct TlsClientAuth {
    /// `--ssl-ca-certs`: the roots a client certificate must chain to, PEM.
    /// The server's own calls to peers' TLS listeners (`tls_client_config`)
    /// trust them too.
    pub ca_certs: String,
    /// `--ssl-allowed-client-identities`: a client is accepted only when its
    /// certificate's identities (see `ClientIdentityExtractor`) include one
    /// of these, compared byte for byte. [`ANY_CLIENT_IDENTITY`] as the only
    /// entry accepts any certificate that chains to `ca_certs`.
    pub allowed_client_identities: Vec<String>,
}

#[pyo3::pymethods]
impl TlsClientAuth {
    #[new]
    #[pyo3(signature = (*, ca_certs, allowed_client_identities))]
    fn py_new(ca_certs: String, allowed_client_identities: Vec<String>) -> Self {
        Self {
            ca_certs,
            allowed_client_identities,
        }
    }
}

/// The `--ssl-allowed-client-identities` entry that, as the only one, accepts
/// any client certificate that chains to `--ssl-ca-certs`, without reading
/// its identities.
pub(crate) const ANY_CLIENT_IDENTITY: &str = "*";

impl TlsClientAuth {
    /// Whether the allowlist is [`ANY_CLIENT_IDENTITY`] alone.
    pub(crate) fn allows_any_client(&self) -> bool {
        self.allowed_client_identities == [ANY_CLIENT_IDENTITY]
    }
}

/// `--plaintext-listener-routes`: what the plaintext listener serves to a
/// peer on another host once the TLS listener serves every route. Peers on
/// this host (loopback, or the listener's own address) get every route either
/// way.
#[pyo3::pyclass(
    eq,
    frozen,
    from_py_object,
    module = "sglang.srt.rust_extensions._server"
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlaintextListenerRoutes {
    /// Every route.
    #[default]
    All,
    /// Only health probes, metrics scrapes, the PD bootstrap registry and
    /// the token-checked DP relay; every other route answers 403.
    Probe,
}

/// Prometheus metrics, as Python serves them with `--enable-metrics`.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct MetricsConfig {
    /// `PROMETHEUS_MULTIPROC_DIR`: every process's prometheus_client files,
    /// which `/metrics` merges on each scrape. The frontend writes its own
    /// request metrics there too.
    pub multiproc_dir: String,
    /// The labels on every request metric (`tokenizer_metric_labels()`).
    pub labels: BTreeMap<String, String>,
    /// `--enable-priority-scheduling`: the `priority` label carries each
    /// request's priority.
    pub priority_label: bool,
    /// Bucket overrides (`--bucket-*`, resolved `--*-tokens-buckets` rules);
    /// `None` keeps Python's default buckets.
    pub bucket_time_to_first_token: Option<Vec<f64>>,
    pub bucket_inter_token_latency: Option<Vec<f64>>,
    pub bucket_e2e_request_latency: Option<Vec<f64>>,
    pub bucket_prompt_tokens: Option<Vec<f64>>,
    pub bucket_generation_tokens: Option<Vec<f64>>,
    /// Whether the offset-0 Rust listener mounts `/metrics`. Defaults to `true`
    /// (unset `--metrics-server-port`); set to `false` when `--metrics-server-port`
    /// serves `/metrics` from the Python parent while Rust listeners keep flushing
    /// frontend samples into `multiproc_dir`.
    pub mount_metrics_route: bool,
}

#[pyo3::pymethods]
impl MetricsConfig {
    #[new]
    #[pyo3(signature = (*,
        multiproc_dir,
        labels,
        priority_label,
        bucket_time_to_first_token,
        bucket_inter_token_latency,
        bucket_e2e_request_latency,
        bucket_prompt_tokens,
        bucket_generation_tokens,
        mount_metrics_route = true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        multiproc_dir: String,
        labels: BTreeMap<String, String>,
        priority_label: bool,
        bucket_time_to_first_token: Option<Vec<f64>>,
        bucket_inter_token_latency: Option<Vec<f64>>,
        bucket_e2e_request_latency: Option<Vec<f64>>,
        bucket_prompt_tokens: Option<Vec<f64>>,
        bucket_generation_tokens: Option<Vec<f64>>,
        mount_metrics_route: bool,
    ) -> Self {
        Self {
            multiproc_dir,
            labels,
            priority_label,
            bucket_time_to_first_token,
            bucket_inter_token_latency,
            bucket_e2e_request_latency,
            bucket_prompt_tokens,
            bucket_generation_tokens,
            mount_metrics_route,
        }
    }
}

/// Whether a Rust listener at `port_offset` mounts `/metrics`.
///
/// Only the offset-0 listener serves the node's `/metrics` directory, and only
/// when `MetricsConfig::mount_metrics_route` is `true` (unset
/// `--metrics-server-port`). Offset listeners and listeners running alongside
/// a dedicated `--metrics-server-port` skip the route while still flushing
/// frontend samples into `multiproc_dir`.
pub(crate) fn should_mount_metrics_listener(
    port_offset: Option<u16>,
    metrics: Option<&MetricsConfig>,
) -> bool {
    port_offset.unwrap_or(0) == 0 && metrics.is_none_or(|m| m.mount_metrics_route)
}

#[cfg(test)]
impl MetricsConfig {
    /// Default buckets, no labels, files under `dir`.
    pub(crate) fn for_dir(dir: &std::path::Path) -> Self {
        Self {
            multiproc_dir: dir.to_string_lossy().into_owned(),
            labels: BTreeMap::new(),
            priority_label: false,
            bucket_time_to_first_token: None,
            bucket_inter_token_latency: None,
            bucket_e2e_request_latency: None,
            bucket_prompt_tokens: None,
            bucket_generation_tokens: None,
            mount_metrics_route: true,
        }
    }
}

/// Python's `RequestLogger` settings for `--log-requests`. Every value comes
/// from Python so the two servers render the same lines: the level's metadata
/// (`RequestLogger._compute_metadata`), the format, the request class with its
/// fields in order and each default as Python renders it, the OpenAI request
/// models' fields, the header whitelist, `SGLANG_LOG_REQUEST_EXCEEDED_MS` and
/// the targets (`--log-requests-target`).
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct RequestLogConfig {
    /// Strings and lists longer than this are cut to their two halves.
    pub max_length: usize,
    /// Request fields and output keys left out of the lines at this level.
    pub skip_names: Vec<String>,
    pub out_skip_names: Vec<String>,
    /// `--log-requests-format json`: each line is the JSON object Python's
    /// `log_json` writes; otherwise the text line.
    pub json: bool,
    /// The request class name and its `(field, rendered default)` pairs, in
    /// declaration order; the default as the format renders a value (its
    /// `repr`-style text, or its JSON).
    pub class_name: String,
    pub fields: Vec<(String, String)>,
    /// The fields a batch item's object (Python `obj[i]`) takes from the
    /// batch: its own entry of the per-item ones, the shared ones as they are;
    /// the rest keep their defaults.
    pub batch_item_fields: Vec<String>,
    pub batch_shared_fields: Vec<String>,
    /// Request headers a line carries when present, lowercase.
    pub headers: Vec<String>,
    /// A finished request faster than this (ms) is not logged; `<= 0` logs all.
    pub exceeded_ms: i64,
    /// Log each OpenAI request as received, before it is adapted (Python's
    /// `log_openai_received_request`, from level 2).
    pub openai_requests: bool,
    /// `ChatCompletionRequest`'s and `CompletionRequest`'s fields in
    /// declaration order, each with its default as JSON (`None` when it has
    /// none or it is `None`), for the OpenAI line's `model_dump`.
    pub chat_completion_fields: Vec<(String, Option<String>)>,
    pub completion_fields: Vec<(String, Option<String>)>,
    /// Write to stdout; and to each of `files`, an hourly-rotated
    /// `{hostname}_{rank}.log` in a target directory (Python creates the
    /// directory).
    pub stdout: bool,
    pub files: Vec<String>,
}

#[pyo3::pymethods]
impl RequestLogConfig {
    #[new]
    #[pyo3(signature = (*,
        max_length,
        skip_names,
        out_skip_names,
        json = false,
        class_name,
        fields,
        batch_item_fields,
        batch_shared_fields,
        headers,
        exceeded_ms,
        openai_requests = false,
        chat_completion_fields = Vec::new(),
        completion_fields = Vec::new(),
        stdout = true,
        files = Vec::new(),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        max_length: usize,
        skip_names: Vec<String>,
        out_skip_names: Vec<String>,
        json: bool,
        class_name: String,
        fields: Vec<(String, String)>,
        batch_item_fields: Vec<String>,
        batch_shared_fields: Vec<String>,
        headers: Vec<String>,
        exceeded_ms: i64,
        openai_requests: bool,
        chat_completion_fields: Vec<(String, Option<String>)>,
        completion_fields: Vec<(String, Option<String>)>,
        stdout: bool,
        files: Vec<String>,
    ) -> Self {
        Self {
            max_length,
            skip_names,
            out_skip_names,
            json,
            class_name,
            fields,
            batch_item_fields,
            batch_shared_fields,
            headers,
            exceeded_ms,
            openai_requests,
            chat_completion_fields,
            completion_fields,
            stdout,
            files,
        }
    }
}

/// What the request log and dump settings `/configure_logging` changes are
/// built from. Python renders all of it at launch, so a change needs neither
/// Python nor a scheduler that still answers.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct RuntimeLoggingConfig {
    /// `--log-requests-level` and `--log-requests-format json`, which a change
    /// that names neither keeps.
    pub log_requests_level: i64,
    pub json: bool,
    /// Each `--log-requests-level`'s settings, in both formats.
    pub modes: Vec<(i64, RequestLogConfig)>,
    /// The module of the request class a dump holds, and the attributes of its
    /// instances, each with its value as JSON in a normalized request that
    /// sets none of them. The modes carry the rest of the class.
    pub request_module: String,
    pub request_defaults: Vec<(String, String)>,
}

#[pyo3::pymethods]
impl RuntimeLoggingConfig {
    #[new]
    #[pyo3(signature = (*, log_requests_level, json, modes, request_module, request_defaults))]
    fn py_new(
        log_requests_level: i64,
        json: bool,
        modes: Vec<(i64, RequestLogConfig)>,
        request_module: String,
        request_defaults: Vec<(String, String)>,
    ) -> Self {
        Self {
            log_requests_level,
            json,
            modes,
            request_module,
            request_defaults,
        }
    }
}

/// `--preferred-sampling-params`, carried verbatim: `/model_info` echoes
/// whatever Python advertises, and the keys are whatever `SamplingParams`
/// accepts, so there is no fixed field list to model as a `#[pyclass]`.
#[derive(Clone, Debug, Serialize)]
#[serde(transparent)]
pub struct PreferredSamplingParams(pub serde_json::Value);

impl<'py> pyo3::FromPyObject<'_, 'py> for PreferredSamplingParams {
    type Error = pyo3::PyErr;

    fn extract(obj: pyo3::Borrowed<'_, 'py, pyo3::PyAny>) -> pyo3::PyResult<Self> {
        let text = obj.extract::<String>()?;
        serde_json::from_str(&text).map(Self).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "preferred_sampling_params is not valid JSON: {e}"
            ))
        })
    }
}

/// A launch-time JSON object Python computes and the Rust server reports
/// verbatim: `rust_server/config.py`'s `_launch_server_info` (the resolved
/// `server_args`, `launch_command`, the scheduler's init info, `kv_events`)
/// and its `/model_info` fields. `Arc` because every response starts from a
/// copy.
#[derive(Clone, Debug, Default)]
pub struct JsonObject(pub Arc<serde_json::Map<String, serde_json::Value>>);

impl<'py> pyo3::FromPyObject<'_, 'py> for JsonObject {
    type Error = pyo3::PyErr;

    fn extract(obj: pyo3::Borrowed<'_, 'py, pyo3::PyAny>) -> pyo3::PyResult<Self> {
        let text = obj.extract::<String>()?;
        match serde_json::from_str(&text) {
            Ok(serde_json::Value::Object(fields)) => Ok(Self(Arc::new(fields))),
            Ok(_) => Err(pyo3::exceptions::PyValueError::new_err(
                "expected a JSON object",
            )),
            Err(e) => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected a JSON object, got invalid JSON: {e}"
            ))),
        }
    }
}

/// PD-disaggregation role, the values of `--disaggregation-mode`. Exposed to
/// Python as an enum (`DisaggregationMode.Null` / `.Prefill` / `.Decode`).
#[pyo3::pyclass(
    eq,
    frozen,
    from_py_object,
    module = "sglang.srt.rust_extensions._server"
)]
// Lowercase to match the values Python reports for the same field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DisaggregationMode {
    /// Unified prefill + decode.
    #[default]
    Null,
    Prefill,
    Decode,
}

/// How much of the hidden states a request asks for or a server allows,
/// ordered like Python's `CaptureHiddenMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HiddenStatesMode {
    Null,
    Last,
    Full,
}

impl DisaggregationMode {
    /// The value Python reports for the same field.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// The slice of the resolved Python `ModelConfig` the rust server reads.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct ModelConfig {
    /// Authoritative HF model type, used to select a native chat formatter.
    pub model_type: Option<String>,
    /// HF `architectures`, reported by model info.
    pub architectures: Option<Vec<String>>,
    /// Resolved context length (`max_model_len` in `/v1/models`); the ceiling
    /// for input + `max_new_tokens`.
    pub context_len: u64,
    /// Bounds client-supplied token ids — return 400s out-of-vocab ids before
    /// they crash the scheduler's embedding lookup.
    pub vocab_size: u64,
    /// Whether the model accepts multimodal inputs. Gates the MM Encoding branch
    /// in to-scheduler; `false` silently ignores mm fields, as the Python
    /// `TokenizerManager` does with `mm_processor is None`.
    pub is_multimodal: bool,
    /// Resolved default sampling parameters, from Python's
    /// `ModelConfig.get_default_sampling_params()`. Already gated on
    /// `--sampling-defaults`: holds the model's generation_config.json values
    /// in "model" mode, and is all-`None` in "openai" mode. Consumed when a chat
    /// request omits `temperature`/`top_p` — the conversion must not skip
    /// straight to the OpenAI terminal defaults.
    pub default_sampling_params: DefaultSamplingParams,
}

#[pyo3::pymethods]
impl ModelConfig {
    #[new]
    #[pyo3(signature = (*, context_len, vocab_size, is_multimodal, default_sampling_params, model_type, architectures))]
    fn py_new(
        context_len: u64,
        vocab_size: u64,
        is_multimodal: bool,
        default_sampling_params: DefaultSamplingParams,
        model_type: Option<String>,
        architectures: Option<Vec<String>>,
    ) -> Self {
        Self {
            context_len,
            vocab_size,
            is_multimodal,
            default_sampling_params,
            model_type,
            architectures,
        }
    }
}

impl Default for ModelConfig {
    /// Test-only: a small but complete model so the runtime boots.
    fn default() -> Self {
        Self {
            context_len: 2048,
            model_type: None,
            architectures: None,
            vocab_size: 1000,
            is_multimodal: false,
            default_sampling_params: DefaultSamplingParams::default(),
        }
    }
}

/// One `SamplingParams` field per key `get_default_sampling_params()` may emit
/// (`repetition_penalty`, `temperature`, `top_k`, `top_p`, `min_p`); `None`
/// where the generation config does not set it.
///
/// `top_k` / `min_p` / `repetition_penalty` are carried for parity with the
/// Python dict but not yet consumed: the Dynamo chat request type only carries
/// `temperature` and `top_p`, so the conversion resolves just those two.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct DefaultSamplingParams {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
}

#[pyo3::pymethods]
impl DefaultSamplingParams {
    #[new]
    #[pyo3(signature = (*, temperature = None, top_p = None, top_k = None, min_p = None, repetition_penalty = None))]
    fn py_new(
        temperature: Option<f64>,
        top_p: Option<f64>,
        top_k: Option<i64>,
        min_p: Option<f64>,
        repetition_penalty: Option<f64>,
    ) -> Self {
        Self {
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
        }
    }
}

/// The Rust MM pipeline handoff, built by `RustServer._build_mm_spec` from
/// the resolved `RustMmSpec` and passed to `Server.start_mm_workers`. Same
/// contract as [`ServerArgs`]: every field is a required, typed constructor
/// keyword, so a drifted Python caller fails at boot.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct MmSpec {
    /// Park feature buffers in POSIX shm rather than inline. Set by the Python
    /// launcher (`RustMmProcessor._use_feature_shm`) exactly when the scheduler
    /// broadcasts across TP ranks and will unwrap `ShmPointerMMData`.
    pub feature_shm: bool,
    /// The family pipeline and its resolved processor parameters.
    pub pipeline: sglang_processor::dynamo_multimodal::registry::ProcessorSpec,
    /// SGLang's video sampling; `None` refuses video.
    pub video: Option<sglang_processor::VideoPolicy>,
    /// Resolved WAV decode budget; `None` refuses audio.
    pub audio: Option<sglang_processor::dynamo_multimodal::audio::decode::DecodeLimits>,
}

/// Video input for an `MmSpec`, from `RustMmVideoSpec`: the token ids and HF
/// video processor of the dynamo family, and SGLang's own sampling
/// (`RustMmVideoSampling`). Typed keywords, as `MmSpec`.
#[pyo3::pyclass(frozen, from_py_object, module = "sglang.srt.rust_extensions._server")]
#[derive(Clone, Debug)]
pub struct MmVideoSpec {
    family: sglang_processor::dynamo_multimodal::models::qwen_vl::QwenVlVideoSpec,
    sampling: sglang_processor::VideoSampling,
}

#[pyo3::pymethods]
impl MmVideoSpec {
    #[new]
    #[pyo3(signature = (*,
        video_token_id,
        vision_start_token_id,
        vision_end_token_id,
        patch_size,
        merge_size,
        temporal_patch_size,
        min_pixels,
        max_pixels,
        image_mean,
        image_std,
        config,
        fps,
        min_frames,
        max_frames,
        frame_factor,
        factor,
        sampling_min_pixels,
        sampling_max_pixels,
        sampling_total_pixels,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        video_token_id: i32,
        vision_start_token_id: i32,
        vision_end_token_id: i32,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        min_pixels: usize,
        max_pixels: usize,
        image_mean: [f32; 3],
        image_std: [f32; 3],
        config: std::collections::HashMap<String, f64>,
        fps: f64,
        min_frames: f64,
        max_frames: f64,
        frame_factor: f64,
        factor: f64,
        sampling_min_pixels: f64,
        sampling_max_pixels: f64,
        sampling_total_pixels: f64,
    ) -> pyo3::PyResult<Self> {
        use sglang_processor::dynamo_multimodal::models::qwen_vl::{Qwen3VlVideo, QwenVlVideoSpec};
        let invalid = |e: String| pyo3::exceptions::PyValueError::new_err(e);
        let processor = Qwen3VlVideo::new(
            patch_size,
            merge_size,
            temporal_patch_size,
            min_pixels,
            max_pixels,
        )
        .map_err(|e| invalid(e.to_string()))?;
        let config = serde_json::to_value(&config)
            .and_then(serde_json::from_value)
            .map_err(|e| invalid(format!("video config: {e}")))?;
        Ok(Self {
            family: QwenVlVideoSpec {
                video_token_id,
                vision_start_token_id,
                vision_end_token_id,
                processor,
                pre_resized: false,
                pre_sampled: true,
                image_mean,
                image_std,
            },
            sampling: sglang_processor::VideoSampling {
                config,
                fps,
                min_frames,
                max_frames,
                frame_factor,
                factor,
                min_pixels: sampling_min_pixels,
                max_pixels: sampling_max_pixels,
                total_pixels: sampling_total_pixels,
            },
        })
    }
}

#[pyo3::pymethods]
impl MmSpec {
    /// Typed configuration for vision families that share the Qwen-VL
    /// processor geometry. Audio has its own constructor.
    #[new]
    #[pyo3(signature = (*,
        family,
        feature_shm,
        image_token_id,
        patch_size,
        merge_size,
        temporal_patch_size,
        min_pixels,
        max_pixels,
        image_mean,
        image_std,
        resample,
        video,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        family: MmFamily,
        feature_shm: bool,
        image_token_id: i32,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        min_pixels: usize,
        max_pixels: usize,
        image_mean: [f32; 3],
        image_std: [f32; 3],
        resample: MmResample,
        video: Option<MmVideoSpec>,
    ) -> Self {
        use sglang_processor::dynamo_multimodal::models::qwen_vl::QwenVlSpec;
        use sglang_processor::dynamo_multimodal::registry::ProcessorSpec;
        let pipeline = match family {
            MmFamily::QwenVl => ProcessorSpec::QwenVl(QwenVlSpec {
                image_token_id,
                patch_size,
                merge_size,
                temporal_patch_size,
                min_pixels,
                max_pixels,
                image_mean,
                image_std,
                resample: resample.into(),
                vision_start_token_id: None,
                vision_end_token_id: None,
                video: video.as_ref().map(|v| v.family.clone()),
            }),
        };
        Self {
            feature_shm,
            pipeline,
            video: video.map(|v| sglang_processor::VideoPolicy::Qwen(v.sampling)),
            audio: None,
        }
    }

    #[staticmethod]
    #[pyo3(signature = (*, audio_token_id, audio_start_id, audio_end_id, max_bytes, max_frames))]
    pub(crate) fn qwen3_asr(
        audio_token_id: i32,
        audio_start_id: i32,
        audio_end_id: i32,
        max_bytes: usize,
        max_frames: usize,
    ) -> Self {
        use sglang_processor::dynamo_multimodal::audio::decode::DecodeLimits;
        use sglang_processor::dynamo_multimodal::models::qwen3_asr::Qwen3AsrSpec;
        use sglang_processor::dynamo_multimodal::registry::ProcessorSpec;
        Self {
            feature_shm: false,
            video: None,
            audio: Some(DecodeLimits {
                max_bytes,
                max_frames,
            }),
            pipeline: ProcessorSpec::Qwen3Asr(Qwen3AsrSpec {
                audio_token_id,
                audio_start_id,
                audio_end_id,
            }),
        }
    }

    /// The spec of `family` (`RustMmFamily.name`) from the checkpoint at `model_path`;
    /// `nemotron_vl` also takes the server and `hf_config` values of `RustMmNemotronSpec`.
    #[staticmethod]
    #[pyo3(signature = (*,
        family,
        model_path,
        revision,
        resample,
        feature_shm,
        max_model_len=None,
        video_target_num_patches=None,
        video_maintain_aspect_ratio=None,
        video_pruning_rate=None,
        desired_fps=None,
        max_frames=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_model_dir(
        family: &str,
        model_path: &str,
        revision: Option<&str>,
        resample: MmResample,
        feature_shm: bool,
        max_model_len: Option<u32>,
        video_target_num_patches: Option<u32>,
        video_maintain_aspect_ratio: Option<bool>,
        video_pruning_rate: Option<f64>,
        desired_fps: Option<f64>,
        max_frames: Option<i64>,
    ) -> pyo3::PyResult<Self> {
        let invalid = |e: String| pyo3::exceptions::PyValueError::new_err(e);
        let missing = |name: &str| invalid(format!("nemotron_vl takes {name}"));
        let nemotron_args = max_model_len.is_some()
            || video_target_num_patches.is_some()
            || video_maintain_aspect_ratio.is_some()
            || video_pruning_rate.is_some()
            || desired_fps.is_some()
            || max_frames.is_some();
        if nemotron_args && family != "nemotron_vl" {
            return Err(invalid(format!(
                "{family} takes no max_model_len, video_target_num_patches, \
                 video_maintain_aspect_ratio, video_pruning_rate, desired_fps or max_frames"
            )));
        }
        let family = match family {
            "glm5_next" => sglang_processor::MmDirFamily::Glm5Next,
            "inkling" => sglang_processor::MmDirFamily::Inkling,
            "muse_spark" => sglang_processor::MmDirFamily::MuseSpark,
            "kimi_k25" => sglang_processor::MmDirFamily::KimiK25,
            "llama4" => sglang_processor::MmDirFamily::Llama4,
            "nemotron_vl" => sglang_processor::MmDirFamily::NemotronVl {
                max_model_len: max_model_len.ok_or_else(|| missing("max_model_len"))?,
                video_target_num_patches: video_target_num_patches
                    .ok_or_else(|| missing("video_target_num_patches"))?,
                video_maintain_aspect_ratio: video_maintain_aspect_ratio
                    .ok_or_else(|| missing("video_maintain_aspect_ratio"))?,
                video_pruning_rate: video_pruning_rate
                    .ok_or_else(|| missing("video_pruning_rate"))?,
                desired_fps: desired_fps.ok_or_else(|| missing("desired_fps"))?,
                max_frames: max_frames.ok_or_else(|| missing("max_frames"))?,
            },
            other => return Err(invalid(format!("no model-dir spec for family {other:?}"))),
        };
        let config = sglang_processor::resolve_model_file(model_path, revision, "config.json")
            .ok_or_else(|| invalid(format!("no config.json for {model_path}")))?;
        let dir = std::path::Path::new(&config)
            .parent()
            .expect("a file has a parent");
        let (pipeline, video) = sglang_processor::spec_from_model_dir(family, dir, resample.into())
            .map_err(|e| invalid(e.to_string()))?;
        Ok(Self {
            feature_shm,
            pipeline,
            video,
            audio: None,
        })
    }

    /// DeepSeek-V4.1, from the `hf_config` values `DeepseekV41ImageProcessor`
    /// reads (`RustMmDeepseekV41Spec`): the checkpoint ships no processor file.
    #[staticmethod]
    #[pyo3(signature = (*,
        feature_shm,
        image_token_id,
        vision_patch_size,
        vision_downsample_ratio,
        vision_min_pixels,
        vision_max_n_token,
        vision_max_wh_ratio,
    ))]
    fn deepseek_v41(
        feature_shm: bool,
        image_token_id: i32,
        vision_patch_size: u32,
        vision_downsample_ratio: u32,
        vision_min_pixels: u32,
        vision_max_n_token: u32,
        vision_max_wh_ratio: Option<f64>,
    ) -> Self {
        use sglang_processor::dynamo_multimodal::models::deepseek_v41::{
            DeepseekV41GeometrySpec, DeepseekV41Spec,
        };
        use sglang_processor::dynamo_multimodal::registry::ProcessorSpec;
        Self {
            feature_shm,
            pipeline: ProcessorSpec::DeepseekV41(DeepseekV41Spec {
                image_token_id,
                geometry: DeepseekV41GeometrySpec {
                    vision_patch_size,
                    vision_downsample_ratio,
                    vision_min_pixels,
                    vision_max_n_token,
                    vision_max_wh_ratio,
                },
            }),
            video: None,
            audio: None,
        }
    }

    /// The input kinds the built-in worker serves.
    #[getter]
    fn modalities(&self) -> Vec<&'static str> {
        if self.audio.is_some() {
            return vec!["audio"];
        }
        let mut kinds = vec!["image"];
        if self.video.is_some() {
            kinds.push("video");
        }
        let pipeline = sglang_processor::MmProcessor::from_spec(self.pipeline.clone(), None);
        if pipeline.is_ok_and(|pipeline| pipeline.takes_audio()) {
            kinds.push("audio");
        }
        kinds
    }
}

/// Vision families accepted by the geometry-based constructor.
/// Python maps `RustMmFamily.name` to this enum at handoff.
#[pyo3::pyclass(
    eq,
    frozen,
    from_py_object,
    module = "sglang.srt.rust_extensions._server"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmFamily {
    QwenVl,
}

/// The HF image processor the Rust resize must reproduce bit-exactly (see
/// `dynamo-multimodal`'s `qwen_vl::Resampler`). Exposed to Python as an enum
/// (`MmResample.AtenU8` / `.Pil`); `RustMmFamily.image_processors` maps each
/// processor class onto it.
#[pyo3::pyclass(
    eq,
    frozen,
    from_py_object,
    module = "sglang.srt.rust_extensions._server"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmResample {
    /// `Qwen2VLImageProcessor` / `…Fast` — torchvision on a uint8 tensor.
    AtenU8,
    /// `Qwen2VLImageProcessorPil`, behind `--image-processor-backend pil`.
    Pil,
}

impl From<MmResample> for sglang_processor::dynamo_multimodal::models::qwen_vl::Resampler {
    fn from(r: MmResample) -> Self {
        match r {
            MmResample::AtenU8 => Self::AtenU8,
            MmResample::Pil => Self::Pil,
        }
    }
}

fn join_host_port(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}") // bare IPv6 (`::`) needs brackets to bind
    } else {
        format!("{host}:{port}")
    }
}

impl ServerArgs {
    /// Fail fast at startup on values the types cannot express.
    pub fn validate(&self) -> Result<(), String> {
        if self.served_model_name.is_empty() {
            return Err("empty 'served_model_name' in server_args".into());
        }
        for (name, value) in &self.health_generate_headers {
            if http::HeaderName::from_bytes(name.as_bytes()).is_err()
                || http::HeaderValue::from_str(value).is_err()
            {
                return Err(format!(
                    "invalid 'health_generate_headers' entry {name:?}: {value:?}"
                ));
            }
        }
        if let Some(grpc_port) = self.grpc_port {
            if grpc_port == 0 {
                return Err("'grpc_port' must be between 1 and 65535".into());
            }
            if grpc_port == self.port {
                return Err(format!(
                    "'grpc_port' ({grpc_port}) must differ from 'port' ({})",
                    self.port
                ));
            }
        }
        if let Some(tls) = &self.tls {
            if tls.port == 0 || tls.port == self.port {
                return Err(format!(
                    "'ssl_port' ({}) must be between 1 and 65535 and differ from 'port' ({})",
                    tls.port, self.port
                ));
            }
            if let Some(auth) = &tls.client_auth {
                if auth.ca_certs.is_empty() {
                    return Err("'ssl_client_auth' required needs 'ssl_ca_certs'".into());
                }
                let identities = &auth.allowed_client_identities;
                if identities.is_empty() {
                    return Err(
                        "'ssl_client_auth' required needs 'ssl_allowed_client_identities'".into(),
                    );
                }
                if identities.len() > 1
                    && identities
                        .iter()
                        .any(|identity| identity == ANY_CLIENT_IDENTITY)
                {
                    return Err(format!(
                        "'ssl_allowed_client_identities' {ANY_CLIENT_IDENTITY:?} (any client \
                         certificate that chains to 'ssl_ca_certs') must be its only entry"
                    ));
                }
            }
        }
        if self.plaintext_listener_routes == PlaintextListenerRoutes::Probe {
            // Probe mode sends every other route to the TLS listener, so that
            // listener must authenticate its clients.
            if self
                .tls
                .as_ref()
                .is_none_or(|tls| tls.client_auth.is_none())
            {
                return Err(
                    "'plaintext_listener_routes' probe requires 'ssl_port' with \
                     'ssl_client_auth' required"
                        .into(),
                );
            }
            if self.grpc_port.is_some() {
                return Err(
                    "'plaintext_listener_routes' probe refuses 'grpc_port': the gRPC \
                     listener serves every request without a client certificate"
                        .into(),
                );
            }
        }
        if let Some(preferred) = &self.preferred_sampling_params {
            // The wire schema is the contract: a preferred value the decoder
            // rejects would 400 every request, so reject it at boot instead.
            serde_json::from_value::<sglang_api_types::api::v1::SamplingParams>(
                preferred.0.clone(),
            )
            .map_err(|e| format!("invalid preferred_sampling_params: {e}"))?;
        }
        // A malformed media byte budget stops startup, not the first media request.
        sglang_mm::driver::max_request_bytes()?;
        // The only checks of these two: past here they are trusted.
        let high_water = self.mm_family_admission_high_water;
        if high_water != 0.0 && !(high_water > 0.0 && high_water < 1.0) {
            return Err(format!(
                "'mm_family_admission_high_water' (SGLANG_MM_FAMILY_ADMISSION_HIGH_WATER) \
                 must be 0 (off) or in (0, 1), got {high_water}"
            ));
        }
        if self.mm_queue_capacity < 0 {
            return Err(format!(
                "'mm_queue_capacity' (SGLANG_MM_QUEUE_CAPACITY) must not be negative, got {}",
                self.mm_queue_capacity
            ));
        }
        Ok(())
    }

    /// The MM pool's queue capacity: `mm_queue_capacity`, or
    /// `stage_channel_cap` (every other stage queue's) when that is 0.
    pub fn mm_queue_capacity_or(&self, stage_channel_cap: usize) -> usize {
        match usize::try_from(self.mm_queue_capacity)
            .expect("mm_queue_capacity is validated by ServerArgs::validate")
        {
            0 => stage_channel_cap,
            capacity => capacity,
        }
    }

    /// The most a request's `return_hidden_states` may ask for
    /// (Python `get_server_return_hidden_states_mode`).
    pub fn hidden_states_mode(&self) -> HiddenStatesMode {
        match self.return_hidden_states_mode.as_deref() {
            Some("last") => HiddenStatesMode::Last,
            Some("full") => HiddenStatesMode::Full,
            _ if self.enable_return_hidden_states => HiddenStatesMode::Full,
            _ => HiddenStatesMode::Null,
        }
    }

    /// True on a prefill or decode node — requests need bootstrap routing.
    pub fn is_disaggregation(&self) -> bool {
        self.disaggregation_mode != DisaggregationMode::Null
    }

    /// Serve the PD KV bootstrap registry on the api listener: every prefill
    /// rust server hosts it, unconditionally — no extra topology gating. KV
    /// managers and decode nodes reach the registry at the resolved
    /// `disaggregation_bootstrap_port`, which rust-server mode aliases to the
    /// api port, so whichever prefill server that port names is the one that
    /// receives the registrations.
    pub fn enable_pd_bootstrap(&self) -> bool {
        self.disaggregation_mode == DisaggregationMode::Prefill
    }

    /// Whether the served model is multimodal, from the scheduler's config. See
    /// [`ModelConfig::is_multimodal`].
    pub fn model_is_multimodal(&self) -> bool {
        self.model_config.is_multimodal
    }

    /// Bind address `host:port`. `host` is expected to be an IP — the result is
    /// parsed as a `SocketAddr`, so a bare IPv6 host gets bracketed.
    pub fn bind(&self) -> String {
        join_host_port(&self.host, self.port)
    }

    /// Whether the HTTP access log is emitted, mirroring the Python server:
    /// uvicorn runs at `log_level_http or log_level` and prints access lines
    /// only at info/debug. `--log-level-http warning` turns them off.
    pub fn http_access_log_enabled(&self) -> bool {
        let level = self
            .log_level_http
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.log_level);
        matches!(
            level.to_ascii_lowercase().as_str(),
            "trace" | "debug" | "info"
        )
    }

    /// Pinned API threads for the embedded HTTP api-server. Python `server_args`
    /// has no such field — this is derived: enough to cover the widest pool.
    pub fn http_api_worker_num(&self) -> usize {
        4.max(self.tokenizer_worker_num)
            .max(self.detokenizer_worker_num)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_brackets_bare_ipv6() {
        let sa = ServerArgs {
            host: "::".into(),
            port: 30001,
            ..Default::default()
        };
        assert_eq!(sa.bind(), "[::]:30001");
        assert_eq!(ServerArgs::default().bind(), "127.0.0.1:30000");
    }

    /// Python serves a declared modality the spec lacks on its own path, so the spec
    /// reports every modality its family takes: Muse Spark Omni's audio among them.
    #[test]
    fn mm_spec_reports_each_modality_its_family_takes() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../sglang-processor/tests/fixtures/mm_parity/muse-spark-open-816b-a42b-quark-mxfp4"
        );
        let (pipeline, video) = sglang_processor::spec_from_model_dir(
            sglang_processor::MmDirFamily::MuseSpark,
            std::path::Path::new(dir),
            MmResample::Pil.into(),
        )
        .unwrap();
        let muse = MmSpec {
            feature_shm: false,
            pipeline,
            video,
            audio: None,
        };
        assert_eq!(muse.modalities(), ["image", "video", "audio"]);
        let deepseek = MmSpec::deepseek_v41(false, 129264, 14, 3, 295936, 1024, None);
        assert_eq!(deepseek.modalities(), ["image"]);
    }

    #[test]
    fn disaggregation_mode_wire_values_match_python() {
        let json = |m| serde_json::to_string(&m).unwrap();
        assert_eq!(json(DisaggregationMode::Null), "\"null\"");
        assert_eq!(json(DisaggregationMode::Prefill), "\"prefill\"");
        assert_eq!(json(DisaggregationMode::Decode), "\"decode\"");
    }

    #[test]
    fn pd_role_derivations() {
        let prefill = ServerArgs {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..Default::default()
        };
        assert!(prefill.is_disaggregation());
        assert!(prefill.enable_pd_bootstrap());
        let decode = ServerArgs {
            disaggregation_mode: DisaggregationMode::Decode,
            ..Default::default()
        };
        assert!(decode.is_disaggregation());
        assert!(!decode.enable_pd_bootstrap());
        assert!(!ServerArgs::default().is_disaggregation());
    }

    #[test]
    fn validate_requires_served_model_name_and_valid_health_headers() {
        assert!(ServerArgs::default().validate().is_err());
        let sa = ServerArgs {
            served_model_name: "m".into(),
            ..Default::default()
        };
        assert!(sa.validate().is_ok());
        let bad = ServerArgs {
            health_generate_headers: [("bad header".into(), "v".into())].into(),
            ..sa
        };
        assert!(
            bad.validate()
                .unwrap_err()
                .contains("health_generate_headers")
        );
    }

    /// The MM queue's settings fail startup rather than turning family
    /// admission off or sizing the queue some other way unnoticed.
    #[test]
    fn validate_checks_mm_queue_settings() {
        let base = ServerArgs {
            served_model_name: "m".into(),
            ..Default::default()
        };
        let with = |high_water, capacity| ServerArgs {
            mm_family_admission_high_water: high_water,
            mm_queue_capacity: capacity,
            ..base.clone()
        };
        for high_water in [0.0, 0.5, 0.85, 0.999] {
            assert!(with(high_water, 0).validate().is_ok(), "{high_water}");
        }
        assert!(with(0.85, 512).validate().is_ok());
        for high_water in [-0.1, 1.0, 1.5, f64::NAN, f64::INFINITY] {
            let err = with(high_water, 0).validate().unwrap_err();
            assert!(
                err.contains("mm_family_admission_high_water"),
                "{high_water}: {err}"
            );
        }
        let err = with(0.0, -1).validate().unwrap_err();
        assert!(err.contains("mm_queue_capacity"), "{err}");
    }

    /// A TLS listener needs its own port; with client auth required, a CA and
    /// an identity allowlist (`*` only alone). The probe-only plaintext
    /// listener needs a TLS listener that requires client certificates, to
    /// send the other routes to, and no plaintext gRPC listener beside it.
    #[test]
    fn validate_checks_tls_settings() {
        let base = ServerArgs {
            served_model_name: "m".into(),
            port: 30000,
            ..Default::default()
        };
        let auth = |ca: &str, allowed: &[&str]| TlsClientAuth {
            ca_certs: ca.into(),
            allowed_client_identities: allowed.iter().map(|id| id.to_string()).collect(),
        };
        let tls = |port, client_auth| TlsConfig {
            port,
            certfile: "server.pem".into(),
            keyfile: "server.pem".into(),
            client_auth,
            refresh: false,
        };
        let required = |allowed: &[&str]| Some(tls(31000, Some(auth("ca.pem", allowed))));
        let with = |tls, routes| ServerArgs {
            tls,
            plaintext_listener_routes: routes,
            ..base.clone()
        };
        use PlaintextListenerRoutes::{All, Probe};
        assert!(with(required(&["id"]), Probe).validate().is_ok());
        assert!(with(required(&["*"]), Probe).validate().is_ok());
        // `--ssl-client-auth none`: plain HTTPS, but never behind probe mode.
        assert!(with(Some(tls(31000, None)), All).validate().is_ok());
        let err = with(Some(tls(31000, None)), Probe).validate().unwrap_err();
        assert!(err.contains("'ssl_client_auth' required"), "{err}");
        let err = with(None, Probe).validate().unwrap_err();
        assert!(err.contains("requires 'ssl_port'"), "{err}");
        for (client_auth, error) in [
            (auth("ca.pem", &[]), "ssl_allowed_client_identities"),
            (auth("", &["id"]), "ssl_ca_certs"),
            (auth("ca.pem", &["*", "id"]), "must be its only entry"),
        ] {
            let err = with(Some(tls(31000, Some(client_auth))), All)
                .validate()
                .unwrap_err();
            assert!(err.contains(error), "{err}");
        }
        let err = with(Some(tls(30000, None)), All).validate().unwrap_err();
        assert!(err.contains("differ from 'port'"), "{err}");
        let grpc = |routes| ServerArgs {
            grpc_port: Some(50051),
            ..with(required(&["id"]), routes)
        };
        assert!(grpc(All).validate().is_ok());
        let err = grpc(Probe).validate().unwrap_err();
        assert!(err.contains("refuses 'grpc_port'"), "{err}");
    }

    /// The MM queue has its own capacity when one is set, else every stage
    /// queue's.
    #[test]
    fn mm_queue_capacity_defaults_to_the_stage_queues() {
        let args = ServerArgs::default();
        assert_eq!(args.mm_queue_capacity_or(8192), 8192);
        let args = ServerArgs {
            mm_queue_capacity: 512,
            ..args
        };
        assert_eq!(args.mm_queue_capacity_or(8192), 512);
    }

    #[test]
    fn grpc_is_disabled_by_default_and_rejects_invalid_ports() {
        assert!(ServerArgs::default().grpc_port.is_none());
        assert!(RustServerServerArgs::default().grpc_addr.is_none());

        let base = ServerArgs {
            served_model_name: "m".into(),
            ..Default::default()
        };
        assert!(base.validate().is_ok());
        assert!(
            ServerArgs {
                grpc_port: Some(0),
                ..base.clone()
            }
            .validate()
            .unwrap_err()
            .contains("between 1 and 65535")
        );
        assert!(
            ServerArgs {
                grpc_port: Some(base.port),
                ..base
            }
            .validate()
            .unwrap_err()
            .contains("must differ")
        );
    }

    /// `--log-level-http` overrides `--log-level` for the access log; unset or
    /// empty falls through.
    #[test]
    fn access_log_follows_http_level_then_global() {
        let mut sa = ServerArgs::default();
        assert!(sa.http_access_log_enabled());
        sa.log_level_http = Some("warning".into());
        assert!(!sa.http_access_log_enabled());
        sa.log_level_http = Some(String::new());
        sa.log_level = "error".into();
        assert!(!sa.http_access_log_enabled());
    }
}
