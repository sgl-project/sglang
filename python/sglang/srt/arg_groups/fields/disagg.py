"""Config fields of the ``disagg`` namespace."""

from __future__ import annotations

from typing import (
    List,
    Literal,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
    json_list_type,
)
from sglang.srt.arg_groups.choices import DISAGG_TRANSFER_BACKEND_CHOICES

DEFERRED_DECODE_ALLOCATION_POLICIES: tuple[str, ...] = (
    "prefill_complete",
    "prefill_start",
    "just_in_time",
)


class Disagg(msgspec.Struct):
    """Namespace ``disagg``."""

    _NS_PATH = "disagg"

    # Decoupled speculative decoding: draft and verify run as
    # separate engines, currently connected by a ZMQ IPC mesh.
    decoupled_spec_bind_endpoint: A[
        Optional[str],
        "ZMQ endpoint this engine binds for its inbound channel in decoupled "
        "speculative decoding (verifier: result PULL; drafter: control PULL).",
    ] = None
    decoupled_spec_connect_endpoints: A[
        Optional[List[str]],
        Arg(
            help="Peer inbound (bind) endpoints to connect to, ordered by peer "
            "rank, for decoupled speculative decoding.",
            type_parser=json_list_type,
        ),
    ] = None
    decoupled_spec_rank: A[
        Optional[int],
        "This engine's rank within its own role space (verifier-rank or "
        "drafter-rank) for decoupled speculative decoding.",
    ] = None
    decoupled_spec_role: A[
        Literal["null", "verifier", "drafter"],
        "Role in decoupled speculative decoding: 'null' disables it, 'verifier' "
        "runs the target/verify half, 'drafter' runs the draft half.",
    ] = "null"

    # -------------------------------------------------------------------------
    # PD disaggregation
    # -------------------------------------------------------------------------
    disaggregation_mode: A[
        Literal["null", "prefill", "decode"],
        'Only used for PD disaggregation. "prefill" for prefill-only server, and "decode" for decode-only server. If not specified, it is not PD disaggregated',
    ] = "null"
    disaggregation_decode_allocation_policy: A[
        Literal["early", "prefill_complete", "prefill_start", "just_in_time"],
        "When to reserve per-request decode KV in disaggregated serving. "
        "prefill_complete retains KV on prefill until prefill finishes, then "
        "admits it on decode. prefill_start withholds decode KV while a "
        "request waits in the prefill queue and signals decode readiness when "
        "prefill first schedules it, overlapping handshake and transfer with "
        "prefill compute. just_in_time signals readiness during prefill, timed "
        "so decode's reservation handshake completes as prefill finishes. Set "
        "the same policy on both roles. Default: early.",
    ] = "early"
    disaggregation_decode_first_token_stream: A[
        Optional[str],
        Arg(
            help=(
                "When a PD decode server streams a request's first output token, "
                "which prefill sampled: 'admission' sends it as soon as decode "
                "admits the request; 'first_decode' holds it to go out with the "
                "request's first decode output. No token arrives earlier in either "
                "mode. The choice only moves when the first token is sent, so TTFT "
                "trades against TPOT measured as (e2e latency - TTFT) / (output "
                "tokens - 1): 'admission' has the lower TTFT, by about one decode "
                "step; 'first_decode' counts the wait for the second token in TTFT "
                "instead of that TPOT. A request that finishes at admission is "
                "sent at once either way. Default: first_decode."
            ),
            choices=["admission", "first_decode"],
        ),
    ] = None
    disaggregation_transfer_backend: A[
        str,
        Arg(
            help="The backend for disaggregation transfer. Default is mooncake.",
            choices=DISAGG_TRANSFER_BACKEND_CHOICES,
        ),
    ] = "mooncake"
    disaggregation_enable_kv_checksum: A[
        bool,
        "Compute an Adler-32 checksum over each request's KV pages on prefill "
        "and verify it on decode. Enable on both prefill and decode engines. "
        "A mismatch aborts the request, or raises in CI. With a decode-side "
        "radix cache the digest covers only the pages prefill sends. A prefill "
        "whose KV layout differs (TP width, PP stage, page size, dtype) is "
        "admitted unverified with one warning. Disabled by default.",
    ] = False
    disaggregation_bootstrap_port: A[
        int, "Bootstrap server port on the prefill server. Default is 8998."
    ] = 8998
    disaggregation_ib_device: A[
        Optional[str],
        'The InfiniBand devices for disaggregation transfer. Supports a single device (e.g., --disaggregation-ib-device mlx5_0), a shared comma-separated list (e.g., --disaggregation-ib-device mlx5_0,mlx5_1), a per-GPU JSON mapping (e.g., --disaggregation-ib-device \'{"0": "mlx5_0,mlx5_1", "1": "mlx5_2"}\'), or a path to a JSON file containing that mapping. Supported by Mooncake and NIXL UCX. Mapping keys are process-visible GPU IDs (after CUDA_VISIBLE_DEVICES); use HCA names without port suffixes for NIXL UCX. For NIXL UCX, a non-empty UCX_NET_DEVICES takes precedence over this option, including per-GPU mappings. Default is None, which preserves backend device selection.',
    ] = None
    disaggregation_max_top_logprobs_num: A[
        int,
        "Largest top_logprobs_num a PD request can use: the width of the metadata "
        "buffer that carries the first output token's top logprobs from prefill to "
        "decode. Set the same value on both roles. Default is 128.",
    ] = 128
    disaggregation_decode_enable_radix_cache: A[
        bool,
        "Enable radix cache on decode server (PD mode). Caches KV prefixes to avoid redundant transfers. Incompatible with --enable-hisparse, --disaggregation-transfer-backend fake, and speculative algorithms other than EAGLE, EAGLE3, DSPARK, DFLASH, and registered algorithms that declare decode radix cache support.",
    ] = False
    disaggregation_decode_radix_cache_prompt_only: A[
        bool,
        "With --disaggregation-decode-enable-radix-cache, cache only the prompt KV that prefill sent. The KV decode computes for output tokens is freed when the request finishes, so a later turn receives those tokens' KV from prefill and its outputs match a decode without the radix cache.",
    ] = False
    disaggregation_decode_enable_offload_kvcache: A[
        bool, "Enable async KV cache offloading on decode server (PD mode)."
    ] = False
    disaggregation_decode_retraction_backup: A[
        Optional[str],
        Arg(
            help=(
                "Storage backend for KV preserved across PD decode retraction. "
                "'cpu_tensor' uses per-request CPU tensors. 'host_pool' uses "
                "a reserved HiCache pool and does not fall back on exhaustion. "
                "'none' keeps no backup: a retracted request is aborted with "
                "503 for the client to retry. "
                "If omitted, the backend is inferred from the decode KV pool."
            ),
            choices=["cpu_tensor", "host_pool", "none"],
        ),
    ] = None
    num_reserved_decode_tokens: A[
        int,
        "Number of decode tokens that will have memory reserved when adding new request to the running batch.",
    ] = 512
    disaggregation_decode_extra_slots: A[
        Optional[int],
        "Number of extra decode req_to_token slots pre-allocated for in-transfer requests (PD mode). If unset, defaults to 0 (or 2x the per-worker running batch for small batches).",
    ] = None
    disaggregation_decode_polling_interval: A[
        int,
        "The interval to poll requests in decode server. Can be set to >1 to reduce the overhead of this.",
    ] = 1
    disaggregation_decode_admission_cap: A[
        int,
        "On a PD decode server, keep transferred requests in the waiting queue "
        "while this many unfinished requests run; never admits past "
        "--max-running-requests. A smaller decode batch speeds up each decode "
        "step, at the cost of a longer TTFT for the held requests. Health checks "
        "at the head of the queue and requests resumed after a retraction are "
        "never held. 0 (default) admits as usual. Not supported with pipeline "
        "parallelism or with --disaggregation-decode-host-receive-threshold "
        "below 1.",
    ] = 0
    disaggregation_decode_admission_max_wait_ms: A[
        Optional[float],
        "With --disaggregation-decode-admission-cap, admit the head of the "
        "waiting queue anyway once it has waited this many milliseconds. "
        "Default: None, a held request waits until the running batch is below "
        "the cap.",
    ] = None
    enable_pd_role_switch: A[
        bool,
        "Allow runtime prefill<->decode role switch via /pd_role_switch (PD mode).",
    ] = False
    pd_role_switch_local: A[
        bool,
        "Keep prefilled KV in this instance and switch locally to decode. Requires --enable-pd-role-switch and --tokenizer-worker-num 1; currently supports single-node DeepSeek-V4 PCP4/DP4 only.",
    ] = False
    pd_role_switch_controller_config: A[
        Optional[str],
        Arg(
            help="Configure local P/D control with typed JSON settings: policy=prefill_first (default) or manual, carry batch/token/age thresholds, pending-first return to P, bounded pending queues/deadlines, cached all-rank snapshots, expiring leases and retry cooldown. Requires --pd-role-switch-local and an explicit measured decode_cuda_graph_memory_gb. Default: automatic control disabled.",
        ),
    ] = None
    pd_role_switch_config: A[
        Optional[str],
        Arg(
            help='Per-role startup settings as JSON, e.g. \'{"prefill":{"attn_cp_size":4,"attn_dp_size":1},"decode":{"attn_cp_size":1,"attn_dp_size":4}}\'. Uses supported ServerArgs names and requires the opt-in DSV4 PCP4/DP4 adapter. Unspecified tuning inherits public flags; model, TP/EP and KV pools remain shared.',
        ),
    ] = None
    optimistic_prefill_attempts: A[
        int, "Number of optimistic prefill forward passes that skip the bootstrap wait."
    ] = 0

    # -------------------------------------------------------------------------
    # Encode prefill disaggregation
    # -------------------------------------------------------------------------
    encoder_only: A[
        bool,
        "For MLLM with an encoder, launch an encoder-only server",
    ] = False
    language_only: A[
        bool,
        "For VLM, load weights for the language model only.",
    ] = False
    language_model_only: A[
        bool,
        "Skip the multimodal encoder entirely: its weights are never loaded and the "
        "tower is never built, freeing that GPU memory for KV cache. Multimodal "
        "requests are rejected. Unlike --language-only this is a standalone mode, "
        "not part of encoder/decoder disaggregation.",
    ] = False
    encoder_transfer_backend: A[
        str,
        Arg(
            help="The backend for encoder disaggregation transfer. Auto selects a model- and TP-aware backend.",
            choices=["auto", "zmq_to_scheduler", "zmq_to_tokenizer", "mooncake"],
        ),
    ] = "auto"
    encoder_urls: A[List[str], "List of encoder server urls."] = msgspec.field(
        default_factory=list
    )
    encoder_bootstrap_port: A[
        int,
        "Port for the EncoderBootstrapServer that runs in the language-only tokenizer manager process. Encoders register here, and language-only receivers fetch the current URL list from here.",
    ] = 8997
    encoder_register_urls: A[
        List[str],
        "One or more EncoderBootstrapServer URLs to register this encoder with on startup, for dynamic encoder discovery. Example: --encoder-register-urls http://prefill0:8997 http://prefill1:8997. Used with --encoder-only servers.",
    ] = msgspec.field(default_factory=list)
    enable_adaptive_dispatch_to_encoder: A[
        bool,
        "When enabled, adaptively dispatch: multi-image requests go to encoder in language_only epd mode, single-image requests are processed locally.",
    ] = False

    disaggregation_decode_host_receive_threshold: A[
        float,
        "Device token usage fraction at which incoming KV is received in the decode retraction host pool, excluding evictable cache pages. Range [0, 1]; 1 disables host receive (default), 0 always uses host receive. Size with --hicache-size or --hicache-ratio; requires dense NHD MHA buffers (including separate paged SWA pools) and a transfer backend that supports host destinations. No built-in backend currently supports this.",
    ] = 1.0
