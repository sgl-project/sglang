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
        Literal["early", "prefill_complete"],
        "When to reserve per-request decode KV in disaggregated serving. "
        "prefill_complete retains KV on prefill until prefill finishes, then "
        "admits it on decode. Set the same policy on both roles. Default: early.",
    ] = "early"
    disaggregation_decode_late_binding: A[
        bool,
        "Prototype. On a prefill_complete decode server with DP attention, decide "
        "the decode DP rank when prefill reports readiness instead of at arrival: "
        "a rank whose committed request count is >= the minimum plus "
        "--disaggregation-decode-late-binding-threshold hands the ready, "
        "unallocated request to a less committed rank, which re-binds the "
        "prefill room (REBIND). Off by default.",
    ] = False
    disaggregation_decode_late_binding_threshold: A[
        int,
        "Committed-count gap (this rank minus the least committed rank) at or "
        "above which --disaggregation-decode-late-binding hands a request off.",
    ] = 2
    disaggregation_decode_late_binding_ack_timeout: A[
        float,
        "Seconds the source DP rank waits for the target's ack of a late-binding "
        "handoff before it fails the request and releases prefill KV.",
    ] = 10.0
    disaggregation_decode_late_binding_room: A[
        bool,
        "Requires --disaggregation-decode-late-binding. Bind by room: each decode "
        "DP rank also gathers its admission room net of its ready queue, and a "
        "ready request whose KV does not fit goes to a rank where it fits now; "
        "a count-rule move needs room on its target. Off by default.",
    ] = False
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
    disaggregation_decode_enable_radix_cache: A[
        bool,
        "Enable radix cache on decode server (PD mode). Caches KV prefixes to avoid redundant transfers. Incompatible with --enable-hisparse, --disaggregation-transfer-backend fake, and speculative algorithms other than EAGLE, EAGLE3, and DSPARK.",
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
    enable_pd_role_switch: A[
        bool,
        "Allow runtime prefill<->decode role switch via /pd_role_switch (PD mode).",
    ] = False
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
