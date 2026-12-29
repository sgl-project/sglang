"""Config fields of the ``mm`` namespace."""

from __future__ import annotations

import argparse
import json
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Union,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
)


class Mm(msgspec.Struct):
    """Namespace ``mm``."""

    _NS_PATH = "mm"
    enable_multimodal: A[
        Optional[bool],
        "Enable the multimodal functionality for the served model. If the model being served is not multimodal, nothing will happen",
    ] = None
    disable_multimodal: A[
        bool,
        "Disable the multimodal functionality to serve a multimodal model as text-only. "
        "Cannot be combined with --enable-multimodal.",
    ] = False
    mm_attention_backend: A[
        Optional[str],
        Arg(
            help="Set multimodal attention backend. `auto` (CUDA) times the platform "
            "default against the other kernels this GPU runs in a vision model's "
            "first forward, normally the startup warmup, on representative image, "
            "video and window layouts, and per shape bucket switches only to a kernel "
            "at least 5 percent faster back to back and no slower on the GPU, also at the "
            "bucket's extremes. A bucket first met later runs the default until the "
            "next start; decisions are kept in SGLANG_VISION_ATTENTION_AUTO_CACHE_DIR. "
            "Multi-rank DP encoders keep the platform default. "
            "`fa2` is PyTorch's bundled FlashAttention-2.",
            choices=[
                "auto",
                "sdpa",
                "fa2",
                "fa3",
                "fa4",
                "triton_attn",
                "ascend_attn",
                "aiter_attn",
                "flashinfer_cudnn",
                "amx_attn",
                "xpu_attn",
            ],
        ),
    ] = None

    # -------------------------------------------------------------------------
    # Multi-modal optimization configs
    # -------------------------------------------------------------------------
    enable_broadcast_mm_inputs_process: A[
        bool,
        "Enable broadcast mm-inputs process in scheduler.",
    ] = False
    enable_prefix_mm_cache: A[
        bool, "Enable prefix multimodal cache. Currently only supports mm-only."
    ] = False
    mm_enable_dp_encoder: A[
        Optional[bool],
        Arg(
            help="Enabling data parallelism for mm encoder. The dp size will be set to the tp size automatically.",
            action=argparse.BooleanOptionalAction,
            resolvable=True,
            fallback=False,
        ),
    ] = None
    mm_process_config: A[
        Optional[Dict[str, Any]],
        Arg(
            help="Multimodal preprocessing config, a json config contains keys: `image`, `video`, `audio`, "
            "and `video_preprocessing_device`, the device the token-space processor decodes and preprocesses "
            'a video request on (e.g. `{"video_preprocessing_device": "cpu"}`)',
            type_parser=json.loads,
        ),
    ] = None
    enable_token_space_processor: A[
        bool,
        "Enable token-space multimodal preprocessing for supported models. "
        "Unsupported models keep their existing processor. Not supported with "
        "--encoder-only or --language-only.",
    ] = False
    mm_processor_worker_num: A[
        int,
        "Number of threads for multimodal processor calls. 0 selects the "
        "model-specific default. Only processors with isolated-worker support "
        "can use more than one thread.",
    ] = 0
    mm_io_worker_num: A[
        int,
        "Number of threads for multimodal data loading and decoding. 0 selects "
        "the model-specific default. SGLANG_IO_WORKERS remains supported as an "
        "environment override when this argument is 0.",
    ] = 0
    mm_decode_slots: A[
        int,
        "Maximum number of requests whose decoded media may be held at once, "
        "whether decoding or waiting for the multimodal processor. A higher "
        "value overlaps decoding with processing at the cost of up to one more "
        "decoded set in memory per slot. 0 selects the default: the processor "
        "worker count, plus one when the processor's GPU temporaries are freed "
        "between calls. Applies to video requests of the Qwen-VL processors, "
        "Intern-S1-Pro included (2 with the CPU feature transport, 1 with CUDA "
        "IPC; not used with --enable-token-space-processor), and of the "
        "MiniMax-M3 processor (which preprocesses video on the CPU and so "
        "defaults to one slot per processor worker).",
    ] = 0
    allowed_media_domains: A[
        List[str],
        "Restrict client-supplied HTTP(S) image, video, and audio URLs to these "
        "exact hostnames. Redirect destinations are checked against the same "
        "allowlist, and an allowlisted host may resolve to a private address. "
        "When unset, any host that resolves only to public addresses is allowed "
        "(see --allow-private-media-hosts).",
    ] = msgspec.field(default_factory=list)
    allow_private_media_hosts: A[
        bool,
        Arg(
            help=(
                "Allow client-supplied HTTP(S) media URLs to resolve to private, "
                "loopback, or link-local IP addresses (including cloud metadata "
                "endpoints such as 169.254.169.254). Disabled by default; enable "
                "only when the server intentionally fetches media from a private "
                "network. An explicitly allowlisted domain is exempt regardless."
            ),
            action=argparse.BooleanOptionalAction,
        ),
    ] = False
    allowed_local_media_paths: A[
        Optional[List[str]],
        Arg(
            help=(
                "Python frontend only. Restrict client-supplied local media files and file:// URIs to these "
                "allowed directories or files. When unset and allowed_media_domains is set, "
                "local media access is disabled. Paths are resolved to their canonical real paths."
            ),
            nargs="*",
        ),
    ] = None
    media_url_max_file_size_mb: A[
        int,
        "Maximum size in MiB for one client-supplied remote media download. "
        "The limit is enforced while streaming; set to 0 to disable it.",
    ] = 64
    media_url_timeout: A[
        Optional[float],
        "Seconds to download one client-supplied media URL, redirects and body "
        "included, for every media type; a server that sends the body slowly "
        "is cut off when the budget runs out. When unset, REQUEST_TIMEOUT "
        "applies, else each loader's default.",
    ] = None
    allow_local_media_files: A[
        bool,
        Arg(
            help="Allow client media to name local files (paths or file:// URLs). "
            "Enabled by default; use --no-allow-local-media-files to reject them.",
            action=argparse.BooleanOptionalAction,
        ),
    ] = True
    mm_preprocess_cache_size_mb: A[
        Optional[int],
        Arg(
            help=(
                "CPU memory budget for content-addressed multimodal preprocessing "
                "artifacts. Unset selects a model-specific default (256 MiB for "
                "Kimi-K3 and Muse Spark; off for others); 0 disables the cache. The "
                "budget is divided across tokenizer workers, counts the bytes of "
                "the stored tensors, and does not reserve GPU memory. Single-frame "
                "Qwen-VL images (4x smaller than BF16, 8x smaller than FP32) and "
                "DeepSeek-V4.1 images (2x smaller than BF16) are stored as lossless "
                "packed uint8 patches and unpacked on the encoder device. On "
                "single-node single-tokenizer-worker colocated Linux deployments "
                "using CPU shared-memory transport, admitted CPU features are also "
                "promoted once into read-only /dev/shm segments (capped at 25 percent of "
                "/dev/shm and shared 1x across all TP scheduler ranks) so subsequent "
                "hits transfer only a tiny key reference with zero per-request copy. "
                "Only processors that support "
                "the cache use it (Qwen-VL family, Kimi-K3, Muse Spark, "
                "DeepSeek-V4.1)."
            ),
            resolvable=True,
        ),
    ] = None
    mm_preprocess_cache_admission: A[
        Literal["reuse", "all"],
        "Which preprocessed media the cache keeps. 'reuse' keeps an input "
        "seen before, or one sent with an input the cache has seen (a "
        "conversation resending its history), so one-off media never displace "
        "reused media. 'all' keeps every input on first sight.",
    ] = "reuse"
    mm_feature_shm_budget_mb: A[
        int,
        "MiB that multimodal features sent through /dev/shm (CPU feature "
        "transport) may hold at once; a request's features count until it "
        "finishes. A request that does not fit waits, and one larger than the "
        "budget runs alone. Under a budget, large multi-segment writes move off "
        "the tokenizer's event loop; a single segment and small multi-segment "
        "writes still block it. 0 selects half of /dev/shm, or no budget when "
        "/dev/shm is under 1 GiB or missing; -1 turns the budget off. Divided "
        "across tokenizer workers. A waiting request also counts against "
        "--max-queued-requests per worker; that check only pre-screens, as the "
        "scheduler enforces the limit process-wide.",
    ] = 0
    trust_mm_content_hashes: A[
        bool,
        "Trust caller-provided multimodal SHA-256 content hashes. This can "
        "skip reading media on a hot metadata-cache hit; only enable it when "
        "the caller guarantees that hashes identify immutable media bytes.",
    ] = False
    limit_mm_data_per_request: A[
        Optional[Union[str, Dict[str, int]]],
        Arg(
            help='Limit the number of multimodal inputs per request. e.g. \'{"image": 1, "video": 1, "audio": 1}\'',
            type_parser=json.loads,
        ),
    ] = None
    enable_mm_global_cache: A[
        bool,
        "Enable global multimodal embedding cache to skip redundant ViT inference.",
    ] = False
    image_processor_backend: A[
        Literal["auto", "torchvision", "pil"],
        "Image processor backend. 'auto' lets Transformers select the best "
        "available backend.",
    ] = "auto"
    mm_preprocessing_device: A[
        Literal["auto", "cpu", "cuda"],
        "Device for fast visual (image and video) preprocessing, which runs in "
        "the tokenizer process. 'auto' preserves platform defaults. 'cpu' runs "
        "shared HF preprocessing and JPEG and video decode on CPU without "
        "changing the image processor backend. 'cuda' selects the serving GPU "
        "and cannot be combined with --rl-on-policy-target. Model-specific "
        "video placement still takes precedence. Custom processors and GPU "
        "feature transports may still use CUDA; this is not a VRAM limit.",
    ] = "auto"
    mm_global_cache_backend: A[
        str,
        Arg(
            help="Storage backend for the multimodal global embedding cache. "
            "Used when --enable-mm-global-cache is set.",
            choices=["mooncake"],
        ),
    ] = "mooncake"
    mm_global_cache_mooncake_master: A[
        Optional[str],
        "Mooncake master address (host:port) for the multimodal global embedding "
        "cache and node-level 0-GPU Host DRAM segment donor.",
    ] = None
    mm_global_cache_dram_size: A[
        Optional[str],
        "Host DRAM quota per local GPU contributed by this SGLang node process to "
        "the multimodal Mooncake global cache (explicit byte size, e.g. '25gb' on "
        "an 8-GPU node mounts 200 GiB total, or '192gb' on a 1-GPU --encoder-only "
        "node; '0' or unset disables; percentages are rejected).",
    ] = None
    mm_global_cache_backend_extra_config: A[
        Optional[str],
        "Extra backend config (inline JSON or @file) for the multimodal global "
        "embedding cache and DRAM donor. Allowed keys: protocol, metadata_server, "
        "ib_device (or device_name), tenant_id.",
    ] = None
    mm_feature_transport: A[
        Optional[Literal["cpu", "cuda_ipc", "cuda_vmm"]],
        Arg(
            help=(
                "Transport multimodal features through CPU memory, a bounded CUDA IPC "
                "pool, or a bounded CUDA VMM pool. "
                "Unset uses cpu except for validated multi-node GB200/GB300 MNNVL models, "
                "which use cuda_vmm when an IMEX channel is available. Select cuda_ipc "
                "explicitly for single-node GPU transport. GPU transports reserve "
                "SGLANG_MM_FEATURE_CACHE_MB (default 1024 MiB) on the base GPU and fall "
                "back to CPU transport when the pool is full."
            ),
            resolvable=True,
        ),
    ] = None
