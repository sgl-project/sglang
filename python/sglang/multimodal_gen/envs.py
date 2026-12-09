# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/envs.py

import logging
import os
import warnings
from typing import TYPE_CHECKING, Any, Callable

from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var

logger = logging.getLogger(__name__)

if "SGLANG_DIFFUSION_TRACE_FUNCTION" in os.environ:
    warnings.warn(
        "SGLANG_DIFFUSION_TRACE_FUNCTION was unused and has been removed. "
        "Use Python profiling tools for function-level tracing.",
        FutureWarning,
        stacklevel=2,
    )

if TYPE_CHECKING:
    SGLANG_DIFFUSION_NCCL_SO_PATH: str | None = None
    LOCAL_RANK: int = 0
    SGLANG_DIFFUSION_ATTENTION_CONFIG: str | None = None
    SGLANG_DIFFUSION_COSMOS3_MULTIVIEW_ATTENTION_BACKEND: str | None = None
    SGLANG_DIFFUSION_DEBUG_COSMOS3_MULTIVIEW_SP_CHECK: bool = False
    SGLANG_DIFFUSION_COSMOS3_LIDAR_USE_NATTEN: bool = False
    SGLANG_DIFFUSION_WAN_ANIMATE_2_FP8_REFERENCE_KV: bool = False
    SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION: bool = False
    SGLANG_DIFFUSION_TORCH_PROFILER_DIR: str | None = None
    SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING: bool = False
    SGLANG_DIFFUSION_CACHE_ROOT: str = os.path.expanduser("~/.cache/sgl_diffusion")
    SGLANG_DIFFUSION_DISABLE_EARLY_VAE_DECODER_CAST: bool = False
    SGLANG_DIFFUSION_DISABLE_VAE_DECODER_STORE: bool = False
    SGLANG_DIFFUSION_DISABLE_MAPPED_WILLNEED: bool = False
    SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ: bool = False
    SGLANG_DIFFUSION_DEBUG_HOST_MEMORY: bool = False
    SGLANG_DIFFUSION_DEBUG_LAYERWISE_TIMING: bool = False
    SGLANG_DIFFUSION_DISABLE_LORA_MERGE_CACHE: bool = False
    SGLANG_DIFFUSION_PLATFORM_OVERRIDE: str = ""
    SGLANG_EXTERNAL_MODEL_PACKAGE: str = ""
    SGLANG_DIFFUSION_DISABLE_SP_PAD_MASK: bool = False
    SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK: bool = False
    SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG: bool = False
    SGLANG_DIFFUSION_DISABLE_MAPPED_COURIER: bool = False
    SGLANG_DIFFUSION_HOST_SPILL_DIR: str = os.path.expanduser(
        "~/.cache/sglang/diffusion/host_spill"
    )
    SGLANG_DIFFUSION_DISABLE_HOST_SPILL: bool = False
    SGLANG_DIFFUSION_TEST_FORCE_HOST_AVAILABLE_GIB: float | None = None
    SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB: float | None = None
    SGLANG_TEST_NUM_INFERENCE_STEPS: int | None = None
    SGLANG_DIFFUSION_CI_DIAGNOSTICS: bool = False
    SGLANG_DIFFUSION_STAGE_LOGGING: bool = False
    SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY: bool = False
    SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS: int = 64
    SGLANG_DIFFUSION_MINIMAX_H3_ADALN_FP32: bool = False
    SGLANG_DIFFUSION_ENABLE_MINIMAX_H3_ARCH35_TILELANG: bool = True
    SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_ADALN_CACHE: bool = True
    SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_DEFER_GATE: bool = True
    SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_VAE_TILE_BATCH: int = 7
    SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_GPU: bool = True
    SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_THREADS: int = 4
    SGLANG_DIFFUSION_CONVROT_INT8_BACKEND: str = "auto"
    SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS: str | None = None
    SGLANG_DIFFUSION_FLUX3_NATTEN_BACKEND: str | None = None
    SGLANG_DIFFUSION_CFG_GATE_STEP: float = 1.0
    SGLANG_DIFFUSION_WAN_TEXT_PADDING: str = "max"
    SGLANG_DIFFUSION_BCG_MAX_ENTRIES: int = 32
    SGLANG_DIFFUSION_BCG_MAX_SEGMENTS: int = 512
    # on by default; engages only on 2 ranks with peer-to-peer access and falls
    # back to NCCL when unavailable. Set 0 to force NCCL. Keep this in step with
    # the resolver below -- that is the value the runtime reads.
    SGLANG_DIFFUSION_IPC_A2A: bool = True
    # copy-engine transport for the plain Ulysses all-to-all on one host: unset
    # picks it where it measured faster than NCCL (see plain_exchange_ready),
    # 1 forces it for every exchange, 0 keeps NCCL
    SGLANG_DIFFUSION_IPC_A2A_MULTI: bool | None = None
    # Ulysses Q/K/V exchange in the attention backend's own operand format when
    # the backend offers one (UlyssesQKVFormat): the same output bytes, fewer
    # bytes on the wire. Set 0 to exchange BF16.
    SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT: bool = True
    # Ordinary unquantized FlashInfer Ulysses; overrides the IPC pipeline.
    # Set identically on every rank. Uneven sequence shards retain their transport.
    SGLANG_DIFFUSION_FLASHINFER_ULYSSES: bool = False
    SGLANG_DIFFUSION_FLASHINFER_ULYSSES_BACKEND: str = "auto"
    # head groups for pipelining the Ulysses exchange against dense attention
    # over the copy-engine transport (MiniMax-H3, and USPAttention's plain path),
    # or over the collective one for MiniMax-H3 on aiter, and for USPAttention's
    # dense path on ROCm, where only N >= 2 enables it (-1 keeps the sequential
    # exchange):
    # -1 picks the most groups that divide the heads per rank while each group's
    # call still fills the GPU (two on the collective path), and steps aside when
    # the buffers do not fit; 0 or 1 keeps the sequential exchange; N >= 2 forces
    # N groups
    SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS: int = -1
    # every in-kernel peer wait of the copy-engine transports: a deadlock
    # backstop, not a per-step budget, as a rank can legitimately stall for
    # seconds (layerwise offload, wan2.2 expert-tower swaps). Expiry retires the
    # transport on every rank; on the multi-rank transport it fails the request
    # after its denoising stage and marks the server unusable, on the two-rank
    # transport it fails the next request
    SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS: float = 10000.0
    # distinct (n_local, n_peer, dtype) staging pairs kept; each is two
    # slots and is never freed, so multi-resolution serving needs a cap
    SGLANG_DIFFUSION_IPC_A2A_MAX_BUFFERS: int = 16
    # device-IPC K/V gather for a 2-rank K/V-gather SP group; ROCm only and off
    # by default while it is validated. Falls back to NCCL when unavailable.
    SGLANG_DIFFUSION_IPC_KV_GATHER: bool = False
    # distinct (shape, dtype) staging pairs kept; each is two slots and is
    # never freed, so multi-resolution serving needs a cap
    SGLANG_DIFFUSION_IPC_KV_GATHER_MAX_BUFFERS: int = 8
    # debug: also gather over NCCL every call and count mismatches. Doubles the
    # exchange cost, so this is for validation runs only.
    SGLANG_DIFFUSION_IPC_KV_GATHER_CHECK: bool = False
    # two-rank TP on one host: a row-parallel layer's epilogue kernel reads both
    # ranks' partial sums instead of an all-reduced tensor. Set 0 to all-reduce.
    SGLANG_DIFFUSION_TP_PEER_PARTIALS: bool = True
    # cache-dit env vars (primary transformer)
    SGLANG_CACHE_DIT_ENABLED: bool = False
    SGLANG_CACHE_DIT_FN: int = 1
    SGLANG_CACHE_DIT_BN: int = 0
    SGLANG_CACHE_DIT_WARMUP: int = 4
    SGLANG_CACHE_DIT_RDT: float = 0.24
    SGLANG_CACHE_DIT_MC: int = 3
    SGLANG_CACHE_DIT_TAYLORSEER: bool = False
    SGLANG_CACHE_DIT_TS_ORDER: int = 1
    SGLANG_CACHE_DIT_DMD: bool = False
    SGLANG_CACHE_DIT_DMD_HISTORY: int = 6
    SGLANG_CACHE_DIT_DMD_RANK: int = 0
    SGLANG_CACHE_DIT_DMD_RIDGE: float = 1e-8
    SGLANG_CACHE_DIT_DMD_SVD_PRECISION: str = "medium"
    SGLANG_CACHE_DIT_SCM_PRESET: str = "none"
    SGLANG_CACHE_DIT_SCM_COMPUTE_BINS: str | None = None
    SGLANG_CACHE_DIT_SCM_CACHE_BINS: str | None = None
    SGLANG_CACHE_DIT_SCM_POLICY: str = "dynamic"
    # cache-dit env vars (secondary transformer, e.g., Wan2.2 low-noise expert)
    SGLANG_CACHE_DIT_SECONDARY_FN: int = 1
    SGLANG_CACHE_DIT_SECONDARY_BN: int = 0
    SGLANG_CACHE_DIT_SECONDARY_WARMUP: int = 4
    SGLANG_CACHE_DIT_SECONDARY_RDT: float = 0.24
    SGLANG_CACHE_DIT_SECONDARY_MC: int = 3
    SGLANG_CACHE_DIT_SECONDARY_TAYLORSEER: bool = False
    SGLANG_CACHE_DIT_SECONDARY_TS_ORDER: int = 1
    # HunyuanImage-3: batch all condition images of a request group into one
    # VAE/ViT encode call (halve-on-OOM backoff). Opt-in, off by default.
    SGLANG_HI3_COND_ENCODE_BATCHING: bool = False
    # HunyuanImage-3: apply the post-decode output geometry (native crop/pad
    # and exact-size resample) to hit the requested aspect ratio. On by
    # default; set 0 to skip the plan and return the full decoded native
    # bucket untouched.
    SGLANG_HI3_OUTPUT_CROP: bool = True
    SGLANG_CACHE_DIT_SECONDARY_DMD: bool = False
    SGLANG_CACHE_DIT_SECONDARY_DMD_HISTORY: int = 6
    SGLANG_CACHE_DIT_SECONDARY_DMD_RANK: int = 0
    SGLANG_CACHE_DIT_SECONDARY_DMD_RIDGE: float = 1e-8
    SGLANG_CACHE_DIT_SECONDARY_DMD_SVD_PRECISION: str = "medium"
    # model loading
    SGLANG_USE_RUNAI_MODEL_STREAMER: bool = True
    SGLANG_DIFFUSION_REPLICATED_WEIGHT_COPY: bool = True
    SGLANG_LINGBOT_ENABLE_INTERACTIVE_KV_WINDOW: bool = False
    SGLANG_LINGBOT_LAZY_VAE_ENCODE_BLACK_FRAMES: int | None = None
    SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND: str | None = None
    SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM: bool = False
    SGLANG_ENABLE_FUSED_QKNORM_ROPE: bool = True
    MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM: bool = True
    MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT: bool = True
    SGLANG_DIFFUSION_MXFP8_FA_HEAD_CHUNK_SIZE: int = 4
    SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE: bool = True
    SGLANG_DIFFUSION_ENABLE_COSMOS3_STEP_MIXED_PRECISION: bool = True
    SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_FIRST_STEPS: int = 3
    SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_LAST_STEPS: int = 3
    SGLANG_DIFFUSION_VAE_CHANNELS_LAST_3D: str = "auto"
    SGLANG_USE_ROCM_VAE: bool = False
    SGLANG_USE_ROCM_CUDNN_BENCHMARK: bool = False
    SGLANG_USE_ROCM_VAE_CONV2D: bool = False
    SGLANG_USE_ROCM_VAE_CONV2D_BF16: bool = False
    SGLANG_USE_ROCM_AITER_TGEMM: bool = False
    SGLANG_USE_NVENC: bool = False


def get_default_cache_root() -> str:
    return os.getenv(
        "XDG_CACHE_HOME",
        os.path.join(os.path.expanduser("~"), ".cache"),
    )


# helpers for environment variable definitions
def _lazy_str(key: str, default: str | None = None) -> Callable[[], str | None]:
    return lambda: os.getenv(key, default)


def _lazy_int(key: str, default: str | int | None = None) -> Callable[[], int | None]:
    def _getter():
        val = os.getenv(key)
        if val is None:
            return int(default) if default is not None else None
        return int(val)

    return _getter


def _lazy_float(key: str, default: str | float) -> Callable[[], float]:
    return lambda: float(os.getenv(key, str(default)))


def _lazy_optional_float(key: str) -> Callable[[], float | None]:
    def _getter():
        val = os.getenv(key)
        return float(val) if val is not None else None

    return _getter


def _lazy_bool(key: str, default: str = "false") -> Callable[[], bool]:
    return lambda: get_bool_env_var(key, default)


def _lazy_optional_bool(key: str) -> Callable[[], bool | None]:
    def _getter():
        if os.getenv(key) is None:
            return None
        return get_bool_env_var(key)

    return _getter


def _lazy_path(
    key: str, default_func: Callable[[], str] | None = None
) -> Callable[[], str | None]:
    def _getter():
        val = os.getenv(key)
        if val is None:
            if default_func is None:
                return None
            val = default_func()
        return os.path.expanduser(val)

    return _getter


# Diffusion env vars are declared in this dict and read lazily as attributes
# of this module (e.g. envs.SGLANG_DIFFUSION_IPC_A2A).

# begin-env-vars-definition

environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Runtime Env Vars ==================
    # Root directory for SGL-diffusion cache files
    # Defaults to `~/.cache/sgl_diffusion` unless `XDG_CACHE_HOME` is set
    "SGLANG_DIFFUSION_CACHE_ROOT": _lazy_path(
        "SGLANG_DIFFUSION_CACHE_ROOT",
        lambda: os.path.join(get_default_cache_root(), "sgl_diffusion"),
    ),
    # Path to the NCCL library file. It is needed because nccl>=2.19 brought
    # by PyTorch contains a bug: https://github.com/NVIDIA/nccl/issues/1234
    "SGLANG_DIFFUSION_NCCL_SO_PATH": _lazy_str("SGLANG_DIFFUSION_NCCL_SO_PATH"),
    # local rank of the process in the distributed setting, used to determine
    # the GPU device id
    "LOCAL_RANK": _lazy_int("LOCAL_RANK", 0),
    # Path to the attention configuration file. Only used for sliding tile
    # attention for now.
    "SGLANG_DIFFUSION_ATTENTION_CONFIG": _lazy_path(
        "SGLANG_DIFFUSION_ATTENTION_CONFIG"
    ),
    # Cosmos3 Multiview-AV attention backend for masked exports: "auto" (default;
    # FA4 block-sparse on Hopper and Blackwell, FlexAttention Triton elsewhere), "triton" or
    # "fa4". An explicit pipeline-config multiview_attention_backend wins over it.
    # Both kernels compute the same attention.
    "SGLANG_DIFFUSION_COSMOS3_MULTIVIEW_ATTENTION_BACKEND": _lazy_str(
        "SGLANG_DIFFUSION_COSMOS3_MULTIVIEW_ATTENTION_BACKEND"
    ),
    # Debug: under Ulysses, recompute each layer's attention on the gathered
    # full sequence and log the difference to the sharded result (exactness
    # check of the collectives; slow, first denoising step only).
    "SGLANG_DIFFUSION_DEBUG_COSMOS3_MULTIVIEW_SP_CHECK": _lazy_bool(
        "SGLANG_DIFFUSION_DEBUG_COSMOS3_MULTIVIEW_SP_CHECK"
    ),
    "SGLANG_DIFFUSION_COSMOS3_LIDAR_USE_NATTEN": _lazy_bool(
        "SGLANG_DIFFUSION_COSMOS3_LIDAR_USE_NATTEN"
    ),
    # Store the Wan-Animate-2 reference-video K/V cache in FP8 e4m3 with per-(token, head)
    # scales, dequantized one block at a time into the attention buffer.
    "SGLANG_DIFFUSION_WAN_ANIMATE_2_FP8_REFERENCE_KV": _lazy_bool(
        "SGLANG_DIFFUSION_WAN_ANIMATE_2_FP8_REFERENCE_KV", "false"
    ),
    # MXFP8 Attention quantization
    # Applies to both online ``MXFP8Config`` and offline ``ModelSlimConfig`` (W8A8_MXFP8)
    # Q/K/V are getting offline rotating in case of rotation matrices in quant_config
    # Otherwise rotation matrix are generating online
    "SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION": _lazy_bool(
        "SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION", "false"
    ),
    # Number of attention heads processed by each MXFP8 FA call.
    # Smaller chunks can improve performance for large head counts
    # The default value set to 4 is better for video generation
    # For image generation task depends on image quality and the model config
    "SGLANG_DIFFUSION_MXFP8_FA_HEAD_CHUNK_SIZE": _lazy_int(
        "SGLANG_DIFFUSION_MXFP8_FA_HEAD_CHUNK_SIZE", 4
    ),
    # Breakable CUDA graph limits per runner; 0 lifts the limit. Past the entry
    # limit the oldest captured graph is evicted.
    "SGLANG_DIFFUSION_BCG_MAX_ENTRIES": _lazy_int(
        "SGLANG_DIFFUSION_BCG_MAX_ENTRIES", 32
    ),
    # A capture with more segments disables its runner. LTX-2 captures ~289:
    # 48 dual-tower blocks with 6 attention break points each.
    "SGLANG_DIFFUSION_BCG_MAX_SEGMENTS": _lazy_int(
        "SGLANG_DIFFUSION_BCG_MAX_SEGMENTS", 512
    ),
    # Drop the SP tail-pad attention mask and run dense (unmasked) attention on
    # the padded layout, instead of the packed-varlen path. Applies only when
    # sequence parallelism is active and the mask is derived purely from the
    # shard pad span.
    "SGLANG_DIFFUSION_DISABLE_SP_PAD_MASK": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_SP_PAD_MASK"
    ),
    # Skip the per-field torch.isnan() scan (a full-size kernel plus a host
    # sync) that StageValidators runs alongside shape/type checks on every
    # request. Shape/type checks still run; only the NaN scan is skipped.
    "SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK"
    ),
    # Encode large compressed PNG outputs with Pillow on one thread instead of
    # the strip-parallel encoder; pixels are identical either way.
    "SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG"
    ),
    # Select a built-in platform or an installed platform entry point.
    # Empty means automatic plugin activation followed by built-in detection.
    "SGLANG_DIFFUSION_PLATFORM_OVERRIDE": _lazy_str(
        "SGLANG_DIFFUSION_PLATFORM_OVERRIDE", ""
    ),
    # Import an installed package that registers out-of-tree diffusion models
    # and pipelines. This is shared with the SRT model plugin mechanism.
    "SGLANG_EXTERNAL_MODEL_PACKAGE": _lazy_str("SGLANG_EXTERNAL_MODEL_PACKAGE", ""),
    # Trace directory for requests sent with profile=True; it does not enable
    # profiling. Falls back to SGLANG_TORCH_PROFILER_DIR, then ./logs.
    "SGLANG_DIFFUSION_TORCH_PROFILER_DIR": _lazy_path(
        "SGLANG_DIFFUSION_TORCH_PROFILER_DIR"
    ),
    # Opt-in for per-request torch profiling over HTTP (profile /
    # profile_all_stages / num_profiled_timesteps). Off by default so a client
    # cannot make the server write unbounded profiler traces to disk; the
    # CLI and Python API (--profile) are not affected.
    "SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING": _lazy_bool(
        "SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING"
    ),
    # Kill-switch for the courier thread that ships checkpoint-mapped layers to
    # the device off the compute thread. The courier already falls back to the
    # synchronous copy on any failure; this forces that path up front.
    "SGLANG_DIFFUSION_DISABLE_MAPPED_COURIER": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_MAPPED_COURIER"
    ),
    # Where transformed weight copies (fused q/k/v, reordered rows) live as
    # file mappings when host copies must stay reclaimable; reused across
    # starts of the same checkpoint.
    "SGLANG_DIFFUSION_HOST_SPILL_DIR": _lazy_str(
        "SGLANG_DIFFUSION_HOST_SPILL_DIR",
        os.path.expanduser("~/.cache/sglang/diffusion/host_spill"),
    ),
    "SGLANG_DIFFUSION_DISABLE_HOST_SPILL": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_HOST_SPILL"
    ),
    # Test hook: make the host memory budget behave as if the machine had this
    # many GiB of RAM (available = this figure minus the process's own
    # anonymous memory). CI uses it to exercise the constrained placement
    # paths -- mapped weights, partial pinning, the courier -- on runners whose
    # real hosts are never short of memory.
    "SGLANG_DIFFUSION_TEST_FORCE_HOST_AVAILABLE_GIB": _lazy_optional_float(
        "SGLANG_DIFFUSION_TEST_FORCE_HOST_AVAILABLE_GIB"
    ),
    # Test-only: cap the CUDA caching allocator at this many GiB, so a large
    # CI card behaves like the consumer card a case is written for. Without
    # the cap the allocator is free to reserve past the pretended budget and
    # a peak-VRAM baseline stops meaning "fits the card".
    "SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB": _lazy_optional_float(
        "SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB"
    ),
    # Test hook: run every request with this many denoising steps instead of
    # its own count, so CI on slow runners stays short.
    "SGLANG_TEST_NUM_INFERENCE_STEPS": _lazy_int("SGLANG_TEST_NUM_INFERENCE_STEPS"),
    # If set, sgl_diffusion will enable stage logging, which will print the time
    # taken for each stage
    "SGLANG_DIFFUSION_CI_DIAGNOSTICS": _lazy_bool("SGLANG_DIFFUSION_CI_DIAGNOSTICS"),
    "SGLANG_DIFFUSION_STAGE_LOGGING": _lazy_bool("SGLANG_DIFFUSION_STAGE_LOGGING"),
    # Kill-switch for the warmup-calibrated auto residency promotion that runs
    # under `--performance-mode auto` with server warmup. Set to disable the
    # promotion without giving up the rest of the auto performance policy.
    "SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY"
    ),
    # Plan slots in the MiniMax-H3 --minimax-h3-adaln-online GPU slab
    # (9.25 MiB per slot-timestep; 64 x width 4 = 2.31 GiB). A request needs
    # up to num_inference_steps slots; the default covers the 50-step
    # serving schedule, so this is an escape hatch, not a deployment knob.
    "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS": _lazy_int(
        "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS", 64
    ),
    # Experimental: compute the online AdaLN rebuild projections once in fp32
    # (TF32 off) before the bf16 store. Not bit-comparable to resident
    # adaln_proj weights; keep off until an e2e trajectory gate clears it.
    "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_FP32": _lazy_bool(
        "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_FP32"
    ),
    # Ascend 950 (arch35 / dav-3510) TileLang fused DiT & VAE operator suite for
    # MiniMax-H3. Automatically skipped on non-arch35 NPUs (910B / A3), non-NPU
    # platforms, or when `tilelang` is not installed. Set 0 as a kill-switch.
    "SGLANG_DIFFUSION_ENABLE_MINIMAX_H3_ARCH35_TILELANG": _lazy_bool(
        "SGLANG_DIFFUSION_ENABLE_MINIMAX_H3_ARCH35_TILELANG", "true"
    ),
    # Runtime per-step AdaLN LRU cache for MiniMax-H3 arch35 TileLang DiT.
    "SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_ADALN_CACHE": _lazy_bool(
        "SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_ADALN_CACHE", "true"
    ),
    # Cross-block deferred MLP gate fusion for MiniMax-H3 arch35 TileLang DiT.
    "SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_DEFER_GATE": _lazy_bool(
        "SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_DEFER_GATE", "true"
    ),
    # L2-optimal spatial tile batch size for MiniMax-H3 VideoVAE on Ascend 950
    # (7 tiles x 32 heads = 224 = 8 exact waves on 28-AIC Ascend 950PR).
    "SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_VAE_TILE_BATCH": _lazy_int(
        "SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_VAE_TILE_BATCH", 7
    ),
    # MiniMax-H3 image: quantize and LANCZOS-resize the decoded canvas on the
    # GPU (byte-identical to Pillow, verified once per geometry at first use,
    # with a Pillow fallback on any difference). Set 0 to always use Pillow.
    "SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_GPU": _lazy_bool(
        "SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_GPU", "true"
    ),
    # Threads for the Pillow fallback resize (byte-identical to one call).
    "SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_THREADS": _lazy_int(
        "SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_THREADS", 4
    ),
    # Fraction of denoising steps that run both CFG branches before reusing the
    # last conditional-minus-unconditional residual. Keep 1.0 to disable.
    "SGLANG_DIFFUSION_CFG_GATE_STEP": _lazy_float(
        "SGLANG_DIFFUSION_CFG_GATE_STEP", 1.0
    ),
    # Wan UMT5 text padding. "max" (default) pads every prompt to 512 tokens.
    # "longest" encodes only the real tokens; "bucket" rounds up to a multiple of
    # 64. Both are faster but change the bf16 rounding, so outputs are not
    # bit-identical to "max".
    "SGLANG_DIFFUSION_WAN_TEXT_PADDING": _lazy_str(
        "SGLANG_DIFFUSION_WAN_TEXT_PADDING", "max"
    ),
    # Kernel backend for convrot_int8 (online or serialized ConvRot INT8):
    # "auto" prefers SGLang's JIT-compiled convrot_int8 ops where they build
    # and run (CC 9.0, 10.0, 12.0, 12.1 with nvcc) and falls back to
    # comfy_kitchen; "jit" or "comfy_kitchen" forces one backend.
    "SGLANG_DIFFUSION_CONVROT_INT8_BACKEND": _lazy_str(
        "SGLANG_DIFFUSION_CONVROT_INT8_BACKEND", "auto"
    ),
    # Path to a Parallel Decoding Distillation head stack (one fused output head
    # per denoise step, produced by fuse_minimax_h3_pdd_heads.py). Set only when serving a
    # PDD-distilled checkpoint; an ordinary run leaves the projection alone.
    "SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS": _lazy_str(
        "SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS"
    ),
    # NATTEN backend of the FLUX 3 video VAE (blackwell-fna, hopper-fna,
    # cutlass-fna or flex-fna); probed per GPU when unset.
    "SGLANG_DIFFUSION_FLUX3_NATTEN_BACKEND": _lazy_str(
        "SGLANG_DIFFUSION_FLUX3_NATTEN_BACKEND"
    ),
    "SGLANG_DIFFUSION_VAE_CHANNELS_LAST_3D": _lazy_str(
        "SGLANG_DIFFUSION_VAE_CHANNELS_LAST_3D", "auto"
    ),
    # Kill-switch: keep VAE decoder weights in their checkpoint dtype at load
    # instead of the decode compute dtype the decode stage would round them to
    # on first use anyway.
    "SGLANG_DIFFUSION_DISABLE_EARLY_VAE_DECODER_CAST": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_EARLY_VAE_DECODER_CAST"
    ),
    # Kill-switch: keep the decode-dtype VAE decoder weights in anonymous host
    # memory instead of a file-backed cache mapping the page cache can drop.
    "SGLANG_DIFFUSION_DISABLE_VAE_DECODER_STORE": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_VAE_DECODER_STORE"
    ),
    # Kill-switch: do not madvise(MADV_WILLNEED) mapped layers ahead of the
    # courier; their pages arrive at fault-time readahead beats instead.
    "SGLANG_DIFFUSION_DISABLE_MAPPED_WILLNEED": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_MAPPED_WILLNEED"
    ),
    # Kill-switch: on a shared host/device pool the courier reads mapped layers
    # from their checkpoint files with O_DIRECT instead of through the page
    # cache. This forces the mmap path.
    "SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ"
    ),
    # Debug: after auto residency settles, log where this process's host memory
    # sits -- per component and per kind (anonymous, mapped, pinned) -- next to
    # the kernel's view of the process.
    "SGLANG_DIFFUSION_DEBUG_HOST_MEMORY": _lazy_bool(
        "SGLANG_DIFFUSION_DEBUG_HOST_MEMORY"
    ),
    # Debug: at the end of every layerwise stage, log where the courier and the
    # compute thread spent their time (populate, memcpy, H2D, waits).
    "SGLANG_DIFFUSION_DEBUG_LAYERWISE_TIMING": _lazy_bool(
        "SGLANG_DIFFUSION_DEBUG_LAYERWISE_TIMING"
    ),
    # Kill-switch: keep LoRA-merged weights in anonymous host memory instead
    # of the file-backed LoRA merge cache.
    "SGLANG_DIFFUSION_DISABLE_LORA_MERGE_CACHE": _lazy_bool(
        "SGLANG_DIFFUSION_DISABLE_LORA_MERGE_CACHE"
    ),
    # ================== Ulysses / IPC all-to-all ==================
    # CUDA-IPC transport for 2-rank Ulysses all-to-all (NVLink same-node)
    "SGLANG_DIFFUSION_IPC_A2A": _lazy_bool("SGLANG_DIFFUSION_IPC_A2A", "true"),
    "SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT": _lazy_bool(
        "SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT", "true"
    ),
    "SGLANG_DIFFUSION_FLASHINFER_ULYSSES": _lazy_bool(
        "SGLANG_DIFFUSION_FLASHINFER_ULYSSES", "false"
    ),
    "SGLANG_DIFFUSION_FLASHINFER_ULYSSES_BACKEND": lambda: os.getenv(
        "SGLANG_DIFFUSION_FLASHINFER_ULYSSES_BACKEND", "auto"
    ),
    "SGLANG_DIFFUSION_IPC_A2A_MULTI": _lazy_optional_bool(
        "SGLANG_DIFFUSION_IPC_A2A_MULTI"
    ),
    "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS": _lazy_int(
        "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", -1
    ),
    "SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS": _lazy_float(
        "SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS", 10000.0
    ),
    "SGLANG_DIFFUSION_IPC_A2A_MAX_BUFFERS": _lazy_int(
        "SGLANG_DIFFUSION_IPC_A2A_MAX_BUFFERS", 16
    ),
    # device-IPC K/V gather for a 2-rank K/V-gather SP group
    "SGLANG_DIFFUSION_IPC_KV_GATHER": _lazy_bool(
        "SGLANG_DIFFUSION_IPC_KV_GATHER", "false"
    ),
    "SGLANG_DIFFUSION_IPC_KV_GATHER_MAX_BUFFERS": _lazy_int(
        "SGLANG_DIFFUSION_IPC_KV_GATHER_MAX_BUFFERS", 8
    ),
    "SGLANG_DIFFUSION_IPC_KV_GATHER_CHECK": _lazy_bool(
        "SGLANG_DIFFUSION_IPC_KV_GATHER_CHECK", "false"
    ),
    "SGLANG_DIFFUSION_TP_PEER_PARTIALS": _lazy_bool(
        "SGLANG_DIFFUSION_TP_PEER_PARTIALS", "true"
    ),
    # ================== cache-dit Env Vars ==================
    # Enable cache-dit acceleration for DiT inference
    "SGLANG_CACHE_DIT_ENABLED": _lazy_bool("SGLANG_CACHE_DIT_ENABLED"),
    # Number of first blocks to always compute (DBCache F parameter)
    "SGLANG_CACHE_DIT_FN": _lazy_int("SGLANG_CACHE_DIT_FN", 1),
    # Number of last blocks to always compute (DBCache B parameter)
    "SGLANG_CACHE_DIT_BN": _lazy_int("SGLANG_CACHE_DIT_BN", 0),
    # Warmup steps before caching (DBCache W parameter)
    "SGLANG_CACHE_DIT_WARMUP": _lazy_int("SGLANG_CACHE_DIT_WARMUP", 4),
    # Residual difference threshold (DBCache R parameter)
    "SGLANG_CACHE_DIT_RDT": _lazy_float("SGLANG_CACHE_DIT_RDT", 0.24),
    # Maximum continuous cached steps (DBCache MC parameter)
    "SGLANG_CACHE_DIT_MC": _lazy_int("SGLANG_CACHE_DIT_MC", 3),
    # Enable TaylorSeer calibrator
    "SGLANG_CACHE_DIT_TAYLORSEER": _lazy_bool("SGLANG_CACHE_DIT_TAYLORSEER", "false"),
    # TaylorSeer order (1 or 2)
    "SGLANG_CACHE_DIT_TS_ORDER": _lazy_int("SGLANG_CACHE_DIT_TS_ORDER", 1),
    # Enable DMD (Dynamic Mode Decomposition) calibrator (mutually exclusive
    # with TaylorSeer). DMD forecasts Bn residuals via an exponential basis.
    "SGLANG_CACHE_DIT_DMD": _lazy_bool("SGLANG_CACHE_DIT_DMD", "false"),
    # DMD snapshot window length (>= 4 uniformly spaced snapshots to engage)
    "SGLANG_CACHE_DIT_DMD_HISTORY": _lazy_int("SGLANG_CACHE_DIT_DMD_HISTORY", 6),
    # DMD SVD truncation rank (0 = automatic)
    "SGLANG_CACHE_DIT_DMD_RANK": _lazy_int("SGLANG_CACHE_DIT_DMD_RANK", 0),
    # DMD Tikhonov regularisation term added to inverted singular values
    "SGLANG_CACHE_DIT_DMD_RIDGE": _lazy_float("SGLANG_CACHE_DIT_DMD_RIDGE", 1e-8),
    # DMD SVD precision mode: low, medium, high
    "SGLANG_CACHE_DIT_DMD_SVD_PRECISION": _lazy_str(
        "SGLANG_CACHE_DIT_DMD_SVD_PRECISION", "medium"
    ),
    # SCM preset: none, slow, medium, fast, ultra
    "SGLANG_CACHE_DIT_SCM_PRESET": _lazy_str("SGLANG_CACHE_DIT_SCM_PRESET", "none"),
    # SCM custom compute bins (e.g., "8,3,3,2,2")
    "SGLANG_CACHE_DIT_SCM_COMPUTE_BINS": _lazy_str("SGLANG_CACHE_DIT_SCM_COMPUTE_BINS"),
    # SCM custom cache bins (e.g., "1,2,2,2,3")
    "SGLANG_CACHE_DIT_SCM_CACHE_BINS": _lazy_str("SGLANG_CACHE_DIT_SCM_CACHE_BINS"),
    # SCM policy: dynamic or static
    "SGLANG_CACHE_DIT_SCM_POLICY": _lazy_str("SGLANG_CACHE_DIT_SCM_POLICY", "dynamic"),
    # HunyuanImage-3: batch all condition images of a request group into one
    # VAE/ViT encode call (halve-on-OOM backoff on OOM). Opt-in, off by
    # default; the AR backbone resident on the same device makes full-batch
    # encoding tight on memory, so it must be explicitly enabled.
    "SGLANG_HI3_COND_ENCODE_BATCHING": _lazy_bool("SGLANG_HI3_COND_ENCODE_BATCHING"),
    # HunyuanImage-3: post-decode output geometry (native crop/pad plus
    # exact-size resample). On by default; 0 returns the raw native bucket.
    "SGLANG_HI3_OUTPUT_CROP": _lazy_bool("SGLANG_HI3_OUTPUT_CROP", "true"),
    # model loading
    "SGLANG_USE_RUNAI_MODEL_STREAMER": _lazy_bool(
        "SGLANG_USE_RUNAI_MODEL_STREAMER", "true"
    ),
    # a DiT that every rank loads whole reaches the GPUs as one host slice per
    # rank plus an all-gather; 0 has every rank copy the whole checkpoint
    "SGLANG_DIFFUSION_REPLICATED_WEIGHT_COPY": _lazy_bool(
        "SGLANG_DIFFUSION_REPLICATED_WEIGHT_COPY", "true"
    ),
    "SGLANG_LINGBOT_ENABLE_INTERACTIVE_KV_WINDOW": _lazy_bool(
        "SGLANG_LINGBOT_ENABLE_INTERACTIVE_KV_WINDOW"
    ),
    "SGLANG_LINGBOT_LAZY_VAE_ENCODE_BLACK_FRAMES": _lazy_int(
        "SGLANG_LINGBOT_LAZY_VAE_ENCODE_BLACK_FRAMES"
    ),
    # FlashInfer FP4 GEMM backend override for diffusion NVFP4.
    # When unset: trtllm (auto on SM120).
    # Values: auto, cudnn|flashinfer_cudnn, cutlass|flashinfer_cutlass,
    # trtllm|flashinfer_trtllm.
    "SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND": _lazy_str(
        "SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND"
    ),
    # Experimental opt-in for W8A8 FP8 GEMM in diffusion weight-only FP8 linears.
    # When disabled, FP8 weights are dequantized to compute dtype before matmul.
    "SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM": _lazy_bool(
        "SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM"
    ),
    # Kill-switch for the fused QK RMSNorm + RoPE kernels in diffusion DiTs.
    # Only 0/false/off/no disable it; any other value keeps it on.
    "SGLANG_ENABLE_FUSED_QKNORM_ROPE": lambda: (
        os.getenv("SGLANG_ENABLE_FUSED_QKNORM_ROPE", "1").lower()
        not in {"0", "false", "off", "no"}
    ),
    # MiniMax-H3 VAE decoder: run the ViT norms in FP32 (the released recipe).
    # Only 1/true/yes/on keep it enabled.
    "MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM": lambda: (
        os.getenv("MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM", "1").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # MiniMax-H3 VAE: stitch temporal decode chunks into a preallocated output
    # as they finish instead of concatenating at the end.
    "MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT": lambda: (
        os.getenv("MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT", "1").strip().lower()
        not in ("0", "false", "no", "off", "disable", "disabled")
    ),
    # Dequantize storage-only FP8 linear weights to the compute dtype once,
    # at first use (bit-identical outputs; trades weight VRAM for skipping
    # the per-forward dequant pass). Weights are kept FP8-resident when free
    # memory is low or when this flag is disabled.
    "SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": _lazy_bool(
        "SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE", "true"
    ),
    # Run the first/last denoising steps of a ModelOpt FP8 (W8A8) Cosmos3 DiT
    # as W8A16 when the checkpoint's diffusion_step_policy asks for it; the
    # same FP8 weights are dequantized per call and fed to a 16-bit GEMM.
    # Kill-switch: set 0 to run pure W8A8 regardless of the checkpoint.
    "SGLANG_DIFFUSION_ENABLE_COSMOS3_STEP_MIXED_PRECISION": _lazy_bool(
        "SGLANG_DIFFUSION_ENABLE_COSMOS3_STEP_MIXED_PRECISION", "true"
    ),
    # Manual overrides for experiments: setting either explicitly overrides
    # that field of the checkpoint policy, or force-enables mixed precision
    # on a checkpoint without one (the other field then takes the default
    # below). When neither is set, the checkpoint fully owns the behavior.
    "SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_FIRST_STEPS": _lazy_int(
        "SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_FIRST_STEPS", 3
    ),
    "SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_LAST_STEPS": _lazy_int(
        "SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_LAST_STEPS", 3
    ),
    # ROCm: use AITer GroupNorm in VAE for improved performance
    "SGLANG_USE_ROCM_VAE": _lazy_bool("SGLANG_USE_ROCM_VAE"),
    # ROCm: enable cudnn.benchmark (MIOpen auto-tuning) for VAE conv layers
    "SGLANG_USE_ROCM_CUDNN_BENCHMARK": _lazy_bool("SGLANG_USE_ROCM_CUDNN_BENCHMARK"),
    # ROCm: replace CausalConv3d with temporal-unfolded batched Conv2D in VAE
    "SGLANG_USE_ROCM_VAE_CONV2D": _lazy_bool("SGLANG_USE_ROCM_VAE_CONV2D"),
    # ROCm: use BF16 compute for the Conv2D replacement (implies CONV2D=true)
    "SGLANG_USE_ROCM_VAE_CONV2D_BF16": _lazy_bool("SGLANG_USE_ROCM_VAE_CONV2D_BF16"),
    # ROCm: route unquantized bf16/fp16 linears through aiter tgemm, which picks
    # the backend per (M, N, K) from aiter's bf16_tuned_gemm CSVs
    "SGLANG_USE_ROCM_AITER_TGEMM": _lazy_bool("SGLANG_USE_ROCM_AITER_TGEMM"),
    # Use NVENC to accelerate video output encoding on the GPU.
    "SGLANG_USE_NVENC": _lazy_bool("SGLANG_USE_NVENC"),
}

# Add cache-dit Secondary Transformer Env Vars via programmatic generation to reduce duplication
_CACHE_DIT_SECONDARY_CONFIGS = [
    ("FN", int, "1"),
    ("BN", int, "0"),
    ("WARMUP", int, "4"),
    ("RDT", float, "0.24"),
    ("MC", int, "3"),
    ("TS_ORDER", int, "1"),
    ("DMD_HISTORY", int, "6"),
    ("DMD_RANK", int, "0"),
    ("DMD_RIDGE", float, "1e-8"),
    ("DMD_SVD_PRECISION", str, "medium"),
]


def _create_secondary_getter(suffix, type_func, default_val):
    primary_key = f"SGLANG_CACHE_DIT_{suffix}"
    secondary_key = f"SGLANG_CACHE_DIT_SECONDARY_{suffix}"

    def _getter():
        val = os.getenv(secondary_key)
        if val is not None:
            return type_func(val)
        return type_func(os.getenv(primary_key, str(default_val)))

    return secondary_key, _getter


for suffix, type_func, default_val in _CACHE_DIT_SECONDARY_CONFIGS:
    key, getter = _create_secondary_getter(suffix, type_func, default_val)
    environment_variables[key] = getter


# Special handling for boolean secondary var (TaylorSeer)
def _secondary_taylorseer_getter():
    return get_bool_env_var(
        "SGLANG_CACHE_DIT_SECONDARY_TAYLORSEER",
        default=os.getenv("SGLANG_CACHE_DIT_TAYLORSEER", "false"),
    )


environment_variables["SGLANG_CACHE_DIT_SECONDARY_TAYLORSEER"] = (
    _secondary_taylorseer_getter
)


# Special handling for boolean secondary var (DMD)
def _secondary_dmd_getter():
    return get_bool_env_var(
        "SGLANG_CACHE_DIT_SECONDARY_DMD",
        default=os.getenv("SGLANG_CACHE_DIT_DMD", "false"),
    )


environment_variables["SGLANG_CACHE_DIT_SECONDARY_DMD"] = _secondary_dmd_getter


# end-env-vars-definition
def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())
