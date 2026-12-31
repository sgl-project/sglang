# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/envs.py

import os
import sys
import warnings
from typing import TYPE_CHECKING, Any, Callable

from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var

if "SGLANG_DIFFUSION_TRACE_FUNCTION" in os.environ:
    warnings.warn(
        "SGLANG_DIFFUSION_TRACE_FUNCTION was unused and has been removed. "
        "Use Python profiling tools for function-level tracing.",
        FutureWarning,
        stacklevel=2,
    )

if TYPE_CHECKING:
    SGLANG_DIFFUSION_NCCL_SO_PATH: str | None
    LOCAL_RANK: int
    SGLANG_DIFFUSION_ATTENTION_CONFIG: str | None
    SGLANG_DIFFUSION_COSMOS3_MULTIVIEW_ATTENTION_BACKEND: str | None
    SGLANG_DIFFUSION_DEBUG_COSMOS3_MULTIVIEW_SP_CHECK: bool
    SGLANG_DIFFUSION_COSMOS3_LIDAR_USE_NATTEN: bool
    SGLANG_DIFFUSION_WAN_ANIMATE_2_FP8_REFERENCE_KV: bool
    SGLANG_DIFFUSION_TORCH_PROFILER_DIR: str | None
    SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING: bool
    SGLANG_DIFFUSION_CACHE_ROOT: str
    SGLANG_DIFFUSION_DISABLE_EARLY_VAE_DECODER_CAST: bool
    SGLANG_DIFFUSION_DISABLE_VAE_DECODER_STORE: bool
    SGLANG_DIFFUSION_DISABLE_MAPPED_WILLNEED: bool
    SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ: bool
    SGLANG_DIFFUSION_DEBUG_HOST_MEMORY: bool
    SGLANG_DIFFUSION_DEBUG_LAYERWISE_TIMING: bool
    SGLANG_DIFFUSION_DISABLE_LORA_MERGE_CACHE: bool
    SGLANG_DIFFUSION_PLATFORM_OVERRIDE: str
    SGLANG_EXTERNAL_MODEL_PACKAGE: str
    SGLANG_DIFFUSION_DISABLE_SP_PAD_MASK: bool
    SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK: bool
    SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG: bool
    SGLANG_DIFFUSION_DISABLE_MAPPED_COURIER: bool
    SGLANG_DIFFUSION_HOST_SPILL_DIR: str
    SGLANG_DIFFUSION_DISABLE_HOST_SPILL: bool
    SGLANG_DIFFUSION_TEST_FORCE_HOST_AVAILABLE_GIB: float | None
    SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB: float | None
    SGLANG_TEST_NUM_INFERENCE_STEPS: int | None
    SGLANG_DIFFUSION_CI_DIAGNOSTICS: bool
    SGLANG_DIFFUSION_STAGE_LOGGING: bool
    SGLANG_DIFFUSION_SYNC_STAGE_PROFILING: bool
    SGLANG_PERF_LOG_DIR: str | None
    SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY: bool
    SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS: int
    SGLANG_DIFFUSION_MINIMAX_H3_ADALN_FP32: bool
    SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_GPU: bool
    SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_THREADS: int
    SGLANG_DIFFUSION_CONVROT_INT8_BACKEND: str
    SGLANG_KITCHEN_INT8_MAX_ROWS: int
    SGLANG_KITCHEN_INT8_MIN_SPLIT_N: int
    SGLANG_DISABLE_COSMOS3_GUARDRAILS: bool
    SGLANG_SANA_WM_SKIP_REFINER: bool
    SGLANG_DIFFUSION_H3_SAGE_FUSED_PREPOST: bool
    SGLANG_DIFFUSION_DISABLE_PREPARED_SAGE_QKV: bool
    SGLANG_LTX2_TWO_STAGE_DEVICE_MODE: str | None
    SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS: str | None
    SGLANG_DIFFUSION_FLUX3_NATTEN_BACKEND: str | None
    SGLANG_DIFFUSION_CFG_GATE_STEP: float
    SGLANG_DIFFUSION_WAN_TEXT_PADDING: str
    SGLANG_DIFFUSION_BCG_MAX_ENTRIES: int
    SGLANG_DIFFUSION_BCG_MAX_SEGMENTS: int
    # on by default; engages only on 2 ranks with peer-to-peer access and falls
    # back to NCCL when unavailable. Set 0 to force NCCL. Keep this in step with
    # the resolver below -- that is the value the runtime reads.
    SGLANG_DIFFUSION_IPC_A2A: bool
    # copy-engine transport for the plain Ulysses all-to-all on one host: unset
    # picks it where it measured faster than NCCL (see plain_exchange_ready),
    # 1 forces it for every exchange, 0 keeps NCCL
    SGLANG_DIFFUSION_IPC_A2A_MULTI: bool | None
    # Use direct peer stores for two-rank BF16 Ulysses on ROCm.
    SGLANG_DIFFUSION_ROCM_PEER_STORE: bool
    # Ulysses Q/K/V exchange in the attention backend's own operand format when
    # the backend offers one (UlyssesQKVFormat): the same output bytes, fewer
    # bytes on the wire. Set 0 to exchange BF16.
    SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT: bool
    # Ordinary unquantized FlashInfer Ulysses; overrides the IPC pipeline.
    # Set identically on every rank. Uneven sequence shards retain their transport.
    SGLANG_DIFFUSION_FLASHINFER_ULYSSES: bool
    SGLANG_DIFFUSION_FLASHINFER_ULYSSES_BACKEND: str
    # ROCm: the Ulysses all-to-all on the SDMA copy engines instead of RCCL;
    # engages only when every peer link has its own engine. Unset enables it for
    # models that opt in (MAGI-2 Base), 1 for every model, 0 for none.
    SGLANG_DIFFUSION_SDMA_A2A: bool | None
    # ROCm: number of SDMA engines per peer link (1 or 2; 2 stripes large
    # copies across two distinct engines when >= 2 * (world - 1) engines exist)
    SGLANG_DIFFUSION_SDMA_ENGINES_PER_PEER: int
    # ROCm: pairing order when striping across 2 SDMA engines per peer
    # ("strided" pairs (i, i + n_peers); "adjacent" pairs (2*i, 2*i + 1))
    SGLANG_DIFFUSION_SDMA_STRIPE_PAIRING: str
    # ROCm: minimum per-peer copy size (bytes) before splitting across 2 engines
    SGLANG_DIFFUSION_SDMA_STRIPE_MIN_BYTES: int
    # ROCm: bounded wait timeout (ms) for SDMA GPU/host waits (0 disables)
    SGLANG_DIFFUSION_SDMA_TIMEOUT_MS: float
    # head groups for pipelining the Ulysses exchange against dense attention
    # over the copy-engine transport (MiniMax-H3, and USPAttention's plain path),
    # or over the collective one for MiniMax-H3 on aiter, and for USPAttention's
    # dense path on ROCm, where only N >= 2 enables it (-1 keeps the sequential
    # exchange); magi-2-preview pipelines its Ulysses exchange:
    # -1 picks the most groups that divide the heads per rank while each group's
    # call still fills the GPU (two on the collective path), and steps aside when
    # the buffers do not fit; 0 or 1 keeps the sequential exchange; N >= 2 asks
    # for N groups, reduced to a divisor of the local head count. magi-2-preview
    # instead picks its own fixed preferred count and keeps the exchange
    # sequential when its peers are fully NVLink-connected, where splitting it
    # costs more than it hides
    SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS: int
    # serialize attention launches across head-group streams while keeping
    # input/output peer copies overlapped; unset defaults on for SM100 (B200)
    # to prevent multi-stream 2-CTA self-contention
    SGLANG_DIFFUSION_ULYSSES_PIPELINE_SERIALIZE_ATTN: bool | None
    # every in-kernel peer wait of the copy-engine transports: a deadlock
    # backstop, not a per-step budget, as a rank can legitimately stall for
    # seconds (layerwise offload, wan2.2 expert-tower swaps). Expiry retires the
    # transport on every rank; on the multi-rank transport it fails the request
    # after its denoising stage and marks the server unusable, on the two-rank
    # transport it fails the next request
    SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS: float
    # distinct (n_local, n_peer, dtype) staging pairs kept; each is two
    # slots and is never freed, so multi-resolution serving needs a cap
    SGLANG_DIFFUSION_IPC_A2A_MAX_BUFFERS: int
    # B200/sm_100: route dense non-causal head_dim=128 attention with H >= 4 and
    # Sq, Skv >= 1024 through FlashInfer cute-dsl FMHA inside DynamicCudnnSDPAImpl
    # (keeping H < 4, short-KV cross-attention, exact mode, and non-SM100 GPUs on
    # their existing paths). Set 0 to disable for cuDNN SDPA A/B comparison.
    SGLANG_DIFFUSION_SM100_FLASHINFER_CUTE_DSL: bool
    # device-IPC K/V gather for a 2-rank K/V-gather SP group; ROCm only and off
    # by default while it is validated. Falls back to NCCL when unavailable.
    SGLANG_DIFFUSION_IPC_KV_GATHER: bool
    # distinct (shape, dtype) staging pairs kept; each is two slots and is
    # never freed, so multi-resolution serving needs a cap
    SGLANG_DIFFUSION_IPC_KV_GATHER_MAX_BUFFERS: int
    # debug: also gather over NCCL every call and count mismatches. Doubles the
    # exchange cost, so this is for validation runs only.
    SGLANG_DIFFUSION_IPC_KV_GATHER_CHECK: bool
    # two-rank TP on one host: a row-parallel layer's epilogue kernel reads both
    # ranks' partial sums instead of an all-reduced tensor. Set 0 to all-reduce.
    SGLANG_DIFFUSION_TP_PEER_PARTIALS: bool
    # cache-dit env vars (primary transformer)
    SGLANG_CACHE_DIT_ENABLED: bool
    SGLANG_CACHE_DIT_FN: int
    SGLANG_CACHE_DIT_BN: int
    SGLANG_CACHE_DIT_WARMUP: int
    SGLANG_CACHE_DIT_RDT: float
    SGLANG_CACHE_DIT_MC: int
    SGLANG_CACHE_DIT_TAYLORSEER: bool
    SGLANG_CACHE_DIT_TS_ORDER: int
    SGLANG_CACHE_DIT_DMD: bool
    SGLANG_CACHE_DIT_DMD_HISTORY: int
    SGLANG_CACHE_DIT_DMD_RANK: int
    SGLANG_CACHE_DIT_DMD_RIDGE: float
    SGLANG_CACHE_DIT_DMD_SVD_PRECISION: str
    SGLANG_CACHE_DIT_SCM_PRESET: str
    SGLANG_CACHE_DIT_SCM_COMPUTE_BINS: str | None
    SGLANG_CACHE_DIT_SCM_CACHE_BINS: str | None
    SGLANG_CACHE_DIT_SCM_POLICY: str
    # cache-dit env vars (secondary transformer, e.g., Wan2.2 low-noise expert)
    SGLANG_CACHE_DIT_SECONDARY_FN: int
    SGLANG_CACHE_DIT_SECONDARY_BN: int
    SGLANG_CACHE_DIT_SECONDARY_WARMUP: int
    SGLANG_CACHE_DIT_SECONDARY_RDT: float
    SGLANG_CACHE_DIT_SECONDARY_MC: int
    SGLANG_CACHE_DIT_SECONDARY_TAYLORSEER: bool
    SGLANG_CACHE_DIT_SECONDARY_TS_ORDER: int
    # HunyuanImage-3: batch all condition images of a request group into one
    # VAE/ViT encode call (halve-on-OOM backoff). Opt-in, off by default.
    SGLANG_HI3_COND_ENCODE_BATCHING: bool
    # HunyuanImage-3: apply the post-decode output geometry (native crop/pad
    # and exact-size resample) to hit the requested aspect ratio. On by
    # default; set 0 to skip the plan and return the full decoded native
    # bucket untouched.
    SGLANG_HI3_OUTPUT_CROP: bool
    SGLANG_CACHE_DIT_SECONDARY_DMD: bool
    SGLANG_CACHE_DIT_SECONDARY_DMD_HISTORY: int
    SGLANG_CACHE_DIT_SECONDARY_DMD_RANK: int
    SGLANG_CACHE_DIT_SECONDARY_DMD_RIDGE: float
    SGLANG_CACHE_DIT_SECONDARY_DMD_SVD_PRECISION: str
    # model loading
    SGLANG_USE_RUNAI_MODEL_STREAMER: bool
    SGLANG_DIFFUSION_REPLICATED_WEIGHT_COPY: bool
    SGLANG_DIFFUSION_PARALLEL_SAFETENSORS: bool
    SGLANG_LINGBOT_ENABLE_INTERACTIVE_KV_WINDOW: bool
    SGLANG_LINGBOT_LAZY_VAE_ENCODE_BLACK_FRAMES: int | None
    SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND: str | None
    SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM: bool
    SGLANG_ENABLE_FUSED_QKNORM_ROPE: bool
    MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM: bool
    MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT: bool
    SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE: bool
    SGLANG_DIFFUSION_ENABLE_COSMOS3_STEP_MIXED_PRECISION: bool
    SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_FIRST_STEPS: int
    SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_LAST_STEPS: int
    SGLANG_DIFFUSION_VAE_CHANNELS_LAST_3D: str
    SGLANG_MAGI2_SM103_BF16X3_ROUTER: bool
    SGLANG_USE_ROCM_VAE: bool
    SGLANG_MAGI2_ROCM_VAE_WARMUP: bool
    SGLANG_USE_ROCM_CUDNN_BENCHMARK: bool
    SGLANG_USE_ROCM_VAE_CONV2D: bool
    SGLANG_USE_ROCM_VAE_CONV2D_BF16: bool
    SGLANG_USE_ROCM_AITER_TGEMM: bool
    SGLANG_ROCM_MHA_V4: bool
    SGLANG_DIFFUSION_AITER_FP8_ATTN: bool
    SGLANG_MAGI2_FP8_ATTN: str
    SGLANG_MAGI2_SM90_EP_OVERLAP: bool
    SGLANG_MAGI2_SM90_EP_DIRECT: bool
    SGLANG_MAGI2_SOL_ATTN_BETA: str
    SGLANG_MAGI2_SM103_EP_OVERLAP: bool
    SGLANG_MAGI2_BASE_TIER: str
    SGLANG_MAGI2_SM103_FP8_MOE: bool
    SGLANG_MAGI2_FAST_LOAD: bool
    SGLANG_MAGI2_CPU_PARALLEL_LOAD: bool
    SGLANG_MAGI2_LOAD_THREADS: int
    SGLANG_MAGI2_LOAD_DIRECT_IO: str
    SGLANG_MAGI2_AUDIO_OVERLAP: bool
    SGLANG_MAGI2_QWEN_FAST: bool
    SGLANG_MAGI2_QWEN_FLA_GDN: bool
    SGLANG_MAGI2_QWEN_PREFIX_CACHE: bool
    SGLANG_MAGI2_QWEN_PREFIX_POLICY: str
    SGLANG_MAGI2_QWEN_PREFIX_CACHE_MAX_MB: float | None
    SGLANG_MAGI2_TURBO_VAE_FAST: bool
    SGLANG_MAGI2_EAR_FAST: bool
    SGLANG_MAGI2_ASYM_KV_MAX_GIB: str | None
    SGLANG_MAGI2_EXPERT_MXFP4: str
    SGLANG_MAGI2_MHMOE: str
    SGLANG_MAGI2_MXFP8_ULYSSES: bool
    SGLANG_MAGI2_NPU_MHC_BACKEND: str
    SGLANG_MAGI2_NPU_PACKED_QKV: bool
    SGLANG_MAGI2_NPU_QKV_FUSION: bool
    SGLANG_MAGI2_PROJECTION_PREFETCH: bool
    SGLANG_MAGI2_QWEN_NPU_GDN: str
    SGLANG_MAGI2_SHARD_TEXT: bool
    SGLANG_MAGI2_SHARED_EXPERT_OVERLAP: bool
    SGLANG_MAGI2_STRIPED_PREFETCH: bool
    SGLANG_MAGI2_W4A8: bool
    SGLANG_MAGI2_ASYM_KV_HEADROOM_GIB: str | None
    SGLANG_MAGI2_ASYM_KV_OFFLOAD: str
    SGLANG_USE_ROCM_FLYDSL: bool
    SGLANG_ROCM_TRITON_NORM_SCALE_SHIFT: bool
    SGLANG_ROCM_VAE_NATIVE_CONV3D: bool
    SGLANG_USE_NVENC: bool


def get_default_cache_root() -> str:
    return os.getenv(
        "XDG_CACHE_HOME",
        os.path.join(os.path.expanduser("~"), ".cache"),
    )


# Register getters, not values. Workers and tests can change the environment
# after this module has been imported.
environment_variables: dict[str, Callable[[], Any]] = {}


def _register_str(key: str, default: str | None = None):
    environment_variables[key] = lambda: os.getenv(key, default)


def _register_number(
    key: str, parse: type[int] | type[float], default: int | float | None = None
):
    def get():
        value = os.getenv(key)
        return parse(value) if value is not None else default

    environment_variables[key] = get


def _register_bool(key: str, default: str | None = "false"):
    if default is None:
        environment_variables[key] = lambda: (
            None if os.getenv(key) is None else get_bool_env_var(key)
        )
    else:
        environment_variables[key] = lambda: get_bool_env_var(key, default)


def _register_path(key: str, default_func: Callable[[], str] | None = None):
    def get():
        value = os.getenv(key)
        if value is None and default_func is not None:
            value = default_func()
        return os.path.expanduser(value) if value is not None else None

    environment_variables[key] = get


# begin-env-vars-definition
# ================== Runtime Env Vars ==================
# Root directory for SGL-diffusion cache files
# Defaults to `~/.cache/sgl_diffusion` unless `XDG_CACHE_HOME` is set
_register_path(
    "SGLANG_DIFFUSION_CACHE_ROOT",
    lambda: os.path.join(get_default_cache_root(), "sgl_diffusion"),
)
# Path to the NCCL library file. It is needed because nccl>=2.19 brought
# by PyTorch contains a bug: https://github.com/NVIDIA/nccl/issues/1234
_register_str("SGLANG_DIFFUSION_NCCL_SO_PATH")
# local rank of the process in the distributed setting, used to determine
# the GPU device id
_register_number("LOCAL_RANK", int, 0)
# Path to the attention configuration file. Only used for sliding tile
# attention for now.
_register_path("SGLANG_DIFFUSION_ATTENTION_CONFIG")
# Cosmos3 Multiview-AV attention backend for masked exports: "auto" (default;
# FA4 block-sparse on Hopper and Blackwell, FlexAttention Triton elsewhere), "triton" or
# "fa4". An explicit pipeline-config multiview_attention_backend wins over it.
# Both kernels compute the same attention.
_register_str("SGLANG_DIFFUSION_COSMOS3_MULTIVIEW_ATTENTION_BACKEND")
# Debug: under Ulysses, recompute each layer's attention on the gathered
# full sequence and log the difference to the sharded result (exactness
# check of the collectives; slow, first denoising step only).
_register_bool("SGLANG_DIFFUSION_DEBUG_COSMOS3_MULTIVIEW_SP_CHECK")
_register_bool("SGLANG_DIFFUSION_COSMOS3_LIDAR_USE_NATTEN")
# Store the Wan-Animate-2 reference-video K/V cache in FP8 e4m3 with per-(token, head)
# scales, dequantized one block at a time into the attention buffer.
_register_bool("SGLANG_DIFFUSION_WAN_ANIMATE_2_FP8_REFERENCE_KV")
# Breakable CUDA graph limits per runner; 0 lifts the limit. Past the entry
# limit the oldest captured graph is evicted.
_register_number("SGLANG_DIFFUSION_BCG_MAX_ENTRIES", int, 32)
# A capture with more segments disables its runner. LTX-2 captures ~289:
# 48 dual-tower blocks with 6 attention break points each.
_register_number("SGLANG_DIFFUSION_BCG_MAX_SEGMENTS", int, 512)
# Drop the SP tail-pad attention mask and run dense (unmasked) attention on
# the padded layout, instead of the packed-varlen path. Applies only when
# sequence parallelism is active and the mask is derived purely from the
# shard pad span.
_register_bool("SGLANG_DIFFUSION_DISABLE_SP_PAD_MASK")
# Skip the per-field torch.isnan() scan (a full-size kernel plus a host
# sync) that StageValidators runs alongside shape/type checks on every
# request. Shape/type checks still run; only the NaN scan is skipped.
_register_bool("SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK")
# Encode large compressed PNG outputs with Pillow on one thread instead of
# the strip-parallel encoder; pixels are identical either way.
_register_bool("SGLANG_DIFFUSION_DISABLE_PARALLEL_PNG")
# Select a built-in platform or an installed platform entry point.
# Empty means automatic plugin activation followed by built-in detection.
_register_str("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "")
# Import an installed package that registers out-of-tree diffusion models
# and pipelines. This is shared with the SRT model plugin mechanism.
_register_str("SGLANG_EXTERNAL_MODEL_PACKAGE", "")
# Trace directory for requests sent with profile=True; it does not enable
# profiling. Falls back to SGLANG_TORCH_PROFILER_DIR, then ./logs.
_register_path("SGLANG_DIFFUSION_TORCH_PROFILER_DIR")
# Opt-in for per-request torch profiling over HTTP (profile /
# profile_all_stages / num_profiled_timesteps). Off by default so a client
# cannot make the server write unbounded profiler traces to disk; the
# CLI and Python API (--profile) are not affected.
_register_bool("SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING")
# Kill-switch for the courier thread that ships checkpoint-mapped layers to
# the device off the compute thread. The courier already falls back to the
# synchronous copy on any failure; this forces that path up front.
_register_bool("SGLANG_DIFFUSION_DISABLE_MAPPED_COURIER")
# Where transformed weight copies (fused q/k/v, reordered rows) live as
# file mappings when host copies must stay reclaimable; reused across
# starts of the same checkpoint.
_register_str(
    "SGLANG_DIFFUSION_HOST_SPILL_DIR",
    os.path.expanduser("~/.cache/sglang/diffusion/host_spill"),
)
_register_bool("SGLANG_DIFFUSION_DISABLE_HOST_SPILL")
# Test hook: make the host memory budget behave as if the machine had this
# many GiB of RAM (available = this figure minus the process's own
# anonymous memory). CI uses it to exercise the constrained placement
# paths -- mapped weights, partial pinning, the courier -- on runners whose
# real hosts are never short of memory.
_register_number("SGLANG_DIFFUSION_TEST_FORCE_HOST_AVAILABLE_GIB", float)
# Test-only: cap the CUDA caching allocator at this many GiB, so a large
# CI card behaves like the consumer card a case is written for. Without
# the cap the allocator is free to reserve past the pretended budget and
# a peak-VRAM baseline stops meaning "fits the card".
_register_number("SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB", float)
# Test hook: run every request with this many denoising steps instead of
# its own count, so CI on slow runners stays short.
_register_number("SGLANG_TEST_NUM_INFERENCE_STEPS", int)
# If set, sgl_diffusion will enable stage logging, which will print the time
# taken for each stage
_register_bool("SGLANG_DIFFUSION_CI_DIAGNOSTICS")
_register_bool("SGLANG_DIFFUSION_STAGE_LOGGING")
# Synchronize the device at stage/step profiler boundaries so queued GPU work
# is attributed to the stage that launched it.
environment_variables["SGLANG_DIFFUSION_SYNC_STAGE_PROFILING"] = lambda: (
    os.getenv("SGLANG_DIFFUSION_SYNC_STAGE_PROFILING", "0") == "1"
)
# Output directory for performance.log; empty string disables logging, unset
# falls back to the repository .cache/logs directory.
_register_str("SGLANG_PERF_LOG_DIR")
# Kill-switch for the warmup-calibrated auto residency promotion that runs
# under `--performance-mode auto` with server warmup. Set to disable the
# promotion without giving up the rest of the auto performance policy.
_register_bool("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY")
# Plan slots in the MiniMax-H3 --minimax-h3-adaln-online GPU slab
# (9.25 MiB per slot-timestep; 64 x width 4 = 2.31 GiB). A request needs
# up to num_inference_steps slots; the default covers the 50-step
# serving schedule, so this is an escape hatch, not a deployment knob.
_register_number("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS", int, 64)
# Experimental: compute the online AdaLN rebuild projections once in fp32
# (TF32 off) before the bf16 store. Not bit-comparable to resident
# adaln_proj weights; keep off until an e2e trajectory gate clears it.
_register_bool("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_FP32")
# MiniMax-H3 image: quantize and LANCZOS-resize the decoded canvas on the
# GPU (byte-identical to Pillow, verified once per geometry at first use,
# with a Pillow fallback on any difference). Set 0 to always use Pillow.
_register_bool("SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_GPU", "true")
# Threads for the Pillow fallback resize (byte-identical to one call).
_register_number("SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_THREADS", int, 4)
# Fraction of denoising steps that run both CFG branches before reusing the
# last conditional-minus-unconditional residual. Keep 1.0 to disable.
_register_number("SGLANG_DIFFUSION_CFG_GATE_STEP", float, 1.0)
# Wan UMT5 text padding. "max" (default) pads every prompt to 512 tokens.
# "longest" encodes only the real tokens; "bucket" rounds up to a multiple of
# 64. Both are faster but change the bf16 rounding, so outputs are not
# bit-identical to "max".
_register_str("SGLANG_DIFFUSION_WAN_TEXT_PADDING", "max")
# Kernel backend for convrot_int8 (online or serialized ConvRot INT8):
# "auto" prefers SGLang's JIT-compiled convrot_int8 ops where they build
# and run (CC 9.0, 10.0, 12.0, 12.1 with nvcc) and falls back to
# comfy_kitchen; "jit" or "comfy_kitchen" forces one backend.
_register_str("SGLANG_DIFFUSION_CONVROT_INT8_BACKEND", "auto")
# Row-splitting thresholds for comfy_kitchen int8_linear calls.
_register_number("SGLANG_KITCHEN_INT8_MAX_ROWS", int, 0)
_register_number("SGLANG_KITCHEN_INT8_MIN_SPLIT_N", int, 8192)
# Disable Cosmos3 text/video guardrails when set to "1".
environment_variables["SGLANG_DISABLE_COSMOS3_GUARDRAILS"] = lambda: (
    os.getenv("SGLANG_DISABLE_COSMOS3_GUARDRAILS", "0") == "1"
)
# Skip the SANA-WM stage-2 LTX-2 refiner when truthy.
environment_variables["SGLANG_SANA_WM_SKIP_REFINER"] = lambda: (
    os.getenv("SGLANG_SANA_WM_SKIP_REFINER", "").strip().lower()
    in {"1", "true", "yes", "on"}
)
# MiniMax-H3 prepared Sage SubBlock attention fused pre/post kernels (set "0"
# to run the unfused reference path).
environment_variables["SGLANG_DIFFUSION_H3_SAGE_FUSED_PREPOST"] = lambda: (
    os.getenv("SGLANG_DIFFUSION_H3_SAGE_FUSED_PREPOST", "1") != "0"
)
# Disable prepared Sage QKV Ulysses routing when set to "1" or "true".
environment_variables["SGLANG_DIFFUSION_DISABLE_PREPARED_SAGE_QKV"] = lambda: (
    os.getenv("SGLANG_DIFFUSION_DISABLE_PREPARED_SAGE_QKV", "0").lower()
    in ("1", "true")
)
# Override the LTX-2.3 two-stage device residency mode ("original" or "resident").
_register_str("SGLANG_LTX2_TWO_STAGE_DEVICE_MODE")
# Path to a Parallel Decoding Distillation head stack (one fused output head
# per denoise step, produced by fuse_minimax_h3_pdd_heads.py). Set only when serving a
# PDD-distilled checkpoint; an ordinary run leaves the projection alone.
_register_str("SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS")
# NATTEN backend of the FLUX 3 video VAE (blackwell-fna, hopper-fna,
# cutlass-fna or flex-fna); probed per GPU when unset.
_register_str("SGLANG_DIFFUSION_FLUX3_NATTEN_BACKEND")
_register_str("SGLANG_DIFFUSION_VAE_CHANNELS_LAST_3D", "auto")
# Kill-switch: keep VAE decoder weights in their checkpoint dtype at load
# instead of the decode compute dtype the decode stage would round them to
# on first use anyway.
_register_bool("SGLANG_DIFFUSION_DISABLE_EARLY_VAE_DECODER_CAST")
# Kill-switch: keep the decode-dtype VAE decoder weights in anonymous host
# memory instead of a file-backed cache mapping the page cache can drop.
_register_bool("SGLANG_DIFFUSION_DISABLE_VAE_DECODER_STORE")
# Kill-switch: do not madvise(MADV_WILLNEED) mapped layers ahead of the
# courier; their pages arrive at fault-time readahead beats instead.
_register_bool("SGLANG_DIFFUSION_DISABLE_MAPPED_WILLNEED")
# Kill-switch: on a shared host/device pool the courier reads mapped layers
# from their checkpoint files with O_DIRECT instead of through the page
# cache. This forces the mmap path.
_register_bool("SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ")
# Debug: after auto residency settles, log where this process's host memory
# sits -- per component and per kind (anonymous, mapped, pinned) -- next to
# the kernel's view of the process.
_register_bool("SGLANG_DIFFUSION_DEBUG_HOST_MEMORY")
# Debug: at the end of every layerwise stage, log where the courier and the
# compute thread spent their time (populate, memcpy, H2D, waits).
_register_bool("SGLANG_DIFFUSION_DEBUG_LAYERWISE_TIMING")
# Kill-switch: keep LoRA-merged weights in anonymous host memory instead
# of the file-backed LoRA merge cache.
_register_bool("SGLANG_DIFFUSION_DISABLE_LORA_MERGE_CACHE")
# ================== Ulysses / IPC all-to-all ==================
# CUDA-IPC transport for 2-rank Ulysses all-to-all (NVLink same-node)
_register_bool("SGLANG_DIFFUSION_IPC_A2A", "true")
_register_bool("SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT", "true")
_register_bool("SGLANG_DIFFUSION_FLASHINFER_ULYSSES")
_register_str("SGLANG_DIFFUSION_FLASHINFER_ULYSSES_BACKEND", "auto")
_register_bool("SGLANG_DIFFUSION_IPC_A2A_MULTI", None)
_register_bool("SGLANG_DIFFUSION_ROCM_PEER_STORE")
_register_bool("SGLANG_DIFFUSION_SDMA_A2A", None)
_register_number("SGLANG_DIFFUSION_SDMA_ENGINES_PER_PEER", int, 1)
_register_str("SGLANG_DIFFUSION_SDMA_STRIPE_PAIRING", "strided")
_register_number("SGLANG_DIFFUSION_SDMA_STRIPE_MIN_BYTES", int, 262144)
_register_number("SGLANG_DIFFUSION_SDMA_TIMEOUT_MS", float, 60000.0)
_register_number("SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", int, -1)
_register_bool("SGLANG_DIFFUSION_ULYSSES_PIPELINE_SERIALIZE_ATTN", None)
_register_number("SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS", float, 10000.0)
_register_number("SGLANG_DIFFUSION_IPC_A2A_MAX_BUFFERS", int, 16)
_register_bool("SGLANG_DIFFUSION_SM100_FLASHINFER_CUTE_DSL", "true")
# device-IPC K/V gather for a 2-rank K/V-gather SP group
_register_bool("SGLANG_DIFFUSION_IPC_KV_GATHER")
_register_number("SGLANG_DIFFUSION_IPC_KV_GATHER_MAX_BUFFERS", int, 8)
_register_bool("SGLANG_DIFFUSION_IPC_KV_GATHER_CHECK")
_register_bool("SGLANG_DIFFUSION_TP_PEER_PARTIALS", "true")
# ================== cache-dit Env Vars ==================
# Enable cache-dit acceleration for DiT inference
_register_bool("SGLANG_CACHE_DIT_ENABLED")
# Number of first blocks to always compute (DBCache F parameter)
_register_number("SGLANG_CACHE_DIT_FN", int, 1)
# Number of last blocks to always compute (DBCache B parameter)
_register_number("SGLANG_CACHE_DIT_BN", int, 0)
# Warmup steps before caching (DBCache W parameter)
_register_number("SGLANG_CACHE_DIT_WARMUP", int, 4)
# Residual difference threshold (DBCache R parameter)
_register_number("SGLANG_CACHE_DIT_RDT", float, 0.24)
# Maximum continuous cached steps (DBCache MC parameter)
_register_number("SGLANG_CACHE_DIT_MC", int, 3)
# Enable TaylorSeer calibrator
_register_bool("SGLANG_CACHE_DIT_TAYLORSEER")
# TaylorSeer order (1 or 2)
_register_number("SGLANG_CACHE_DIT_TS_ORDER", int, 1)
# Enable DMD (Dynamic Mode Decomposition) calibrator (mutually exclusive
# with TaylorSeer). DMD forecasts Bn residuals via an exponential basis.
_register_bool("SGLANG_CACHE_DIT_DMD")
# DMD snapshot window length (>= 4 uniformly spaced snapshots to engage)
_register_number("SGLANG_CACHE_DIT_DMD_HISTORY", int, 6)
# DMD SVD truncation rank (0 = automatic)
_register_number("SGLANG_CACHE_DIT_DMD_RANK", int, 0)
# DMD Tikhonov regularisation term added to inverted singular values
_register_number("SGLANG_CACHE_DIT_DMD_RIDGE", float, 1e-8)
# DMD SVD precision mode: low, medium, high
_register_str("SGLANG_CACHE_DIT_DMD_SVD_PRECISION", "medium")
# SCM preset: none, slow, medium, fast, ultra
_register_str("SGLANG_CACHE_DIT_SCM_PRESET", "none")
# SCM custom compute bins (e.g., "8,3,3,2,2")
_register_str("SGLANG_CACHE_DIT_SCM_COMPUTE_BINS")
# SCM custom cache bins (e.g., "1,2,2,2,3")
_register_str("SGLANG_CACHE_DIT_SCM_CACHE_BINS")
# SCM policy: dynamic or static
_register_str("SGLANG_CACHE_DIT_SCM_POLICY", "dynamic")
# HunyuanImage-3: batch all condition images of a request group into one
# VAE/ViT encode call (halve-on-OOM backoff on OOM). Opt-in, off by
# default; the AR backbone resident on the same device makes full-batch
# encoding tight on memory, so it must be explicitly enabled.
_register_bool("SGLANG_HI3_COND_ENCODE_BATCHING")
# HunyuanImage-3: post-decode output geometry (native crop/pad plus
# exact-size resample). On by default; 0 returns the raw native bucket.
_register_bool("SGLANG_HI3_OUTPUT_CROP", "true")
# model loading
_register_bool("SGLANG_USE_RUNAI_MODEL_STREAMER", "true")
# a DiT that every rank loads whole reaches the GPUs as one host slice per
# rank plus an all-gather; 0 has every rank copy the whole checkpoint
_register_bool("SGLANG_DIFFUSION_REPLICATED_WEIGHT_COPY", "true")
_register_bool("SGLANG_DIFFUSION_PARALLEL_SAFETENSORS")
_register_bool("SGLANG_LINGBOT_ENABLE_INTERACTIVE_KV_WINDOW")
_register_number("SGLANG_LINGBOT_LAZY_VAE_ENCODE_BLACK_FRAMES", int)
# FlashInfer FP4 GEMM backend override for diffusion NVFP4.
# When unset: trtllm (auto on SM120).
# Values: auto, cudnn|flashinfer_cudnn, cutlass|flashinfer_cutlass,
# trtllm|flashinfer_trtllm.
_register_str("SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND")
# Experimental opt-in for W8A8 FP8 GEMM in diffusion weight-only FP8 linears.
# When disabled, FP8 weights are dequantized to compute dtype before matmul.
_register_bool("SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM")
# Kill-switch for the fused QK RMSNorm + RoPE kernels in diffusion DiTs.
# Only 0/false/off/no disable it; any other value keeps it on.
environment_variables["SGLANG_ENABLE_FUSED_QKNORM_ROPE"] = lambda: (
    os.getenv("SGLANG_ENABLE_FUSED_QKNORM_ROPE", "1").lower()
    not in {"0", "false", "off", "no"}
)
# MiniMax-H3 VAE decoder: run the ViT norms in FP32 (the released recipe).
# Only 1/true/yes/on keep it enabled.
environment_variables["MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM"] = lambda: (
    os.getenv("MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM", "1").strip().lower()
    in ("1", "true", "yes", "on")
)
# MiniMax-H3 VAE: stitch temporal decode chunks into a preallocated output
# as they finish instead of concatenating at the end.
environment_variables["MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT"] = lambda: (
    os.getenv("MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT", "1").strip().lower()
    not in ("0", "false", "no", "off", "disable", "disabled")
)
# Dequantize storage-only FP8 linear weights to the compute dtype once,
# at first use (bit-identical outputs; trades weight VRAM for skipping
# the per-forward dequant pass). Weights are kept FP8-resident when free
# memory is low or when this flag is disabled.
_register_bool("SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE", "true")
# Run the first/last denoising steps of a ModelOpt FP8 (W8A8) Cosmos3 DiT
# as W8A16 when the checkpoint's diffusion_step_policy asks for it; the
# same FP8 weights are dequantized per call and fed to a 16-bit GEMM.
# Kill-switch: set 0 to run pure W8A8 regardless of the checkpoint.
_register_bool("SGLANG_DIFFUSION_ENABLE_COSMOS3_STEP_MIXED_PRECISION", "true")
# Manual overrides for experiments: setting either explicitly overrides
# that field of the checkpoint policy, or force-enables mixed precision
# on a checkpoint without one (the other field then takes the default
# below). When neither is set, the checkpoint fully owns the behavior.
_register_number("SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_FIRST_STEPS", int, 3)
_register_number("SGLANG_DIFFUSION_COSMOS3_STEP_MIXED_PRECISION_LAST_STEPS", int, 3)
# MAGI-2 Ascend loading, precision and kernel selection.
_register_str("SGLANG_MAGI2_EXPERT_MXFP4", "off")
_register_str("SGLANG_MAGI2_MHMOE", "auto")
_register_bool("SGLANG_MAGI2_MXFP8_ULYSSES")
_register_str("SGLANG_MAGI2_NPU_MHC_BACKEND", "torch")
_register_bool("SGLANG_MAGI2_NPU_PACKED_QKV")
_register_bool("SGLANG_MAGI2_NPU_QKV_FUSION")
_register_bool("SGLANG_MAGI2_PROJECTION_PREFETCH")
_register_str("SGLANG_MAGI2_QWEN_NPU_GDN", "auto")
_register_bool("SGLANG_MAGI2_SHARD_TEXT", "true")
_register_bool("SGLANG_MAGI2_SHARED_EXPERT_OVERLAP")
_register_bool("SGLANG_MAGI2_STRIPED_PREFETCH")
_register_bool("SGLANG_MAGI2_W4A8")

# MAGI-2 Base high quality only. Gate reduction order and expert selection may differ.
_register_bool("SGLANG_MAGI2_SM103_BF16X3_ROUTER", default=False)
# ROCm: use AITer GroupNorm in VAE for improved performance
_register_bool("SGLANG_USE_ROCM_VAE")
# ROCm: enable cudnn.benchmark (MIOpen auto-tuning) for VAE conv layers
_register_bool("SGLANG_USE_ROCM_CUDNN_BENCHMARK")
# ROCm: replace CausalConv3d with temporal-unfolded batched Conv2D in VAE
_register_bool("SGLANG_USE_ROCM_VAE_CONV2D")
# ROCm: use BF16 compute for the Conv2D replacement (implies CONV2D=true)
_register_bool("SGLANG_USE_ROCM_VAE_CONV2D_BF16")
# ROCm: route unquantized bf16/fp16 linears through aiter tgemm, which picks
# the backend per (M, N, K) from aiter's bf16_tuned_gemm CSVs
_register_bool("SGLANG_USE_ROCM_AITER_TGEMM")
# ROCm: dispatch BF16 head-dim-128 dense attention to the aiter MHA v4 kernel
_register_bool("SGLANG_ROCM_MHA_V4")
# ROCm: quantize eligible DiT attention to FP8 before the aiter FMHA FP8 kernel
_register_bool("SGLANG_DIFFUSION_AITER_FP8_ATTN")
# ROCm (gfx950): opt-in quantized mha_v4 attention for MAGI-2-Base in quality="high"
# (with exact softmax LSE sink scaling). Off when unset/empty/0/false/bf16;
# 1/true selects "mxfp8"; explicit values: mxfp8, fp8, bf16fp8, i8fp8, mxfp6,
# mxfp6_all, f6f4, bf16_v3.
_register_str("SGLANG_MAGI2_FP8_ATTN", "")
# MAGI-2 Base: overlap NCCL all-to-all with independent experts on Hopper EP8
# or B300 EP4. Enable the corresponding flag on all ranks.
_register_bool("SGLANG_MAGI2_SM90_EP_OVERLAP")
_register_bool("SGLANG_MAGI2_SM90_EP_DIRECT")
# ROCm (gfx950): opt-in AITER Sol-Attn (arXiv 2607.24027) sparse+pooled routing
# threshold beta for MAGI-2-Base in quality="high" (exact/lossless always stay
# dense). Empty/0/false/off disables sparse routing; 1/true selects beta=1.0;
# finite numeric string (e.g. "0.0", "0.8", "1.0", "1.2") selects blocks above
# mean + beta * std with pooled tail approximation and full dense protection on
# non-video (audio/text) tokens via force_block_mask.
_register_str("SGLANG_MAGI2_SOL_ATTN_BETA", "")
_register_bool("SGLANG_MAGI2_SM103_EP_OVERLAP")
# MAGI-2 Base precision tier. Empty/bf16 keeps the default BF16 behavior.
# B300 fp8_experts streams FP8 experts. fp8_experts_fast also enables BF16x3
# gating, which can change top-k selection. Both require high quality requests.
_register_str("SGLANG_MAGI2_BASE_TIER", "")
# Experimental W8A8 for high-quality Base requests. Retains BF16 weights and
# caches FP8 per block (~109 GiB/rank extra at EP4). Requires immutable weights.
_register_bool("SGLANG_MAGI2_SM103_FP8_MOE", default=False)
# Parallel pinned-buffer preadv + async H2D + rank-striped broadcast loader for MAGI-2 Base.
_register_bool("SGLANG_MAGI2_FAST_LOAD", default=True)
# Parallel buffered reads into CPU-resident BF16 weights for layerwise offload.
_register_bool(
    "SGLANG_MAGI2_CPU_PARALLEL_LOAD",
    default=sys.platform.startswith("linux") and hasattr(os, "preadv"),
)
# Reader threads per rank for MAGI-2 Base parallel loader (0 = auto: 8 for EP>=4, 16 otherwise).
_register_number("SGLANG_MAGI2_LOAD_THREADS", int, default=0)
# Direct I/O mode for MAGI-2 Base parallel loader: "auto" (O_DIRECT when cold,
# buffered when page cache is hot), "never", or "always".
_register_str("SGLANG_MAGI2_LOAD_DIRECT_IO", "auto")
# MAGI-2 Base: Decode audio and video concurrently outside quality="exact".
_register_bool("SGLANG_MAGI2_AUDIO_OVERLAP", "true")
# MAGI-2 Base: Triton Conv1d and gated-delta kernels in the Qwen3.5 text encoder (CUDA and ROCm).
_register_bool("SGLANG_MAGI2_QWEN_FAST", "true")
# MAGI-2 Base: Use the FLA gated-delta kernel within the fast text-encoder path.
_register_bool("SGLANG_MAGI2_QWEN_FLA_GDN", "true")
# MAGI-2 Base: Hybrid KV + GatedDeltaNet radix prefix cache for Qwen3.5 LM
# (disabled automatically for quality="exact" and when conditioning cache is off).
_register_bool("SGLANG_MAGI2_QWEN_PREFIX_CACHE", "true")
# MAGI-2 Base Qwen3.5 prefix cache policy: "aligned" (single-pass 64-token
# per-slot boundaries) or "canonical" (2-segment deterministic prompt-only split).
_register_str("SGLANG_MAGI2_QWEN_PREFIX_POLICY", "aligned")
# MAGI-2 Base Qwen3.5 prefix cache host RAM cap in MiB (None = auto up to 4096 MiB).
_register_number("SGLANG_MAGI2_QWEN_PREFIX_CACHE_MAX_MB", float, None)
# MAGI-2 Base: Fused Triton TurboVAE decode kernels (CUDA and ROCm).
_register_bool("SGLANG_MAGI2_TURBO_VAE_FAST", "true")
# MAGI-2 Base: Fused Triton Snake activation in the EAR audio VAE (CUDA and ROCm).
_register_bool("SGLANG_MAGI2_EAR_FAST", "true")
# MAGI-2 Base asymmetric Cache-DiT video KV: GiB budget and free-memory headroom
# (empty/auto = derived from the device), and host spill ("fallback"/"always").
_register_str("SGLANG_MAGI2_ASYM_KV_MAX_GIB")
_register_str("SGLANG_MAGI2_ASYM_KV_HEADROOM_GIB")
_register_str("SGLANG_MAGI2_ASYM_KV_OFFLOAD", "")
# ROCm: FlyDSL fused (residual +) norm + scale/shift
_register_bool("SGLANG_USE_ROCM_FLYDSL")
# ROCm: FP32-compute Triton LayerNorm + scale/shift
_register_bool("SGLANG_ROCM_TRITON_NORM_SCALE_SHIFT")
# ROCm: keep the Conv3d weight so the VAE runs one native conv3d instead of the
# temporal unfold
_register_bool("SGLANG_ROCM_VAE_NATIVE_CONV3D")
# ROCm: pre-compile MIOpen conv plans for MAGI-2 VAEs at load time to avoid cold
# first-request spikes.
_register_bool("SGLANG_MAGI2_ROCM_VAE_WARMUP", default="true")
# Use NVENC to accelerate video output encoding on the GPU.
_register_bool("SGLANG_USE_NVENC")


# The secondary transformer inherits the primary value, including its default,
# unless the user sets an explicit override.
def _register_secondary(suffix: str, parse: type):
    primary = f"SGLANG_CACHE_DIT_{suffix}"
    secondary = f"SGLANG_CACHE_DIT_SECONDARY_{suffix}"
    if parse is bool:
        # Parse the original string so a warning names the secondary key.
        environment_variables[secondary] = lambda: get_bool_env_var(
            secondary, default=os.getenv(primary, "false")
        )
    else:
        get_primary = environment_variables[primary]

        def get():
            value = os.getenv(secondary)
            return get_primary() if value is None else parse(value)

        environment_variables[secondary] = get


for _suffix, _parse in (
    ("FN", int),
    ("BN", int),
    ("WARMUP", int),
    ("RDT", float),
    ("MC", int),
    ("TS_ORDER", int),
    ("DMD_HISTORY", int),
    ("DMD_RANK", int),
    ("DMD_RIDGE", float),
    ("DMD_SVD_PRECISION", str),
    ("TAYLORSEER", bool),
    ("DMD", bool),
):
    _register_secondary(_suffix, _parse)


# end-env-vars-definition
def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())
