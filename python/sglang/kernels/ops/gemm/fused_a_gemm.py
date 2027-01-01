"""Unified entry point for the DeepSeek-V3 fused QKV-A GEMM.

Dispatches to one of two interchangeable implementations via ``backend``:

- ``"jit"``: runtime-compiled CUDA C++ (``sglang.kernels.ops.gemm.dsv3_fused_a_gemm``).
- ``"cutedsl"``: CuTe DSL (``sglang.kernels.ops.gemm.cutedsl_dsv3_fused_a_gemm``).
- ``"auto"``: CuTe DSL on SM120+, otherwise the JIT kernel.

All backends share the signature ``(mat_a, mat_b, output=None) -> Tensor`` with
``mat_a`` row-major ``[M, K]`` (M in [1, 16], bf16) and ``mat_b`` the column-major
weight ``[K, N]`` (``weight.T``).

On SM10x, selected block-FP8 projections are served by the JIT
W8A16 kernel (row-major weights, BF16 activations): ``Fp8LinearMethod`` checks
``fp8_small_m_eligible`` once after weight loading and calls ``fp8_small_m_linear``
from ``apply``. Other layers keep their normal dispatch, and so does every layer when
``--fp8-gemm-backend`` is set explicitly.
"""

from enum import Enum

import torch

from sglang.srt.utils.device import get_device_sm, is_cuda, is_sm120_supported


class FusedAGemmBackend(str, Enum):
    AUTO = "auto"
    JIT = "jit"
    CUTEDSL = "cutedsl"


_AUTO_BACKEND = (
    FusedAGemmBackend.CUTEDSL if is_sm120_supported() else FusedAGemmBackend.JIT
)

# Mirrors the K asserts in each backend's _dsv3_fused_a_gemm_run.
_K_ALIGNMENT = {
    FusedAGemmBackend.JIT: 256,
    FusedAGemmBackend.CUTEDSL: 256,
}

_IS_CUDA = is_cuda()
# Read only on CUDA: off it (NPU through torch.cuda) the capability query fails at import.
_DEVICE_SM = get_device_sm() if _IS_CUDA else 0
# The kernel's limit: two 8-token MMA tiles.
_FP8_MAX_TOKENS = 16
# (N, K) of the block-FP8 self_attn projections served by the W8A16 kernel (GLM-5.2 TP4 and TP8 shards, incl. indexer wq_b).
_FP8_SMALL_M_SHAPES = frozenset(
    {
        (2624, 6144),  # fused qkv_a
        (4096, 2048),  # q_b (TP4) and indexer wq_b
        (6144, 4096),  # o_proj (TP4)
        (2048, 2048),  # q_b (TP8)
        (6144, 2048),  # o_proj (TP8)
    }
)
# Additional Qwen3.6-35B-A3B and dense attention o_proj shapes measured on B300 (M <= 16).
# TP2 Qwen3.6 out_proj and in_proj_qkvz already match the SM10x shapes above.
_SM103_FP8_SMALL_M_SHAPES = frozenset(
    {
        (2048, 4096),  # TP1 GDN out_proj / attention o_proj
        (1024, 2048),  # TP1 shared expert gate_up_proj
        (2048, 512),  # TP1 shared expert down_proj
        (4608, 2048),  # TP2 attention qkv_proj
        (512, 2048),  # TP2 shared expert gate_up_proj
        (2048, 256),  # TP2 shared expert down_proj
        (5120, 1024),  # Qwen3-32B o_proj (TP8)
        (5120, 1280),  # Qwen3-14B o_proj (TP4)
        (5120, 2048),  # Qwen3-32B o_proj (TP4)
        (4096, 1024),  # Qwen3-8B o_proj (TP4)
        (4096, 4096),  # Qwen3-8B o_proj (TP1)
        (5120, 4096),  # Qwen3-32B o_proj (TP2)
        (8192, 2048),  # Llama3-70B o_proj (TP4)
    }
)
# Larger dense o_proj shapes on B300 where W8A16 beats DeepGEMM (quant+GEMM) for M <= 8
# while DeepGEMM wins past M = 8.
_SM103_FP8_SMALL_M_8_SHAPES = frozenset(
    {
        (5120, 8192),  # Qwen3-32B o_proj (TP1)
    }
)


def _resolve_backend(backend: FusedAGemmBackend | str) -> FusedAGemmBackend:
    backend = FusedAGemmBackend(backend)
    return _AUTO_BACKEND if backend == FusedAGemmBackend.AUTO else backend


def fused_a_gemm_weight_eligible(
    layer: torch.nn.Module,
    *,
    backend: FusedAGemmBackend | str = FusedAGemmBackend.AUTO,
) -> bool:
    # Any module may be passed (callers and tests use plain linears), and a
    # packed-quantized one (e.g. compressed-tensors W4A16) has no dense weight.
    weight = getattr(layer, "weight", None)
    return (
        weight is not None
        and weight.dtype == torch.bfloat16
        # The kernels compute x @ weight.T only, so a biased layer keeps its own path.
        and layer.bias is None
        and weight.shape[0] % 16 == 0
        and weight.shape[1] % _K_ALIGNMENT[_resolve_backend(backend)] == 0
        and _IS_CUDA
        and _DEVICE_SM >= 90
    )


def fp8_small_m_eligible(layer: torch.nn.Module, weight_block_size: list[int]) -> bool:
    # SM10x only (SM100, SM103, SM107), where the kernel is validated; MXFP8-view layers have 32-wide K blocks.
    if not _IS_CUDA or _DEVICE_SM // 10 != 10 or weight_block_size != [128, 128]:
        return False
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.quantization.fp8_utils import get_fp8_gemm_runner_backend
    from sglang.srt.runtime_context import get_context, get_exec

    # An explicit --fp8-gemm-backend keeps the selected W8A8 backend for every M.
    if not get_fp8_gemm_runner_backend().is_auto():
        return False

    weight, scale = layer.weight, layer.weight_scale_inv
    n, k = weight.shape
    supported_shape = (n, k) in _FP8_SMALL_M_SHAPES or (
        _DEVICE_SM == 103
        and (
            (n, k) in _SM103_FP8_SMALL_M_SHAPES or (n, k) in _SM103_FP8_SMALL_M_8_SHAPES
        )
    )
    if not supported_shape:
        return False

    # Standalone linears may be loaded before the runtime config is published.
    if (
        not get_context().is_config_namespace_published("exec")
        or get_exec().deterministic.enable_deterministic_inference
        or is_batch_invariant_mode_enabled()
    ):
        return False

    if (
        weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or weight.storage_offset() % 16 != 0
        or any(stride <= 0 for stride in scale.stride())
    ):
        return False
    if scale.dtype == torch.float32:
        return tuple(scale.shape) == ((n + 127) // 128, k // 128)
    return scale.dtype == torch.int32 and tuple(scale.shape) == (n, (k + 511) // 512)


def fp8_small_m_max_tokens(layer: torch.nn.Module) -> int:
    """Maximum token count routed to :func:`fp8_small_m_linear` for ``layer``."""
    cached = getattr(layer, "small_m_w8a16_max_tokens", 0)
    if cached > 0:
        return cached
    weight = getattr(layer, "weight", None)
    if (
        weight is not None
        and weight.ndim == 2
        and _DEVICE_SM == 103
        and (weight.shape[0], weight.shape[1]) in _SM103_FP8_SMALL_M_8_SHAPES
    ):
        return 8
    return _FP8_MAX_TOKENS


def fp8_small_m_linear(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    max_tokens = fp8_small_m_max_tokens(layer)
    if (
        x.ndim != 2
        or not 1 <= x.shape[0] <= max_tokens
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.storage_offset() % 8 != 0  # 16-byte vector loads of BF16
    ):
        return None
    from sglang.kernels.ops.gemm.dsv3_fused_a_gemm import dsv3_fused_a_gemm_fp8

    return dsv3_fused_a_gemm_fp8(
        input=x, weight=layer.weight, weight_scale=layer.weight_scale_inv
    )


def linear_with_fused_a_gemm(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    backend: "FusedAGemmBackend | str" = FusedAGemmBackend.AUTO,
) -> torch.Tensor:
    # LoRA reads weight.T directly, bypassing the adapter, so fall back when active.
    if (
        not isinstance(hidden_states, tuple)
        and 1 <= hidden_states.shape[0] <= 16
        and not getattr(layer, "set_lora", False)
    ):
        return dsv3_fused_a_gemm(hidden_states, layer.weight.T, backend=backend)
    return layer(hidden_states)[0]


def dsv3_fused_a_gemm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    output: torch.Tensor | None = None,
    backend: FusedAGemmBackend | str = FusedAGemmBackend.AUTO,
) -> torch.Tensor:
    if _resolve_backend(backend) == FusedAGemmBackend.JIT:
        from sglang.kernels.ops.gemm.dsv3_fused_a_gemm import dsv3_fused_a_gemm as impl
    else:
        from sglang.kernels.ops.gemm.cutedsl_dsv3_fused_a_gemm import (
            dsv3_fused_a_gemm as impl,
        )
    return impl(mat_a, mat_b, output)
