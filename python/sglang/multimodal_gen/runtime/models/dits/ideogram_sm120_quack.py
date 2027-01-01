# SPDX-License-Identifier: Apache-2.0
"""SM120 QuACK CuTe-DSL BF16 fused SwiGLU and persistent GEMM routing for Ideogram-4 / 4.6."""

from __future__ import annotations

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.gemm.sm120_quack_common import (
    has_forward_hooks,
    is_sm120_188sm_quack_supported,
    run_sm120_quack_gemm,
    run_sm120_quack_swiglu,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    WeightOnlyFP8ColumnParallelLinear,
    WeightOnlyFP8Linear,
    WeightOnlyFP8MergedColumnParallelLinear,
    WeightOnlyFP8RowParallelLinear,
    _maybe_promote_fp8_weight,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)

# Module-level warmup registry for CuTe-DSL / QuACK kernels. A cold shape must
# compile eagerly before entering CUDA graph capture so JIT compilation never
# runs while a stream is capturing.
_SM120_QUACK_WARMED: set[tuple[str, int, int, int]] = set()
_FP8_LINEAR_TYPES = (
    WeightOnlyFP8Linear,
    WeightOnlyFP8ColumnParallelLinear,
    WeightOnlyFP8MergedColumnParallelLinear,
    WeightOnlyFP8RowParallelLinear,
)
_BF16_LINEAR_TYPES = (
    ReplicatedLinear,
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)


def is_sm120_quack_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return is_sm120_188sm_quack_supported(
        idx, required_attrs=("gemm", "gemm_gated_out")
    )


def _extract_plain_bf16_weight(mod: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Return a plain contiguous single-GPU BF16 2-D weight, promoting
    storage-only FP8 weights once when safe."""
    if has_forward_hooks(mod):
        return None
    if getattr(mod, "bias", None) is not None:
        return None
    if getattr(mod, "tp_size", 1) != 1:
        return None

    if isinstance(mod, _FP8_LINEAR_TYPES):
        if getattr(mod, "enable_fused_w8a8", False):
            return None
        if not getattr(mod, "_fp8_dequant_decided", False):
            if torch.cuda.is_current_stream_capturing():
                return None
            _maybe_promote_fp8_weight(mod, x_dtype=x.dtype)
    elif isinstance(mod, _BF16_LINEAR_TYPES):
        if not isinstance(getattr(mod, "quant_method", None), UnquantizedLinearMethod):
            return None
    else:
        return None

    w = getattr(mod, "weight", None)
    if (
        w is None
        or type(w.data) is not torch.Tensor
        or not w.is_cuda
        or w.device != x.device
        or w.dtype is not torch.bfloat16
        or w.ndim != 2
        or not w.is_contiguous()
        or getattr(w, "_sglang_layerwise_offloaded", False)
    ):
        return None
    return w


def _should_use_quack_linear(role: str, m: int, n: int, k: int) -> bool:
    """Empirically gated SM120 188-SM dispatch predicates for Ideogram-4.6 shapes.

    Only routes (role, M, N, K) combinations where QuACK persistent BF16 GEMM
    beats cuBLAS on RTX PRO 6000 (SM120), avoiding regressions on shapes where
    cuBLAS selects a faster tile.
    """
    if role == "qkv" and n == 13824 and k == 4608:
        return (
            (256 <= m <= 1536)
            or (4160 <= m <= 4288)
            or (m == 4608)
            or (8192 <= m <= 32768)
        )
    if role == "o" and n == 4608 and k == 4608:
        return (
            (256 <= m <= 768)
            or (4160 <= m <= 4608)
            or (8192 <= m <= 8704)
            or (9472 <= m <= 32768)
        )
    if role == "w2" and n == 4608 and k == 12288:
        return (4096 <= m <= 4160) or (8192 <= m <= 8704) or (9472 <= m <= 32768)
    return False


def _input_ready(x: torch.Tensor) -> bool:
    return not (
        torch.compiler.is_compiling()
        or not x.is_cuda
        or x.dtype is not torch.bfloat16
        or x.ndim < 2
        or (torch.is_grad_enabled() and x.requires_grad)
        or (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") is not torch.bfloat16
        )
        or not request_allows_lossless()
        or not is_sm120_quack_supported(x.device)
    )


def try_sm120_quack_linear(
    mod: nn.Module, x: torch.Tensor, role: str
) -> torch.Tensor | None:
    """Execute a biasless BF16 linear via QuACK on SM120 when strictly faster."""
    if not _input_ready(x):
        return None

    w = _extract_plain_bf16_weight(mod, x)
    if w is None:
        return None

    x_2d = x.reshape(-1, x.shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    n, wk = w.shape
    if wk != k or not _should_use_quack_linear(role, m, n, k):
        return None

    out = run_sm120_quack_gemm(
        x_2d,
        w,
        None,
        m=m,
        n=n,
        k=k,
        activation=None,
        warmed=_SM120_QUACK_WARMED,
        key=("linear", m, n, k),
    )
    return None if out is None else out.view(*x.shape[:-1], n)


def get_packed_w13_for_quack(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Return a zero-extra-VRAM contiguous ``[2*H, D]`` view backing ``w1`` and ``w3``."""
    if (
        torch.compiler.is_compiling()
        or not x.is_cuda
        or x.dtype is not torch.bfloat16
        or x.ndim < 2
    ):
        return None

    w1 = _extract_plain_bf16_weight(mlp.w1, x)
    w3 = _extract_plain_bf16_weight(mlp.w3, x)
    if w1 is None or w3 is None or w1.shape != w3.shape:
        mlp._sm120_w13_packed = None
        return None

    packed = getattr(mlp, "_sm120_w13_packed", None)
    if (
        packed is not None
        and packed.device == x.device
        and packed.dtype is torch.bfloat16
        and packed.shape == (2 * w1.shape[0], w1.shape[1])
        and w1.data_ptr() == packed.data_ptr()
        and w3.data_ptr() == packed.data_ptr() + w1.nbytes
    ):
        return packed

    if torch.cuda.is_current_stream_capturing():
        return None

    # Share one contiguous [2*H, D] allocation between w1 and w3 so zero extra
    # parameter memory is retained and in-place weight updates stay coherent.
    packed = torch.cat((w1.detach(), w3.detach()), dim=0).contiguous()
    h = w1.shape[0]
    mlp.w1.weight.data = packed[:h]
    mlp.w3.weight.data = packed[h:]
    mlp._sm120_w13_packed = packed
    return packed


def try_sm120_quack_swiglu(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Fuse ``silu(x @ w1.T) * (x @ w3.T)`` via SM120 QuACK ``gemm_gated_out``."""
    if not _input_ready(x):
        return None

    w13 = get_packed_w13_for_quack(mlp, x)
    if w13 is None:
        return None

    x_2d = x.reshape(-1, x.shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    n_total, wk = w13.shape
    if (
        wk != k
        or n_total % 2 != 0
        or m < 64
        or m > 32768
        or n_total % 256 != 0
        or k % 128 != 0
    ):
        return None

    out = run_sm120_quack_swiglu(
        x_2d,
        w13,
        m=m,
        n_total=n_total,
        k=k,
        warmed=_SM120_QUACK_WARMED,
        key=("swiglu", m, n_total, k),
    )
    return None if out is None else out.view(*x.shape[:-1], n_total // 2)
