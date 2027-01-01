# SPDX-License-Identifier: Apache-2.0
"""SM120 CuTe-DSL fused GeGLU (exact erf) and persistent BF16 GEMM site for ERNIE-Image.

On NVIDIA Blackwell SM120 GPUs, ERNIE-Image spends >93% of end-to-end latency
inside the 36-block single-stream DiT (D=4096, FFN=12288, exact-erf GeGLU).
This site provides two zero-flag SM120 CuTe-DSL (quack) kernels gated under
``QualityGatedFusion`` (``lossless`` tier):

1. ``ernie_image_sm120_linear_geglu``: custom packed ``f32x2`` CuTe-DSL
   ``@gemm_epilogue`` computing exact-erf ``0.5 * gate * (1 + erf(gate / sqrt(2))) * up``
   directly inside the FP32 GEMM epilogue with ``concat_layout=("B",)`` on the
   stock ``[24576, 4096]`` ``MergedColumnParallelLinear`` weight.
2. ``ernie_image_sm120_bf16_linear``: persistent SM120 BF16 GEMM for packed QKV
   (``[M, 4096] -> [M, 12288]``) and ``linear_fc2`` (``[M, 12288] -> [M, 4096]``)
   at ``M < 8192``, preserving cuBLAS on large-M shapes.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.sites.sm120_quack_common import (
    QualityGatedFusion,
    has_forward_hooks,
    is_capture_warmed,
    is_sm120_cuda,
    is_unquantized_linear,
    load_sm120_gemm_configs,
    unwrap_lora_linear,
)
from sglang.srt.utils.custom_op import register_custom_op

ERNIE_IMAGE_SM120_GEMM = QualityGatedFusion(
    name="ERNIE-Image SM120 CuTe-DSL GeGLU and persistent BF16 GEMMs",
    marker_attr="_ernie_image_sm120_gemm_site",
    enabled_attr="_ernie_image_sm120_gemm_enabled",
)

_MIN_M = 512
_LARGE_M_THRESHOLD = 8192
_WARMED_KEYS: set[tuple[int, str, str, torch.dtype]] = set()


@functools.lru_cache(maxsize=1)
def _load_quack_ernie_sm120() -> tuple[Any, Any, dict[str, Any]] | None:
    configs = load_sm120_gemm_configs()
    if configs is None:
        return None
    try:
        import cutlass.cute as cute
        from cutlass import const_expr
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.activation import F32_or_F32x2
        from quack.epilogue import gemm_epilogue, pack, unpack
        from quack.epilogue.library import identity_epi
    except Exception:
        return None

    inv_sqrt_2 = 1.0 / math.sqrt(2.0)

    @dsl_user_op
    def _geglu_erf_act(
        gate: F32_or_F32x2, up: F32_or_F32x2, *, loc=None, ip=None
    ) -> F32_or_F32x2:
        if const_expr(not isinstance(gate, tuple)):
            u = cute.math.erf(gate * inv_sqrt_2, fastmath=True, loc=loc, ip=ip)
            return (gate * (0.5 + 0.5 * u)) * up
        g_scaled = cute.arch.mul_packed_f32x2(gate, (inv_sqrt_2, inv_sqrt_2))
        u = (
            cute.math.erf(g_scaled[0], fastmath=True, loc=loc, ip=ip),
            cute.math.erf(g_scaled[1], fastmath=True, loc=loc, ip=ip),
        )
        cdf = cute.arch.fma_packed_f32x2(u, (0.5, 0.5), (0.5, 0.5))
        gelu_g = cute.arch.mul_packed_f32x2(gate, cdf)
        return cute.arch.mul_packed_f32x2(gelu_g, up)

    @gemm_epilogue(outputs=("mAuxOut",), mode="acc_pair")
    def _geglu_erf_epi(acc):
        gate, up = unpack(acc)
        return {"D": pack(gate, up), "mAuxOut": _geglu_erf_act(gate, up)}

    return _geglu_erf_epi, identity_epi, configs


def _select_geglu_tag(m: int) -> str:
    return "128x192" if m >= _LARGE_M_THRESHOLD else "128x128_pp"


def _select_linear_tag(m: int, k: int, n: int) -> str | None:
    if m >= _LARGE_M_THRESHOLD:
        return None
    if n >= 8192:
        return "128x160_swap"
    if k >= 8192:
        return "128x192_swap"
    return None


def _is_plain_unquantized_linear(
    linear: nn.Module,
    expected_types: tuple[type[nn.Module], ...],
) -> bool:
    base, lora_active = unwrap_lora_linear(linear)
    if lora_active or base is not linear:
        return False
    return (
        type(linear) in expected_types
        and getattr(linear, "tp_size", 1) == 1
        and is_unquantized_linear(linear)
        and getattr(linear, "bias", None) is None
        and not has_forward_hooks(linear)
        and getattr(linear, "weight", None) is not None
    )


def _common_tensor_guard(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if (
        not is_sm120_cuda()
        or _load_quack_ernie_sm120() is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or weight.ndim != 2
        or x.ndim < 2
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or torch.compiler.is_compiling()
    ):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return False
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    return m >= _MIN_M and k == weight.shape[1] and k % 128 == 0


def can_use_ernie_image_sm120_geglu(linear: nn.Module, x: torch.Tensor) -> bool:
    """Return whether ``linear`` + exact-erf GeGLU can run on SM120 CuTe-DSL."""
    from sglang.multimodal_gen.runtime.layers.linear import MergedColumnParallelLinear

    if not _is_plain_unquantized_linear(linear, (MergedColumnParallelLinear,)):
        return False
    weight = linear.weight
    if not _common_tensor_guard(x, weight):
        return False
    n2 = weight.shape[0]
    if n2 % 256 != 0:
        return False
    m = x.numel() // x.shape[-1]
    tag = _select_geglu_tag(m)
    return is_capture_warmed(_WARMED_KEYS, (x.device.index, "geglu", tag, x.dtype))


def can_use_ernie_image_sm120_linear(linear: nn.Module, x: torch.Tensor) -> bool:
    """Return whether ``linear`` (e.g. ``linear_fc2``) can run on SM120 CuTe-DSL."""
    from sglang.multimodal_gen.runtime.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )

    if not _is_plain_unquantized_linear(
        linear, (RowParallelLinear, ColumnParallelLinear)
    ):
        return False
    weight = linear.weight
    if not _common_tensor_guard(x, weight):
        return False
    n = weight.shape[0]
    if n % 128 != 0:
        return False
    m = x.numel() // x.shape[-1]
    tag = _select_linear_tag(m, weight.shape[1], n)
    if tag is None:
        return False
    return is_capture_warmed(_WARMED_KEYS, (x.device.index, "linear", tag, x.dtype))


def can_use_ernie_image_sm120_packed_qkv(
    to_q: nn.Module,
    to_k: nn.Module,
    to_v: nn.Module,
    x: torch.Tensor,
) -> bool:
    """Return whether ``(to_q, to_k, to_v)`` can run as one packed SM120 GEMM."""
    from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear

    layers = (to_q, to_k, to_v)
    if not all(
        _is_plain_unquantized_linear(layer, (ColumnParallelLinear,)) for layer in layers
    ):
        return False
    w0 = to_q.weight
    if not all(
        layer.weight.shape == w0.shape and layer.weight.device == w0.device
        for layer in layers[1:]
    ):
        return False
    if not _common_tensor_guard(x, w0):
        return False
    n_total = 3 * w0.shape[0]
    if n_total % 128 != 0:
        return False
    m = x.numel() // x.shape[-1]
    tag = _select_linear_tag(m, w0.shape[1], n_total)
    if tag is None:
        return False
    return is_capture_warmed(_WARMED_KEYS, (x.device.index, "linear", tag, x.dtype))


def get_packed_ernie_qkv_weight(
    to_q: nn.Module,
    to_k: nn.Module,
    to_v: nn.Module,
) -> torch.Tensor | None:
    """Return a shared ``[3 * H, K]`` weight view for ``(to_q, to_k, to_v)``."""
    from sglang.multimodal_gen.runtime.layers.linear import (
        pack_rows_into_one_buffer,
        rows_of_one_buffer,
    )

    weights = [to_q.weight, to_k.weight, to_v.weight]
    packed = rows_of_one_buffer(weights)
    if packed is not None:
        return packed
    if torch.cuda.is_current_stream_capturing():
        return None
    pack_rows_into_one_buffer(weights)
    return rows_of_one_buffer(weights)


def _ernie_image_sm120_linear_geglu_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_ernie_image_sm120_linear_geglu",
    mutates_args=[],
    fake_impl=_ernie_image_sm120_linear_geglu_fake,
)
def ernie_image_sm120_linear_geglu(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Fused ``F.gelu(gate) * up`` for ``[gate; up] = x @ weight.T`` on SM120."""
    loaded = _load_quack_ernie_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 ERNIE-Image backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("ernie_image_sm120_linear_geglu requires an SM120 CUDA GPU")
    geglu_epi, _, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m = x2d.shape[0]
    n = weight.shape[0] // 2
    tag = _select_geglu_tag(m)
    out = x.new_empty((m, n))
    geglu_epi(
        x2d,
        weight.t(),
        None,
        out={"mAuxOut": out},
        store_d=False,
        config=configs[tag],
        tuned=False,
        dynamic_scheduler=False,
        concat_layout=("B",),
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add((x.device.index, "geglu", tag, x.dtype))
    return out.view(*x.shape[:-1], n)


def _ernie_image_sm120_bf16_linear_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_ernie_image_sm120_bf16_linear",
    mutates_args=[],
    fake_impl=_ernie_image_sm120_bf16_linear_fake,
)
def ernie_image_sm120_bf16_linear(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL BF16 ``x @ weight.T`` for ERNIE-Image projections."""
    loaded = _load_quack_ernie_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 ERNIE-Image backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("ernie_image_sm120_bf16_linear requires an SM120 CUDA GPU")
    _, identity_epi, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_linear_tag(m, k, n) or "128x160_swap"
    out = x.new_empty((m, n))
    identity_epi(
        x2d,
        weight.t(),
        None,
        out={"D": out},
        config=configs[tag],
        tuned=False,
        dynamic_scheduler=False,
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add((x.device.index, "linear", tag, x.dtype))
    return out.view(*x.shape[:-1], n)
