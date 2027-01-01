# SPDX-License-Identifier: Apache-2.0
"""SM120 CuTe-DSL persistent GEMMs, strided direct-cat GELU, and gated residual for LongCat-Image.

In ``LongCatImageTransformer2DModel`` (10 double-stream + 20 single-stream
blocks, ``D = 3072``, ``FFN = 12288``, ``gelu_pytorch_tanh``):
1. Zero-copy strided TMA ``D`` direct-cat ``proj_mlp + GELU-tanh`` writes
   directly into ``cat_buf[..., attn_dim:]`` in ``_SingleTransformerBlock``.
2. Shared SM120 gated-residual epilogue fuses ``residual + gate * (x @ W.T + bias)``
   for double-stream ``to_out[0]`` / ``ff.net[2]`` and large-``M`` ``proj_out``.
3. Zero-extra-VRAM packed QKV shares one contiguous buffer across ``(to_q, to_k, to_v)``.
4. Fused double-stream ``Linear+Bias+GELU-tanh`` accelerates ``ff`` / ``ff_context``.

Gated under ``quality="lossless"`` / ``"high"`` via ``QualityGatedFusion``;
unmounted and 100% bit-exact untouched under ``quality="exact"``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites.sm120_quack_common import (
    QualityGatedFusion,
    is_biased_bf16_linear_eligible,
    is_capture_warmed,
    is_sm120_cuda,
    load_sm120_bias_gelu_residual_epilogues,
)
from sglang.srt.utils.custom_op import register_custom_op

_MIN_K = 2048
_MIN_N_QKV = 6144
_MIN_N_GELU = 8192
_MIN_N_RESIDUAL = 2048

_WARMED_KEYS: set[tuple[int, str, str, torch.dtype]] = set()
_load_quack_longcat_sm120 = load_sm120_bias_gelu_residual_epilogues


def _select_qkv_tag(m: int, k: int, n: int) -> str | None:
    """Select SM120 dispatch tag for packed QKV (``"cublas"`` or tile tag)."""
    if m < 2048 or k < _MIN_K or n < _MIN_N_QKV or k % 16 != 0 or n % 16 != 0:
        return None
    if m <= 4096:
        return "128x160"
    if m < 8192:
        return "cublas"
    return "128x192" if (m % 1024 == 0) else "128x192_sw"


def _select_gelu_tag(m: int, k: int, n: int) -> str | None:
    """Select empirically optimal SM120 tile config for Linear+Bias+GELU-tanh."""
    if m < 128 or k < _MIN_K or n < _MIN_N_GELU or k % 16 != 0 or n % 16 != 0:
        return None
    if m < 2048:
        return "128x160"
    if m <= 4096:
        return "128x192"
    if m < 8192:
        return "128x160"
    return "128x192_sw"


def _select_gated_residual_tag(m: int, k: int, n: int) -> str | None:
    """Select SM120 tile config for ``residual + gate * (x @ W.T + bias)``."""
    if m < 2048 or k < _MIN_K or n < _MIN_N_RESIDUAL or k % 16 != 0 or n % 16 != 0:
        return None
    if k <= 4096:
        return "128x192_sw" if m < 8192 else "128x192"
    if k <= 12288:
        return "128x192"
    # Single-stream proj_out (K=15360): CuTe-DSL wins on large-M (2048^2);
    # cuBLAS wins on 1024^2 (M=4608).
    return "128x160_sw" if m >= 8192 else None


def _linear_is_eligible(linear: Any, x: torch.Tensor) -> bool:
    return is_biased_bf16_linear_eligible(
        linear, x, backend_ready=_load_quack_longcat_sm120() is not None
    )


def _capture_guard_ok(
    device: torch.device, op_kind: str, tag: str, dtype: torch.dtype
) -> bool:
    if tag == "cublas":
        return True
    return is_capture_warmed(_WARMED_KEYS, (device.index or 0, op_kind, tag, dtype))


def _get_or_pack_qkv(
    to_q: nn.Module, to_k: nn.Module, to_v: nn.Module
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return shared contiguous ``(w_qkv, b_qkv)`` without duplicating VRAM."""
    from sglang.multimodal_gen.runtime.layers.linear import (
        pack_rows_into_one_buffer,
        rows_of_one_buffer,
    )

    weights = [to_q.weight, to_k.weight, to_v.weight]
    biases = [to_q.bias, to_k.bias, to_v.bias]
    w_packed = rows_of_one_buffer(weights)
    b_packed = rows_of_one_buffer(biases)
    if w_packed is not None and b_packed is not None:
        return w_packed, b_packed
    if torch.cuda.is_current_stream_capturing():
        return None
    pack_rows_into_one_buffer(weights)
    pack_rows_into_one_buffer(biases)
    w_packed = rows_of_one_buffer(weights)
    b_packed = rows_of_one_buffer(biases)
    if w_packed is None or b_packed is None:
        return None
    return w_packed, b_packed


def can_use_longcat_sm120_packed_qkv(
    to_q: Any, to_k: Any, to_v: Any, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not (
        _linear_is_eligible(to_q, x)
        and _linear_is_eligible(to_k, x)
        and _linear_is_eligible(to_v, x)
    ):
        return None
    k = to_q.weight.shape[1]
    n_q = to_q.weight.shape[0]
    if to_k.weight.shape != (n_q, k) or to_v.weight.shape != (n_q, k):
        return None
    m = x.numel() // x.shape[-1]
    tag = _select_qkv_tag(m, k, 3 * n_q)
    if tag is None or not _capture_guard_ok(x.device, "qkv", tag, x.dtype):
        return None
    return _get_or_pack_qkv(to_q, to_k, to_v)


def can_use_longcat_sm120_linear_gelu(linear: Any, x: torch.Tensor) -> bool:
    if not _linear_is_eligible(linear, x):
        return False
    m = x.numel() // x.shape[-1]
    n, k = linear.weight.shape
    tag = _select_gelu_tag(m, k, n)
    if tag is None:
        return False
    return _capture_guard_ok(x.device, "gelu", tag, x.dtype)


def can_use_longcat_sm120_linear_gelu_into_cat(
    linear: Any, x: torch.Tensor, attn_dim: int
) -> bool:
    if attn_dim <= 0 or attn_dim % 16 != 0:
        return False
    if not _linear_is_eligible(linear, x):
        return False
    m = x.numel() // x.shape[-1]
    n, k = linear.weight.shape
    tag = _select_gelu_tag(m, k, n)
    if tag is None:
        return False
    return _capture_guard_ok(x.device, "gelu_cat", tag, x.dtype)


def can_use_longcat_sm120_linear_gated_residual(
    linear: Any,
    x: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    if x.ndim != 3 or x.shape[0] != 1:
        return False
    if not _linear_is_eligible(linear, x):
        return False
    m = x.shape[1]
    n, k = linear.weight.shape
    if (
        residual.shape != (1, m, n)
        or residual.dtype != torch.bfloat16
        or residual.device != x.device
        or residual.requires_grad
        or not residual.reshape(m, n).is_contiguous()
    ):
        return False
    if (
        gate.dtype != torch.bfloat16
        or gate.device != x.device
        or gate.requires_grad
        or gate.numel() != n
    ):
        return False
    tag = _select_gated_residual_tag(m, k, n)
    if tag is None:
        return False
    return _capture_guard_ok(x.device, "gated_residual", tag, x.dtype)


def _longcat_sm120_bf16_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_longcat_sm120_bf16_linear",
    mutates_args=[],
    fake_impl=_longcat_sm120_bf16_linear_fake,
)
def longcat_sm120_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """SM120 packed QKV ``x @ weight.T + bias`` (CuTe-DSL or cuBLAS by M)."""
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_qkv_tag(m, k, n) or "128x192"
    if tag == "cublas":
        return F.linear(x2d, weight, bias).reshape((*x.shape[:-1], n))
    loaded = _load_quack_longcat_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 LongCat backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("longcat_sm120_bf16_linear requires an SM120 CUDA GPU")
    bias_d_epi, _, _, configs = loaded
    out = x.new_empty((m, n))
    bias_d_epi(
        x2d,
        weight.t(),
        None,
        out={"D": out},
        config=configs[tag],
        tuned=False,
        dynamic_scheduler=False,
        bias=bias.unsqueeze(0),
    )
    _WARMED_KEYS.add((x.device.index or 0, "qkv", tag, x.dtype))
    return out.reshape((*x.shape[:-1], n))


def _longcat_sm120_linear_gelu_tanh_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_longcat_sm120_linear_gelu_tanh",
    mutates_args=[],
    fake_impl=_longcat_sm120_linear_gelu_tanh_fake,
)
def longcat_sm120_linear_gelu_tanh(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL BF16 ``gelu_tanh(x @ weight.T + bias)``."""
    loaded = _load_quack_longcat_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 LongCat backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("longcat_sm120_linear_gelu_tanh requires an SM120 CUDA GPU")
    _, gelu_bias_d_epi, _, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_gelu_tag(m, k, n) or "128x192"
    out = x.new_empty((m, n))
    gelu_bias_d_epi(
        x2d,
        weight.t(),
        None,
        out={"D": out},
        config=configs[tag],
        tuned=False,
        dynamic_scheduler=False,
        bias=bias.unsqueeze(0),
    )
    _WARMED_KEYS.add((x.device.index or 0, "gelu", tag, x.dtype))
    return out.reshape((*x.shape[:-1], n))


def _longcat_sm120_linear_gelu_tanh_into_cat_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, attn_dim: int
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], attn_dim + weight.shape[0]))


@register_custom_op(
    op_name="diffusion_longcat_sm120_linear_gelu_tanh_into_cat",
    mutates_args=[],
    fake_impl=_longcat_sm120_linear_gelu_tanh_into_cat_fake,
)
def longcat_sm120_linear_gelu_tanh_into_cat(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    attn_dim: int,
) -> torch.Tensor:
    """Write ``gelu_tanh(x @ weight.T + bias)`` directly into ``cat_buf[..., attn_dim:]``."""
    loaded = _load_quack_longcat_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 LongCat backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError(
            "longcat_sm120_linear_gelu_tanh_into_cat requires an SM120 CUDA GPU"
        )
    _, gelu_bias_d_epi, _, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_gelu_tag(m, k, n) or "128x160"
    cat_buf = x.new_empty((m, attn_dim + n))
    gelu_bias_d_epi(
        x2d,
        weight.t(),
        None,
        out={"D": cat_buf[:, attn_dim:]},
        config=configs[tag],
        tuned=False,
        dynamic_scheduler=False,
        bias=bias.unsqueeze(0),
    )
    _WARMED_KEYS.add((x.device.index or 0, "gelu_cat", tag, x.dtype))
    return cat_buf.reshape((*x.shape[:-1], attn_dim + n))


def _longcat_sm120_linear_gated_residual_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    return residual.new_empty(residual.shape)


@register_custom_op(
    op_name="diffusion_longcat_sm120_linear_gated_residual",
    mutates_args=[],
    fake_impl=_longcat_sm120_linear_gated_residual_fake,
)
def longcat_sm120_linear_gated_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL ``residual + gate * (x @ weight.T + bias)``."""
    loaded = _load_quack_longcat_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 LongCat backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError(
            "longcat_sm120_linear_gated_residual requires an SM120 CUDA GPU"
        )
    _, _, gated_residual_bias_epi, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    res2d = residual.reshape(m, n)
    gate_row = gate.reshape(1, n).contiguous()
    tag = _select_gated_residual_tag(m, k, n) or "128x192"
    out = residual.new_empty((m, n))
    gated_residual_bias_epi(
        x2d,
        weight.t(),
        res2d,
        out={"D": out},
        config=configs[tag],
        tuned=False,
        dynamic_scheduler=False,
        bias=bias.unsqueeze(0),
        gate=gate_row,
    )
    _WARMED_KEYS.add((x.device.index or 0, "gated_residual", tag, x.dtype))
    return out.reshape(residual.shape)


def _reject_longcat_sm120_gemm_site(_module: nn.Module) -> str | None:
    if not is_sm120_cuda():
        return "requires SM120 CUDA GPU"
    if _load_quack_longcat_sm120() is None:
        return "quack SM120 backend unavailable"
    return None


LONGCAT_SM120_GEMM = QualityGatedFusion(
    name="longcat_sm120_gemm",
    marker_attr="_longcat_sm120_gemm_site",
    enabled_attr="_longcat_sm120_gemm_enabled",
    reject_reason=_reject_longcat_sm120_gemm_site,
)
