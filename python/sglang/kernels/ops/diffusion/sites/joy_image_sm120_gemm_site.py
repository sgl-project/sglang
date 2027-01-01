# SPDX-License-Identifier: Apache-2.0
"""SM120 CuTe-DSL persistent BF16 GEMMs, GELU-tanh, and gated residual for JoyImage.

In ``JoyImageEditTransformer3DModel`` (40 ``MMDoubleStreamBlock`` layers,
``D = 4096``, ``FFN = 16384``):
1. ``img_attn_proj`` (``[4096, 4096]``) and ``img_mlp.fc_out`` (``[4096, 16384]``)
   followed by ``residual + gate * (x @ W.T + bias)`` are fused into the shared
   SM120 CuTe-DSL gated-residual epilogue.
2. ``img_mlp.fc_in`` and ``txt_mlp.fc_in`` (``[16384, 4096]``) with
   ``gelu_pytorch_tanh`` use the fused SM120 GELU-tanh epilogue.
3. ``img_attn_qkv`` and ``txt_attn_qkv`` (``[12288, 4096]``) use the persistent
   SM120 bias epilogue writing directly to TMA output ``D``.

Gated under ``quality="lossless"`` / ``"high"`` via ``QualityGatedFusion``;
unmounted and 100% bit-exact untouched under ``quality="exact"``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.sites.sm120_quack_common import (
    QualityGatedFusion,
    has_forward_hooks,
    is_biased_bf16_linear_eligible,
    is_capture_warmed,
    is_sm120_cuda,
    load_sm120_bias_gelu_residual_epilogues,
)
from sglang.srt.utils.custom_op import register_custom_op

_MIN_K = 2048
_MIN_N_QKV = 8192
_MIN_N_GELU = 8192
_MIN_N_RESIDUAL = 2048

_WARMED_KEYS: set[tuple[int, str, str, torch.dtype]] = set()
_load_quack_joy_image_sm120 = load_sm120_bias_gelu_residual_epilogues


def _select_qkv_tag(m: int, k: int, n: int) -> str | None:
    """Select empirically optimal SM120 tile config for QKV bias GEMM."""
    if m < 256 or k < _MIN_K or n < _MIN_N_QKV or k % 16 != 0 or n % 16 != 0:
        return None
    if m < 2048:
        return "128x160" if (m % 128 != 0) else "128x192"
    return "128x192"


def _select_gelu_tag(m: int, k: int, n: int) -> str | None:
    """Select empirically optimal SM120 tile config for Linear+Bias+GELU-tanh."""
    if m < 128 or k < _MIN_K or n < _MIN_N_GELU or k % 16 != 0 or n % 16 != 0:
        return None
    if m < 1024:
        return "128x192"
    if m < 2048:
        return "128x160_sw" if (m % 128 != 0) else "128x128_pp"
    if m <= 8192:
        return "128x128_pp"
    return "128x192"


def _select_gated_residual_tag(m: int, k: int, n: int) -> str | None:
    """Select SM120 tile config for ``residual + gate * (x @ W.T + bias)``."""
    if k < _MIN_K or n < _MIN_N_RESIDUAL or k % 16 != 0 or n % 16 != 0:
        return None
    if k <= 8192:
        return "128x128_pp" if m >= 2048 else None
    return "128x128_pp" if m >= 8192 else None


def _linear_is_eligible(linear: Any, x: torch.Tensor) -> bool:
    return is_biased_bf16_linear_eligible(
        linear, x, backend_ready=_load_quack_joy_image_sm120() is not None
    )


def can_use_joy_image_sm120_linear(linear: Any, x: torch.Tensor) -> bool:
    if not _linear_is_eligible(linear, x):
        return False
    m = x.numel() // x.shape[-1]
    n, k = linear.weight.shape
    tag = _select_qkv_tag(m, k, n)
    if tag is None:
        return False
    return is_capture_warmed(_WARMED_KEYS, (x.device.index or 0, "qkv", tag, x.dtype))


def can_use_joy_image_sm120_linear_gelu(mlp: Any, x: torch.Tensor) -> bool:
    if not isinstance(mlp, nn.Module) or has_forward_hooks(mlp, include_global=True):
        return False
    act = getattr(mlp, "act", None)
    if not isinstance(act, nn.GELU) or act.approximate != "tanh":
        return False
    fc_in = getattr(mlp, "fc_in", None)
    if not _linear_is_eligible(fc_in, x):
        return False
    m = x.numel() // x.shape[-1]
    n, k = fc_in.weight.shape
    tag = _select_gelu_tag(m, k, n)
    if tag is None:
        return False
    return is_capture_warmed(_WARMED_KEYS, (x.device.index or 0, "gelu", tag, x.dtype))


def can_use_joy_image_sm120_linear_gated_residual(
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
    return is_capture_warmed(
        _WARMED_KEYS, (x.device.index or 0, "gated_residual", tag, x.dtype)
    )


def _joy_image_sm120_bf16_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_joy_image_sm120_bf16_linear",
    mutates_args=[],
    fake_impl=_joy_image_sm120_bf16_linear_fake,
)
def joy_image_sm120_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL BF16 ``x @ weight.T + bias`` writing directly to D."""
    loaded = _load_quack_joy_image_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 JoyImage backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("joy_image_sm120_bf16_linear requires an SM120 CUDA GPU")
    bias_d_epi, _, _, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_qkv_tag(m, k, n) or "128x192"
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


def _joy_image_sm120_linear_gelu_tanh_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_joy_image_sm120_linear_gelu_tanh",
    mutates_args=[],
    fake_impl=_joy_image_sm120_linear_gelu_tanh_fake,
)
def joy_image_sm120_linear_gelu_tanh(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL BF16 ``gelu_tanh(x @ weight.T + bias)``."""
    loaded = _load_quack_joy_image_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 JoyImage backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError(
            "joy_image_sm120_linear_gelu_tanh requires an SM120 CUDA GPU"
        )
    _, gelu_bias_d_epi, _, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_gelu_tag(m, k, n) or "128x128_pp"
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


def _joy_image_sm120_linear_gated_residual_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    return residual.new_empty(residual.shape)


@register_custom_op(
    op_name="diffusion_joy_image_sm120_linear_gated_residual",
    mutates_args=[],
    fake_impl=_joy_image_sm120_linear_gated_residual_fake,
)
def joy_image_sm120_linear_gated_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL ``residual + gate * (x @ weight.T + bias)``."""
    loaded = _load_quack_joy_image_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 JoyImage backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError(
            "joy_image_sm120_linear_gated_residual requires an SM120 CUDA GPU"
        )
    _, _, gated_residual_bias_epi, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    res2d = residual.reshape(m, n)
    gate_row = gate.reshape(1, n).contiguous()
    tag = _select_gated_residual_tag(m, k, n) or "128x128_pp"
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


def _reject_joy_image_sm120_gemm_site(_module: nn.Module) -> str | None:
    if not is_sm120_cuda():
        return "requires SM120 CUDA GPU"
    if _load_quack_joy_image_sm120() is None:
        return "quack SM120 backend unavailable"
    return None


JOY_IMAGE_SM120_GEMM = QualityGatedFusion(
    name="joy_image_sm120_gemm",
    marker_attr="_joy_image_sm120_gemm_site",
    enabled_attr="_joy_image_sm120_gemm_enabled",
    reject_reason=_reject_joy_image_sm120_gemm_site,
)
