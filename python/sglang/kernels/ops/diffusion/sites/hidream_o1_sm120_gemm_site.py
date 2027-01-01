# SPDX-License-Identifier: Apache-2.0
"""SM120 CuTe-DSL fused Linear+SwiGLU and persistent BF16 GEMMs for HiDream-O1-Image.

Across all 36 decoder layers of HiDream-O1-Image (``hidden_size = 4096``,
``intermediate_size = 12288``, ``Q = 4096``, ``K = V = 1024``, ``bias = False``),
dispatching ``gate_up_proj + SiluAndMul`` directly from the checkpoint's stacked
``[gate; up]`` weight (``concat_layout=("B",)``) through persistent CuTe-DSL
``gemm_gated(activation="swiglu", store_preact=False)`` eliminates the
``[M, 24576]`` intermediate HBM round-trip and computes gating in FP32.
Persistent SM120 ``identity_epi`` kernels further accelerate ``qkv_proj``,
``down_proj``, and ``o_proj`` on empirically winning shapes.

Gated under ``quality="lossless"`` / ``"high"`` via ``QualityGatedFusion``;
unmounted and 100% bit-exact untouched for ``quality="exact"``.
"""

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.sites.sm120_quack_common import (
    QualityGatedFusion,
    has_forward_hooks,
    is_capture_warmed,
    is_sm120_cuda,
    is_tp_safe_linear,
    is_unquantized_linear,
    load_sm120_gemm_configs,
    unwrap_lora_linear,
)
from sglang.srt.utils.custom_op import register_custom_op

_MIN_SWIGLU_M = 1024
_MIN_SWIGLU_K = 1024
_MIN_SWIGLU_N = 1024
_MIN_LINEAR_M = 1024
_MIN_LINEAR_K = 2048
_MIN_LINEAR_N = 2048

_WARMED_KEYS: set[tuple[int, str, str, torch.dtype]] = set()
_is_sm12x_cuda = is_sm120_cuda


@functools.lru_cache(maxsize=1)
def _load_quack_hidream_sm120():
    """Lazily load SM120 CuTe-DSL SwiGLU/identity interfaces and GemmConfigs."""
    configs = load_sm120_gemm_configs()
    if configs is None:
        return None
    try:
        import quack.gemm_interface as qgi
        from quack.epilogue.library import identity_epi
    except Exception:
        return None
    return qgi.gemm_gated, identity_epi, configs


def _select_swiglu_tag(m: int, k: int, n_out: int) -> str | None:
    """Select empirically optimal SM120 SwiGLU tile config, or None."""
    if m < _MIN_SWIGLU_M or k < _MIN_SWIGLU_K or n_out < _MIN_SWIGLU_N:
        return None
    if m < 2048:
        return "128x160"
    if m < 3072:
        return "128x128"
    return "128x192"


def _select_linear_tag(m: int, k: int, n: int) -> str | None:
    """Select empirically winning SM120 plain BF16 GEMM tile config, or None."""
    if m < _MIN_LINEAR_M or k < _MIN_LINEAR_K or n < _MIN_LINEAR_N:
        return None
    # Wide-K down_proj (e.g. 12288 -> 4096).
    if k >= 8192:
        if m < 1536 or m > 6144:
            return None
        if m < 3072:
            return "128x192"
        if m < 3840:
            return "128x160_sw"
        if m < 4096:
            return None
        return "128x192_sw"
    # Wide-N qkv_proj (e.g. 4096 -> 6144).
    if n > k:
        if m < 1536:
            return "128x160_sw"
        if m < 3840:
            return "128x192"
        if m < 4096:
            return None
        if m < 4256:
            return "128x160_sw"
        if m <= 6144:
            return "128x192_sw"
        return "128x128"
    # Square o_proj (e.g. 4096 -> 4096).
    if m < 1536:
        return None
    if m < 3072:
        return "128x192"
    if m < 3840:
        return "128x160_sw"
    if m <= 6144:
        return "128x192"
    return "128x160"


def _hidream_o1_sm120_linear_swiglu_fake(
    x: torch.Tensor, packed_weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], packed_weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_hidream_o1_sm120_linear_swiglu",
    mutates_args=[],
    fake_impl=_hidream_o1_sm120_linear_swiglu_fake,
)
def hidream_o1_sm120_linear_swiglu(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL ``silu(x @ w_gate.T) * (x @ w_up.T)``."""
    loaded = _load_quack_hidream_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 HiDream-O1 backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("hidream_o1_sm120_linear_swiglu requires an SM120 CUDA GPU")
    gemm_gated, _, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    m, k = x2d.shape
    n_out = packed_weight.shape[0] // 2
    tag = _select_swiglu_tag(m, k, n_out) or "128x192"
    out = x.new_empty((m, n_out))
    gemm_gated(
        x2d,
        packed_weight.t(),
        activation="swiglu",
        postact_out=out,
        store_preact=False,
        dynamic_scheduler=False,
        tuned=False,
        config=configs[tag],
        concat_layout=("B",),
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add((x.device.index, "swiglu", tag, x.dtype))
    return out.view(*x.shape[:-1], n_out)


def _hidream_o1_sm120_bf16_linear_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_hidream_o1_sm120_bf16_linear",
    mutates_args=[],
    fake_impl=_hidream_o1_sm120_bf16_linear_fake,
)
def hidream_o1_sm120_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL BF16 ``x @ weight.T`` for HiDream-O1-Image."""
    loaded = _load_quack_hidream_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 HiDream-O1 backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("hidream_o1_sm120_bf16_linear requires an SM120 CUDA GPU")
    _, identity_epi, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_linear_tag(m, k, n) or "128x192"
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


def _is_plain_bf16_linear(linear: nn.Module, *, allow_tp_reduce: bool) -> bool:
    base, lora_active = unwrap_lora_linear(linear)
    if lora_active:
        return False
    if has_forward_hooks(linear, include_global=True) or (
        base is not linear and has_forward_hooks(base, include_global=True)
    ):
        return False
    if getattr(base, "bias", None) is not None:
        return False
    if not is_tp_safe_linear(base, allow_tp_reduce=allow_tp_reduce):
        return False
    if not is_unquantized_linear(base):
        return False
    weight = getattr(base, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.dtype is torch.bfloat16
        and weight.ndim == 2
        and weight.is_contiguous()
    )


def can_use_hidream_o1_sm120_swiglu(
    gate_up_proj: nn.Module, act_fn: nn.Module, x: torch.Tensor
) -> bool:
    """Return True when ``gate_up_proj + SiluAndMul`` can dispatch to SM120 CuTe-DSL."""
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not is_sm120_cuda()
        or _load_quack_hidream_sm120() is None
    ):
        return False
    if not (x.is_cuda and x.dtype is torch.bfloat16 and x.ndim >= 2):
        return False
    if type(act_fn).__name__ != "SiluAndMul" or has_forward_hooks(
        act_fn, include_global=True
    ):
        return False
    if not _is_plain_bf16_linear(gate_up_proj, allow_tp_reduce=True):
        return False
    weight = gate_up_proj.weight
    if weight.shape[0] % 2 != 0 or weight.shape[1] != x.shape[-1]:
        return False
    m = x.numel() // x.shape[-1]
    k = weight.shape[1]
    n_out = weight.shape[0] // 2
    tag = _select_swiglu_tag(m, k, n_out)
    if tag is None:
        return False
    return is_capture_warmed(_WARMED_KEYS, (x.device.index, "swiglu", tag, x.dtype))


def can_use_hidream_o1_sm120_linear(linear: nn.Module, x: torch.Tensor) -> bool:
    """Return True when a biasless HiDream-O1 BF16 projection can run on SM120 CuTe-DSL."""
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not is_sm120_cuda()
        or _load_quack_hidream_sm120() is None
    ):
        return False
    if not (x.is_cuda and x.dtype is torch.bfloat16 and x.ndim >= 2):
        return False
    if not _is_plain_bf16_linear(linear, allow_tp_reduce=False):
        return False
    weight = linear.weight
    if weight.shape[1] != x.shape[-1]:
        return False
    m = x.numel() // x.shape[-1]
    k = weight.shape[1]
    n = weight.shape[0]
    tag = _select_linear_tag(m, k, n)
    if tag is None:
        return False
    return is_capture_warmed(_WARMED_KEYS, (x.device.index, "linear", tag, x.dtype))


def _reject_reason(site: nn.Module) -> str | None:
    del site
    if not is_sm120_cuda():
        return "not SM120 CUDA"
    if _load_quack_hidream_sm120() is None:
        return "quack SM120 backend unavailable"
    return None


HIDREAM_O1_SM120_GEMM = QualityGatedFusion(
    name="hidream_o1_sm120_gemm",
    marker_attr="_hidream_o1_sm120_gemm_site",
    enabled_attr="_hidream_o1_sm120_gemm_enabled",
    reject_reason=_reject_reason,
)
