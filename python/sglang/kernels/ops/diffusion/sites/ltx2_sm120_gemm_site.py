# SPDX-License-Identifier: Apache-2.0
"""SM120 CuTe-DSL persistent BF16 GEMM+Bias and Linear+GELU-tanh for LTX-2/LTX-2.3.

Across all 48 blocks of LTX-2 / LTX-2.3 video DiT (``M = 6144..18432``,
``D = 4096``, ``FFN = 16384``), large BF16 linear projections with bias
dominate total denoising latency. On NVIDIA Blackwell SM120, dispatching these
projections through empirically tuned persistent CuTe-DSL warp-MMA epilogues
(``linear_act_mod`` with FP32 accumulation and fused bias / ``gelu_tanh_approx``)
outperforms cuBLASLt while achieving equal or lower FP64-oracle RMS error.

Gated under ``quality="lossless"`` / ``"high"`` via ``QualityGatedFusion``;
unmounted and 100% bit-exact untouched for ``quality="exact"``.
"""

from __future__ import annotations

import functools
import weakref
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.sites.sm120_quack_common import (
    LinearQualityGatedFusion,
    has_forward_hooks,
    is_capture_warmed,
    is_sm120_cuda,
    is_tp_safe_linear,
    is_unquantized_linear,
    load_sm120_gemm_configs,
    unwrap_lora_linear,
)
from sglang.srt.utils.custom_op import register_custom_op

_MIN_M = 4096
_CFG_MID_LO = 8192
_CFG_MID_HI = 14336
_MIN_K = 2048
_MIN_N = 2048

_WARMED_KEYS: set[tuple[int, str, str, bool, torch.dtype]] = set()
_VERDICTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@functools.lru_cache(maxsize=1)
def _load_quack_ltx2_sm120():
    """Lazily load SM120 CuTe-DSL epilogue mods and pinned GemmConfigs."""
    configs = load_sm120_gemm_configs()
    if configs is None:
        return None
    try:
        from quack.epilogue.library import identity_epi, linear_act_mod
    except Exception:
        return None

    bias_mod = linear_act_mod(
        None, gated=False, has_c=False, has_rowvec=True, has_colvec=False
    )
    gelu_bias_mod = linear_act_mod(
        "gelu_tanh_approx",
        gated=False,
        has_c=False,
        has_rowvec=True,
        has_colvec=False,
    )
    gelu_nobias_mod = linear_act_mod(
        "gelu_tanh_approx",
        gated=False,
        has_c=False,
        has_rowvec=False,
        has_colvec=False,
    )
    return identity_epi, bias_mod, gelu_bias_mod, gelu_nobias_mod, configs


def _select_linear_tag(m: int, k: int, n: int) -> str | None:
    """Select empirically optimal SM120 tile config, or None to keep cuBLASLt."""
    if m < _MIN_M or k < _MIN_K or n < _MIN_N:
        return None
    if m < _CFG_MID_LO:
        # Non-CFG / distilled video (e.g., M=6144): cuBLASLt wins on wide-K ff.out.
        if k >= 8192:
            return None
        if n >= 8192:
            return "128x128"
        if n <= 2048:
            return "128x192_sw"
        if k <= 2048:
            return "128x160_pp"
        return "128x128_pp"
    if m <= _CFG_MID_HI:
        # Standard CFG video (e.g., 768x512x121f CFG M=12288): all 8 linear shapes win.
        if n >= 8192:
            return "128x192"
        if n <= 2048:
            return "128x128_pp"
        return "128x192_sw"
    # Large-M video (e.g., M=18432): cuBLASLt wins on wide-K ff.out.
    if k >= 8192:
        return None
    if n >= 8192:
        return "128x192_sw"
    if n <= 2048:
        return "128x160_sw"
    return "128x128_pp_sw"


def _select_gelu_tag(m: int, k: int, n: int) -> str | None:
    if m < _MIN_M or k < _MIN_K or n < 8192:
        return None
    if m < _CFG_MID_LO:
        return "128x192_sw"
    if m <= _CFG_MID_HI:
        return "128x192"
    return "128x128_pp"


def _ltx2_sm120_bf16_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_ltx2_sm120_bf16_linear",
    mutates_args=[],
    fake_impl=_ltx2_sm120_bf16_linear_fake,
)
def ltx2_sm120_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL BF16 ``x @ weight.T (+ bias)`` for LTX-2."""
    loaded = _load_quack_ltx2_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 LTX-2 backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("ltx2_sm120_bf16_linear requires an SM120 CUDA GPU")
    identity_epi, bias_mod, _, _, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_linear_tag(m, k, n) or "128x192"
    out = x.new_empty((m, n))
    if bias is not None:
        bias_mod(
            x2d,
            weight.t(),
            None,
            out={"mAuxOut": out},
            store_d=False,
            config=configs[tag],
            tuned=False,
            dynamic_scheduler=False,
            mRowVecBroadcast=bias.unsqueeze(0),
        )
    else:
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
        _WARMED_KEYS.add((x.device.index, "linear", tag, bias is not None, x.dtype))
    return out.view(*x.shape[:-1], n)


def _ltx2_sm120_linear_gelu_tanh_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_ltx2_sm120_linear_gelu_tanh",
    mutates_args=[],
    fake_impl=_ltx2_sm120_linear_gelu_tanh_fake,
)
def ltx2_sm120_linear_gelu_tanh(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL ``gelu_tanh(x @ weight.T + bias)`` for LTX-2."""
    loaded = _load_quack_ltx2_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 LTX-2 backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("ltx2_sm120_linear_gelu_tanh requires an SM120 CUDA GPU")
    _, _, gelu_bias_mod, gelu_nobias_mod, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_gelu_tag(m, k, n) or "128x192"
    out = x.new_empty((m, n))
    if bias is not None:
        gelu_bias_mod(
            x2d,
            weight.t(),
            None,
            out={"mAuxOut": out},
            store_d=False,
            config=configs[tag],
            tuned=False,
            dynamic_scheduler=False,
            mRowVecBroadcast=bias.unsqueeze(0),
        )
    else:
        gelu_nobias_mod(
            x2d,
            weight.t(),
            None,
            out={"mAuxOut": out},
            store_d=False,
            config=configs[tag],
            tuned=False,
            dynamic_scheduler=False,
        )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add((x.device.index, "gelu", tag, bias is not None, x.dtype))
    return out.view(*x.shape[:-1], n)


def _linear_static_reject_reason(linear: Any) -> str | None:
    base, _ = unwrap_lora_linear(linear)
    if _load_quack_ltx2_sm120() is None:
        return "quack SM120 LTX-2 backend unavailable"
    if not is_unquantized_linear(base):
        return "quantized linear"
    if not is_tp_safe_linear(base):
        return "multi-rank TP reduction/gather"
    weight = getattr(base, "weight", None)
    if weight is None:
        return "missing weight"
    if weight.dtype != torch.bfloat16:
        return f"unsupported weight dtype {weight.dtype}"
    bias = getattr(base, "bias", None)
    if bias is not None and bias.dtype != torch.bfloat16:
        return f"unsupported bias dtype {bias.dtype}"
    if not getattr(weight, "_sglang_layerwise_offloaded", False):
        if weight.dim() != 2:
            return "non-2D weight"
        n, k = weight.shape
        if n == 0 or (n & 31) != 0 or (k & 15) != 0:
            return f"unaligned weight shape ({n}, {k})"
    return None


def _input_independent_ok(linear: Any) -> bool:
    if not is_sm120_cuda():
        return False
    return _linear_static_reject_reason(linear) is None


def _check_tensors_and_tag(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    is_gelu: bool,
) -> bool:
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.is_contiguous()
        and x.numel() > 0
        and is_sm120_cuda()
        and weight.is_cuda
        and weight.device == x.device
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and weight.is_contiguous()
    ):
        return False
    n, k = weight.shape
    if x.shape[-1] != k or (k & 15) != 0 or (n & 31) != 0:
        return False
    if bias is not None and not (
        bias.is_cuda
        and bias.device == x.device
        and bias.dtype == torch.bfloat16
        and bias.dim() == 1
        and bias.shape[0] == n
        and bias.is_contiguous()
    ):
        return False
    m = x.numel() // k
    tag = _select_gelu_tag(m, k, n) if is_gelu else _select_linear_tag(m, k, n)
    if tag is None:
        return False
    op_kind = "gelu" if is_gelu else "linear"
    return is_capture_warmed(
        _WARMED_KEYS, (x.device.index, op_kind, tag, bias is not None, x.dtype)
    )


def _can_use_layer(linear: Any, x: torch.Tensor, *, is_gelu: bool) -> bool:
    if not is_sm120_cuda():
        return False
    base, lora_active = unwrap_lora_linear(linear)
    if lora_active:
        return False
    if has_forward_hooks(linear) or (base is not linear and has_forward_hooks(base)):
        return False
    weight = getattr(base, "weight", None)
    bias = getattr(base, "bias", None)
    if weight is None or not _check_tensors_and_tag(x, weight, bias, is_gelu=is_gelu):
        return False
    if torch.compiler.is_compiling():
        return _input_independent_ok(linear)
    verdict = _VERDICTS.get(linear)
    if verdict is None:
        verdict = _VERDICTS[linear] = _input_independent_ok(linear)
    return verdict


def can_use_ltx2_sm120_linear(linear: Any, x: torch.Tensor) -> bool:
    """Whether an LTX-2 linear module may use SM120 CuTe-DSL BF16 GEMM."""
    return _can_use_layer(linear, x, is_gelu=False)


def can_use_ltx2_sm120_linear_gelu(linear: Any, x: torch.Tensor) -> bool:
    """Whether an LTX-2 ``proj_in + GELU`` module may use SM120 CuTe-DSL."""
    return _can_use_layer(linear, x, is_gelu=True)


def can_use_ltx2_sm120_packed_linear(
    layers: tuple[nn.Module, ...],
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> bool:
    """Whether packed QKV / KV projections may use SM120 CuTe-DSL BF16 GEMM."""
    if not is_sm120_cuda() or _load_quack_ltx2_sm120() is None:
        return False
    for layer in layers:
        base, lora_active = unwrap_lora_linear(layer)
        if lora_active or not is_unquantized_linear(base) or not is_tp_safe_linear(base):
            return False
        if has_forward_hooks(layer) or (base is not layer and has_forward_hooks(base)):
            return False
    return _check_tensors_and_tag(x, weight, bias, is_gelu=False)


def _site_reject_reason(site: nn.Module) -> str | None:
    if _load_quack_ltx2_sm120() is None:
        return "quack SM120 LTX-2 backend unavailable"
    for attr in ("proj_in", "to_q"):
        layer = getattr(site, attr, None)
        if layer is not None:
            return _linear_static_reject_reason(layer)
    return "unsupported LTX-2 site"


LTX2_SM120_GEMM = LinearQualityGatedFusion(
    name="LTX-2 SM120 CuTe-DSL BF16 GEMM+GELU",
    marker_attr="_sgl_ltx2_sm120_gemm_marked",
    enabled_attr="_sgl_ltx2_sm120_gemm_enabled",
    verdicts=_VERDICTS,
    reject_reason=_site_reject_reason,
)
