# SPDX-License-Identifier: Apache-2.0
"""SM120 CuTe-DSL fused Linear+SiTU and persistent BF16 GEMMs for MOSS-Image.

MOSS-Image blocks compute ``SiTU(hidden, gate)`` over a fused ``[hidden; gate]``
projection ``ffn_up_gate``::

    (4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))

followed by ``ffn_down``, alongside large bias-free ``qkv`` and ``o`` BF16
projections. On NVIDIA Blackwell SM120, fusing ``SiTU`` directly into a
persistent CuTe-DSL warp-MMA epilogue (``concat_layout=("B",)``,
``store_preact=False``) eliminates the ``[M, 2*N]`` intermediate allocation
and standalone activation launch while computing ``SiTU`` on FP32 GEMM
accumulators before a single BF16 round.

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
    is_unquantized_linear,
    load_sm120_gemm_configs,
    unwrap_lora_linear,
)
from sglang.srt.utils.custom_op import register_custom_op

_SITU_MIN_M = 1024
_SITU_LARGE_M = 6144
_LINEAR_MIN_M = 2048
_LINEAR_LARGE_M = 6144
_MIN_K = 1024
_MIN_N = 1024
_MIN_N2 = 2048

# Tracks (device_index, op_kind, config_tag, dtype) keys compiled eagerly so
# cold CUDA graph capture never triggers CuTe-DSL JIT compilation on a
# capturing stream.
_WARMED_KEYS: set[tuple[int, str, str, torch.dtype]] = set()
_VERDICTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@functools.lru_cache(maxsize=1)
def _load_quack_moss_sm120():
    """Lazily build SM120 CuTe-DSL SiTU + identity epilogues and configs."""
    configs = load_sm120_gemm_configs()
    if configs is None:
        return None
    try:
        import cutlass.cute as cute
        from cutlass import const_expr
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.activation import F32_or_F32x2, sigmoid, tanh
        from quack.epilogue import gemm_epilogue, pack, unpack
        from quack.epilogue.library import identity_epi
    except Exception:
        return None

    @dsl_user_op
    def _situ_act(
        hidden: F32_or_F32x2, gate: F32_or_F32x2, *, loc=None, ip=None
    ) -> F32_or_F32x2:
        # MOSS-Image ffn_up_gate weight is [hidden; gate]; concat_layout=("B",)
        # unpacks (hidden, gate) directly with zero weight repacking.
        if const_expr(not isinstance(hidden, tuple)):
            g = (4.0 * tanh(gate * 0.25, loc=loc, ip=ip)) * sigmoid(
                gate, loc=loc, ip=ip
            )
            h = 25.0 * tanh(hidden * 0.04, loc=loc, ip=ip)
            return g * h
        g_t = tanh(cute.arch.mul_packed_f32x2(gate, (0.25, 0.25)), loc=loc, ip=ip)
        g_s = sigmoid(gate, loc=loc, ip=ip)
        g = cute.arch.mul_packed_f32x2(cute.arch.mul_packed_f32x2(g_t, (4.0, 4.0)), g_s)
        h_t = tanh(cute.arch.mul_packed_f32x2(hidden, (0.04, 0.04)), loc=loc, ip=ip)
        h = cute.arch.mul_packed_f32x2(h_t, (25.0, 25.0))
        return cute.arch.mul_packed_f32x2(g, h)

    @gemm_epilogue(outputs=("mAuxOut",), mode="acc_pair")
    def _situ_epi(acc):
        hidden, gate = unpack(acc)
        return {"D": pack(hidden, gate), "mAuxOut": _situ_act(hidden, gate)}

    return _situ_epi, identity_epi, configs


def _select_situ_tag(m: int) -> str:
    return "128x192" if m >= _SITU_LARGE_M else "128x128_pp"


def _select_linear_tag(m: int, k: int, n: int) -> str:
    if m >= _LINEAR_LARGE_M:
        return "128x192" if n >= 6144 else "128x160"
    if k >= 6144:
        return "128x192_swap"
    if n >= 6144:
        return "128x160_swap"
    return "128x192"


def _moss_fused_linear_situ_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_moss_fused_linear_situ",
    mutates_args=[],
    fake_impl=_moss_fused_linear_situ_fake,
)
def moss_fused_linear_situ(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``SiTU(hidden, gate)`` for ``[hidden; gate] = x @ weight.T`` on SM120."""
    loaded = _load_quack_moss_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 MOSS-Image backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("moss_fused_linear_situ requires an SM120 CUDA GPU")
    situ_epi, _, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m = x2d.shape[0]
    n = weight.shape[0] // 2
    tag = _select_situ_tag(m)
    out = x.new_empty((m, n))
    situ_epi(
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
        _WARMED_KEYS.add((x.device.index, "situ", tag, x.dtype))
    return out.view(*x.shape[:-1], n)


def _moss_sm120_bf16_linear_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_moss_sm120_bf16_linear",
    mutates_args=[],
    fake_impl=_moss_sm120_bf16_linear_fake,
)
def moss_sm120_bf16_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Persistent SM120 CuTe-DSL BF16 ``x @ weight.T`` for MOSS-Image projections."""
    loaded = _load_quack_moss_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 MOSS-Image backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("moss_sm120_bf16_linear requires an SM120 CUDA GPU")
    _, identity_epi, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m, k = x2d.shape
    n = weight.shape[0]
    tag = _select_linear_tag(m, k, n)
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


def _linear_static_reject_reason(linear: Any, *, paired_n: bool) -> str | None:
    base, _ = unwrap_lora_linear(linear)
    if _load_quack_moss_sm120() is None:
        return "quack SM120 backend unavailable"
    if not is_unquantized_linear(base):
        return "quantized linear"
    if getattr(base, "bias", None) is not None:
        return "bias present"
    weight = getattr(base, "weight", None)
    if weight is None:
        return "missing weight"
    if weight.dtype != torch.bfloat16:
        return f"unsupported weight dtype {weight.dtype}"
    if not getattr(weight, "_sglang_layerwise_offloaded", False):
        if weight.dim() != 2:
            return "non-2D weight"
        out_f, in_f = weight.shape
        n_align = 31 if paired_n else 15
        if out_f == 0 or (out_f & n_align) != 0 or (in_f & 15) != 0:
            return f"unaligned weight shape ({out_f}, {in_f})"
    return None


def _input_independent_ok(linear: Any, *, paired_n: bool) -> bool:
    if not is_sm120_cuda():
        return False
    return _linear_static_reject_reason(linear, paired_n=paired_n) is None


def _can_use_impl(linear: Any, x: torch.Tensor, *, paired_n: bool) -> bool:
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.is_contiguous()
        and x.numel() > 0
        and is_sm120_cuda()
    ):
        return False
    base, lora_active = unwrap_lora_linear(linear)
    if lora_active:
        return False
    if has_forward_hooks(linear) or (base is not linear and has_forward_hooks(base)):
        return False
    weight = getattr(base, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.device != x.device
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or not weight.is_contiguous()
    ):
        return False
    out_f, in_f = weight.shape
    m = x.numel() // x.shape[-1]
    min_m = _SITU_MIN_M if paired_n else _LINEAR_MIN_M
    min_out = _MIN_N2 if paired_n else _MIN_N
    n_align = 31 if paired_n else 15
    if (
        x.shape[-1] != in_f
        or m < min_m
        or in_f < _MIN_K
        or out_f < min_out
        or (in_f & 15) != 0
        or (out_f & n_align) != 0
    ):
        return False
    op_kind = "situ" if paired_n else "linear"
    tag = _select_situ_tag(m) if paired_n else _select_linear_tag(m, in_f, out_f)
    if not is_capture_warmed(_WARMED_KEYS, (x.device.index, op_kind, tag, x.dtype)):
        return False
    if torch.compiler.is_compiling():
        return _input_independent_ok(linear, paired_n=paired_n)
    verdict = _VERDICTS.get(linear)
    if verdict is None:
        verdict = _VERDICTS[linear] = _input_independent_ok(linear, paired_n=paired_n)
    return verdict


def can_use_moss_linear_situ(linear: Any, x: torch.Tensor) -> bool:
    """Whether ``ffn_up_gate`` + ``SiTU`` may use the SM120 CuTe-DSL epilogue."""
    return _can_use_impl(linear, x, paired_n=True)


def can_use_moss_sm120_linear(linear: Any, x: torch.Tensor) -> bool:
    """Whether a bias-free BF16 MOSS projection may use SM120 CuTe-DSL GEMM."""
    return _can_use_impl(linear, x, paired_n=False)


def _site_reject_reason(site: nn.Module) -> str | None:
    proj = getattr(site, "proj", None)
    if proj is None or "ffn_up_gate" not in proj:
        return "missing MOSS proj.ffn_up_gate"
    return _linear_static_reject_reason(proj["ffn_up_gate"], paired_n=True)


MOSS_IMAGE_SM120_GEMM = LinearQualityGatedFusion(
    name="MOSS-Image SM120 CuTe-DSL SiTU+GEMM",
    marker_attr="_sgl_moss_sm120_gemm_marked",
    enabled_attr="_sgl_moss_sm120_gemm_enabled",
    verdicts=_VERDICTS,
    reject_reason=_site_reject_reason,
)
