# SPDX-License-Identifier: Apache-2.0
"""SM120 CuTe-DSL split QKV + fused SwiGLU + zero-copy addmm for FLUX.2 single-stream blocks.

FLUX.2 single-stream blocks (``Flux2ParallelSelfAttention``) pack QKV and the
SwiGLU gate/up projection into a single ``to_qkv_mlp_proj`` linear
(``[3*D + 2*M_mlp, D]``). On NVIDIA Blackwell SM120, splitting
``to_qkv_mlp_proj.weight`` into zero-copy contiguous views ``w_qkv = w[:3*D]``
and ``w_mlp = w[3*D:]`` enables:
1. Fused persistent CuTe-DSL SwiGLU (``quack.gemm_gated``, ``concat_layout=("B",)``,
   ``store_preact=False``) computing SwiGLU on FP32 accumulators before a single
   BF16 round with zero ``[B, S, 2*M_mlp]`` HBM intermediate.
2. Tighter ``3*D`` row stride for QKV (SM120 CuTe-DSL persistent GEMM at
   large ``M >= 8192`` and cuBLASLt for smaller ``M``).
3. Zero-copy strided ``to_out`` accumulation via ``F.linear(attn_out, w_out[:, :D])``
   followed by in-place ``torch.addmm(..., mlp_post, w_out[:, D:].t())``.

Gated under ``quality="lossless"`` / ``"high"`` via ``QualityGatedFusion``;
unmounted and 100% bit-exact untouched for ``quality="exact"``.
"""

from __future__ import annotations

import functools
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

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

_MIN_M = 1024
_LARGE_M = 4096
_QKV_QUACK_MIN_M = 8192
_MIN_K = 1024
_MIN_MLP_DIM = 1024

_WARMED_KEYS: set[tuple[int, str, str, torch.dtype]] = set()
_VERDICTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@functools.lru_cache(maxsize=1)
def _load_quack_flux2_sm120():
    """Return ``(gemm_gated, identity_epi, configs)`` or ``None`` if unavailable."""
    configs = load_sm120_gemm_configs()
    if configs is None:
        return None
    try:
        from quack.epilogue.library import identity_epi
        from quack.gemm_interface import gemm_gated
    except Exception:
        return None
    return gemm_gated, identity_epi, configs


def _select_swiglu_tag(m: int) -> str:
    return "128x192" if m >= _LARGE_M else "128x128_pp"


def _flux2_sm120_single_stream_in_fake(
    x: torch.Tensor,
    weight_in: torch.Tensor,
    qkv_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    mlp_dim = (weight_in.shape[0] - qkv_dim) // 2
    qkv = x.new_empty((*x.shape[:-1], qkv_dim))
    mlp_post = x.new_empty((x.numel() // x.shape[-1], mlp_dim))
    return qkv, mlp_post


@register_custom_op(
    op_name="diffusion_flux2_sm120_single_stream_in",
    mutates_args=[],
    fake_impl=_flux2_sm120_single_stream_in_fake,
)
def flux2_sm120_single_stream_in(
    x: torch.Tensor,
    weight_in: torch.Tensor,
    qkv_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(qkv, swiglu(mlp))`` from packed ``to_qkv_mlp_proj`` weight on SM120."""
    loaded = _load_quack_flux2_sm120()
    if loaded is None:
        raise RuntimeError("quack SM120 FLUX.2 backend is unavailable")
    if not is_sm120_cuda():
        raise RuntimeError("flux2_sm120_single_stream_in requires an SM120 CUDA GPU")
    gemm_gated, identity_epi, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m = x2d.shape[0]
    w_qkv = weight_in[:qkv_dim]
    w_mlp = weight_in[qkv_dim:]

    if m >= _QKV_QUACK_MIN_M:
        qkv2d = x.new_empty((m, qkv_dim))
        identity_epi(
            x2d,
            w_qkv.t(),
            None,
            out={"D": qkv2d},
            config=configs["128x192"],
            tuned=False,
            dynamic_scheduler=False,
        )
        if not torch.cuda.is_current_stream_capturing():
            _WARMED_KEYS.add((x.device.index, "qkv", "128x192", x.dtype))
    else:
        qkv2d = F.linear(x2d, w_qkv)

    tag = _select_swiglu_tag(m)
    _, mlp_post = gemm_gated(
        x2d,
        w_mlp.t(),
        activation="swiglu",
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
        config=configs[tag],
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add((x.device.index, "swiglu", tag, x.dtype))
    return qkv2d.view(*x.shape[:-1], qkv_dim), mlp_post


def flux2_sm120_single_stream_out(
    attn_out: torch.Tensor,
    mlp_post: torch.Tensor,
    weight_out: torch.Tensor,
    bias_out: torch.Tensor | None,
    attn_dim: int,
) -> torch.Tensor:
    """Zero-copy ``attn_out @ w_attn.T + mlp_post @ w_mlp.T (+ bias)``."""
    out2d = F.linear(attn_out.reshape(-1, attn_dim), weight_out[:, :attn_dim], bias_out)
    torch.addmm(
        out2d, mlp_post, weight_out[:, attn_dim:].t(), beta=1.0, alpha=1.0, out=out2d
    )
    return out2d.view(*attn_out.shape[:-1], weight_out.shape[0])


def _static_reject_reason(site: nn.Module) -> str | None:
    if _load_quack_flux2_sm120() is None:
        return "quack SM120 backend unavailable"
    if getattr(site, "tp_size", 1) != 1:
        return "multi-rank TP unsupported"
    if getattr(site, "mlp_mult_factor", 2) != 2:
        return "non-SwiGLU mlp_mult_factor"
    proj_in = getattr(site, "to_qkv_mlp_proj", None)
    proj_out = getattr(site, "to_out", None)
    if proj_in is None or proj_out is None:
        return "missing single-stream projections"
    base_in, _ = unwrap_lora_linear(proj_in)
    base_out, _ = unwrap_lora_linear(proj_out)
    if not (is_unquantized_linear(base_in) and is_unquantized_linear(base_out)):
        return "quantized linear"
    if getattr(base_in, "bias", None) is not None:
        return "input projection bias present"
    w_in = getattr(base_in, "weight", None)
    w_out = getattr(base_out, "weight", None)
    if w_in is None or w_out is None:
        return "missing weight"
    if w_in.dtype != torch.bfloat16 or w_out.dtype != torch.bfloat16:
        return "non-BF16 weight"
    return None


def _input_independent_ok(site: nn.Module) -> bool:
    if not is_sm120_cuda():
        return False
    return _static_reject_reason(site) is None


def can_use_flux2_sm120_single_stream(site: nn.Module, x: torch.Tensor) -> bool:
    """Whether ``Flux2ParallelSelfAttention`` may run the SM120 split SwiGLU path."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.is_contiguous()
        and x.numel() > 0
        and is_sm120_cuda()
    ):
        return False
    proj_in = site.to_qkv_mlp_proj
    proj_out = site.to_out
    base_in, lora_in = unwrap_lora_linear(proj_in)
    base_out, lora_out = unwrap_lora_linear(proj_out)
    if lora_in or lora_out:
        return False
    if (
        has_forward_hooks(proj_in)
        or has_forward_hooks(base_in)
        or has_forward_hooks(proj_out)
        or has_forward_hooks(base_out)
    ):
        return False
    w_in = getattr(base_in, "weight", None)
    w_out = getattr(base_out, "weight", None)
    if (
        w_in is None
        or w_out is None
        or not (w_in.is_cuda and w_out.is_cuda)
        or w_in.device != x.device
        or w_out.device != x.device
        or w_in.dtype != torch.bfloat16
        or w_out.dtype != torch.bfloat16
        or w_in.dim() != 2
        or w_out.dim() != 2
        or not (w_in.is_contiguous() and w_out.is_contiguous())
    ):
        return False
    k = x.shape[-1]
    m = x.numel() // k
    qkv_dim = 3 * site.local_inner_dim
    mlp_dim = site.local_mlp_hidden_dim
    if (
        w_in.shape != (qkv_dim + 2 * mlp_dim, k)
        or w_out.shape[1] != site.local_inner_dim + mlp_dim
        or m < _MIN_M
        or k < _MIN_K
        or mlp_dim < _MIN_MLP_DIM
        or (k & 15) != 0
        or (qkv_dim & 15) != 0
        or ((2 * mlp_dim) & 31) != 0
    ):
        return False
    tag = _select_swiglu_tag(m)
    if not is_capture_warmed(_WARMED_KEYS, (x.device.index, "swiglu", tag, x.dtype)):
        return False
    if m >= _QKV_QUACK_MIN_M and not is_capture_warmed(
        _WARMED_KEYS, (x.device.index, "qkv", "128x192", x.dtype)
    ):
        return False
    if torch.compiler.is_compiling():
        return _input_independent_ok(site)
    verdict = _VERDICTS.get(site)
    if verdict is None:
        verdict = _VERDICTS[site] = _input_independent_ok(site)
    return verdict


FLUX2_SM120_SINGLE_STREAM = LinearQualityGatedFusion(
    name="FLUX.2 SM120 split single-stream SwiGLU",
    marker_attr="_sgl_flux2_sm120_single_stream_marked",
    enabled_attr="_sgl_flux2_sm120_single_stream_enabled",
    verdicts=_VERDICTS,
    reject_reason=_static_reject_reason,
)
