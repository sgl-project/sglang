# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 TP4 target QKV + index projection on gfx950 amd-kernels.

Keep this MXFP8 path independent of the [128,128] block FP8 path. The GEMM
and add+norm producer must agree on the code layout even for partial tiles.
"""
from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import NamedTuple

import torch

from sglang.srt.layers.layer_boundary.residual.add_norm import NormQuantReadout
from sglang.srt.layers.layernorm import GemmaRMSNorm


class AkrQkvInput(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor
    # The tiled code shape can include padding. Carry the true row count.
    rows: int


@functools.cache
def _report(route: str):
    logging.getLogger(__name__).info("M3.1 gfx950 MXFP8 QKV+index %s", route)


def prepare(proj) -> bool:
    """Run once, before converting to block FP8. No fallback after packing."""
    w, s = proj.weight.data, proj.weight_scale_inv.data
    if (
        proj.orig_dtype != torch.bfloat16
        or tuple(proj.logical_widths) != (2304, 256)
        or tuple(w.shape) != (2560, 6144)
        or tuple(s.shape) != (2560, 192)
        or w.dtype != torch.float8_e4m3fn
        or s.dtype != torch.uint8
        or not w.is_cuda
        or w.device != s.device
        or not w.is_contiguous()
        or not s.is_contiguous()
    ):
        return False
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    gemm = _require_amd_op("gemm.common.mxfp8")

    if not gemm.preshuffle_mxfp8_weight_(w, s):
        raise ValueError("amd-kernels rejected M3.1 MXFP8 QKV+index weights")
    # Warm all selection buckets through the supported prefill budget before
    # graph capture. The library deduplicates by shape, dtype and device.
    gemm.warmup_mxfp8_gemm_weight(w, s, 32768, torch.bfloat16)
    _report("packed and warmed")
    return True


def project(proj, x):
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    gemm = _require_amd_op("gemm.common.mxfp8")

    w, s = proj.weight, proj.weight_scale_inv
    if isinstance(x, AkrQkvInput):
        _report("consuming fused Gemma norm codes")
        return gemm.mxfp8_gemm_prequant(x.codes, x.scales, w, s, torch.bfloat16, x.rows)
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
        raise ValueError("M3.1 MXFP8 QKV expects BF16 or its own packed codes")
    _report("consuming BF16")
    return gemm.mxfp8_linear(x, w, s, torch.bfloat16)


@dataclass(frozen=True)
class AkrQkvReadout(NormQuantReadout):
    """Preserve the regular readout when no compatible add can be fused."""

    attention: object = None

    def update_and_read(
        self,
        update,
        hidden_states,
        residual,
        norm,
        quant_format="",
        post_residual_addition=None,
    ):
        proj = self.attention._fused_qkv_index
        if (
            getattr(proj, "_m31_akr_mxfp8", False)
            and not quant_format
            and update.is_plain_add
            and residual is not None
            and post_residual_addition is None
            and isinstance(norm, GemmaRMSNorm)
            and hidden_states.shape[0] > 0
        ):
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            add_rmsnorm = _require_amd_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144").add_rmsnorm

            if add_rmsnorm.add_rmsnorm_ok(hidden_states, residual, norm.weight):
                q, scales, res = add_rmsnorm.gemma_add_rmsnorm_mxfp8_for(
                    hidden_states,
                    residual,
                    norm.weight,
                    norm.variance_epsilon,
                    proj.weight,
                )
                return AkrQkvInput(q, scales, hidden_states.shape[0]), res
        return super().update_and_read(
            update, hidden_states, residual, norm, quant_format, post_residual_addition
        )
