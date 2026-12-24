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

from sglang.kernels.plugin_kernels.amd.ops import require_op
from sglang.srt.layers.layer_boundary.residual.add_norm import NormQuantReadout
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_forward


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
    gemm = require_op("gemm.minimax_m31.mxfp8")

    if not gemm.preshuffle_mxfp8_weight_(w, s):
        raise ValueError("The MiniMax kernel rejected M3.1 MXFP8 QKV+index weights")
    # Warm all selection buckets through the supported prefill budget before
    # graph capture. The library deduplicates by shape, dtype and device.
    gemm.warmup_mxfp8_gemm_weight(w, s, 32768, torch.bfloat16)
    _report("packed and warmed")
    return True


def project(proj, x):
    gemm = require_op("gemm.minimax_m31.mxfp8")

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
            add_rmsnorm = require_op(
                "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144"
            ).add_rmsnorm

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


def gather_input(model, input_ids, batch):
    """Read a TP4 embedding shard, then feed layer 0 its normalized MXFP8 input."""
    embeds = model.get_input_embeddings()
    gather = getattr(embeds, "_m31_vocab_gather", None)
    rows = input_ids.numel()
    if (
        gather is None
        or not getattr(embeds, "_m31_vocab_gather_norm_warmed", False)
        or not 1 <= rows <= 2048
        or not (batch.forward_mode.is_decode() or batch.forward_mode.is_target_verify())
        or batch.can_run_tbo
        or batch.tbo_parent_token_range is not None
        or torch.compiler.is_compiling()
        or is_in_breakable_cuda_graph()
        or get_forward().sp_active
        or getattr(model.layers[0], "_is_layer_to_capture", False)
        or not getattr(
            model.layers[0].self_attn._fused_qkv_index, "_m31_akr_mxfp8", False
        )
    ):
        return None
    op = require_op("embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144")
    gemm = require_op("gemm.minimax_m31.mxfp8")
    norm = model.layers[0].input_layernorm
    tile = gemm.prequant_code_tile_rows(rows, 2560, 6144, torch.bfloat16)
    codes, scales, residual = op.vocab_gather_gemma_mxfp8(
        input_ids.reshape(-1).contiguous(),
        gather,
        norm.weight,
        norm.variance_epsilon,
        tile,
    )
    return AkrQkvInput(codes, scales, rows), residual
