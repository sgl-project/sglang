# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 TP4 target QKV + index projection on gfx950.

Keep this MXFP8 path independent of the [128,128] block FP8 path. The GEMM
and add+norm producer must agree on the code layout even for partial tiles.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import NamedTuple

import torch

from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono
from sglang.srt.layers.layer_boundary.residual.add_norm import NormQuantReadout
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_forward

logger = logging.getLogger(__name__)


class MXFP8QKVInput(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor
    # The tiled code shape can include padding. Carry the true row count.
    rows: int


def prepare(proj):
    """Let the original quantization method handle incompatible checkpoint layouts."""
    widths = tuple(proj.logical_widths)
    if (
        proj.orig_dtype != torch.bfloat16
        or widths != (2304, 256)
        or proj.weight.shape != (2560, 6144)
    ):
        logger.warning_once(
            "Keeping the checkpoint QKV method for dtype=%s, widths=%s, weight=%s",
            proj.orig_dtype,
            widths,
            tuple(proj.weight.shape),
        )
        return None
    # This is the last point at which the unmodified checkpoint is available.
    linear = mono.optional(
        "mxfp8_linear",
        proj.weight.data,
        proj.weight_scale_inv.data,
        max_rows=32768,
        inplace=True,
    )
    if linear is not None:
        linear.warm_up()
    return linear


@dataclass(frozen=True)
class MXFP8QKVReadout(NormQuantReadout):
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
            getattr(proj, "_m31_linear", None) is not None
            and not quant_format
            and update.is_plain_add
            and residual is not None
            and post_residual_addition is None
            and isinstance(norm, GemmaRMSNorm)
            and hidden_states.shape[0] > 0
        ):
            result = proj._m31_linear.add_norm(
                hidden_states, residual, norm.weight, norm.variance_epsilon
            )
            if result is not None:
                q, scales, res = result
                return MXFP8QKVInput(q, scales, hidden_states.shape[0]), res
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
        or getattr(model.layers[0].self_attn._fused_qkv_index, "_m31_linear", None)
        is None
    ):
        return None
    first = model.layers[0]
    norm = first.input_layernorm
    codes, scales, residual = gather.normalized(
        input_ids.reshape(-1).contiguous(),
        norm.weight,
        norm.variance_epsilon,
        first.self_attn._fused_qkv_index._m31_linear,
    )
    return MXFP8QKVInput(codes, scales, rows), residual
