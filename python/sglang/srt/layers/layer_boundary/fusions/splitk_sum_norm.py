"""o_proj split-K sum handoff, consumed at the post-attention input norm
(SGLANG_OPT_SPLITK_SUM_ADD_RMSNORM, default off).

An attention whose o_proj takes the BF16 TGV split-K route hands its FP32
partials to the FFN input, whose one kernel sums them, adds the residual and
applies the post-attention RMSNorm. Every other consumer completes the handoff
with the unfused ``_splitk_sum`` first, as the o_proj itself would.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary.output import DeferredFinalize

logger = logging.getLogger(__name__)


class SplitKSumHandoff(DeferredFinalize, frozen=True):
    """``partials``: [split_k, T, H] FP32, the o_proj split-K partials whose
    in-order sum is its output."""

    partials: torch.Tensor

    @property
    def completion_group(self):
        # No collective completes it: only the carried norm fusion or complete().
        return None

    def complete(self) -> torch.Tensor:
        """The o_proj's own sum: ``_splitk_sum_kernel`` over the partials."""
        import triton

        from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
            _SPLITK_SUM_BLOCK,
            _splitk_sum_kernel,
        )

        split_k, num_tokens, hidden = self.partials.shape
        out = torch.empty(
            (num_tokens, hidden), dtype=torch.bfloat16, device=self.partials.device
        )
        numel = out.numel()
        _splitk_sum_kernel[(triton.cdiv(numel, _SPLITK_SUM_BLOCK),)](
            self.partials,
            out,
            numel,
            SPLIT_K=split_k,
            BLOCK=_SPLITK_SUM_BLOCK,
        )
        return out


def splitk_sum_handoff(o_proj, x: torch.Tensor, forward_batch) -> Optional[
    SplitKSumHandoff
]:
    """The handoff for ``o_proj(x)`` at decode, verify and draft extend, when the
    knob is on and the projection takes the TGV split-K route; else None (the
    caller runs ``o_proj`` as usual)."""
    if not envs.SGLANG_OPT_SPLITK_SUM_ADD_RMSNORM.get():
        return None
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()):
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    # The partials are this rank's whole output only without an attention TP / CP sum.
    if parallel.attn_tp_size != 1 or parallel.attn_cp_size != 1:
        return None
    from sglang.srt.layers.quantization.unquant import bf16_linear_splitk_partials

    partials = bf16_linear_splitk_partials(o_proj, x)
    if partials is None:
        return None
    return SplitKSumHandoff(partials)


def ffn_carried_fusions(plan) -> tuple:
    """The FFN input's candidates for a carried split-K sum handoff."""
    if not envs.SGLANG_OPT_SPLITK_SUM_ADD_RMSNORM.get():
        return ()
    return (functools.partial(_sum_add_norm, plan),)


def _sum_add_norm(plan, owed, residual, forward_batch, post_residual_addition):
    """Run the fused kernel; None (nothing touched) when it does not take the
    batch, so the handoff completes unfused and the ordinary add + norm runs."""
    if not isinstance(owed, SplitKSumHandoff):
        return None
    from sglang.kernels.ops.layernorm.splitk_add_rmsnorm import (
        can_use_splitk_add_rmsnorm,
        splitk_add_rmsnorm,
    )
    from sglang.srt.layers.layer_boundary.fusions.megamoe_epilogue import (
        _matches_fused_norm,
    )

    norm = plan.norm
    if not (
        post_residual_addition is None
        and _matches_fused_norm(norm)
        and can_use_splitk_add_rmsnorm(owed.partials, residual, norm.weight)
    ):
        _log_once("completed unfused: the norm or operands do not match it")
        return None
    split_k, _, hidden = owed.partials.shape
    _log_once(f"engaged hidden={hidden} split_k={split_k}")
    hidden_states = splitk_add_rmsnorm(
        owed.partials, residual, norm.weight, norm.variance_epsilon
    )
    return hidden_states, residual


@functools.cache
def _log_once(what: str) -> None:
    logger.info("SPLITK_SUM_ADD_RMSNORM %s", what)
