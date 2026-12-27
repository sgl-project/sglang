"""Attention-DP decode boundary with no collective: the MoE's shared-expert add,
the residual add, the input norm and DeepGEMM's 1x128 FP8 quant of the attention
input in one rmsnorm launch."""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch

from sglang.kernels.ops.layernorm.norm import (
    can_use_rmsnorm_g128,
    can_use_rmsnorm_mxfp8_g32,
    fused_add_rmsnorm,
    fused_add_rmsnorm_g128,
    fused_add_rmsnorm_mxfp8_g32,
)
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import SharedExpertAdd
from sglang.srt.layers.layer_boundary.fusions.norm import fused_norm_gamma
from sglang.srt.layers.quantization.fp8_utils import attach_g128_input
from sglang.srt.layers.quantization.mxfp8_input import (
    Mxfp8SwizzledInput,
    attach_mxfp8_input,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)


class DpAddNormFusion:
    """One layer's attention-input fusion under attention DP; ``attn_input_fp8_min_rows``
    is set once qkv_a's weight scales are packed (above it qkv_a takes the FP8 input)."""

    def __init__(self, *, hidden_size: int) -> None:
        self.supported = can_use_rmsnorm_g128(
            hidden_size, torch.bfloat16
        ) or can_use_rmsnorm_mxfp8_g32(hidden_size, torch.bfloat16)
        self.attn_input_fp8_min_rows: Optional[int] = None
        self.attn_input_mxfp8: bool = False

    def attn_input_fusions(self, plan) -> tuple:
        return (partial(self._shared_add_norm, plan),)

    def ffn_input_fusions(self, plan) -> tuple:
        return ()

    def can_defer_all_reduce(self, plan, forward_batch: ForwardBatch) -> bool:
        return False

    def can_defer_finalize(self, plan, forward_batch: ForwardBatch) -> bool:
        mode = forward_batch.forward_mode
        if not (
            self.supported
            and not plan.terminal
            and (mode.is_decode() or mode.is_target_verify() or mode.is_extend())
            and not forward_batch.can_run_tbo
            and not is_in_breakable_cuda_graph()
        ):
            return False
        # Only an output already complete on this rank's rows (MegaMoE) may hand off:
        # a handoff skips the exit's own sum and scatter back to local rows.
        steps = plan.path_for(forward_batch)
        if steps.output.group is not None or steps.returns_over_dp:
            return False
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        return not is_batch_invariant_mode_enabled()

    def _shared_add_norm(
        self, plan, owed, residual, forward_batch, post_residual_addition
    ):
        if not isinstance(owed, SharedExpertAdd):
            return None
        hidden_states = owed.routed_output
        gamma = fused_norm_gamma(plan.norm)
        if (
            gamma is None
            or residual is None
            or any(
                t.dtype != torch.bfloat16 or not t.is_contiguous()
                for t in (hidden_states, owed.shared_output, residual, gamma)
            )
        ):
            return None
        if post_residual_addition is not None:
            residual = residual + post_residual_addition
        eps = plan.norm.variance_epsilon
        min_rows = self.attn_input_fp8_min_rows
        if self.attn_input_mxfp8 and hidden_states.shape[0] > 0:
            q, sf = fused_add_rmsnorm_mxfp8_g32(
                hidden_states, residual, gamma, eps, addend=owed.shared_output
            )
            attach_mxfp8_input(hidden_states, Mxfp8SwizzledInput(q, sf))
        elif min_rows is not None and hidden_states.shape[0] > min_rows:
            fp8 = fused_add_rmsnorm_g128(
                hidden_states, residual, gamma, eps, addend=owed.shared_output
            )
            attach_g128_input(hidden_states, fp8)
        else:
            fused_add_rmsnorm(
                hidden_states, residual, gamma, eps, addend=owed.shared_output
            )
        return hidden_states, residual
