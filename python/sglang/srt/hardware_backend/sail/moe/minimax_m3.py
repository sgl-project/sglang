"""MiniMax M3 MegaMoE on SAIL with per-stream FP8 workspaces."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from sglang.srt.hardware_backend.sail.moe import mega_moe
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.models.minimax_m3 import MiniMaxM3MoE
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class SailMiniMaxM3MoE(MiniMaxM3MoE):
    def allocate_mega_moe_buffer(self):
        """Reserve the serving stream's workspace before KV sizing."""
        from sglang.srt.layers.moe.mega_moe import mega_moe_symm_buffer

        mega_moe.require_packed_experts(self.experts)
        return mega_moe_symm_buffer(
            self.experts,
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            top_k=self.config.num_experts_per_tok,
            activation=self.experts._minimax_activation,
        )

    def forward_mega_moe(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        residual: Optional[torch.Tensor] = None,
        next_norm: Optional[nn.Module] = None,
        next_attn_mxfp8_layout: Optional[str] = None,
    ):
        from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo

        mega_moe.require_packed_experts(self.experts)
        num_tokens = hidden_states.shape[0]
        mega_moe.validate_execution(self.experts)
        hidden_states, valid_rows = mega_moe.mask_fp8_input(
            self.experts, hidden_states, forward_batch.num_token_non_padded
        )
        # Overlap with the router and MegaMoE in any capture. Breakable capture
        # joins forked streams before each segment ends, so a break stays correct.
        fork_shared = (
            self.alt_stream is not None
            and self.shared_experts is not None
            and num_tokens > 0
            and get_is_capture_mode()
        )
        if fork_shared:
            self.alt_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.alt_stream):
                shared = self._forward_shared_experts(hidden_states)
        else:
            shared = self._forward_shared_experts(hidden_states) if num_tokens else None
        topk_ids = topk_weights = None
        if num_tokens:
            output = self.topk(
                hidden_states,
                self._compute_router_logits(hidden_states),
                num_token_non_padded=forward_batch.num_token_non_padded,
                expert_location_dispatch_info=(
                    ExpertLocationDispatchInfo.init_new(layer_id=self.layer_id)
                    if get_exec().moe.enable_eplb
                    else None
                ),
            )
            topk_ids, topk_weights = output.topk_ids, output.topk_weights
            if valid_rows is not None:
                topk_ids, topk_weights = mega_moe.mask_routes(
                    topk_ids, topk_weights, valid_rows
                )
        if self.trtllm_decode_with_mega_moe and forward_batch.forward_mode.is_decode():
            if not num_tokens:
                return hidden_states, None
            output = self._forward_trtllm_decode(hidden_states, topk_ids, topk_weights)
            return self._add_shared(output, shared, fork_shared), None
        output = mega_moe.run_mega_routed_experts(
            self.experts,
            hidden_states,
            topk_ids,
            topk_weights,
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            top_k=self.config.num_experts_per_tok,
            num_tokens=num_tokens,
            activation=self.experts._minimax_activation,
            activation_clamp=self.config.swiglu_limit,
            **(
                {"activation_alpha": self.config.swiglu_alpha}
                if self.experts._minimax_activation == "swigluoai"
                else {}
            ),
        )
        output = self._add_shared(output, shared, fork_shared)
        mega_moe.mask_output_(output, valid_rows)
        return output, None
