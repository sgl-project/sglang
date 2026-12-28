"""MiniMax M3 MegaMoE on SAIL with per-stream FP8 workspaces."""

from __future__ import annotations

from functools import partial

from sglang.srt.hardware_backend.sail.moe import mega_moe
from sglang.srt.models.minimax_m3 import MiniMaxM3MoE


class SailMiniMaxM3MoE(MiniMaxM3MoE):
    # SAIL DeepGEMM manages the SM budget for all streams itself.
    _shared_overlap_reserved_sms = 0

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

    def forward_mega_moe(self, hidden_states, forward_batch, **kwargs):
        mega_moe.require_packed_experts(self.experts)
        mega_moe.validate_execution(self.experts)
        hidden_states, valid_rows = mega_moe.prepare_mega_moe_input(
            self.experts, hidden_states, forward_batch
        )
        if valid_rows is None:
            return super().forward_mega_moe(hidden_states, forward_batch, **kwargs)

        output, residual = super().forward_mega_moe(
            hidden_states,
            forward_batch,
            mask_routes=partial(mega_moe.mask_routes, valid_rows=valid_rows),
            **kwargs,
        )
        mega_moe.mask_output_(output, valid_rows)
        return output, residual
