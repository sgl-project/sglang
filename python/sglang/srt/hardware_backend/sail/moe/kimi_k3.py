"""Kimi K3 MegaMoE on SAIL with a SiTU workspace and separate routed RMSNorm."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.moe import mega_moe
from sglang.srt.models.kimi_k3 import KimiK3MoE
from sglang.srt.runtime_context import get_parallel


class SailKimiK3MoE(KimiK3MoE):
    def __init__(self, *args, shared_experts_stream=None, **kwargs):
        super().__init__(*args, shared_experts_stream=shared_experts_stream, **kwargs)
        # Reuse the decoder's spare stream for any shared TP subgroup. The
        # default fast path only covers the attention-TP multicast group.
        self._shared_comm_stream = shared_experts_stream

    def _merge_front_weights(self) -> None:
        # MegaMoE uses the ordinary TopK padding contract on every batch.
        if not self._use_mega_moe:
            super()._merge_front_weights()

    def _forward_unfused(
        self,
        hidden_states: torch.Tensor,
        *,
        prefix_sum: Optional[torch.Tensor],
        valid_token_count: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Overlap the unmerged SiTU front, shared TP collectives and latent tail."""
        comm = self._shared_comm_stream if self._shared_experts_tp_comm else None
        if not (
            self._use_mega_moe
            and self._sbo_shared_overlap
            and not self._shared_serial
            and hidden_states.shape[0] > 0
            and (self._shared_experts_tp1 or comm is not None)
        ):
            return super()._forward_unfused(
                hidden_states,
                prefix_sum=prefix_sum,
                valid_token_count=valid_token_count,
            )

        current = torch.cuda.current_stream()
        side = self.alt_stream
        shared_input = hidden_states
        if comm is not None:
            comm.wait_stream(current)
            with torch.cuda.stream(comm):
                shared_input = self._gather_shared_expert_inputs(hidden_states)

        side.wait_stream(current)
        with torch.cuda.stream(side):
            topk = self.topk(
                hidden_states,
                self.gate(hidden_states),
                num_token_non_padded=valid_token_count,
            )
        routed_input, _ = self.routed_expert_down_proj(hidden_states)
        current.wait_stream(side)
        if comm is not None:
            # The whole-grid MegaMoE launch cannot co-run with a collective.
            current.wait_stream(comm)

        side.wait_stream(current)
        with torch.cuda.stream(side):
            shared_output = self._shared_mlp(shared_input)
        if comm is not None:
            # Release cross-stream buffers by ordering reuse, not record_stream:
            # eager prefill can otherwise retain all layers' gathered activations.
            comm.wait_stream(side)
        routed = self._forward_mega_experts(
            routed_input, topk, valid_token_count=valid_token_count
        )
        if comm is not None:
            side.wait_stream(current)
            with torch.cuda.stream(side):
                shared_output = self._reduce_scatter_shared_experts(
                    shared_output, hidden_states
                )

        out, _ = self.routed_expert_up_proj(self._reduce_latent(routed))
        current.wait_stream(side)
        out = KimiK3MoE._add3(self, out, shared_output, prefix_sum)
        side.wait_stream(current)
        return out

    def allocate_mega_moe_buffer(self):
        # Prefill CP already reserves this during weight loading. Other SAIL
        # recipes reserve it in the runner's pre-KV buffer pass.
        if not self._use_mega_moe:
            return None
        mega_moe.require_packed_experts(self.experts)
        if get_parallel().attn_cp_size == 1:
            return self._mega_moe_buffer()
        return None

    def _can_fuse_mega_moe_norm(self) -> bool:
        # The SAIL SiTU kernel returns unnormalized rows.
        return False

    def _mega_moe_buffer(self):
        return mega_moe._get_mega_moe_symm_buffer(
            get_parallel().moe_ep_group.device_group,
            num_experts=self.experts.num_experts,
            num_max_tokens_per_rank=envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(),
            num_topk=self._mega_top_k,
            hidden=self.moe_hidden_size,
            intermediate_hidden=self._mega_intermediate_size,
            mma_type=mega_moe._mega_moe_mma_type(self.experts),
            activation="situ",
        )

    def _forward_mega_experts(
        self,
        routed_input: torch.Tensor,
        topk_output,
        *,
        valid_token_count: Optional[torch.Tensor] = None,
        fuse_norm: bool = False,
    ) -> torch.Tensor:
        assert not fuse_norm, "SAIL SiTU returns unnormalized rows"
        num_tokens = routed_input.shape[0]
        topk_ids = topk_weights = valid_rows = None
        if num_tokens:
            topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
            # Keep NaN padding out of the pre-dispatch quantization scales.
            # A partially routed token still needs its original activations.
            valid_rows = (topk_ids >= 0).any(dim=1)
            if valid_token_count is not None:
                valid_rows &= (
                    torch.arange(num_tokens, device=routed_input.device)
                    < valid_token_count
                )
            routed_input = routed_input.masked_fill(~valid_rows[:, None], 0)
            topk_ids, topk_weights = mega_moe.mask_routes(
                topk_ids, topk_weights, valid_rows
            )
        y = mega_moe.run_mega_routed_experts(
            self.experts,
            routed_input,
            topk_ids,
            topk_weights,
            hidden_size=self.moe_hidden_size,
            intermediate_size=self._mega_intermediate_size,
            top_k=self._mega_top_k,
            num_tokens=num_tokens,
            activation="situ",
            buf=self._mega_moe_buffer(),
        )
        mega_moe.mask_output_(y, valid_rows)
        if not self.experts.should_fuse_routed_scaling_factor_in_topk:
            if (
                self.routed_scaling_factor is not None
                and self.routed_scaling_factor != 1.0
            ):
                y.mul_(self.routed_scaling_factor)
        return y
