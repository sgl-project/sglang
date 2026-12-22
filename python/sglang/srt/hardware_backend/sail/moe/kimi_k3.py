"""Kimi K3 MegaMoE on SAIL with a SiTU workspace and separate routed RMSNorm."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.moe import mega_moe
from sglang.srt.models.kimi_k3 import KimiK3MoE
from sglang.srt.runtime_context import get_parallel


class SailKimiK3MoE(KimiK3MoE):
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
        """Run three SAIL precisions, masking padded NaNs before and after dispatch."""
        num_tokens = routed_input.shape[0]
        routed_input, valid_rows = mega_moe.mask_input(routed_input, valid_token_count)
        topk_ids = topk_weights = None
        if num_tokens:
            topk_ids, topk_weights = mega_moe.mask_routes(
                topk_output.topk_ids.to(torch.int64),
                topk_output.topk_weights,
                valid_rows,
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
