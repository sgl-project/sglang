from sys import float_info
from typing import Any, List

import torch

from sglang.srt.dllm.algorithm.base import DllmAlgorithm
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def _non_mask_argmax(logits: torch.Tensor, mask_id: int) -> torch.Tensor:
    """Greedy emittable token, retaining argmax's lowest-index tie break."""
    vocab_size = logits.shape[-1]
    if not 0 <= mask_id < vocab_size:
        return logits.argmax(dim=-1)
    if vocab_size == 1:
        raise ValueError("PrefixBudget requires an emittable token in the vocabulary")
    if mask_id == 0:
        return logits[..., 1:].argmax(dim=-1) + 1
    if mask_id == vocab_size - 1:
        return logits[..., :-1].argmax(dim=-1)

    # Exclude the mask from selection without changing logits or cloning the vocabulary.
    left_value, left_id = logits[..., :mask_id].max(dim=-1)
    right_value, right_id = logits[..., mask_id + 1 :].max(dim=-1)
    return torch.where(left_value >= right_value, left_id, right_id + mask_id + 1)


class PrefixBudget(DllmAlgorithm):
    """Reveal a left-to-right prefix under a cumulative uncertainty budget in nats."""

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        settings = config.algorithm_config
        self.cost_mode = settings.get("cost_mode", "joint")
        if self.cost_mode not in ("joint", "entropy"):
            raise ValueError("PrefixBudget cost_mode must be 'joint' or 'entropy'")
        budget = settings.get("budget")
        if type(budget) not in (int, float) or not 0 <= budget <= float_info.max:
            raise ValueError(
                "PrefixBudget budget must be a finite nonnegative number in nats"
            )
        self.budget = float(budget)

    @torch.no_grad()
    def step(
        self, forward_batch: ForwardBatch, full_logits: torch.Tensor, states: List[Any]
    ) -> List[bool]:
        ids = forward_batch.input_ids.view(forward_batch.batch_size, self.block_size)
        writable = ids == self.mask_id
        if forward_batch.dllm_prompt_mask is not None:
            writable &= ~forward_batch.dllm_prompt_mask
        positions = torch.arange(self.block_size, device=ids.device)
        frontier = torch.where(writable, positions, self.block_size).amin(
            dim=1, keepdim=True
        )

        logits = full_logits.view(*ids.shape, full_logits.shape[-1])
        tokens = _non_mask_argmax(logits, self.mask_id)
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        if self.cost_mode == "joint":
            log_probs = logits.log_softmax(dim=-1, dtype=dtype)
            cost = -log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        else:
            probs = logits.softmax(dim=-1, dtype=dtype)
            # entr(0) is zero; reuse the full-vocabulary probability buffer.
            torch.special.entr(probs, out=probs)
            cost = probs.sum(dim=-1)

        cost.masked_fill_(~writable, 0)
        prefix_cost = cost.cumsum(dim=1, dtype=torch.float64)
        commit = writable & ((prefix_cost <= self.budget) | (positions == frontier))
        ids.copy_(torch.where(commit, tokens, ids))
        # A subsequent forward persists the final tokens in KV before this row can emit.
        return (frontier.squeeze(1) == self.block_size).tolist()


Algorithm = PrefixBudget
