from __future__ import annotations

from typing import Optional, Tuple

import torch


class PPSpecRelayTable:
    """Pool-indexed PP draft-tree relay table; column 0 of tokens_buf is the bonus token."""

    def __init__(
        self,
        *,
        req_pool_size: int,
        num_draft_tokens: int,
        num_steps: int,
        topk: int,
        device: torch.device | str,
    ) -> None:
        self.device = device
        parent_width = topk * (num_steps - 1) + 1 if num_steps > 1 else 0
        top_scores_width = num_draft_tokens - 1

        self.tokens_buf = torch.zeros(
            (req_pool_size, num_draft_tokens), dtype=torch.int64, device=device
        )
        self._chain_parents = torch.arange(
            -1, parent_width - 1, dtype=torch.long, device=device
        )
        self._chain_top_scores = torch.arange(
            top_scores_width, dtype=torch.long, device=device
        )
        self.parents_buf = self._chain_parents.unsqueeze(0).repeat(req_pool_size, 1)
        self.top_scores_buf = self._chain_top_scores.unsqueeze(0).repeat(
            req_pool_size, 1
        )

    def stash_degenerate(
        self, req_pool_indices: torch.Tensor, bonus_tokens: torch.Tensor
    ) -> None:
        if req_pool_indices.shape[0] == 0:
            return
        idx = req_pool_indices.to(device=self.device, dtype=torch.long)
        self.tokens_buf[idx] = 0
        self.tokens_buf[idx, 0] = bonus_tokens.to(device=self.device, dtype=torch.int64)
        self.parents_buf[idx] = self._chain_parents
        self.top_scores_buf[idx] = self._chain_top_scores

    def stash_tree(
        self,
        req_pool_indices: torch.Tensor,
        tokens: torch.Tensor,
        parents: Optional[torch.Tensor],
        top_scores: Optional[torch.Tensor],
    ) -> None:
        if req_pool_indices.shape[0] == 0:
            return
        idx = req_pool_indices.to(device=self.device, dtype=torch.long)
        self.tokens_buf[idx] = tokens.to(device=self.device, dtype=torch.int64)
        if parents is None or top_scores is None:
            self.parents_buf[idx] = self._chain_parents
            self.top_scores_buf[idx] = self._chain_top_scores
            return
        assert (
            parents.shape[1] == self.parents_buf.shape[1]
            and top_scores.shape[1] == self.top_scores_buf.shape[1]
        ), (
            f"PP spec tree width mismatch: got ({parents.shape[1]}, "
            f"{top_scores.shape[1]}), expected "
            f"({self.parents_buf.shape[1]}, {self.top_scores_buf.shape[1]})"
        )
        self.parents_buf[idx] = parents.to(device=self.device, dtype=torch.long)
        self.top_scores_buf[idx] = top_scores.to(device=self.device, dtype=torch.long)

    def gather(
        self, req_pool_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = req_pool_indices.to(device=self.device, dtype=torch.long)
        tree_rows = self.tokens_buf[idx]
        bonus_tokens = tree_rows[:, 0].contiguous()
        draft_tokens = tree_rows[:, 1:].contiguous()
        parent_list = self.parents_buf[idx]
        top_scores_index = self.top_scores_buf[idx]
        return bonus_tokens, draft_tokens, parent_list, top_scores_index
