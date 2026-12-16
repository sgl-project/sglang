"""Static-template device-resident DDTree builder and greedy tree verifier for DFlash.

DFlash predicts per-position draft token distributions across a block of depth ``D``
in a single forward pass. Building a dynamic probability-guided draft tree (DDTree)
with a Python max-heap introduces host overhead, mid-round D2H synchronization, and
dynamic shapes that break ``NPUGraph`` / ``ACLGraph`` capture.

Under a product-of-probabilities objective with sorted per-depth top-``B`` candidates
(``p[d, 0] >= p[d, 1] >= ... >= p[d, B-1]``), any prefix-closed best-first tree of
``budget`` draft nodes (plus root, total width ``W = budget + 1``) can only select
candidate rank tuples ``r = (r_0, ..., r_{d-1})`` whose dominance closure has size
at most ``budget``:

    sum_{k=1..d} prod_{j=0..k-1} (r_j + 1) <= budget.

Precomputing these reachable candidate tuples once at startup reduces batched tree
construction to a single matrix multiply, ``topk``, and vectorized gathers — with
zero host heap, zero mid-round D2H sync, and static shapes suitable for NPU/CUDA
graph capture.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def enumerate_ddtree_candidates(
    max_depth: int, budget: int, top_b: int
) -> list[tuple[int, ...]]:
    """Return all prefix-closed candidate rank tuples reachable by best-first DDTree.

    Ordering:
      - index ``0``: root ``()``
      - indices ``1..min(max_depth, budget)``: pure linear chain ``(0,), (0, 0), ...``
      - remaining indices: all other dominance-reachable tuples sorted by ``(len, tuple)``
    """
    if max_depth < 1 or budget < 1 or top_b < 1:
        raise ValueError(
            f"Expected positive max_depth, budget, top_b; got {(max_depth, budget, top_b)}"
        )
    k_cap = min(top_b, budget)
    cands: list[tuple[int, ...]] = []

    def _dfs(prefix: tuple[int, ...], cum_dom: int, prod: int) -> None:
        if len(prefix) == max_depth:
            return
        for rank in range(k_cap):
            new_prod = prod * (rank + 1)
            new_dom = cum_dom + new_prod
            if new_dom > budget:
                break
            tup = prefix + (rank,)
            cands.append(tup)
            _dfs(tup, new_dom, new_prod)

    _dfs((), 0, 1)
    linear = [tuple([0] * d) for d in range(1, min(max_depth, budget) + 1)]
    linear_set = set(linear)
    others = sorted(
        (t for t in cands if t not in linear_set),
        key=lambda t: (len(t), t),
    )
    return [()] + linear + others


@dataclass(frozen=True)
class DDTreeVerifyPlan:
    """Device-resident batched tree metadata matching SGLang's verify-tree contract.

    All tensors have static leading dimensions ``[B, W]`` (or ``[B, W, W]``) where
    ``W = budget + 1`` includes the anchor root at column ``0``.
    """

    selected_templates: torch.Tensor  # [B, W] int64 template IDs (col 0 == 0)
    draft_tokens: torch.Tensor  # [B, W] int64 token IDs (col 0 == anchor)
    position_offsets: torch.Tensor  # [B, W] int64 depth from root (col 0 == 0)
    anc_mask: torch.Tensor  # [B, W, W] bool, True iff col j is ancestor of row i
    parent_row: torch.Tensor  # [B, W] int64 parent node index (-1 for root)
    retrieve_index: torch.Tensor  # [B, W] int64 flat token index b * W + j
    retrieve_next_token: torch.Tensor  # [B, W] int64 first child index or -1
    retrieve_next_sibling: torch.Tensor  # [B, W] int64 next sibling index or -1


@dataclass(frozen=True)
class DDTreeAcceptResult:
    """Device-resident greedy tree verification output."""

    accept_lens: torch.Tensor  # [B] int64 (1..max_depth+1, includes anchor)
    num_correct_drafts: torch.Tensor  # [B] int64 (0..max_depth)
    bonus_tokens: torch.Tensor  # [B] int64 target argmax at last accepted node
    last_accepted_node: torch.Tensor  # [B] int64 winning node index in [0, W)
    accepted_node_indices: torch.Tensor  # [B, max_depth + 1] int64 (-1 padded)
    accepted_tokens: torch.Tensor  # [B, max_depth + 1] int64 (-1 padded)


def sample_topk_logprobs_from_logits(
    logits: torch.Tensor, top_b: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract sorted top-``top_b`` token IDs and exact log-probabilities without
    materializing a full FP32 ``log_softmax`` tensor.

    Args:
        logits: ``[..., vocab_size]`` draft logits tensor.
        top_b: number of candidates per position.

    Returns:
        ``(topk_ids, topk_log_probs)`` of shape ``[..., top_b]`` with dtypes
        ``(int64, float32)``.
    """
    top_vals, top_ids = torch.topk(logits, k=top_b, dim=-1, largest=True, sorted=True)
    lse = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
    top_log_probs = top_vals.float() - lse
    return top_ids.to(torch.int64), top_log_probs


def build_npu_tree_atten_mask(
    anc_mask: torch.Tensor,
    prefix_lens: torch.Tensor,
    max_kv_len: int,
) -> torch.Tensor:
    """Build a CANN ``fused_infer_attention_score`` boolean mask from ``anc_mask``.

    CANN FIA convention (matching ``AscendAttnMaskBuilder.generate_mask_flag``):
    ``True`` masks out a ``(q, k)`` pair; ``False`` allows attention.

    Each request ``b`` has ``prefix_lens[b]`` committed prefix KV tokens followed by
    ``W`` verify-tree tokens written at slots ``[prefix_lens[b], prefix_lens[b] + W)``.

    Args:
        anc_mask: ``[B, W, W]`` bool allow-mask (``True`` = allowed).
        prefix_lens: ``[B]`` integer tensor of committed prefix lengths.
        max_kv_len: padded KV length (>= ``max(prefix_lens) + W``).

    Returns:
        ``[B, 1, W, max_kv_len]`` bool tensor where ``True`` means masked out.
    """
    bs, width, _ = anc_mask.shape
    device = anc_mask.device
    prefix = prefix_lens.to(device=device, dtype=torch.int64)
    kv_pos = torch.arange(max_kv_len, device=device, dtype=torch.int64).view(1, 1, -1)

    # Prefix tokens [0, prefix_len) are always visible to every tree node.
    allow = kv_pos < prefix.view(bs, 1, 1)  # [B, 1, max_kv_len]
    allow = allow.expand(bs, width, max_kv_len).clone()

    # Scatter the [B, W, W] tree allow-mask into [prefix_len, prefix_len + W).
    tree_cols = prefix.view(bs, 1, 1) + torch.arange(
        width, device=device, dtype=torch.int64
    ).view(1, 1, width)
    allow.scatter_(2, tree_cols.expand(bs, width, width), anc_mask)
    return (~allow).unsqueeze(1).contiguous()


class StaticDDTreeTables:
    """Precomputed device-resident tables for static, loop-free batched DDTree build.

    Args:
        budget: Number of draft nodes (excluding anchor root). Total verify width is
            ``width = budget + 1``. For DFlash block size ``B_s``, pass ``budget = B_s - 1``.
        max_depth: Maximum tree depth (number of DFlash draft positions ``>= 1``).
        top_b: Maximum branching factor per draft depth.
        device: Target device (e.g., ``torch.device("npu")`` or ``torch.device("cpu")``).
        branch_penalty: Optional additive penalty on non-linear candidate scores.
        gap_threshold: Optional slot-0 top1-minus-top2 log-prob margin above which
            a request bypasses branching and selects the linear chain. ``<= 0`` disables.
    """

    def __init__(
        self,
        budget: int,
        max_depth: int,
        top_b: int = 3,
        device: torch.device | str = "cpu",
        branch_penalty: float = 0.0,
        gap_threshold: float = 0.0,
    ) -> None:
        self.budget = int(budget)
        self.max_depth = int(max_depth)
        self.top_b = min(int(top_b), self.budget)
        self.width = self.budget + 1
        self.branch_penalty = float(branch_penalty)
        self.gap_threshold = float(gap_threshold)
        self.device = torch.device(device)

        self.tuples = enumerate_ddtree_candidates(
            self.max_depth, self.budget, self.top_b
        )
        self.num_tpl = len(self.tuples)  # includes root at index 0
        self.num_cands = self.num_tpl - 1
        if self.num_cands < self.budget:
            raise ValueError(
                f"Need at least budget={self.budget} candidates, got {self.num_cands} "
                f"for max_depth={self.max_depth}, top_b={self.top_b}"
            )

        tpl_to_id = {t: i for i, t in enumerate(self.tuples)}
        self.parent_list = [0] + [tpl_to_id[t[:-1]] for t in self.tuples[1:]]
        self.depth_list = [len(t) for t in self.tuples]

        score_mat = torch.zeros(
            (self.num_cands, self.max_depth * self.top_b), dtype=torch.float32
        )
        tok_flat_idx = torch.zeros((self.num_cands,), dtype=torch.int64)
        is_branch = torch.zeros((self.num_cands,), dtype=torch.bool)
        for m, tup in enumerate(self.tuples[1:]):
            for depth_idx, rank in enumerate(tup):
                score_mat[m, depth_idx * self.top_b + rank] = 1.0
            tok_flat_idx[m] = (len(tup) - 1) * self.top_b + tup[-1]
            is_branch[m] = any(rank > 0 for rank in tup)

        cand_depth_no_root = torch.tensor(self.depth_list[1:], dtype=torch.int64)
        # Tiny depth tie-breaker guarantees ancestors strictly precede descendants on ties.
        tie_break = -1e-5 * cand_depth_no_root.float()
        if self.branch_penalty != 0.0:
            tie_break = tie_break - self.branch_penalty * is_branch.float()

        anc = torch.zeros((self.num_tpl, self.num_tpl), dtype=torch.bool)
        for i, ti in enumerate(self.tuples):
            for j, tj in enumerate(self.tuples):
                if len(tj) <= len(ti) and ti[: len(tj)] == tj:
                    anc[i, j] = True

        self.score_mat_t = score_mat.t().contiguous().to(self.device)  # [D*K, M]
        self.tok_flat_idx = tok_flat_idx.to(self.device)  # [M]
        self.cand_depth_no_root = cand_depth_no_root.to(self.device)  # [M]
        self.cand_depth = torch.tensor(
            self.depth_list, dtype=torch.int64, device=self.device
        )
        self.parent_tpl = torch.tensor(
            self.parent_list, dtype=torch.int64, device=self.device
        )
        self.tie_break = tie_break.to(self.device)  # [M]
        self.anc = anc.to(self.device)  # [T, T]
        self.is_branch = is_branch.to(self.device)  # [M]
        self.can_linear_bypass = self.budget <= self.max_depth

        self.arange_w = torch.arange(self.width, dtype=torch.int64, device=self.device)
        self.arange_depth = torch.arange(
            self.max_depth + 1, dtype=torch.int64, device=self.device
        )
        self.strict_upper_w = torch.triu(
            torch.ones((self.width, self.width), dtype=torch.bool, device=self.device),
            diagonal=1,
        )

    def build_batch(
        self,
        anchor_tokens: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_log_probs: torch.Tensor,
        remaining: torch.Tensor | None = None,
    ) -> DDTreeVerifyPlan:
        """Build static-shape batched DDTree plans entirely on device.

        Args:
            anchor_tokens: ``[B]`` committed anchor token IDs.
            topk_ids: ``[B, max_depth, top_b]`` sorted candidate token IDs.
            topk_log_probs: ``[B, max_depth, top_b]`` sorted log-probabilities (``<= 0``).
            remaining: optional ``[B]`` remaining token budget per request (clamped to
                ``[1, max_depth]``). Nodes deeper than ``remaining[b]`` are deprioritized.

        Returns:
            :class:`DDTreeVerifyPlan` with all tensors on ``self.device``.
        """
        bs = int(anchor_tokens.shape[0])
        flat_lp = topk_log_probs.to(torch.float32).reshape(bs, -1)  # [B, D*K]
        # Avoid 0 * -inf on unused edges. Project the mask alongside the finite
        # scores so only paths that actually use a masked edge get -inf.
        masked = torch.isneginf(flat_lp)
        values = torch.cat((flat_lp.masked_fill(masked, 0.0), masked.float()))
        scores, blocked = (values @ self.score_mat_t).chunk(2)
        scores = scores.masked_fill(blocked > 0, -torch.inf) + self.tie_break

        if remaining is not None:
            over = self.cand_depth_no_root.unsqueeze(0) > remaining.to(
                torch.int64
            ).unsqueeze(1)
            scores = torch.where(
                over,
                -1e6 - self.cand_depth_no_root.float().unsqueeze(0),
                scores,
            )

        if self.gap_threshold > 0.0 and self.top_b >= 2:
            gap0 = topk_log_probs[:, 0, 0].float() - topk_log_probs[:, 0, 1].float()
            confident = (gap0 > self.gap_threshold).unsqueeze(
                1
            ) & self.is_branch.unsqueeze(0)
            penalty = 1e4 if self.can_linear_bypass else 2.0
            scores = torch.where(confident, scores - penalty, scores)

        # Sorted descending topk ensures every parent precedes its children.
        _, top_idx = torch.topk(scores, k=self.budget, dim=1, largest=True, sorted=True)
        chosen = top_idx + 1  # [B, budget] in 1..M
        root_col = torch.zeros((bs, 1), dtype=torch.int64, device=self.device)
        sel = torch.cat((root_col, chosen), dim=1)  # [B, W]

        flat_ids = topk_ids.to(torch.int64).reshape(bs, -1)  # [B, D*K]
        cand_tok_pos = self.tok_flat_idx[top_idx]  # [B, budget]
        cand_toks = torch.gather(flat_ids, 1, cand_tok_pos)  # [B, budget]
        draft_tokens = torch.cat(
            (anchor_tokens.to(torch.int64).unsqueeze(1), cand_toks), dim=1
        )  # [B, W]

        position_offsets = self.cand_depth[sel]  # [B, W]
        anc_mask = self.anc[sel.unsqueeze(2), sel.unsqueeze(1)]  # [B, W, W]

        # Map template ID -> node slot index in [0, W) per request.
        tpl_to_row = torch.zeros(
            (bs, self.num_tpl), dtype=torch.int64, device=self.device
        )
        tpl_to_row.scatter_(1, sel, self.arange_w.unsqueeze(0).expand(bs, self.width))
        parent_tpl_ids = self.parent_tpl[sel]  # [B, W]
        parent_row = torch.gather(tpl_to_row, 1, parent_tpl_ids)  # [B, W]
        parent_row[:, 0] = -1

        # CSR tree retrieval indices compatible with HostVerifyTree & verify_tree_greedy.
        w_idx = self.arange_w.view(1, 1, self.width)
        is_child = parent_row.unsqueeze(1) == self.arange_w.view(1, self.width, 1)
        first_child = torch.where(is_child, w_idx, self.width).min(dim=-1).values
        retrieve_next_token = torch.where(first_child < self.width, first_child, -1)

        same_parent = (
            (parent_row.unsqueeze(2) == parent_row.unsqueeze(1))
            & (parent_row.unsqueeze(2) >= 0)
            & self.strict_upper_w.unsqueeze(0)
        )
        next_sib = torch.where(same_parent, w_idx, self.width).min(dim=-1).values
        retrieve_next_sibling = torch.where(next_sib < self.width, next_sib, -1)

        batch_offsets = (
            torch.arange(bs, dtype=torch.int64, device=self.device).unsqueeze(1)
            * self.width
        )
        retrieve_index = batch_offsets + self.arange_w.unsqueeze(0)

        return DDTreeVerifyPlan(
            selected_templates=sel,
            draft_tokens=draft_tokens,
            position_offsets=position_offsets,
            anc_mask=anc_mask,
            parent_row=parent_row,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
        )


def verify_ddtree_greedy(
    plan: DDTreeVerifyPlan,
    target_predict: torch.Tensor,
    max_depth: int | None = None,
) -> DDTreeAcceptResult:
    """Verify a batched DDTree against target greedy predictions purely on device.

    Because every tree node's parent precedes it and siblings at the same parent carry
    distinct top-``B`` token IDs, at most one child per parent matches the target's
    greedy prediction. In the degenerate case of duplicate sibling tokens, the lowest
    node index wins deterministically.

    Args:
        plan: :class:`DDTreeVerifyPlan` returned by :meth:`StaticDDTreeTables.build_batch`.
        target_predict: ``[B, W]`` target greedy argmax token IDs for every tree node.
        max_depth: maximum accepted draft depth (defaults to ``W - 1``).

    Returns:
        :class:`DDTreeAcceptResult` with accepted path indices and bonus tokens.
    """
    bs, width = plan.draft_tokens.shape
    device = plan.draft_tokens.device
    depth_cap = int(max_depth) if max_depth is not None else (width - 1)
    preds = target_predict.to(device=device, dtype=torch.int64).view(bs, width)

    safe_parent = plan.parent_row.clamp(min=0)
    parent_pred = torch.gather(preds, 1, safe_parent)
    edge_ok = preds.new_ones((bs, width), dtype=torch.bool)
    edge_ok[:, 1:] = parent_pred[:, 1:] == plan.draft_tokens[:, 1:]

    # Deterministic tie-break if duplicate token IDs ever appear among siblings.
    strict_lower = torch.tril(
        torch.ones((width, width), dtype=torch.bool, device=device), diagonal=-1
    )
    earlier_same_parent_match = (
        (plan.parent_row.unsqueeze(2) == plan.parent_row.unsqueeze(1))
        & (plan.parent_row.unsqueeze(2) >= 0)
        & strict_lower.unsqueeze(0)
        & edge_ok.unsqueeze(1)
    ).any(dim=-1)
    edge_ok = edge_ok & (~earlier_same_parent_match)

    # A node is accepted iff every ancestor (including itself) has a matched edge.
    node_accepted = ((~plan.anc_mask) | edge_ok.unsqueeze(1)).all(dim=-1)
    node_accepted = node_accepted & (plan.position_offsets <= depth_cap)
    accepted_depth = torch.where(node_accepted, plan.position_offsets, -1)
    last_accepted_node = accepted_depth.argmax(dim=-1)  # [B]
    num_correct_drafts = torch.gather(
        accepted_depth, 1, last_accepted_node.unsqueeze(1)
    ).squeeze(1)
    accept_lens = num_correct_drafts + 1
    bonus_tokens = torch.gather(preds, 1, last_accepted_node.unsqueeze(1)).squeeze(1)

    # Gather accepted tree node indices in exact depth order [0, 1, ..., depth_cap].
    batch_idx = torch.arange(bs, dtype=torch.int64, device=device)
    path_mask = plan.anc_mask[batch_idx, last_accepted_node]  # [B, W]
    depth_grid = torch.arange(depth_cap + 1, dtype=torch.int64, device=device).view(
        1, depth_cap + 1, 1
    )
    w_grid = torch.arange(width, dtype=torch.int64, device=device).view(1, 1, width)
    slot_match = path_mask.unsqueeze(1) & (
        plan.position_offsets.unsqueeze(1) == depth_grid
    )
    accepted_node_indices = torch.where(slot_match, w_grid, -1).max(dim=-1).values

    safe_nodes = accepted_node_indices.clamp(min=0)
    gathered_tokens = torch.gather(plan.draft_tokens, 1, safe_nodes)
    accepted_tokens = torch.where(accepted_node_indices >= 0, gathered_tokens, -1)

    return DDTreeAcceptResult(
        accept_lens=accept_lens,
        num_correct_drafts=num_correct_drafts,
        bonus_tokens=bonus_tokens,
        last_accepted_node=last_accepted_node,
        accepted_node_indices=accepted_node_indices,
        accepted_tokens=accepted_tokens,
    )


def compact_accepted_tree_slots(
    verify_cache_loc_2d: torch.Tensor,
    accepted_node_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather accepted non-contiguous verify KV slots into contiguous depth order.

    Args:
        verify_cache_loc_2d: ``[B, W]`` KV slot indices written during tree verify.
        accepted_node_indices: ``[B, D_out]`` node indices from :func:`verify_ddtree_greedy`
            with ``-1`` padding past ``num_correct_drafts``.

    Returns:
        ``[B, D_out]`` KV slot indices in depth order (``-1`` where unaccepted).
    """
    safe_idx = accepted_node_indices.clamp(min=0)
    gathered = torch.gather(verify_cache_loc_2d, 1, safe_idx)
    return torch.where(accepted_node_indices >= 0, gathered, -1)
