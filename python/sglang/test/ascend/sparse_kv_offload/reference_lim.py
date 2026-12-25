"""Independent FP32 LIM indexer score/TopK oracle for device tests."""

from __future__ import annotations

import torch

PAGE_SIZE = 128


def paged_index_key_rows(
    key: torch.Tensor, block_table: torch.Tensor, row: int, length: int
) -> torch.Tensor:
    """Gather the visible indexer key rows of one request as FP32."""
    width = key.shape[-1]
    flat = key.cpu().float().reshape(-1, width)
    pages = block_table.cpu().long()[row]
    page_count = (length + PAGE_SIZE - 1) // PAGE_SIZE
    offsets = torch.arange(page_count * PAGE_SIZE, dtype=torch.long)
    page_ids = pages[:page_count][offsets // PAGE_SIZE]
    if ((page_ids < 0) | (page_ids >= key.shape[0])).any():
        raise ValueError("index page is outside index_key_cache")
    token_rows = page_ids * PAGE_SIZE + offsets % PAGE_SIZE
    return flat[token_rows[:length]]


def paged_index_scores(
    query: torch.Tensor,
    weights: torch.Tensor,
    key: torch.Tensor,
    block_table: torch.Tensor,
    *,
    row: int,
    length: int,
) -> torch.Tensor:
    """Compute the independent per-query causal indexer scores.

    ``query`` is ``[width, heads, dim]`` for the selected request and
    ``weights`` is ``[width, heads]``.  The returned tensor is
    ``[width, length]`` in FP32 with non-causal entries set to ``-inf``.
    """
    q = query.cpu().float()
    w = weights.cpu().float()
    keys = paged_index_key_rows(key, block_table, row, length)
    width = q.shape[0]
    if width == 0 or length == 0:
        return torch.full((width, length), -torch.inf)
    dots = torch.einsum("qhd,kd->qhk", q, keys)
    scores = (dots.clamp_min(0) * w.unsqueeze(-1)).sum(dim=1)
    qi = torch.arange(width, dtype=torch.long)[:, None]
    ki = torch.arange(length, dtype=torch.long)[None, :]
    reachable = ki <= (length - width + qi)
    return scores.masked_fill(~reachable, -torch.inf)


def assert_lim_topk_matches_scores(
    actual: torch.Tensor,
    scores: torch.Tensor,
    *,
    top_k: int = 2048,
    eps: float = 1e-2,
) -> None:
    """Validate one request's LIM TopK against independent FP32 scores.

    Clear score gaps require the exact reference TopK set.  Tied/near-boundary
    rows validate the legal-equivalence conditions instead.
    """
    actual = actual.cpu().long()
    assert torch.all((actual == -1) | (actual >= 0))
    width, length = scores.shape
    for route in range(width):
        row_scores = scores[route]
        visible_scores = row_scores[row_scores != -torch.inf]
        visible = int(visible_scores.numel())
        assert visible > 0
        count = min(top_k, visible)
        ids = actual[route]
        ids = ids[ids >= 0]
        assert ids.numel() == count
        assert torch.unique(ids).numel() == count
        assert torch.all(ids < visible)
        if count == 0:
            continue
        values = torch.topk(visible_scores, count).values
        threshold = values[-1].item()
        if count < visible:
            next_value = torch.topk(visible_scores, count + 1).values[-1].item()
        else:
            next_value = None
        if next_value is None or threshold - next_value > eps:
            reference = torch.topk(visible_scores, count).indices
            assert set(ids.tolist()) == set(reference.tolist())
        else:
            assert visible_scores[ids].min().item() >= threshold - eps
            mask = torch.ones(visible, dtype=torch.bool)
            mask[ids] = False
            assert visible_scores[mask].max().item() <= next_value + eps
