"""Target verify of a draft tree (EAGLE topk > 1) on the DSA k-pool indexer.

A verify row is a tree node. Its context is the committed prefix plus its own
ancestors, so it must score and attend exactly what a chain verify of its
root-to-node path would:

* its length is ``prefix + depth + 1``, and its page-table row maps the window
  position ``prefix + k`` to the KV slot of its ancestor at depth ``k``;
* a pool closed inside the draft window holds path tokens, so its pooled key
  differs between branches: each row's window pools are compressed from its own
  path and scored on a scratch index page, and their logits replace the row's
  logits at those pools.

The chain's k-pool write runs unchanged: it leaves node ``j``'s index key in the
request's tail ring at position ``prefix + j`` (the window pools it closes there
are not read). Sibling nodes share a position, so after acceptance the accepted
path is rewritten at its own positions (``commit_kpool_tree_verify``).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch


def dsa_tree_verify() -> bool:
    """Whether target verify takes the tree path (EAGLE topk > 1)."""
    from sglang.srt.runtime_context import get_spec

    return (get_spec().speculative_eagle_topk or 1) > 1


class TreeVerifyState:
    """Per-row tree description of the verify being run, in static buffers that a
    captured verify graph reads. Refreshed outside the graph before every verify."""

    def __init__(
        self, max_rows: int, num_draft_tokens: int, kpool: int, tail_size: int, device
    ) -> None:
        n = num_draft_tokens
        self.n = n
        self.kpool = kpool
        self.tail_size = tail_size
        # pools that can close inside the draft window
        self.window_pools = pools = (kpool - 1 + n) // kpool
        i32 = dict(dtype=torch.int32, device=device)
        i64 = dict(dtype=torch.int64, device=device)
        # the tree: parent and depth of every node, and its root-to-node path
        self.parent = torch.zeros(max_rows, **i32)
        self.depth = torch.zeros(max_rows, **i32)
        self.path = torch.zeros((max_rows, n), **i32)
        # tail-ring entries (request * tail_size + slot) of the tokens of each of
        # the row's window pools: prefix tokens and the row's ancestors
        self.pool_tokens = torch.zeros((max_rows, pools, kpool), **i64)
        # the index-cache column of each window pool and whether the row sees it
        self.pool_cols = torch.zeros((max_rows, pools), **i64)
        self.pool_visible = torch.zeros(
            (max_rows, pools), dtype=torch.int8, device=device
        )


_STATE: Optional[TreeVerifyState] = None
# layer_id -> (indexer, pool) of the layers that verify trees, for the commit
_TREE_VERIFY_LAYERS: Dict[int, tuple] = {}


def prepare_tree_verify(
    *,
    spec_info,
    out_cache_loc: Optional[torch.Tensor],
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    row_lens: torch.Tensor,
    dsa_lens: torch.Tensor,
    plan_lens: torch.Tensor,
    plan_pool_lens: torch.Tensor,
    bs: int,
    num_draft_tokens: int,
    topk: int,
    max_requests: int,
    kpool: int,
    tail_size: int,
    index_topk: int,
) -> None:
    """Outside any graph, after the chain's metadata is built: give every verify row
    its node's context length (``row_lens``, ``dsa_lens``, the plan's lengths) and
    page-table row, and describe its window pools for ``patch_window_pool_logits``.
    A batch with no tree (a chain, or a capture's dummy batch) is a chain."""
    from sglang.srt.layers.attention.dsa.tree_verify_kernels import tree_prepare

    global _STATE
    n = num_draft_tokens
    if _STATE is None or _STATE.n != n or _STATE.depth.shape[0] < bs * n:
        _STATE = TreeVerifyState(
            max(max_requests, bs) * n, n, kpool, tail_size, seq_lens.device
        )
    next_token = getattr(spec_info, "retrieve_next_token", None)
    tree_prepare(
        next_token=next_token,
        next_sibling=(
            spec_info.retrieve_next_sibling if next_token is not None else None
        ),
        seq_lens=seq_lens,
        req_pool_indices=req_pool_indices,
        out_cache_loc=out_cache_loc,
        page_table=page_table,
        row_lens=row_lens,
        dsa_lens=dsa_lens,
        plan_lens=plan_lens,
        plan_pool_lens=plan_pool_lens,
        state=_STATE,
        bs=bs,
        topk=topk,
        index_topk=index_topk,
    )


def patch_window_pool_logits(
    *,
    indexer,
    pool,
    layer_id: int,
    logits: torch.Tensor,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Replace each row's logits at the pools closed inside the draft window by the
    scores of those pools compressed from the row's own path."""
    from sglang.srt.layers.attention.dsa.tree_verify_kernels import tree_window_logits

    _TREE_VERIFY_LAYERS[layer_id] = (indexer, pool)
    st = _STATE
    tree_window_logits(
        state=st,
        pool=pool,
        layer_id=layer_id,
        ape=indexer.index_kpool_compress_ape,
        q_fp8=q_fp8,
        weights=weights,
        logits=logits,
        round_scale=indexer.scale_fmt is not None,
    )
    return logits


def commit_kpool_tree_verify(
    accept_index: torch.Tensor, accept_lens: torch.Tensor, out_cache_loc: torch.Tensor
) -> None:
    """Rewrite the accepted path of the last tree verify into every layer's k-pool
    state, as a chain verify of those tokens would have: the tail ring at the
    path's positions and the pools it closes.

    ``accept_index`` is [bs, steps + 1] node rows of the accepted path (-1 padded),
    ``accept_lens`` [bs] its length (bonus included), ``out_cache_loc`` the verify
    window's KV slots [bs * N]."""
    from sglang.srt.layers.attention.dsa.kpool_plan import last_tree_verify_plan
    from sglang.srt.layers.attention.dsa.tree_verify_kernels import tree_commit

    plan = last_tree_verify_plan()
    if plan is None or not _TREE_VERIFY_LAYERS:
        return
    accept_index = accept_index.contiguous()
    accept_lens = accept_lens.contiguous()
    out_cache_loc = out_cache_loc.contiguous()
    for layer_id, (indexer, pool) in _TREE_VERIFY_LAYERS.items():
        tree_commit(
            pool=pool,
            layer_id=layer_id,
            ape=indexer.index_kpool_compress_ape,
            plan=plan,
            accept_index=accept_index,
            accept_lens=accept_lens,
            out_cache_loc=out_cache_loc,
            round_scale=indexer.scale_fmt is not None,
        )
