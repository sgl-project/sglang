"""Forced acceptance (``SGLANG_SIMULATE_ACC_LEN``) for an EAGLE draft tree.

``simulated_accept`` accepts a request's first ``L`` verify rows, which is a root
path only when the rows are a chain. For a tree (topk > 1) the accepted tokens
must be a root path, so this kernel picks one: the node at depth ``L - 1`` with
the lowest index, which the tree tables number in the draft's ranking order, and
its ancestors. A tree shallower than ``L - 1`` accepts its deepest such path, so
that request's accepted length is its depth + 1 instead of ``L``.

Per request it writes

* ``accept_index``: the path's verify rows, root first, ``-1`` past its end;
* ``num_correct_drafts``: the path's draft count (its length - 1);
* ``predict``: with real tokens, each path row's next token on the path and the
  target's token at the last row (the bonus); otherwise the fixed token ``100``
  at every row of the request, as ``simulated_accept`` writes.

A chain-shaped tree gives ``simulated_accept``'s result.

The tree's parents and depths stay in registers: a program's warps are not in
step, so a warp can read working state kept in memory before it is written (with
four warps on gfx950 that read was an out-of-bounds index). Every load here is of
an input.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import triton
import triton.language as tl


@triton.jit
def _take(vec, idx, ks):
    # vec[idx] for a vector held in registers; an index outside it gives 0
    return tl.sum(tl.where(idx[:, None] == ks[None, :], vec[None, :], 0), axis=1)


@triton.jit(do_not_specialize=["accept_len"])
def _simulated_accept_tree_kernel(
    retrieve_index_ptr,
    next_token_ptr,
    next_sibling_ptr,
    candidates_ptr,
    target_ptr,
    accept_index_ptr,
    predict_ptr,
    num_correct_ptr,
    accept_len_ptr,
    accept_len,
    stride_tree,
    stride_candidates,
    stride_target,
    stride_index,
    N: tl.constexpr,
    NP2: tl.constexpr,
    WIDTH: tl.constexpr,
    WP2: tl.constexpr,
    TOPK: tl.constexpr,
    REAL_TOKENS: tl.constexpr,
    LEN_ON_DEVICE: tl.constexpr,
):
    b = tl.program_id(0)
    ks = tl.arange(0, NP2)
    kmask = ks < N
    # the request's first verify row
    base = tl.load(retrieve_index_ptr + b * stride_tree).to(tl.int32)

    # parent of every node: a node has at most TOPK children, linked as siblings
    parent = ks * 0 - 1
    for p in tl.static_range(0, N):
        child = tl.load(next_token_ptr + b * stride_tree + p).to(tl.int32)
        for _ in tl.static_range(0, TOPK):
            live = (child >= 0) & (child < N)
            parent = tl.where(live & (ks == child), p, parent)
            at = tl.minimum(tl.maximum(child, 0), N - 1)
            child = tl.where(
                live,
                tl.load(next_sibling_ptr + b * stride_tree + at, mask=live, other=-1),
                -1,
            ).to(tl.int32)

    # depth: the steps up to a root; only node 0's descendants are in the tree
    depth = ks * 0
    top = ks
    for _ in tl.static_range(0, N - 1):
        up = _take(parent, top, ks)
        climbs = up >= 0
        depth = depth + tl.where(climbs, 1, 0)
        top = tl.where(climbs, up, top)
    depths = tl.where(kmask & (top == 0), depth, -N)

    if LEN_ON_DEVICE:
        length = tl.load(accept_len_ptr).to(tl.int32)
    else:
        length = accept_len
    # every depth up to the tree's deepest has a node
    want = tl.minimum(tl.minimum(length, WIDTH) - 1, tl.max(depths, axis=0))
    want = tl.maximum(want, 0)
    node = tl.min(tl.where(depths == want, ks, N - 1), axis=0)

    cols = tl.arange(0, WP2)
    tl.store(
        accept_index_ptr + b * stride_index + cols,
        (cols * 0 - 1).to(accept_index_ptr.dtype.element_ty),
        mask=cols < WIDTH,
    )
    tl.store(num_correct_ptr + b, want.to(num_correct_ptr.dtype.element_ty))
    if not REAL_TOKENS:
        tl.store(
            predict_ptr + base + ks,
            (ks * 0 + 100).to(predict_ptr.dtype.element_ty),
            mask=kmask,
        )

    # walk the path up from its last node
    cur = node
    below = cur * 0 - 1
    for step in tl.static_range(0, WIDTH):
        on_path = step <= want
        at = tl.maximum(cur, 0)
        tl.store(
            accept_index_ptr + b * stride_index + (want - step),
            (base + at).to(accept_index_ptr.dtype.element_ty),
            mask=on_path,
        )
        if REAL_TOKENS:
            # the next token on the path; the target's token (the bonus) at its end
            draft = tl.load(
                candidates_ptr + b * stride_candidates + tl.maximum(below, 0),
                mask=on_path & (below >= 0),
                other=0,
            )
            bonus = tl.load(
                target_ptr + b * stride_target + at,
                mask=on_path & (below < 0),
                other=0,
            )
            token = tl.where(below >= 0, draft, bonus)
            tl.store(
                predict_ptr + base + at,
                token.to(predict_ptr.dtype.element_ty),
                mask=on_path,
            )
        below = tl.where(on_path, cur, below)
        cur = tl.where(on_path, tl.sum(tl.where(ks == at, parent, 0), axis=0), cur)


def simulated_accept_tree(
    *,
    accept_index: torch.Tensor,
    predict: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    candidates: Optional[torch.Tensor],
    target_tokens: Optional[torch.Tensor],
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    topk: int,
    accept_len: Union[int, torch.Tensor],
    real_tokens: bool,
) -> None:
    """Write the forced acceptance of a draft tree in place (module docstring).

    ``accept_index`` [bs, width], ``predict`` [bs * N] and ``num_correct_drafts``
    [bs] are outputs; ``candidates`` and ``target_tokens`` [bs, N] (read with
    ``real_tokens``); the tree tables [bs, N], ``retrieve_index`` holding each
    node's verify row; ``accept_len`` is the forced length (bonus included), an
    int or a device tensor of one element."""
    bs, width = accept_index.shape
    n = retrieve_next_token.shape[1]
    tables = (retrieve_index, retrieve_next_token, retrieve_next_sibling)
    assert all(t.shape == (bs, n) for t in tables)
    assert all(t.dtype == retrieve_index.dtype for t in tables)
    assert all(t.stride() == retrieve_index.stride() for t in tables)
    assert retrieve_index.stride(1) == 1
    assert predict.dim() == 1 and predict.is_contiguous()
    assert num_correct_drafts.dim() == 1 and num_correct_drafts.is_contiguous()
    assert num_correct_drafts.shape[0] == bs
    assert accept_index.stride(1) == 1
    if real_tokens:
        assert candidates.shape == target_tokens.shape == (bs, n)
        assert candidates.stride(1) == 1 and target_tokens.stride(1) == 1
    if bs == 0:
        return
    on_device = isinstance(accept_len, torch.Tensor)
    _simulated_accept_tree_kernel[(bs,)](
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        candidates if real_tokens else predict,
        target_tokens if real_tokens else predict,
        accept_index,
        predict,
        num_correct_drafts,
        accept_len if on_device else num_correct_drafts,
        0 if on_device else int(accept_len),
        retrieve_index.stride(0),
        candidates.stride(0) if real_tokens else 0,
        target_tokens.stride(0) if real_tokens else 0,
        accept_index.stride(0),
        N=n,
        NP2=triton.next_power_of_2(n),
        WIDTH=width,
        WP2=triton.next_power_of_2(width),
        TOPK=max(int(topk), 1),
        REAL_TOKENS=real_tokens,
        LEN_ON_DEVICE=on_device,
    )
