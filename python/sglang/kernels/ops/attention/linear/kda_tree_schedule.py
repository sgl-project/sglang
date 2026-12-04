"""Schedule of a KDA target verify over a draft tree (EAGLE topk > 1).

A tree verify kernel that keeps one recurrent state in registers walks the tree
depth first. Two things keep it from copying states around:

* a leaf with a sibling still to come is a *peek*: its output is computed from its
  parent's state without changing it, so only a node with two or more children that
  have children of their own ever has its state put aside;
* such a node's children are visited in increasing order of the saved states their
  subtrees need, and the last one takes the state for good:
  ``need(v) = max(n1, 1 + n2)`` over the two largest needs of ``v``'s children with
  children. ``need`` reaches 2 only at 11 nodes, so the trees scheduled here (at
  most 8 nodes) put one state aside at a time.

The schedule of a request is ``SCHEDULE_WORDS`` int32, read by the kernel as three
scalars:

* word 0: the node computed at step ``s`` in bits ``4 s .. 4 s + 3``;
* word 1: the parent of node ``i`` in bits ``4 i .. 4 i + 3``, 15 for none;
* word 2: bit ``s``: restore the saved state before step ``s``; bit ``8 + s``:
  save the state after step ``s``; bit ``16 + s``: step ``s`` is a peek.

A node outside the tree (no parent, not the root) is appended as a chain: its
output is never read.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

SCHEDULE_WORDS = 3
SCHEDULE_MAX_NODES = 8


@triton.jit
def _kda_tree_schedule_kernel(
    next_token_ptr,
    next_sibling_ptr,
    sched_ptr,
    scratch_ptr,
    real_bs,
    N: tl.constexpr,
    NP2: tl.constexpr,
    TOPK: tl.constexpr,
    WORDS: tl.constexpr,
    HAS_TREE: tl.constexpr,
):
    b = tl.program_id(0)
    ks = tl.arange(0, NP2)
    kmask = ks < N
    # scratch rows of the request: parent, need, done, children
    parent_ptr = scratch_ptr + b * 4 * N
    need_ptr = parent_ptr + N
    done_ptr = need_ptr + N
    nchild_ptr = done_ptr + N

    if HAS_TREE:
        use_tree = b < real_bs
        tl.store(parent_ptr + ks, tl.where(use_tree, -1, ks - 1), mask=kmask)
        for p in tl.static_range(0, N):
            child = tl.load(next_token_ptr + b * N + p, mask=use_tree, other=-1)
            for _ in tl.static_range(0, TOPK):
                live = child >= 0
                at = tl.maximum(child, 0)
                tl.store(parent_ptr + at, (child * 0 + p).to(tl.int32), mask=live)
                child = tl.where(
                    live,
                    tl.load(next_sibling_ptr + b * N + at, mask=live, other=-1),
                    child,
                )
        # a node outside the tree continues the node before it
        for i in tl.static_range(1, N):
            par = tl.load(parent_ptr + i)
            tl.store(parent_ptr + i, tl.where(par < 0, -2, par))
    else:
        tl.store(parent_ptr + ks, ks - 1, mask=kmask)
    tl.store(done_ptr + ks, ks * 0, mask=kmask)
    tl.store(nchild_ptr + ks, ks * 0, mask=kmask)
    parents = b.to(tl.int64) * 0
    for i in tl.static_range(0, N):
        par = tl.load(parent_ptr + i)
        up = tl.maximum(par, 0)
        tl.store(nchild_ptr + up, tl.load(nchild_ptr + up) + 1, mask=par >= 0)
        parents |= tl.where(par >= 0, par, 15).to(tl.int64) << (4 * i)

    # saved states a subtree needs, children before parents; leaves need none
    for r in tl.static_range(0, N):
        v = N - 1 - r
        m1 = b * 0 - 1
        m2 = b * 0 - 1
        for c in tl.static_range(0, N):
            if c > v:
                inner = (tl.load(parent_ptr + c) == v) & (tl.load(nchild_ptr + c) > 0)
                nc = tl.load(need_ptr + c)
                bigger = inner & (nc > m1)
                m2 = tl.where(bigger, m1, tl.where(inner & (nc > m2), nc, m2))
                m1 = tl.where(bigger, nc, m1)
        tl.store(need_ptr + v, tl.where(m1 < 0, 0, tl.maximum(m1, m2 + 1)))

    # depth-first walk. ``holder`` is the node whose state the kernel holds, ``saved``
    # the node whose state is put aside.
    node = b * 0
    restore = b * 0
    peek = b * 0
    holder = b * 0
    saved = b * 0 - 3
    nodes = b.to(tl.int64) * 0
    flags = b.to(tl.int64) * 0
    for s in tl.static_range(0, N):
        nodes |= node.to(tl.int64) << (4 * s)
        flags |= (restore.to(tl.int64) << s) | (peek.to(tl.int64) << (16 + s))
        tl.store(done_ptr + node, (node * 0 + 1).to(tl.int32))
        holder = tl.where(peek != 0, holder, node)

        # unvisited children of the holder (leaves, and those with children), and of
        # the saved node
        lc = b * 0
        lmin = b * 0 - 1
        ic = b * 0
        imin = b * 0 - 1
        imax = b * 0 - 1
        nmin = b * 0 + N
        nmax = b * 0 - 1
        tcnt = b * 0
        tmin = b * 0 - 1
        tmax = b * 0 - 1
        tnmin = b * 0 + N
        tnmax = b * 0 - 1
        first_free = b * 0 - 1
        for r in tl.static_range(0, N):
            c = N - 1 - r
            par = tl.load(parent_ptr + c)
            free = tl.load(done_ptr + c) == 0
            nc = tl.load(need_ptr + c)
            leaf = tl.load(nchild_ptr + c) == 0
            mine = free & (par == holder)
            lc += (mine & leaf).to(tl.int32)
            lmin = tl.where(mine & leaf, c, lmin)
            inner = mine & (leaf == 0)
            ic += inner.to(tl.int32)
            # ties: the minimum is the lowest index, the maximum the highest
            imin = tl.where(inner & (nc <= nmin), c, imin)
            nmin = tl.where(inner & (nc <= nmin), nc, nmin)
            imax = tl.where(inner & (nc > nmax), c, imax)
            nmax = tl.where(inner & (nc > nmax), nc, nmax)
            theirs = free & (par == saved)
            tcnt += theirs.to(tl.int32)
            tmin = tl.where(theirs & (nc <= tnmin), c, tmin)
            tnmin = tl.where(theirs & (nc <= tnmin), nc, tnmin)
            tmax = tl.where(theirs & (nc > tnmax), c, tmax)
            tnmax = tl.where(theirs & (nc > tnmax), nc, tnmax)
            first_free = tl.where(free, c, first_free)

        # the step that computed the holder puts its state aside if two or more of
        # its children have children
        branch = (peek == 0) & (ic >= 2)
        flags |= branch.to(tl.int64) << (8 + s)
        saved = tl.where(branch, holder, saved)

        total = lc + ic
        go_peek = (lc >= 1) & (total >= 2)
        go_leaf = (lc == 1) & (total == 1)
        go_inner = (lc == 0) & (ic >= 1)
        back = (total == 0) & (tcnt >= 1)
        nxt = tl.where(go_inner, tl.where(ic >= 2, imin, imax), -1)
        nxt = tl.where(go_peek | go_leaf, lmin, nxt)
        nxt = tl.where(back, tl.where(tcnt >= 2, tmin, tmax), nxt)
        restore = back.to(tl.int32)
        peek = go_peek.to(tl.int32)
        # the saved node's last child takes its state for good
        saved = tl.where(back & (tcnt == 1), -3, saved)
        # nothing left in the tree: nodes outside it follow as a chain
        node = tl.where(nxt >= 0, nxt, tl.maximum(first_free, 0))

    sched = sched_ptr + b * WORDS
    tl.store(sched, nodes.to(tl.int32))
    tl.store(sched + 1, parents.to(tl.int32))
    tl.store(sched + 2, flags.to(tl.int32))


class KdaTreeSchedule:
    """Static schedule buffer of a verify batch and its scratch."""

    def __init__(self, max_bs: int, num_draft_tokens: int, device) -> None:
        n = num_draft_tokens
        assert n <= SCHEDULE_MAX_NODES, n
        self.n = n
        self.sched = torch.zeros(
            (max_bs, SCHEDULE_WORDS), dtype=torch.int32, device=device
        )
        self._scratch = torch.zeros((max_bs, 4, n), dtype=torch.int32, device=device)
        self.fill(None, None, max_bs, 1)

    def fill(
        self,
        next_token: Optional[torch.Tensor],
        next_sibling: Optional[torch.Tensor],
        bs: int,
        topk: int,
    ) -> torch.Tensor:
        """Schedules of the first ``bs`` requests: trees for the rows the tree
        tables cover, chains for the rest (padding, or no tree at all)."""
        has_tree = next_token is not None
        real_bs = min(bs, next_token.shape[0]) if has_tree else 0
        if has_tree:
            assert next_token.dtype == next_sibling.dtype
            assert next_token.is_contiguous() and next_sibling.is_contiguous()
        _kda_tree_schedule_kernel[(bs,)](
            next_token if has_tree else self.sched,
            next_sibling if has_tree else self.sched,
            self.sched,
            self._scratch,
            real_bs,
            N=self.n,
            NP2=triton.next_power_of_2(self.n),
            TOPK=max(topk, 1),
            WORDS=SCHEDULE_WORDS,
            HAS_TREE=has_tree,
        )
        return self.sched
