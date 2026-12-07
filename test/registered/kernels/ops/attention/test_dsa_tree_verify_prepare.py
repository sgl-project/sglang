"""DSA k-pool tree verify: the per-row tree description (``tree_prepare``).

Every verify row is a tree node whose context is the committed prefix and the
node's ancestors. The kernel derives, from EAGLE's tree tables, each row's length,
its page-table entries for the draft window and the tail-ring tokens of the pools
that close inside the window. Checked against a plain-Python walk of the tree.
"""

import random

import pytest
import torch

from sglang.srt.layers.attention.dsa.tree_verify import TreeVerifyState
from sglang.srt.layers.attention.dsa.tree_verify_kernels import tree_prepare
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

if not torch.cuda.is_available():
    pytest.skip(
        "the DSA tree verify kernels need a GPU.",
        allow_module_level=True,
    )

_DEVICE = "cuda"


def _random_parents(rng, batch, n, topk):
    trees = []
    for _ in range(batch):
        parents = [-1]
        for i in range(1, n):
            free = [j for j in range(i) if parents.count(j) < topk]
            parents.append(rng.choice(free) if topk > 1 else i - 1)
        trees.append(parents)
    return trees


def _tree_tables(trees, n):
    next_token = [[-1] * n for _ in trees]
    next_sibling = [[-1] * n for _ in trees]
    for r, parents in enumerate(trees):
        last_child = {}
        for i in range(1, n):
            p = parents[i]
            if p in last_child:
                next_sibling[r][last_child[p]] = i
            else:
                next_token[r][p] = i
            last_child[p] = i
    as_tensor = lambda rows: torch.tensor(rows, device=_DEVICE, dtype=torch.int64)
    return as_tensor(next_token), as_tensor(next_sibling)


# (draft tokens, topk, k-pool, requests with a tree, padded requests, has tree tables)
_CASES = [
    (6, 2, 4, 5, 5, True),
    (6, 3, 4, 4, 6, True),  # padding rows past the tree tables are chains
    (8, 2, 4, 3, 3, True),
    (8, 3, 2, 3, 4, True),
    (6, 1, 4, 4, 4, True),
    (6, 2, 4, 0, 3, False),  # a capture's dummy batch: no tables, chains
]


@pytest.mark.parametrize("case", _CASES)
def test_tree_prepare_matches_python_walk(case):
    n, topk, kpool, real_bs, bs, has_tree = case
    rng = random.Random(hash(case) & 0xFFFF)
    tail = kpool + n
    index_topk = 64
    width = 96
    trees = _random_parents(rng, real_bs, n, topk)
    trees += [[i - 1 for i in range(n)] for _ in range(bs - real_bs)]
    prefixes = [rng.randint(1, 60) for _ in range(bs)]
    reqs = rng.sample(range(40), bs)

    i32 = dict(device=_DEVICE, dtype=torch.int32)
    seq_lens = torch.tensor(prefixes, **i32)
    req_pool_indices = torch.tensor(reqs, **i32)
    out_cache_loc = torch.randperm(4096, device=_DEVICE)[: bs * n].to(torch.int64)
    page_table = torch.full((bs * n, width), -7, **i32)
    row_lens = torch.zeros(bs * n, **i32)
    dsa_lens = torch.zeros(bs * n, **i32)
    plan_lens = torch.zeros(bs * n, **i32)
    plan_pool_lens = torch.zeros(bs * n, **i32)
    state = TreeVerifyState(bs * n + 3, n, kpool, tail, _DEVICE)
    next_token, next_sibling = (
        _tree_tables(trees[:real_bs], n) if has_tree else (None,) * 2
    )

    tree_prepare(
        next_token=next_token,
        next_sibling=next_sibling,
        seq_lens=seq_lens,
        req_pool_indices=req_pool_indices,
        out_cache_loc=out_cache_loc,
        page_table=page_table,
        row_lens=row_lens,
        dsa_lens=dsa_lens,
        plan_lens=plan_lens,
        plan_pool_lens=plan_pool_lens,
        state=state,
        bs=bs,
        topk=topk,
        index_topk=index_topk,
    )
    torch.cuda.synchronize()

    slots = out_cache_loc.tolist()
    table = page_table.tolist()
    pools = state.window_pools
    for b in range(bs):
        parents, prefix = trees[b], prefixes[b]
        for i in range(n):
            r = b * n + i
            path = [i]
            while parents[path[0]] >= 0:
                path.insert(0, parents[path[0]])
            depth = len(path) - 1
            length = prefix + depth + 1
            full = (length // kpool) * kpool

            assert int(state.parent[r]) == parents[i]
            assert int(state.depth[r]) == depth
            assert state.path[r].tolist() == path + [-1] * (n - depth - 1)
            assert int(row_lens[r]) == int(plan_lens[r]) == length
            assert int(plan_pool_lens[r]) == length // kpool
            assert int(dsa_lens[r]) == min(full, index_topk) + length - full

            # the draft window's page-table entries are the row's ancestors' slots;
            # the rest of the row is left alone
            expect = [-7] * width
            for k, node in enumerate(path):
                if prefix + k < width:
                    expect[prefix + k] = slots[b * n + node]
            assert table[r] == expect

            for w in range(pools):
                pool = prefix // kpool + w
                tokens = []
                for t in range(kpool):
                    pos = pool * kpool + t
                    # a prefix token's key is in the ring at its position; an
                    # ancestor's where the chain write left it, at prefix + node
                    k = min(max(pos - prefix, 0), n - 1)
                    node = path[k] if k <= depth else i
                    ring = pos if pos < prefix else prefix + node
                    tokens.append(reqs[b] * tail + ring % tail)
                assert state.pool_tokens[r, w].tolist() == tokens
                assert int(state.pool_cols[r, w]) == pool
                assert bool(state.pool_visible[r, w]) == ((pool + 1) * kpool <= length)
