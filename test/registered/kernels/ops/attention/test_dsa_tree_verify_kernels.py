"""DSA k-pool tree verify: the window-pool logits and the commit of the accepted path.

Both are held to the chain write (``kpool_write_tail_and_maybe_compress``), which a
tree verify must agree with:

* ``tree_window_logits``: a row's logit at a pool that closes inside the draft
  window is the logit of the pool the chain write compresses from the row's own
  root path;
* ``tree_commit``: after acceptance, the tail ring and the index cache hold what a
  chain verify of the accepted tokens would have written, bit for bit.
"""

import random
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    INDEX_HEAD_DIM,
    _preshuffle_tile,
    kpool_max_closed_pools,
    kpool_write_tail_and_maybe_compress,
)
from sglang.srt.layers.attention.dsa.tree_verify import TreeVerifyState
from sglang.srt.layers.attention.dsa.tree_verify_kernels import (
    tree_commit,
    tree_prepare,
    tree_window_logits,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

if not torch.cuda.is_available():
    pytest.skip(
        "the DSA tree verify kernels need a GPU.",
        allow_module_level=True,
    )

_DEVICE = "cuda"
_INDEX_PAGE_SIZE = 64
_PAGE_BYTES = _INDEX_PAGE_SIZE * INDEX_HEAD_DIM + _INDEX_PAGE_SIZE * 4
_REQUEST_ROWS = 24
_HEADS = 32  # GLM-5.3-Flash's indexer heads


class _Pool:
    """The slice of ``DSATokenToKVPool`` the k-pool kernels read."""

    index_head_dim = INDEX_HEAD_DIM
    index_page_size = _INDEX_PAGE_SIZE

    def __init__(self, kpool, n, tail_k, tail_score, pages):
        self.index_kpool = kpool
        self.tail_extra_slots = n
        self.tail_k = tail_k
        self.tail_score = tail_score
        self.buf = torch.zeros((pages, _PAGE_BYTES), dtype=torch.uint8, device=_DEVICE)

    def get_compress_tail_buffers(self, layer_id):
        return self.tail_k, self.tail_score

    def get_index_k_with_scale_buffer(self, layer_id):
        return self.buf

    def read_pool(self, loc):
        """The FP8 key and the scale the index cache holds at ``loc``."""
        page, slot = divmod(loc, _INDEX_PAGE_SIZE)
        cols = torch.arange(INDEX_HEAD_DIM, device=_DEVICE)
        tile = _preshuffle_tile()
        if tile:
            offsets = (
                (slot // tile) * (tile * INDEX_HEAD_DIM)
                + (cols // tile) * (tile * tile)
                + (slot % tile) * tile
                + cols % tile
            )
        else:
            offsets = slot * INDEX_HEAD_DIM + cols
        key = self.buf[page].view(torch.float8_e4m3fn)[offsets]
        scale = self.buf[page].view(torch.float32)[
            _INDEX_PAGE_SIZE * INDEX_HEAD_DIM // 4 + slot
        ]
        return key, scale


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


def _root_path(parents, node):
    path = [node]
    while parents[path[0]] >= 0:
        path.insert(0, parents[path[0]])
    return path


class _Verify:
    """A verify batch of draft trees over random prefixes, and its chain write."""

    def __init__(self, seed, bs, n, kpool, topk):
        self.rng = rng = random.Random(seed)
        self.gen = torch.Generator(device=_DEVICE).manual_seed(seed)
        self.bs, self.n, self.kpool, self.topk = bs, n, kpool, topk
        self.tail = kpool + n
        self.max_closed = kpool_max_closed_pools(n, kpool)
        self.trees = _random_parents(rng, bs, n, topk)
        # prefixes at every offset inside a pool
        self.prefixes = [rng.randint(1, 40) * kpool + b % kpool for b in range(bs)]
        self.reqs = rng.sample(range(_REQUEST_ROWS), bs)
        self.keys = self.randn(bs * n, INDEX_HEAD_DIM).to(torch.bfloat16)
        self.scores = self.randn(bs * n, INDEX_HEAD_DIM).to(torch.bfloat16)
        self.ape = self.randn(kpool, INDEX_HEAD_DIM)
        # the ring before the verify: the requests' prefix tokens
        self.tail_k0 = self.randn(_REQUEST_ROWS, self.tail, INDEX_HEAD_DIM).to(
            torch.bfloat16
        )
        self.tail_score0 = self.randn(_REQUEST_ROWS, self.tail, INDEX_HEAD_DIM).to(
            torch.bfloat16
        )
        self.out_cache_loc = (
            torch.randperm(4096, device=_DEVICE, generator=self.gen)[: bs * n] + 1
        ).to(torch.int64)
        # every candidate pool on a page of its own, at some slot of the page
        self.write_loc = torch.tensor(
            [
                [
                    (b * self.max_closed + p) * _INDEX_PAGE_SIZE
                    + rng.randrange(_INDEX_PAGE_SIZE)
                    for p in range(self.max_closed)
                ]
                for b in range(bs)
            ],
            device=_DEVICE,
            dtype=torch.int64,
        )
        self.plan = SimpleNamespace(
            req=torch.tensor(self.reqs, device=_DEVICE, dtype=torch.int64),
            write_start=torch.tensor(self.prefixes, device=_DEVICE, dtype=torch.int32),
            tail_logical_start=torch.tensor(
                [p // kpool * kpool for p in self.prefixes],
                device=_DEVICE,
                dtype=torch.int32,
            ),
            write_loc=self.write_loc,
            num_draft_tokens=n,
        )

    def randn(self, *shape):
        return torch.randn(*shape, device=_DEVICE, generator=self.gen)

    def new_pool(self):
        return _Pool(
            self.kpool,
            self.n,
            self.tail_k0.clone(),
            self.tail_score0.clone(),
            self.bs * self.max_closed,
        )

    def chain_write(self, pool, keys, scores, rows=None, effective_n=None):
        """The chain verify's write of ``keys`` for the requests ``rows``."""
        rows = list(range(self.bs)) if rows is None else rows
        select = torch.tensor(rows, device=_DEVICE)
        tokens = (select[:, None] * self.n + torch.arange(self.n, device=_DEVICE)).view(
            -1
        )
        kpool_write_tail_and_maybe_compress(
            pool=pool,
            buf=pool.buf,
            key=keys,
            score=scores,
            tail_k=pool.tail_k,
            tail_score=pool.tail_score,
            ape=self.ape,
            req_pool_indices=self.plan.req[select],
            write_start=self.plan.write_start[select],
            tail_logical_start=self.plan.tail_logical_start[select],
            write_loc=self.write_loc[select],
            out_cache_loc=self.out_cache_loc[tokens],
            num_draft_tokens=self.n,
            round_scale=True,
            effective_n_per_batch=effective_n,
        )

    def path_tokens(self, b, path):
        """Request ``b``'s draft tokens reordered so ``path`` comes first, in order;
        the tokens past it keep their node's."""
        order = path + list(range(len(path), self.n))
        rows = torch.tensor([b * self.n + i for i in order], device=_DEVICE)
        return self.keys[rows], self.scores[rows]


# (draft tokens, topk, k-pool, requests)
_SHAPES = [
    (6, 2, 4, 6),
    (6, 3, 4, 5),
    (8, 2, 4, 4),
    (8, 3, 4, 4),
    (6, 2, 2, 4),
    (6, 1, 4, 4),
]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("one_hot_query", [True, False])
def test_window_logits_match_chain_write_of_the_row_path(shape, one_hot_query):
    n, topk, kpool, bs = shape
    v = _Verify(seed=hash(shape) & 0xFFFF, bs=bs, n=n, kpool=kpool, topk=topk)
    rows = bs * n
    width = 64
    sentinel = -123.0

    # the tree description, then the verify's own chain write of every node
    state = TreeVerifyState(rows, n, kpool, v.tail, _DEVICE)
    next_token, next_sibling = _tree_tables(v.trees, n)
    i32 = dict(device=_DEVICE, dtype=torch.int32)
    tree_prepare(
        next_token=next_token,
        next_sibling=next_sibling,
        seq_lens=v.plan.write_start,
        req_pool_indices=v.plan.req.to(torch.int32),
        out_cache_loc=v.out_cache_loc,
        page_table=torch.zeros((rows, 96), **i32),
        row_lens=torch.zeros(rows, **i32),
        dsa_lens=torch.zeros(rows, **i32),
        plan_lens=torch.zeros(rows, **i32),
        plan_pool_lens=torch.zeros(rows, **i32),
        state=state,
        bs=bs,
        topk=topk,
        index_topk=2048,
    )
    pool = v.new_pool()
    v.chain_write(pool, v.keys, v.scores)

    if one_hot_query:
        # one channel a head: q . k is that channel of the key, in any precision
        q = torch.zeros(rows, _HEADS, INDEX_HEAD_DIM, device=_DEVICE)
        channel = torch.randint(
            0, INDEX_HEAD_DIM, (rows, _HEADS, 1), device=_DEVICE, generator=v.gen
        )
        sign = torch.randint(0, 2, (rows, _HEADS, 1), device=_DEVICE, generator=v.gen)
        q.scatter_(2, channel, sign.float() * 2 - 1)
    else:
        q = v.randn(rows, _HEADS, INDEX_HEAD_DIM) * 2
    q_fp8 = q.to(torch.float8_e4m3fn)
    weights = v.randn(rows, _HEADS)
    logits = torch.full((rows, width), sentinel, device=_DEVICE)
    tree_window_logits(
        state=state,
        pool=pool,
        layer_id=0,
        ape=v.ape,
        q_fp8=q_fp8,
        weights=weights,
        logits=logits,
        round_scale=True,
    )
    torch.cuda.synchronize()

    checked = 0
    for b in range(bs):
        prefix = v.prefixes[b]
        for i in range(n):
            r = b * n + i
            path = _root_path(v.trees[b], i)
            length = prefix + len(path)
            # a chain verify of the row's path, on a ring of its own
            ref_pool = v.new_pool()
            keys, scores = v.path_tokens(b, path)
            v.chain_write(
                ref_pool,
                keys,
                scores,
                rows=[b],
                effective_n=torch.tensor([len(path)], **i32),
            )
            window_cols = set()
            for w in range(state.window_pools):
                col = prefix // kpool + w
                window_cols.add(col)
                if (col + 1) * kpool > length:
                    continue  # the row does not see this pool
                key, scale = ref_pool.read_pool(int(v.write_loc[b, w]))
                dots = q_fp8[r].double() @ key.double()
                expect = (torch.relu(dots * scale.double()) * weights[r].double()).sum()
                got = logits[r, col].double()
                # the kernel takes the dot in FP8 arithmetic, as aiter does
                tolerance = 1e-6 if one_hot_query else 3e-4
                bound = tolerance * (
                    (dots.abs() * scale.double() * weights[r].abs().double()).sum()
                    + 1e-6
                )
                assert (got - expect).abs() <= bound, (b, i, w, got, expect)
                checked += 1
            # every other column is left alone
            others = [c for c in range(width) if c not in window_cols]
            assert bool((logits[r, others] == sentinel).all())
    assert checked > 0


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("path_width", ["tokens", "steps"])
def test_commit_matches_chain_write_of_the_accepted_path(shape, path_width):
    n, topk, kpool, bs = shape
    v = _Verify(seed=(hash(shape) & 0xFFFF) + 1, bs=bs, n=n, kpool=kpool, topk=topk)
    # request 0 is a padding row: its first KV slot is the null slot
    v.out_cache_loc[0] = 0
    # the accepted path of each request: the root path of some node
    paths = [_root_path(v.trees[b], v.rng.randrange(n)) for b in range(bs)]
    # accept_index is [bs, steps + 1] wide, which can be less than the draft tokens
    width = n if path_width == "tokens" else max(n - 2, max(len(p) for p in paths))
    accept_index = torch.tensor(
        [
            [b * n + node for node in paths[b]] + [-1] * (width - len(paths[b]))
            for b in range(bs)
        ],
        device=_DEVICE,
        dtype=torch.int64,
    )
    accept_lens = torch.tensor(
        [len(p) for p in paths], device=_DEVICE, dtype=torch.int32
    )

    # tree: the verify's chain write of every node, then the commit
    pool = v.new_pool()
    v.chain_write(pool, v.keys, v.scores)
    after_verify = pool.tail_k.clone()
    tree_commit(
        pool=pool,
        layer_id=0,
        ape=v.ape,
        plan=v.plan,
        accept_index=accept_index,
        accept_lens=accept_lens,
        out_cache_loc=v.out_cache_loc,
        round_scale=True,
    )

    # chain: a verify whose draft tokens are the accepted path, closing the pools
    # the accepted tokens close
    ref_pool = v.new_pool()
    reordered = [v.path_tokens(b, paths[b]) for b in range(bs)]
    v.chain_write(
        ref_pool,
        torch.cat([k for k, _ in reordered]),
        torch.cat([s for _, s in reordered]),
        effective_n=accept_lens,
    )
    torch.cuda.synchronize()

    assert torch.equal(pool.tail_k, ref_pool.tail_k)
    assert torch.equal(pool.tail_score, ref_pool.tail_score)
    # the padding row's ring is untouched
    assert torch.equal(pool.tail_k[v.reqs[0]], v.tail_k0[v.reqs[0]])
    closed = 0
    for b in range(1, bs):
        prefix = v.prefixes[b]
        n_pool = (prefix + len(paths[b])) // kpool - prefix // kpool
        for p in range(n_pool):
            page = int(v.write_loc[b, p]) // _INDEX_PAGE_SIZE
            assert torch.equal(pool.buf[page], ref_pool.buf[page]), (b, p)
            assert bool(pool.buf[page].any())
            closed += 1
        if paths[b] == list(range(len(paths[b]))):
            # a path that is the front chain: the commit changes nothing
            assert torch.equal(pool.tail_k[v.reqs[b]], after_verify[v.reqs[b]])
    assert closed > 0
