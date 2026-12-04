"""Inputs and references for the SM90 QSA tile-union sparse prefill tests and benchmark.

Indices follow the QSA layout of Qwen4-35B-A3B: rows below position 2051 select every
visible token, later rows 512 4-token blocks (the 8 local blocks forced, the rest from
per-request block scores plus per-row noise, which sets how much neighbouring rows
overlap) and the 0-3 token causal tail.
"""

from itertools import accumulate
from types import SimpleNamespace
from typing import Optional

import torch

from sglang.kernels.ops.attention.qsa_prefill import tile_union_sm90 as tu
from sglang.srt.layers.attention.qsa.sparse_attn import (
    pack_qsa_prefill_kv,
    sparse_gqa_fwd_interface_triton,
    sparse_gqa_fwd_interface_triton_ck,
)

HQ, HKV, D, TOPK = 16, 2, 256, 2051
PAGE = 64


def qsa_rows(gen, q_len, kv_len, noise, random_tiles=0.0):
    """QSA indices [q_len, 2051] of one request; ``noise`` is the per-row score noise
    relative to the per-request block scores (large = independent rows), and a
    ``random_tiles`` share of 8-row tiles gets independent selections."""
    pos = torch.arange(kv_len - q_len, kv_len, device="cuda")
    out = torch.full((q_len, TOPK), -1, dtype=torch.int32, device="cuda")
    dense = pos < TOPK
    if dense.any():
        r = torch.nonzero(dense).flatten()
        cols = torch.arange(TOPK, device="cuda")
        out[r] = torch.where(cols[None, :] <= pos[r, None], cols[None, :], -1).int()
    sparse = torch.nonzero(~dense).flatten()
    if sparse.numel() == 0:
        return out
    nblk_max = (kv_len) // 4
    base = torch.rand(nblk_max, generator=gen, device="cuda")
    tile_random = (
        torch.rand(q_len // 8 + 1, generator=gen, device="cuda") < random_tiles
    )
    for c in range(0, sparse.numel(), 512):
        r = sparse[c : c + 512]
        p = pos[r]
        nblk = (p + 1) // 4
        blocks = torch.arange(nblk_max, device="cuda")
        row_noise = torch.where(tile_random[r // 8, None], 100.0, noise)
        score = base[None, :] + row_noise * torch.rand(
            (r.numel(), nblk_max), generator=gen, device="cuda"
        )
        score = torch.where(
            blocks[None, :] >= nblk[:, None] - 8, 1e9, score
        )  # local blocks
        score = torch.where(blocks[None, :] < nblk[:, None], score, -1.0)
        sel = score.topk(512, dim=1).indices.sort(dim=1).values
        toks = (sel[:, :, None] * 4 + torch.arange(4, device="cuda")).reshape(
            r.numel(), 2048
        )
        tail = nblk[:, None] * 4 + torch.arange(3, device="cuda")
        tail = torch.where(tail <= p[:, None], tail, -1)
        out[r] = torch.cat([toks, tail], dim=1).int()
    return out


def qsa_batch(
    seed, reqs, *, noise=0.3, random_tiles=0.0, q_scale=1.0, slots=None, single_every=0
):
    """reqs: [(q_len, kv_len)]. Slots mode (any prefix, or forced) builds a shuffled paged pool."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q_lens = [q for q, _ in reqs]
    kv_lens = [k for _, k in reqs]
    slots = any(q != k for q, k in reqs) if slots is None else slots
    T = sum(q_lens)
    idx = torch.cat([qsa_rows(gen, q, k, noise, random_tiles) for q, k in reqs])
    if single_every:
        pos = torch.cat([torch.arange(k - q, k, device="cuda") for q, k in reqs])
        rows = torch.arange(0, T, single_every, device="cuda")
        own = idx[rows, (idx[rows] >= 0).sum(1) // 2]
        idx[rows] = -1
        idx[rows, 0] = torch.where(rows % 2 == 0, own, pos[rows].int())
    q = (torch.randn((T, HQ, D), generator=gen, device="cuda") * q_scale).bfloat16()
    cu = [0]
    for n in q_lens:
        cu.append(cu[-1] + n)
    b = SimpleNamespace(
        q=q, idx=idx.contiguous(), q_lens=q_lens, kv_lens=kv_lens, slots=slots, T=T
    )
    b.cu_q = torch.tensor(cu, dtype=torch.int64, device="cuda")
    b.kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    b.cu_k = torch.tensor([0, *accumulate(kv_lens)], dtype=torch.int32, device="cuda")
    if not slots:
        b.k = torch.randn((T, HKV, D), generator=gen, device="cuda").bfloat16()
        b.v = torch.randn((T, HKV, D), generator=gen, device="cuda").bfloat16()
        b.r2t = b.req = None
        return b
    pages = [-(-k // PAGE) for k in kv_lens]
    n_pages = sum(pages) + 1  # page 0 is never handed out
    perm = torch.randperm(n_pages - 1, generator=gen, device="cuda") + 1
    width = PAGE * max(pages)
    b.r2t = torch.zeros((len(reqs) + 1, width), dtype=torch.int32, device="cuda")
    off = 0
    for i, n in enumerate(pages):
        tok = torch.arange(n * PAGE, device="cuda")
        b.r2t[i + 1, : n * PAGE] = (perm[off + tok // PAGE] * PAGE + tok % PAGE).int()
        off += n
    b.req = torch.arange(1, len(reqs) + 1, dtype=torch.int64, device="cuda")
    b.k = torch.randn((n_pages * PAGE, HKV, D), generator=gen, device="cuda").bfloat16()
    b.v = torch.randn((n_pages * PAGE, HKV, D), generator=gen, device="cuda").bfloat16()
    return b


def kv_row(b, req, p):
    return b.r2t[b.req[req], p].long() if b.slots else b.cu_q[req] + p


def reference(b, rows, scale):
    """fp32 attention of the given rows over their selections."""
    req = torch.searchsorted(b.cu_q, rows, right=True) - 1
    ii = b.idx[rows].long()
    valid = ii >= 0
    tok = kv_row(b, req[:, None], ii.clamp(min=0))
    k, v = b.k[tok].float(), b.v[tok].float()  # [n, TOPK, HKV, D]
    q = b.q[rows].float().view(-1, HKV, HQ // HKV, D)
    s = torch.einsum("ngjd,nkgd->ngjk", q, k) * scale
    s = s.masked_fill(~valid[:, None, None, :], float("-inf"))
    o = torch.einsum("ngjk,nkgd->ngjd", torch.softmax(s, -1), v)
    return o.reshape(-1, HQ, D)


def triton_prefill(b, scale):
    """The Triton kernels the QSA backend runs for prefill (packed rows, or pool slots
    packed into a bf16 copy of each request's context first)."""
    if not b.slots:
        return sparse_gqa_fwd_interface_triton(
            b.q, b.k, b.v, max(b.kv_lens), b.idx, b.cu_q.int(), scale
        )
    pk, pv = pack_qsa_prefill_kv(
        k=b.k, v=b.v, req_to_token=b.r2t, req_indices=b.req, cu_k=b.cu_k, total_k=sum(b.kv_lens),
        max_k=max(b.kv_lens), output_dtype=torch.bfloat16,
    )  # fmt: skip
    return sparse_gqa_fwd_interface_triton_ck(
        b.q,
        pk,
        pv,
        b.idx,
        b.cu_q.int(),
        b.cu_k,
        b.kv_lens_t,
        scale,
        max_q=max(b.q_lens),
    )


def tile_union_plan(b, scratch, cute_ready):
    return tu.tile_union_plan(
        q_lens=b.q_lens, kv_lens_cpu=b.kv_lens, q=b.q, k=b.k, v=b.v, indices=b.idx, cu_seqlens_q=b.cu_q,
        cu_seqlens_k=b.cu_q, kv_lens=b.kv_lens_t, scratch=scratch, cute_ready=cute_ready,
        req_to_token=b.r2t, req_pool_indices=b.req,
    )  # fmt: skip


def tile_union_run(b, scratch, plan, scale, q: Optional[torch.Tensor] = None):
    assert not plan.fallback, plan.fallback
    return tu.qsa_tile_union_prefill_sm90(
        plan=plan, q=b.q if q is None else q, k=b.k, v=b.v, indices=b.idx, cu_seqlens_q=b.cu_q,
        cu_seqlens_k=b.cu_q, kv_lens=b.kv_lens_t, scale=scale, scratch=scratch, req_to_token=b.r2t,
        req_pool_indices=b.req,
    )  # fmt: skip
