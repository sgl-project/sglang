# SPDX-License-Identifier: Apache-2.0
"""SGLang adapter to FlashInfer's unmodified sparse_deco_attention API."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .layout import check_selected


@triton.jit
def _pack_gqa(
    Q, K, V, OQ, OK, OV, n, heads, start, H: tl.constexpr, COPY_Q: tl.constexpr
):
    # A single coalesced pass, with the eight replicated KV lanes sharing L1.
    tile = tl.program_id(0).to(tl.int64)
    idx = tile * 16 + tl.arange(0, 16)
    r = idx // H
    head = idx % H + start
    d = tl.arange(0, 128)
    dst = idx[:, None] * 128 + d[None, :]
    src = (r * (heads // 8) + head // 8)[:, None] * 128 + d[None, :]
    valid = r < n
    if COPY_Q:
        q = tl.load(
            Q + (r * heads + head)[:, None] * 128 + d[None, :], valid[:, None], 0.0
        )
        tl.store(OQ + dst, q)
    k = tl.load(K + src, valid[:, None], 0.0)
    v = tl.load(V + src, valid[:, None], 0.0)
    tl.store(OK + dst, k)
    tl.store(OV + dst, v)


@triton.jit
def _last(
    Q,
    K,
    V,
    Ids,
    Y,
    L,
    n,
    blocks,
    keep,
    heads,
    start,
    H: tl.constexpr,
    ADD: tl.constexpr,
    B: tl.constexpr,
):
    # The final sorted ID is the only one that can refer to a partial tile.
    # Compute one selected tile directly, omitting every padded KV lane.
    i = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    j = i // (128 // B)
    r = i * B + tl.arange(0, B)
    t = tl.load(Ids + ((h + start) * blocks + j) * keep + keep - 1)
    c = t.to(tl.int64) * 128 + tl.arange(0, 128)
    d = tl.arange(0, 128)
    off = (r * heads + (start + h))[:, None] * 128 + d[None, :]
    kv = (c * (heads // 8) + (start + h) // 8)[:, None] * 128 + d[None, :]
    q = tl.load(Q + off, r[:, None] < n, 0.0)
    k = tl.load(K + kv, c[:, None] < n, 0.0)
    v = tl.load(V + kv, c[:, None] < n, 0.0)
    score = tl.dot(q, tl.trans(k)) * 0.08838834764831845
    score = tl.where(c[None, :] < n, score, -float("inf"))
    peak = tl.max(score, 1)
    prob = tl.exp(score - peak[:, None])
    z = tl.sum(prob, 1)
    partial = tl.dot(prob.to(tl.bfloat16), v)
    dst = (r * H + h)[:, None] * 128 + d[None, :]
    li = h * (blocks * 128) + r
    if ADD:
        a = tl.load(Y + dst, r[:, None] < n, 0.0).to(tl.float32)
        la = tl.load(L + li, r < n, 0.0)
        top = tl.maximum(la, peak)
        wa = tl.exp(la - top)
        wb = tl.exp(peak - top)
        z = wa + wb * z
        partial = a * wa[:, None] + partial * wb[:, None]
        peak = top
    tl.store(Y + dst, partial * (1.0 / z)[:, None], r[:, None] < n)
    tl.store(L + li, peak + tl.log(z), r < n)


def _pack(q, k, v, n, start, h, size, use_q):
    aq = q[:n] if use_q else q.new_empty((size, h, 128))
    ak, av = q.new_empty((2, size, h, 128)).unbind()
    _pack_gqa[(size * h // 16,)](
        q, k, v, aq, ak, av, n, q.shape[1], start, h, not use_q, num_warps=4
    )
    return aq, ak, av


def _chunk(q, k, v, ids, n, start, h):
    from flashinfer.sparse_deco import sparse_deco_attention

    heads = q.shape[1]
    blocks, keep = ids.shape[-2:]
    size = blocks * 128
    tail = n != size
    width = keep - int(tail)
    if width:
        use_q = not tail and heads == h and q.data_ptr() % 256 == 0
        aq, ak, av = _pack(q, k, v, n, start, h, size, use_q)
        core = ids[start : start + h, :, :width].contiguous()
        y, lse = sparse_deco_attention(
            aq[None],
            ak[None],
            av[None],
            core[None],
            pv_mass_skip=False,
            skip_v_mean_compensation=False,
        )
        y, lse = y[0], lse[0]
    else:
        y = q.new_empty((size, h, 128))
        lse = q.new_empty((h, size), dtype=torch.float32)
    if tail:
        block = 64 if torch.cuda.get_device_capability(q.device) == (12, 0) else 128
        _last[(triton.cdiv(n, block), h)](
            q,
            k,
            v,
            ids,
            y,
            lse,
            n,
            blocks,
            keep,
            heads,
            start,
            h,
            width > 0,
            block,
            num_warps=4 if block == 64 else 8,
        )
    return y[:n], lse[:, :n]


@torch.inference_mode()
def selected(q, k, v, ids, n):
    """DECO NVFP4 on Blackwell, with a masked tail for a partial KV128."""
    check_selected(q, k, v, ids, n)
    if ids.shape[-1] == 0:
        raise ValueError("DECO requires at least one selected block")
    h = q.shape[1]
    if torch.cuda.get_device_capability(q.device) not in (
        (10, 0),
        (10, 3),
        (12, 0),
    ):
        raise NotImplementedError(
            "FlashInfer sparse DECO requires SM100, SM103 or SM120"
        )
    # Bound transient memory for Ulysses 1/2 and cap the internal 32-bit offsets.
    rows = ids.shape[1] * 128
    step = min(h, max(8, (6_000_000 // (8 * rows)) * 8))
    with torch.cuda.device(q.device):
        if step == h:
            return _chunk(q, k, v, ids, n, 0, h)
        y = q.new_empty((n, h, 128))
        l = q.new_empty((h, n), dtype=torch.float32)
        for first in range(0, h, step):
            width = min(step, h - first)
            a, b = _chunk(q, k, v, ids, n, first, width)
            y[:, first : first + width].copy_(a)
            l[first : first + width].copy_(b)
            del a, b
        return y, l
