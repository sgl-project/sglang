# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Modifications copyright NVIDIA CORPORATION (xk / code vx), 2026
"""xk (code vx): BF16-Q x FP8-KV EXTEND (prefill) attention for the global layers, k_only semantics.

An EXTEND of n new tokens over a cached prefix of P tokens is served as ceil(n / 16) query chunks
of 16 tokens. Chunk j is one work item of the bqv verify kernel (verify_attention.py, code vs) in
its extend mode: its 128 query rows (16 tokens x 8 q heads of one KV head) fill one M = 128 MMA
tile, and its key range is the request's first P + 16 j + 16 keys with the verify kernel's causal
mask over the last 16 (token t of the chunk sees keys < P + 16 j + t + 1), which is exactly the
EXTEND's causal mask. The last chunk of a request is aligned to its end (tokens n - 16 .. n - 1,
overlapping the previous chunk; only its new rows are kept); a request with n < 16 gets leading pad
rows whose outputs are dropped.

Numerics (per the bqv V5 kernel, k_only): Q BF16 end to end (copied bit-exactly into TMEM), K E4M3
widened exactly to BF16 in SMEM, QK^T tcgen05 kind::f16 with FP32 accumulation; softmax FP32 (exp2,
online max, FP32 row sums); P E4M3 x V E4M3 via kind::f8f6f4 with FP32 accumulation; FP32 split
partials and an FP32 merge.

A plan (chunk rows, block-table rows, per-chunk lengths) is built once per forward from host
lengths and shared by every global layer of that forward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from . import verify_attention as VA

CHUNK = VA.MAX_QT_EXTEND  # query tokens per work item (128 rows)
MAX_ITEMS_PER_LAUNCH = VA.MAX_ITEMS  # one KV head per rank: items == chunks


@dataclass
class ExtendPlan:
    rows: int  # chunked rows (chunks x CHUNK)
    chunks: int
    q_src: (
        torch.Tensor
    )  # [rows] int64: source token of each chunk row (clamped for pad rows)
    keep_src: Optional[
        torch.Tensor
    ]  # [tokens] int64: chunk row of each token row (None: identity)
    block_table: torch.Tensor  # [chunks, pages] int32
    seq_lens: torch.Tensor  # [chunks] int32
    identity: (
        bool  # chunk row i == token row i for every i (no gather / scatter needed)
    )


def build_plan(
    prefix_lens: Sequence[int],
    extend_lens: Sequence[int],
    page_table: torch.Tensor,
    device: torch.device,
) -> ExtendPlan:
    """Chunk plan for requests b with prefix_lens[b] cached and extend_lens[b] new tokens, their
    new tokens laid out back to back in the Q / output rows; page_table [reqs, pages] int32.
    Host work is per request only; the per-chunk / per-token indices are built on the device with
    sizes known on the host (no device sync)."""
    req, p_l, n_l, t0_l = [], [], [], []
    t0 = 0
    for b, (p, n) in enumerate(zip(prefix_lens, extend_lens)):
        p, n = int(p), int(n)
        if n > 0:
            req.append(b)
            p_l.append(p)
            n_l.append(n)
            t0_l.append(t0)
            t0 += n
    tokens = t0
    nch_l = [(n + CHUNK - 1) // CHUNK for n in n_l]
    chunks = sum(nch_l)
    identity = all(n % CHUNK == 0 for n in n_l)
    nr = len(req)
    meta = torch.tensor(req + p_l + n_l + t0_l + nch_l, dtype=torch.int64).to(
        device, non_blocking=True
    )
    req_d, p, n, t0, nch = meta.view(5, nr).unbind(0)
    ar = torch.arange(nr, device=device)
    c_first = torch.cumsum(nch, 0) - nch
    # per chunk: request, index j within the request, first token (the last chunk is end-aligned)
    c_req = torch.repeat_interleave(ar, nch, output_size=chunks)
    j = torch.arange(chunks, device=device) - c_first[c_req]
    nc = n[c_req]
    start = torch.where(
        j == nch[c_req] - 1, torch.minimum(j * CHUNK, nc - CHUNK), j * CHUNK
    )
    lens = (p[c_req] + start + CHUNK).to(torch.int32)
    # chunk rows: source token (pad rows of an n < 16 request clamp to its first token)
    t = torch.arange(CHUNK, device=device)
    q_src = (t0[c_req].unsqueeze(1) + (start.unsqueeze(1) + t).clamp(min=0)).flatten()
    keep_src = None
    if not identity:
        # token rows (in order): the chunk row that holds each new token
        t_req = torch.repeat_interleave(ar, n, output_size=tokens)
        tok = torch.arange(tokens, device=device) - t0[t_req]
        tc = c_first[t_req] + torch.minimum(tok // CHUNK, nch[t_req] - 1)
        keep_src = tc * CHUNK + (tok - start[tc])
    return ExtendPlan(
        rows=chunks * CHUNK,
        chunks=chunks,
        q_src=q_src,
        keep_src=keep_src,
        block_table=page_table.index_select(0, req_d[c_req])
        .to(torch.int32)
        .contiguous(),
        seq_lens=lens,
        identity=identity,
    )


def unsupported(k4: torch.Tensor, v4: torch.Tensor, q_heads: int) -> Optional[str]:
    """None if the extend kernel takes this layer (k4 / v4 from VA.paged_view())."""
    why = VA.unsupported(k4, v4, 1, q_heads, 1)
    if why:
        return why
    if k4.shape[2] != 1:
        return f"{k4.shape[2]} KV heads per rank (extend mode serves 1)"
    return None


def compile_extend(num_ctas: Optional[int] = None):
    """Compile ahead of use (not under CUDA graph capture)."""
    device = torch.cuda.current_device()
    num_ctas = num_ctas or VA._sm_count(device)
    return VA._compile(CHUNK, 1, True, num_ctas, device, True, True)


def xk_extend_attn(
    q: torch.Tensor,
    k4: torch.Tensor,
    v4: torch.Tensor,
    plan: ExtendPlan,
    out: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
    num_ctas: Optional[int] = None,
) -> torch.Tensor:
    """q, out: [tokens, 8 * 128] BF16 (one KV head per rank); k4, v4: VA.paged_view() of the FP8
    K / V caches. Runs after the K/V of the new tokens are stored (no PDL on the main kernel)."""
    device = q.device.index
    num_ctas = num_ctas or VA._sm_count(device)
    kernel = VA._compile(CHUNK, 1, True, num_ctas, device, True, True)
    ws = VA._workspace_extend(device, num_ctas)
    es = k4.element_size()
    st = [x * es // 16 for x in k4.stride()]  # page, slot, head (16 B units)
    kb, vb = VA._bytes(k4), VA._bytes(v4)
    if plan.identity:
        q_c, o_c = q, out
    else:
        q_c = q.index_select(0, plan.q_src)
        o_c = torch.empty_like(q_c)
    scale_log2 = scale * k_scale * VA.LOG2E
    for c0 in range(0, plan.chunks, MAX_ITEMS_PER_LAUNCH):
        c1 = min(plan.chunks, c0 + MAX_ITEMS_PER_LAUNCH)
        r0, r1 = c0 * CHUNK, c1 * CHUNK
        kernel(
            q_c[r0:r1],
            kb,
            vb,
            plan.block_table[c0:c1],
            plan.seq_lens[c0:c1],
            o_c[r0:r1],
            ws,
            k4.shape[0],
            st[1],
            st[2],
            st[0],
            scale_log2,
            v_scale,
        )
    if not plan.identity:
        torch.index_select(o_c, 0, plan.keep_src, out=out)
    return out
