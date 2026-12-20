# Adapted from FLA chunk_delta_h.py and chunk_o.py.
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
"""SM120 GDN prefill for one sequence of complete 64-token chunks."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.fla.op import exp, safe_exp


@triton.jit(do_not_specialize=["N"])
def _update_output(
    q,
    k,
    w,
    u,
    g,
    initial,
    ids,
    out,
    scale,
    pitch,
    N,
    BV: tl.constexpr,
    CHUNK_MAJOR: tl.constexpr,
):
    # A CTA owns 32 value columns of one head for the entire sequence.
    # H stays in FP32 across chunks. Only the MMA inputs round to BF16.
    head = tl.program_id(0)
    j = tl.program_id(1) * BV + tl.arange(0, BV)
    i = tl.arange(0, 64)
    kk = tl.arange(0, 64)
    slot = tl.load(ids).to(tl.int64)
    ps = initial + slot * pitch + head * 128 * 128 + j[:, None] * 128 + kk[None, :]
    h0 = tl.load(ps, mask=slot >= 0, other=0.0).to(tl.float32)
    h1 = tl.load(ps + 64, mask=slot >= 0, other=0.0).to(tl.float32)
    for t in tl.range(0, N):
        row = t * 64 + i
        pq = (row[:, None] * 16 + head // 3) * 128 + kk[None, :]
        if CHUNK_MAJOR:
            # W and U are private [chunk, head, 64, 128] tiles.
            tile = ((t * 48 + head) * 64 + i[:, None]) * 128
        else:
            tile = (row[:, None] * 48 + head) * 128
        pw = tile + kk[None, :]
        pu = tile + j[None, :]
        po = (row[:, None] * 48 + head) * 128 + j[None, :]
        q0 = tl.load(q + pq)
        q1 = tl.load(q + pq + 64)
        k0 = tl.load(k + pq)
        k1 = tl.load(k + pq + 64)
        w0 = tl.load(w + pw)
        w1 = tl.load(w + pw + 64)
        b0 = h0.to(tl.bfloat16)
        b1 = h1.to(tl.bfloat16)
        gate = tl.load(g + row * 48 + head)
        end = tl.load(g + (t * 64 + 63) * 48 + head)
        m = tl.dot(w0, tl.trans(b0))
        m = tl.dot(w1, tl.trans(b1), m)
        delta = tl.load(u + pu) - m
        a = tl.dot(q0, tl.trans(k0))
        a = tl.dot(q1, tl.trans(k1), a)
        a = tl.where(
            i[:, None] >= i[None, :], a * safe_exp(gate[:, None] - gate[None, :]), 0.0
        )
        prev = tl.dot(q0, tl.trans(b0))
        prev = tl.dot(q1, tl.trans(b1), prev)
        val = tl.dot(a.to(tl.bfloat16), delta.to(tl.bfloat16))
        z = prev * exp(gate)[:, None]
        # Match the SM120 unfused kernel's multiply-add rounding.
        y = tl.fma(z, tl.full((64, BV), scale, tl.float32), val * scale)
        tl.store(out + po, y.to(tl.bfloat16))
        new = (delta * safe_exp(end - gate)[:, None]).to(tl.bfloat16)
        # Do not pass the old state as an MMA accumulator.
        h0 = h0 * exp(end) + tl.trans(tl.dot(tl.trans(k0), new))
        h1 = h1 * exp(end) + tl.trans(tl.dot(tl.trans(k1), new))
    tl.store(ps, h0, mask=slot >= 0)
    tl.store(ps + 64, h1, mask=slot >= 0)


def fused_gdn_prefill(q, k, v, g, beta, state, ids) -> torch.Tensor:
    # Exactly one aligned contiguous sequence. No state checkpoint is requested.
    t = q.shape[1]
    q = l2norm_fwd(q.contiguous())
    k = l2norm_fwd(k.contiguous())
    v = v.contiguous()
    beta = beta.contiguous()
    # Avoid building a variable-length chunk table for a single full sequence.
    g = chunk_local_cumsum(g.contiguous(), chunk_size=64)
    nt = t // 64
    # The packed layout helps long prompts but adds overhead on short ones.
    chunk_major = t >= 4096
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k, v, g, beta, sm120_wide_tiles=True, sm120_chunk_major=chunk_major
    )
    o = torch.empty_like(v)
    _update_output[(48, 4)](
        q,
        k,
        w,
        u,
        g,
        state,
        ids,
        o,
        128**-0.5,
        state.stride(0),
        nt,
        32,
        CHUNK_MAJOR=chunk_major,
        num_warps=4,
        num_stages=2,
    )
    return o


def can_fuse_gdn_prefill(q, k, v, g, beta, state, ids, cu) -> bool:
    if any(x is None for x in (q, k, v, g, beta, state, ids, cu)) or q.ndim != 4:
        return False
    t = q.shape[1]
    return (
        q.is_cuda
        and not torch.compiler.is_compiling()
        and torch.cuda.get_device_capability(q.device) == (12, 0)
        and 1024 <= t <= 16384
        and t % 64 == 0
        and ids.dtype in (torch.int32, torch.int64)
        and cu.dtype in (torch.int32, torch.int64)
        and q.shape == k.shape == (1, t, 16, 128)
        and v.shape == (1, t, 48, 128)
        and g.shape == beta.shape == (1, t, 48)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and g.dtype == torch.float32
        and beta.dtype in (torch.float32, torch.bfloat16)
        and state.dtype == torch.float32
        and state.ndim == 4
        and state.shape[1:] == (48, 128, 128)
        and state.stride()[1:] == (128 * 128, 128, 1)
        and state.stride(0) >= 48 * 128 * 128
        and ids.shape == (1,)
        and cu.shape == (2,)
        and ids.is_contiguous()
        and cu.is_contiguous()
        and all(x.device == q.device for x in (k, v, g, beta, state, ids, cu))
        and not torch.cuda.is_current_stream_capturing()
    )
