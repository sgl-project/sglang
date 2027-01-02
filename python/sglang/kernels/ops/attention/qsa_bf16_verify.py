# SPDX-License-Identifier: Apache-2.0
"""BF16 multi-request sparse attention with in-place KV update for SM120."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# FP32 range reduction and minimax P5/Q2 data per NumPy v2.4.6,
# numpy/_core/src/umath/npy_simd_data.h (see qsa_bf16_verify.LICENSE.numpy).
# The argument is max-shifted. Handle masked entries before range reduction.
@triton.jit
def _exp_shifted(x):
    active = x > -103.97208404541016
    v = tl.where(active, x, 0.0)
    n = libdevice.rint(v * 1.4426950408889634)
    r = tl.fma(n, -0.693145752, v)
    r = tl.fma(n, -1.42860677e-6, r)
    num = tl.fma(r, 0.0005082762527590694, 0.006757896990527505)
    num = tl.fma(r, num, 0.05114512081637298)
    num = tl.fma(r, num, 0.24736154348955208)
    num = tl.fma(r, num, 0.7257664613233124)
    num = tl.fma(r, num, 1.0)
    den = tl.fma(r, 0.0215950937568583, -0.27423353904116675)
    den = tl.fma(r, den, 1.0)
    value = libdevice.ldexp(tl.div_rn(num, den), n.to(tl.int32))
    return tl.where(active, value, 0.0)


@triton.jit
def _place(
    K,
    V,
    NK,
    NV,
    LOC,
    MAP,
    REQ,
    IDS,
    LEN,
    POS,
    SLOTS,
    N,
    capacity,
    requests,
    nslots,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SM: tl.constexpr,
    SB: tl.constexpr,
    TILE: tl.constexpr,
    STRIDE: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    where = tl.load(LOC + r)
    if part == 0:
        # Only complete the pool write here. Other CTAs read metadata only.
        if (where > 0) & (where < nslots):
            d = tl.arange(0, 512)
            tl.store(K + where * 512 + d, tl.load(NK + r * SK + d))
            tl.store(V + where * 512 + d, tl.load(NV + r * SV + d))
        return
    req = tl.load(REQ + r)
    live = (where > 0) & (where < nslots) & (req >= 0) & (req < requests)
    lim = tl.minimum(tl.load(LEN + r), capacity)
    n = tl.maximum(0, tl.minimum(tl.load(POS + r), lim - 1) + 1)
    full = n // 4
    end = tl.minimum(full, 512) * 4
    size = tl.where(live, end + n % 4, 0)
    if part == 1:
        tl.store(N + r, size)
    start = (part - 1) * TILE
    if start >= size:
        return
    j = start + tl.arange(0, TILE)
    bid = tl.load(IDS + r * SB + j // 4, j < end, other=-1)
    selected = (bid >= 0) & (bid < full)
    pos = tl.where(selected, bid * 4 + j % 4, full * 4 + (j - end))
    mask = (j < size) & ((j >= end) | selected)
    slot = tl.load(MAP + req.to(tl.int64) * SM + pos, mask, other=0)
    tl.store(
        SLOTS + r * STRIDE + j,
        tl.where((slot > 0) & (slot < nslots), slot, 0),
        j < size,
    )


@triton.jit
def _attend(
    Q,
    K,
    V,
    SLOTS,
    LEN,
    PARTIAL,
    STATS,
    MAXV,
    scale,
    SQ: tl.constexpr,
    SH: tl.constexpr,
    STRIDE: tl.constexpr,
    NP: tl.constexpr,
    SPAN: tl.constexpr,
    B: tl.constexpr,
):
    # Neighbouring CTAs touch the same request, without assuming equal selections.
    pid = tl.program_id(0)
    group = pid // (8 * NP)
    s = (pid // 8) % NP
    kv = (pid // 4) % 2
    row = (group * 4 + pid % 4).to(tl.int64)
    gh = tl.arange(0, 16)
    h = kv * 8 + gh
    ok = gh < 8
    d = tl.arange(0, 256)
    base = (row * 16 + h) * NP + s
    end = tl.minimum(tl.load(LEN + row), (s + 1) * SPAN)
    start = s * SPAN
    if start >= end:
        # No partial read for this split; initialize only the reduction metadata.
        tl.store(STATS + base * 2, float("-inf"), ok)
        tl.store(STATS + base * 2 + 1, 0.0, ok)
        return

    q = tl.load(Q + row * SQ + h[:, None] * SH + d[None, :], ok[:, None], 0.0)
    mx = tl.full((16,), float("-inf"), tl.float32)
    den = tl.full((16,), 0.0, tl.float32)
    val = tl.full((16, 256), 0.0, tl.float32)
    vmax = tl.full((), 0.0, tl.float32)
    for lo in range(start, end, B):
        tok = lo + tl.arange(0, B)
        slot = tl.load(SLOTS + row * STRIDE + tok, tok < end, other=0)
        valid = slot > 0
        off = (slot.to(tl.int64) * 512 + kv * 256)[:, None] + d[None, :]
        k = tl.load(K + off, valid[:, None], 0.0)
        v = tl.load(V + off, valid[:, None], 0.0)
        vmax = tl.maximum(vmax, tl.max(tl.abs(v.to(tl.float32))))
        # Subtract the row maximum before converting differences to base two.
        z = tl.dot(q, tl.trans(k)) * scale
        z = tl.where(valid[None, :], z, float("-inf"))
        new_mx = tl.maximum(mx, tl.max(z, 1))
        safe = tl.where(new_mx == float("-inf"), 0.0, new_mx)
        prob = tl.exp2((z - safe[:, None]) * 1.4426950408889634)
        a = tl.exp2((mx - safe) * 1.4426950408889634)
        den = den * a + tl.sum(prob, 1)
        # Retain the residual instead of rounding nearly identical weights
        # to a single value before a cancellation in the value projection.
        hi = prob.to(tl.bfloat16)
        lo_prob = (prob - hi.to(tl.float32)).to(tl.bfloat16)
        val = tl.dot(hi, v, val * a[:, None])
        val = tl.dot(lo_prob, v, val)
        mx = new_mx
    tl.store(MAXV + base, vmax, ok)
    tl.store(STATS + base * 2, mx, ok)
    tl.store(STATS + base * 2 + 1, den, ok)
    tl.store(PARTIAL + base[:, None] * 256 + d[None, :], val, ok[:, None])


@triton.jit
def _reduce(P, T, MAXV, REDO, O, NP: tl.constexpr, PAD: tl.constexpr):
    i = tl.program_id(0)
    s = tl.arange(0, PAD)
    d = tl.arange(0, 256)
    ix = i * NP + s
    m = tl.load(T + ix * 2, s < NP, other=float("-inf"))
    l = tl.load(T + ix * 2 + 1, s < NP, other=0.0)
    mx = tl.max(m, 0)
    a = tl.exp2((m - tl.where(mx == float("-inf"), 0.0, mx)) * 1.4426950408889634)
    p = tl.load(P + ix[:, None] * 256 + d[None, :], (l > 0)[:, None], other=0.0)
    den = tl.sum(a * l, 0)
    o = tl.sum(p * a[:, None], 0) / tl.where(den > 0, den, 1.0)
    tl.store(O + i * 256 + d, o.to(tl.bfloat16))

    bound = tl.max(tl.load(MAXV + ix, l > 0, other=0.0), 0)
    finite = tl.abs(o) <= 3.3895313892515355e38
    signal = tl.max(tl.where(finite, tl.abs(o), 0.0), 0)
    unstable = (tl.min(finite.to(tl.int32), 0) == 0) | (signal < bound * (1.0 / 128.0))
    tl.store(REDO + i, unstable.to(tl.int32))


@triton.jit
def _paired_norm(S, length):
    # Reconstruct the FP32 pairwise sum with eight lane accumulators.
    # Each of the 32 leaves spans at most 128 positions (2051 maximum).
    leaf = tl.arange(0, 32)
    begin = tl.full((32,), 0, tl.int32)
    count = tl.full((32,), 0, tl.int32) + length
    for depth in tl.static_range(5):
        left = tl.where(count > 128, (count // 16) * 8, count)
        right = (leaf & (16 >> depth)) != 0
        begin += tl.where(right, left, 0)
        count = tl.where(right, count - left, left)
    lanes = tl.arange(0, 8)
    vec = tl.full((32, 8), 0.0, tl.float32)
    groups = (count // 8) * 8
    for offset in range(0, 128, 8):
        ptr = begin[:, None] + offset + lanes[None, :]
        vec += tl.load(S + ptr, offset < groups[:, None], other=0.0)
    a, b = tl.split(tl.reshape(vec, (32, 4, 2)))
    c, d = tl.split(tl.reshape(a + b, (32, 2, 2)))
    e, f = tl.split(c + d)
    total = e + f
    for offset in range(7):
        pos = groups + offset
        total += tl.load(S + begin + pos, pos < count, other=0.0)
    ab, ba = tl.split(tl.reshape(total, (16, 2)))
    cd, dc = tl.split(tl.reshape(ab + ba, (8, 2)))
    ef, fe = tl.split(tl.reshape(cd + dc, (4, 2)))
    gh, hg = tl.split(tl.reshape(ef + fe, (2, 2)))
    ij, ji = tl.split(gh + hg)
    return ij + ji


@triton.jit
def _replay(
    Q,
    K,
    V,
    SLOTS,
    LEN,
    REDO,
    SCORE,
    O,
    scale,
    SQ: tl.constexpr,
    SH: tl.constexpr,
    STRIDE: tl.constexpr,
    B: tl.constexpr,
):
    # Keep this cold path on device so replay needs no host decisions.
    i = tl.program_id(0).to(tl.int64)
    if tl.load(REDO + i) == 0:
        return
    row = i // 16
    h = i % 16
    kv = h // 8
    d = tl.arange(0, 256)
    q = tl.load(Q + row * SQ + h * SH + d).to(tl.float32)
    end = tl.load(LEN + row)
    score = SCORE + i * STRIDE
    address = SLOTS + row * STRIDE
    peak = tl.full((), float("-inf"), tl.float32)
    for lo in range(0, end, B):
        t = lo + tl.arange(0, B)
        ids = tl.load(address + t, t < end, other=0)
        offs = ids.to(tl.int64) * 512 + kv * 256
        key = tl.load(K + offs[:, None] + d[None, :], ids[:, None] > 0, other=0.0)
        z = tl.sum(q[None, :] * key.to(tl.float32), 1) * scale
        z = tl.where(ids > 0, z, float("-inf"))
        peak = tl.maximum(peak, tl.max(z, 0))
        tl.store(score + t, z, t < end)
    tl.debug_barrier()
    if peak == float("-inf"):
        return
    j = tl.arange(0, 4096)
    z = tl.load(score + j, j < end, other=float("-inf"))
    prob = _exp_shifted(z - peak)
    valid = (j < end) & (z != float("-inf"))
    dense = tl.cumsum(valid.to(tl.int32), 0) - 1
    tl.debug_barrier()
    tl.store(score + dense, prob, valid)
    tl.debug_barrier()
    norm = _paired_norm(score, tl.sum(valid.to(tl.int32), 0))
    tl.debug_barrier()
    tl.store(score + j, tl.div_rn(prob, norm), j < end)
    tl.debug_barrier()
    # Normalize before the value product. Accumulate in logical token order.
    out = tl.full((256,), 0.0, tl.float32)
    for t in range(0, end):
        slot = tl.load(address + t)
        p = tl.load(score + t)
        off = slot.to(tl.int64) * 512 + kv * 256
        v = tl.load(V + off + d, slot > 0, other=0.0).to(tl.float32)
        out = tl.fma(v, p, out)
    tl.store(O + i * 256 + d, out.to(tl.bfloat16))


def _supports(
    q, k_cache, v_cache, new_k, new_v, loc, table, req, ids, lens, pos, scale
):
    # Shape/stride only; map ownership, chain ordering and distinct writable locations
    # are invariants of the calling scheduler. Never read device values on the host.
    if q.ndim != 3 or table.ndim != 2:
        return False
    r = q.shape[0]
    if (
        r not in (8, 32, 128)
        or not q.is_cuda
        or q.shape[1:] != (16, 256)
        or not isinstance(scale, float)
        or torch.are_deterministic_algorithms_enabled()
        or torch.cuda.get_device_capability(q.device) != (12, 0)
        or torch.cuda.current_device() != q.device.index
    ):
        return False
    if any(
        t.device != q.device or t.ndim == 0 or t.stride(-1) != 1
        for t in (q, k_cache, v_cache, new_k, new_v, loc, table, req, ids, lens, pos)
    ):
        return False
    if any(t.dtype != torch.bfloat16 for t in (q, k_cache, v_cache, new_k, new_v)):
        return False
    if (
        k_cache.shape[1:] != (2, 256)
        or k_cache.shape != v_cache.shape
        or k_cache.size(0) < 1
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return False
    if any(t.shape != (r, 2, 256) or t.stride(1) != 256 for t in (new_k, new_v)):
        return False
    return (
        loc.shape == (r,)
        and loc.dtype == torch.int64
        and table.dtype == ids.dtype == torch.int32
        and ids.shape == (r, 512)
        and all(t.shape == (r,) and t.dtype == torch.int32 for t in (req, lens, pos))
    )


def qsa_bf16_verify(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    loc: torch.Tensor,
    req_to_token: torch.Tensor,
    row_requests: torch.Tensor,
    blocks: torch.Tensor,
    seq_lens: torch.Tensor,
    qpos: torch.Tensor,
    scale: float,
) -> torch.Tensor | None:
    """Append four-token chains and attend to their selected BF16 KV slots.

    SM120 only. Queries are [8, 32 or 128 rows, 16 heads, 256 dims]. Each
    row selects up to 512 four-token logical blocks plus a causal tail.
    The caller owns the request mapping and distinct nonzero write slots.
    Slot zero marks padding. Unsupported inputs return None before any write.
    """
    if not _supports(
        q,
        k_cache,
        v_cache,
        new_k,
        new_v,
        loc,
        req_to_token,
        row_requests,
        blocks,
        seq_lens,
        qpos,
        scale,
    ):
        return None
    rows = q.shape[0]
    split_tokens = {8: 64, 32: 128, 128: 256}[rows]
    block = 32
    warps = 4
    stages = 2
    # 2051 slots with aligned row bases.
    stride = 2080
    parts = triton.cdiv(2051, split_tokens)

    def alloc(shape, dtype):
        return torch.empty(shape, device=q.device, dtype=dtype)

    slots = alloc((rows, stride), torch.int32)
    size = alloc(rows, torch.int32)
    p = alloc((rows * 16 * parts, 256), torch.float32)
    t = alloc((rows * 16 * parts, 2), torch.float32)
    out = alloc(q.shape, q.dtype)
    vmax = alloc(rows * 16 * parts, torch.float32)
    redo = alloc(rows * 16, torch.int32)
    # Even the widest split reserves 9 * 256 values per head. After reduction
    # all partials are dead, so the same stream can reuse them for 2080 scores.
    scores = p
    _place[(rows, 10)](
        k_cache,
        v_cache,
        new_k,
        new_v,
        loc,
        req_to_token,
        row_requests,
        blocks,
        seq_lens,
        qpos,
        slots,
        size,
        req_to_token.shape[1],
        req_to_token.shape[0],
        k_cache.shape[0],
        new_k.stride(0),
        new_v.stride(0),
        req_to_token.stride(0),
        blocks.stride(0),
        256,
        stride,
        num_warps=2,
    )
    _attend[(rows * 2 * parts,)](
        q,
        k_cache,
        v_cache,
        slots,
        size,
        p,
        t,
        vmax,
        scale,
        q.stride(0),
        q.stride(1),
        stride,
        parts,
        split_tokens,
        block,
        num_warps=warps,
        num_stages=stages,
    )
    _reduce[(rows * 16,)](
        p, t, vmax, redo, out, parts, triton.next_power_of_2(parts), num_warps=4
    )
    _replay[(rows * 16,)](
        q,
        k_cache,
        v_cache,
        slots,
        size,
        redo,
        scores,
        out,
        scale,
        q.stride(0),
        q.stride(1),
        stride,
        16,
        num_warps=4,
    )
    return out
