# SPDX-License-Identifier: Apache-2.0
"""Split-KV long-prefix append attention for Ergo global layers on gfx950."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ergo_append_split_kernel(
    Q,
    K,
    V,
    KC,
    VC,
    QPTR,
    KPTR,
    IDX,
    PART,
    MX,
    DN,
    TOTAL,
    BS,
    SM: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    S: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WOVEN: tl.constexpr,
):
    slot_id = tl.program_id(0)
    if WOVEN:
        work, h, s = slot_id // (H * S), (slot_id // S) % H, slot_id % S
    else:
        work, h, s = slot_id, tl.program_id(1), tl.program_id(2)
    # Sequence i owns [floor(q[i]/BM)+i, floor(q[i+1]/BM)+i+1).
    # This includes at most one empty tile per sequence.
    ix = tl.arange(0, 64)
    begin = tl.load(QPTR + ix, mask=ix < BS, other=0)
    seq = tl.sum(((ix < BS) & (begin // BM + ix <= work)).to(tl.int32), 0) - 1
    start_q = tl.load(QPTR + seq)
    M = tl.load(QPTR + seq + 1) - start_q
    tile = work - start_q // BM - seq
    if tile * BM >= M:
        return
    d = tl.arange(0, 128)
    rows = tile * BM + tl.arange(0, BM)
    qpos = ((start_q + rows) * H + h)[:, None] * 128 + d[None, :]
    q = tl.load(Q + qpos, mask=rows[:, None] < M, other=0.0)
    g = h // (H // HK)
    first = tl.load(KPTR + seq)
    plen = tl.load(KPTR + seq + 1) - first
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, 128), tl.float32)
    live = rows < M
    t0 = tl.cdiv(plen, BN)
    whole = t0 // S
    extra = t0 - whole * S
    start = (s * whole + tl.minimum(s, extra)) * BN
    stop = tl.minimum(plen, start + (whole + (s < extra).to(tl.int32)) * BN)
    # All active prefixes start at the beginning of a key tile. No overlapping keys.
    for c_pre in tl.range(start, stop, BN, num_stages=2):
        col = c_pre + tl.arange(0, BN)
        slot = tl.load(IDX + first + col, mask=col < plen, other=0).to(tl.int64)
        off = (slot * HK + g) * 128
        k = tl.load(
            KC + off[None, :] + d[:, None], mask=col[None, :] < plen, other=0.0
        ).to(tl.bfloat16)
        v = tl.load(
            VC + off[:, None] + d[None, :], mask=col[:, None] < plen, other=0.0
        ).to(tl.bfloat16)
        score = tl.dot(q, k) * SM
        score = tl.where(col[None, :] < plen, score, -float("inf"))
        m = tl.maximum(maximum, tl.max(score, 1))
        alpha = tl.exp(maximum - m)
        prob = tl.exp(score - m[:, None])
        acc = acc * alpha[:, None] + tl.dot(prob.to(tl.bfloat16), v)
        denom = denom * alpha + tl.sum(prob, 1)
        maximum = m
    # The final split owns the whole causal extension even if the prefix is empty.
    if s == S - 1:
        for c_ext in tl.range(0, tl.minimum(M, (tile + 1) * BM), BN, num_stages=1):
            col = c_ext + tl.arange(0, BN)
            off = ((start_q + col) * HK + g) * 128
            k = tl.load(K + off[None, :] + d[:, None], mask=col[None, :] < M, other=0.0)
            v = tl.load(V + off[:, None] + d[None, :], mask=col[:, None] < M, other=0.0)
            score = tl.dot(q, k) * SM
            score = tl.where(
                (col[None, :] <= rows[:, None]) & (col[None, :] < M),
                score,
                -float("inf"),
            )
            m = tl.maximum(maximum, tl.max(score, 1))
            alpha = tl.exp(maximum - m)
            prob = tl.exp(score - m[:, None])
            acc = acc * alpha[:, None] + tl.dot(prob.to(tl.bfloat16), v)
            denom = denom * alpha + tl.sum(prob, 1)
            maximum = m
    p = (s * TOTAL + start_q + rows) * H + h
    tl.store(PART + p[:, None] * 128 + d[None, :], acc, mask=live[:, None])
    tl.store(MX + p, maximum, mask=live)
    tl.store(DN + p, denom, mask=live)


@triton.jit
def _ergo_append_merge_kernel(PART, MX, DN, OUT, N, S: tl.constexpr):
    row = tl.program_id(0)
    p = tl.arange(0, S) * N + row
    d = tl.arange(0, 128)
    denom = tl.load(DN + p)
    mx = tl.load(MX + p)
    data = tl.load(PART + p[:, None] * 128 + d[None, :])
    factor = tl.exp(mx - tl.max(mx, 0))
    z = tl.sum(denom * factor, 0)
    y = tl.sum(factor[:, None] * data, 0)
    tl.store(OUT + row * 128 + d, y / z)


def choose_ergo_append_splits(batch_size: int, total_m: int, head_num: int) -> int:
    """Return power-of-2 split count (>1) when split-KV beats single-pass extend."""
    if batch_size == 1:
        if total_m <= 128:
            return 32
        if total_m <= 512:
            return 16
        if total_m <= 1024:
            return 8
        if total_m <= 2048:
            return 4
        return 1
    # Heterogeneous batch: split when Q tiles alone underfill MI355X (256 CUs).
    if total_m <= 2048 and (total_m // 128 + batch_size) * head_num <= 256:
        return 4
    return 1


def ergo_append_splitkv(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    o_extend: torch.Tensor,
    sm_scale: float,
    num_splits: int,
    block_m: int = 128,
    block_n: int = 64,
    num_warps: int = 8,
    woven: bool = True,
) -> None:
    m, h, d = q_extend.shape
    hk = k_extend.shape[1]
    bs = kv_indptr.numel() - 1
    part = torch.empty(
        (num_splits, m, h, d), device=q_extend.device, dtype=torch.float32
    )
    stats = torch.empty(
        (2, num_splits, m, h), device=q_extend.device, dtype=torch.float32
    )
    count = m // block_m + bs
    grid = (count * h * num_splits,) if woven else (count, h, num_splits)
    _ergo_append_split_kernel[grid](
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        part,
        stats[0],
        stats[1],
        m,
        bs,
        sm_scale,
        h,
        hk,
        num_splits,
        block_m,
        block_n,
        woven,
        num_warps=num_warps,
        waves_per_eu=1,
        matrix_instr_nonkdim=16,
    )
    _ergo_append_merge_kernel[(m * h,)](
        part,
        stats[0],
        stats[1],
        o_extend,
        m * h,
        num_splits,
        num_warps=4,
    )
