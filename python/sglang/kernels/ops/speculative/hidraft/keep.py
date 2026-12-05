"""Target query-ring maintenance kernels for HiDraft (graph-capturable, zero host sync).

Two entry points:
  - ``keep_verify_queries``: per-verify bookkeeping on the side stream inside
    the verify CUDA graph. Promotes accepted rows from the previous verify into
    the per-request query ring ``tq[R, NQ, HQ, D]``, records the current
    pending token's query, snapshots ``qb -> qprev``, and computes ``nk``,
    ``cut``, and ``act``. Crucially sets ``cut = 0`` whenever ``nk <= budget``
    so ``page_mass`` early-exits immediately for all short-context requests.
  - ``keep_prefill_queries``: pure-GPU extend/prefill query capture. Copies
    each request's last ``min(extend_len, NQ)`` queries into ``tq`` / ``qpos``
    with zero host syncs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _keep_verify_kernel(
    QB,
    QPREV,
    TQ,
    QPOS,
    PREV_N,
    RPI,
    POS,
    NK,
    CUT,
    ACT,
    budget,
    recent,
    s_qb,
    s_qp_r,
    s_qp_j,
    s_tq_r,
    s_tq_q,
    s_qpos,
    B: tl.constexpr,
    NQ: tl.constexpr,
    W: tl.constexpr,
    WP: tl.constexpr,
    IS_TREE: tl.constexpr,
):
    b = tl.program_id(0)
    r = tl.load(RPI + b).to(tl.int64)
    p = tl.load(POS + b * B).to(tl.int64)
    n0 = tl.load(PREV_N + r).to(tl.int64)
    a = p - n0
    w = tl.arange(0, WP)
    wm = w < W
    if not IS_TREE:
        for j in tl.static_range(1, B):
            keep = (n0 >= 0) & (j < a) & (a <= B) & (j >= a - NQ)
            if keep:
                v = tl.load(QPREV + r * s_qp_r + j * s_qp_j + w, mask=wm)
                q = (n0 + j) % NQ
                tl.store(TQ + r * s_tq_r + q * s_tq_q + w, v, mask=wm)
                tl.store(QPOS + r * s_qpos + q, (n0 + j).to(tl.int32))
    q0 = p % NQ
    tl.store(TQ + r * s_tq_r + q0 * s_tq_q + w, tl.load(QB + b * s_qb + w, mask=wm), mask=wm)
    tl.store(QPOS + r * s_qpos + q0, p.to(tl.int32))
    if not IS_TREE:
        for j in tl.static_range(0, B):
            tl.store(
                QPREV + r * s_qp_r + j * s_qp_j + w,
                tl.load(QB + b * s_qb + j * W + w, mask=wm),
                mask=wm,
            )
    tl.store(PREV_N + r, p.to(tl.int32))
    nk = (p + 1).to(tl.int32)
    is_active = nk > budget
    # Zero cut when inactive so page_mass skips short-context requests (even 512 < nk <= budget).
    cut = tl.where(is_active, nk - recent, 0)
    tl.store(NK + b, nk)
    tl.store(CUT + b, cut)
    tl.store(ACT + b, is_active.to(tl.int8))


def keep_verify_queries(
    qb: torch.Tensor,
    qprev: torch.Tensor,
    tq: torch.Tensor,
    qpos: torch.Tensor,
    prev_n: torch.Tensor,
    rpi: torch.Tensor,
    pos: torch.Tensor,
    nk: torch.Tensor,
    cut: torch.Tensor,
    act: torch.Tensor,
    *,
    budget: int,
    recent: int,
    is_tree: bool = False,
) -> None:
    """Update per-slot kept target queries on the side stream (CUDA-graph safe)."""
    bs, B, H, D = qb.shape
    if bs == 0:
        return
    W = H * D
    assert qb.is_contiguous()
    assert qprev.stride(1) == W and qprev.stride(2) == D and qprev.stride(3) == 1
    assert tq.stride(1) == W and tq.stride(3) == 1 and qpos.stride(1) == 1
    _keep_verify_kernel[(bs,)](
        qb,
        qprev,
        tq,
        qpos,
        prev_n,
        rpi,
        pos,
        nk,
        cut,
        act,
        budget,
        recent,
        qb.stride(0),
        qprev.stride(0),
        qprev.stride(1),
        tq.stride(0),
        tq.stride(1),
        qpos.stride(0),
        B=B,
        NQ=tq.shape[1],
        W=W,
        WP=triton.next_power_of_2(W),
        IS_TREE=is_tree,
        num_warps=4,
    )


@triton.jit
def _keep_prefill_kernel(
    Q,
    TQ,
    QPOS,
    RPI,
    EXT_START,
    EXT_LEN,
    PREFIX_LEN,
    s_q_r,
    s_tq_r,
    s_tq_q,
    s_qpos,
    NQ: tl.constexpr,
    W: tl.constexpr,
    WP: tl.constexpr,
):
    """Copy each request's last min(extend_len, NQ) prefill queries into tq/qpos."""
    b = tl.program_id(0)
    r = tl.load(RPI + b).to(tl.int64)
    start = tl.load(EXT_START + b).to(tl.int64)
    elen = tl.load(EXT_LEN + b).to(tl.int64)
    pref = tl.load(PREFIX_LEN + b).to(tl.int64)
    if elen <= 0:
        return
    w = tl.arange(0, WP)
    wm = w < W
    k0 = tl.maximum(elen - NQ, 0)
    cnt = elen - k0
    for j in tl.static_range(NQ):
        if j < cnt:
            off = k0 + j
            src_row = start + off
            pos = pref + off
            ring = pos % NQ
            val = tl.load(Q + src_row * s_q_r + w, mask=wm).to(TQ.dtype.element_ty)
            tl.store(TQ + r * s_tq_r + ring * s_tq_q + w, val, mask=wm)
            tl.store(QPOS + r * s_qpos + ring, pos.to(tl.int32))


def keep_prefill_queries(
    q: torch.Tensor,
    tq: torch.Tensor,
    qpos: torch.Tensor,
    rpi: torch.Tensor,
    extend_start_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_prefix_lens: torch.Tensor,
) -> None:
    """Pure-GPU prefill query capture (no host syncs; safe for chunked prefill)."""
    bs = int(rpi.shape[0])
    if bs == 0:
        return
    _, nq, h, d = tq.shape
    W = h * d
    q2 = q.reshape(q.shape[0], W)
    assert q2.stride(1) == 1 and tq.stride(1) == W and tq.stride(3) == 1 and qpos.stride(1) == 1
    _keep_prefill_kernel[(bs,)](
        q2,
        tq,
        qpos,
        rpi,
        extend_start_loc,
        extend_seq_lens,
        extend_prefix_lens,
        q2.stride(0),
        tq.stride(0),
        tq.stride(1),
        qpos.stride(0),
        NQ=nq,
        W=W,
        WP=triton.next_power_of_2(W),
        num_warps=4,
    )
