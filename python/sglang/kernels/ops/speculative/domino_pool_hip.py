"""Deterministic BF16 radix top-K and TP candidate pool kernels for Domino.

Replaces full ``scores.sort(descending=True, stable=True)`` (over 163,840 vocab
elements at bs=1 or 16,384 gathered TP elements at bs>1) and the 2-collective
(including int64 RCCL) + 8-op candidate gather in ``domino_utils`` with
deterministic 2-pass 256-bin BF16 histogram top-K and packed 1-AG helpers.

Every rank receives the exact same top-K candidate set with lowest-index
tie-breaking at the k-th score, in a strictly deterministic order independent
of threadblock scheduling.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils import is_hip

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_IS_HIP = is_hip()


@cache_once
def _jit_domino_pool_topk() -> Module:
    return load_jit(
        "domino_pool_topk_hip",
        cuda_files=["speculative/domino_pool_topk_hip.cuh"],
        cuda_wrappers=[
            ("run_local", "domino_pool_topk::DominoPoolTopKKernel::run_local"),
            ("run_tp_packed", "domino_pool_topk::DominoPoolTopKKernel::run_tp_packed"),
            (
                "run_amax_topk_gather",
                "domino_pool_topk::DominoPoolCoop1RowKernel::run_amax_topk_gather",
            ),
            (
                "coop_can_run",
                "domino_pool_topk::DominoPoolCoop1RowKernel::can_run",
            ),
            (
                "coop_workspace_u32",
                "domino_pool_topk::DominoPoolCoop1RowKernel::workspace_u32",
            ),
            (
                "coop_max_vocab",
                "domino_pool_topk::DominoPoolCoop1RowKernel::max_vocab",
            ),
        ],
    )


_COOP_1ROW_WS: dict[int, tuple[torch.Tensor, int] | None] = {}


def _get_coop_1row_ws(device: torch.device) -> tuple[torch.Tensor, int] | None:
    if not _IS_HIP:
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _COOP_1ROW_WS:
        return _COOP_1ROW_WS[idx]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        mod = _jit_domino_pool_topk()
        if not mod.coop_can_run(int(idx)):
            _COOP_1ROW_WS[idx] = None
            return None
        ws = torch.zeros(int(mod.coop_workspace_u32()), dtype=torch.int32, device=device)
        entry = (ws, int(mod.coop_max_vocab()))
        _COOP_1ROW_WS[idx] = entry
        return entry
    except Exception:
        _COOP_1ROW_WS[idx] = None
        return None


def warm_domino_pool_coop_1row(device: torch.device) -> bool:
    """Eagerly allocate the persistent 129 KiB workspace outside graph capture."""
    return _get_coop_1row_ws(device) is not None


def bf16_amax_topk_gather_1row(
    scores: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-launch cooperative BF16 amax + deterministic top-K + gather for
    ``scores`` of shape ``[1, S, V]`` (unit last stride). Returns ``(ids [1, K],
    gathered_scores [1, S, K])``, or None if unsupported."""
    if (
        not _IS_HIP
        or not scores.is_cuda
        or scores.dtype != torch.bfloat16
        or scores.ndim != 3
        or scores.shape[0] != 1
        or scores.stride(2) != 1
    ):
        return None
    entry = _get_coop_1row_ws(scores.device)
    if entry is None:
        return None
    ws, max_vocab = entry
    _, s_dim, v_dim = scores.shape
    if s_dim < 1 or v_dim <= 0 or v_dim > max_vocab or not (0 < k <= v_dim):
        return None
    out_ids = torch.empty((1, k), dtype=torch.int64, device=scores.device)
    out_scores = torch.empty(
        (1, s_dim, k), dtype=torch.bfloat16, device=scores.device
    )
    _jit_domino_pool_topk().run_amax_topk_gather(
        scores[0].view(torch.uint16),
        out_ids[0],
        out_scores[0].view(torch.uint16),
        ws,
        int(k),
    )
    return out_ids, out_scores


@triton.jit
def _bf16_u16_to_sort_key(u_i32):
    """Map raw BF16 uint16 bit pattern (in int32, 0..65535) to a monotonically
    ordered 16-bit integer key [0..65535] matching torch.sort(descending=True):
      -inf -> 0x007F, -0.0 & +0.0 -> 0x8000, +inf -> 0xFF80, NaN -> 0xFFFF.
    """
    u = tl.where(u_i32 == 0x8000, 0, u_i32)
    is_nan = (u & 0x7FFF) > 0x7F80
    is_neg = (u & 0x8000) != 0
    return tl.where(is_nan, 0xFFFF, tl.where(is_neg, u ^ 0xFFFF, u ^ 0x8000))


@triton.jit
def _find_cutoff_bin(hist, k_rem):
    """Given a 256-bin int32 histogram and 1 <= k_rem <= sum(hist), find the
    unique bin ``b_cut`` with ``gt < k_rem <= gt + hist[b_cut]``, returning
    ``(b_cut, gt_at_cut)`` where ``gt_at_cut`` is the count strictly above b_cut.
    """
    bins = tl.arange(0, 256)
    total = tl.sum(hist, axis=0)
    prefix = tl.cumsum(hist, axis=0)
    gt = total - prefix
    ge = gt + hist
    is_cut = (gt < k_rem) & (ge >= k_rem)
    b_cut = tl.sum(tl.where(is_cut, bins, 0), axis=0)
    gt_at_cut = tl.sum(tl.where(is_cut, gt, 0), axis=0)
    return b_cut, gt_at_cut


# ---------------------------------------------------------------------------
# Path A: 1-launch 1-block-per-row BF16 top-K (N <= 32768)
# ---------------------------------------------------------------------------


@triton.jit
def _bf16_topk_1blk_kernel(
    SCORES_U16,  # [bs, N] uint16 view of BF16 scores
    OUT_IDX,  # [bs, K] int64 indices (when PACK_F32=False) or int32 packed (when PACK_F32=True)
    stride_s0,
    N,
    NUM_VALID,  # elements with col >= NUM_VALID are treated as -inf
    K,
    PACK_F32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row_ptr = SCORES_U16 + row * stride_s0
    neg_inf_u16: tl.constexpr = 0xFF80

    # Pass 1: coarse 256-bin histogram on upper 8 bits of sort key
    coarse = tl.zeros([256], dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        raw = tl.load(row_ptr + offs, mask=valid, other=neg_inf_u16).to(tl.int32)
        raw = tl.where(offs < NUM_VALID, raw, neg_inf_u16)
        sk = _bf16_u16_to_sort_key(raw)
        coarse += tl.histogram(sk >> 8, 256, mask=valid)

    hi_cut, gt_hi = _find_cutoff_bin(coarse, K)
    k_rem = K - gt_hi

    # Pass 2: fine 256-bin histogram on lower 8 bits within hi_cut
    fine = tl.zeros([256], dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        raw = tl.load(row_ptr + offs, mask=valid, other=neg_inf_u16).to(tl.int32)
        raw = tl.where(offs < NUM_VALID, raw, neg_inf_u16)
        sk = _bf16_u16_to_sort_key(raw)
        in_hi = valid & ((sk >> 8) == hi_cut)
        fine += tl.histogram(sk & 0xFF, 256, mask=in_hi)

    lo_cut, gt_lo = _find_cutoff_bin(fine, k_rem)
    sk_cut = (hi_cut << 8) | lo_cut
    need_eq = k_rem - gt_lo

    # Pass 3: deterministic ascending-index compaction
    out_pos = 0
    eq_taken = 0
    out_row = OUT_IDX + row * K
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        raw = tl.load(row_ptr + offs, mask=valid, other=neg_inf_u16).to(tl.int32)
        raw = tl.where(offs < NUM_VALID, raw, neg_inf_u16)
        sk = _bf16_u16_to_sort_key(raw)
        is_gt = valid & (sk > sk_cut)
        is_eq = valid & (sk == sk_cut)
        eq_rank = eq_taken + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
        take = is_gt | (is_eq & (eq_rank < need_eq))
        dst = out_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
        if PACK_F32:
            # Lower 16 bits: BF16 score bits, Upper 16 bits: local position (0..65535)
            packed = (raw & 0xFFFF) | ((offs & 0xFFFF) << 16)
            tl.store(out_row + dst, packed, mask=take)
        else:
            tl.store(out_row + dst, offs.to(tl.int64), mask=take)
        out_pos += tl.sum(take.to(tl.int32), axis=0)
        eq_taken += tl.sum(is_eq.to(tl.int32), axis=0)


@triton.jit
def _bf16_tp_packed_topk_1blk_kernel(
    GATHERED_I32,  # [tp_size, bs, local_k] int32 view of packed (bf16_u16 | (pos_u16 << 16))
    OUT_IDS,  # [bs, K] int64 global token ids
    bs,
    local_k,
    local_vocab_size,
    N,  # tp_size * local_k
    K,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    neg_inf_u16: tl.constexpr = 0xFF80
    rank_stride = bs * local_k
    row_off = row * local_k

    # Pass 1: coarse histogram
    coarse = tl.zeros([256], dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        r = offs // local_k
        j = offs - r * local_k
        packed = tl.load(
            GATHERED_I32 + r * rank_stride + row_off + j,
            mask=valid,
            other=neg_inf_u16,
        )
        raw = packed & 0xFFFF
        sk = _bf16_u16_to_sort_key(raw)
        coarse += tl.histogram(sk >> 8, 256, mask=valid)

    hi_cut, gt_hi = _find_cutoff_bin(coarse, K)
    k_rem = K - gt_hi

    # Pass 2: fine histogram
    fine = tl.zeros([256], dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        r = offs // local_k
        j = offs - r * local_k
        packed = tl.load(
            GATHERED_I32 + r * rank_stride + row_off + j,
            mask=valid,
            other=neg_inf_u16,
        )
        raw = packed & 0xFFFF
        sk = _bf16_u16_to_sort_key(raw)
        in_hi = valid & ((sk >> 8) == hi_cut)
        fine += tl.histogram(sk & 0xFF, 256, mask=in_hi)

    lo_cut, gt_lo = _find_cutoff_bin(fine, k_rem)
    sk_cut = (hi_cut << 8) | lo_cut
    need_eq = k_rem - gt_lo

    # Pass 3: deterministic ascending-index compaction straight to global token ids
    out_pos = 0
    eq_taken = 0
    out_row = OUT_IDS + row * K
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < N
        r = offs // local_k
        j = offs - r * local_k
        packed = tl.load(
            GATHERED_I32 + r * rank_stride + row_off + j,
            mask=valid,
            other=neg_inf_u16,
        )
        raw = packed & 0xFFFF
        sk = _bf16_u16_to_sort_key(raw)
        is_gt = valid & (sk > sk_cut)
        is_eq = valid & (sk == sk_cut)
        eq_rank = eq_taken + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
        take = is_gt | (is_eq & (eq_rank < need_eq))
        dst = out_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
        local_pos = (packed >> 16) & 0xFFFF
        global_id = r.to(tl.int64) * local_vocab_size + local_pos.to(tl.int64)
        tl.store(out_row + dst, global_id, mask=take)
        out_pos += tl.sum(take.to(tl.int32), axis=0)
        eq_taken += tl.sum(is_eq.to(tl.int32), axis=0)


# ---------------------------------------------------------------------------
# Path B: Multi-chunk parallel BF16 top-K (large N / small bs, e.g. c1 163840)
# ---------------------------------------------------------------------------


@triton.jit
def _bf16_topk_coarse_kernel(
    SCORES_U16,
    COARSE_HIST,  # [bs, 256] int32, pre-zeroed
    stride_s0,
    N,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    cid = tl.program_id(1)
    offs = cid * CHUNK + tl.arange(0, CHUNK)
    valid = offs < N
    raw = tl.load(SCORES_U16 + row * stride_s0 + offs, mask=valid, other=0xFF80).to(
        tl.int32
    )
    sk = _bf16_u16_to_sort_key(raw)
    h = tl.histogram(sk >> 8, 256, mask=valid)
    bins = tl.arange(0, 256)
    tl.atomic_add(COARSE_HIST + row * 256 + bins, h)


@triton.jit
def _bf16_topk_fine_kernel(
    SCORES_U16,
    COARSE_HIST,  # [bs, 256] int32
    FINE_HIST,  # [bs, 256] int32, pre-zeroed
    stride_s0,
    N,
    K,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    cid = tl.program_id(1)
    bins = tl.arange(0, 256)
    coarse = tl.load(COARSE_HIST + row * 256 + bins)
    hi_cut, _ = _find_cutoff_bin(coarse, K)

    offs = cid * CHUNK + tl.arange(0, CHUNK)
    valid = offs < N
    raw = tl.load(SCORES_U16 + row * stride_s0 + offs, mask=valid, other=0xFF80).to(
        tl.int32
    )
    sk = _bf16_u16_to_sort_key(raw)
    in_hi = valid & ((sk >> 8) == hi_cut)
    h = tl.histogram(sk & 0xFF, 256, mask=in_hi)
    tl.atomic_add(FINE_HIST + row * 256 + bins, h)


@triton.jit
def _bf16_topk_count_chunks_kernel(
    SCORES_U16,
    COARSE_HIST,
    FINE_HIST,
    CHUNK_GT,  # [bs, NUM_CHUNKS_P2] int32
    CHUNK_EQ,  # [bs, NUM_CHUNKS_P2] int32
    stride_s0,
    N,
    K,
    NUM_CHUNKS_P2: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    cid = tl.program_id(1)
    bins = tl.arange(0, 256)
    coarse = tl.load(COARSE_HIST + row * 256 + bins)
    hi_cut, gt_hi = _find_cutoff_bin(coarse, K)
    fine = tl.load(FINE_HIST + row * 256 + bins)
    lo_cut, _ = _find_cutoff_bin(fine, K - gt_hi)
    sk_cut = (hi_cut << 8) | lo_cut

    offs = cid * CHUNK + tl.arange(0, CHUNK)
    valid = offs < N
    raw = tl.load(SCORES_U16 + row * stride_s0 + offs, mask=valid, other=0xFF80).to(
        tl.int32
    )
    sk = _bf16_u16_to_sort_key(raw)
    n_gt = tl.sum((valid & (sk > sk_cut)).to(tl.int32), axis=0)
    n_eq = tl.sum((valid & (sk == sk_cut)).to(tl.int32), axis=0)
    tl.store(CHUNK_GT + row * NUM_CHUNKS_P2 + cid, n_gt)
    tl.store(CHUNK_EQ + row * NUM_CHUNKS_P2 + cid, n_eq)


@triton.jit
def _bf16_topk_emit_chunks_kernel(
    SCORES_U16,
    COARSE_HIST,
    FINE_HIST,
    CHUNK_GT,  # [bs, NUM_CHUNKS_P2] int32
    CHUNK_EQ,  # [bs, NUM_CHUNKS_P2] int32
    OUT_IDX,  # [bs, K] int64
    stride_s0,
    N,
    K,
    num_chunks,
    NUM_CHUNKS_P2: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    cid = tl.program_id(1)
    bins = tl.arange(0, 256)
    coarse = tl.load(COARSE_HIST + row * 256 + bins)
    hi_cut, gt_hi = _find_cutoff_bin(coarse, K)
    fine = tl.load(FINE_HIST + row * 256 + bins)
    lo_cut, gt_lo = _find_cutoff_bin(fine, K - gt_hi)
    sk_cut = (hi_cut << 8) | lo_cut
    need_eq = (K - gt_hi) - gt_lo

    c_idx = tl.arange(0, NUM_CHUNKS_P2)
    c_valid = c_idx < num_chunks
    all_gt = tl.load(CHUNK_GT + row * NUM_CHUNKS_P2 + c_idx, mask=c_valid, other=0)
    all_eq = tl.load(CHUNK_EQ + row * NUM_CHUNKS_P2 + c_idx, mask=c_valid, other=0)
    total_gt = tl.sum(all_gt, axis=0)
    base_gt = tl.sum(tl.where(c_idx < cid, all_gt, 0), axis=0)
    base_eq = tl.sum(tl.where(c_idx < cid, all_eq, 0), axis=0)

    offs = cid * CHUNK + tl.arange(0, CHUNK)
    valid = offs < N
    raw = tl.load(SCORES_U16 + row * stride_s0 + offs, mask=valid, other=0xFF80).to(
        tl.int32
    )
    sk = _bf16_u16_to_sort_key(raw)
    is_gt = valid & (sk > sk_cut)
    is_eq = valid & (sk == sk_cut)

    gt_dst = base_gt + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
    eq_rank = base_eq + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
    take_eq = is_eq & (eq_rank < need_eq)

    out_row = OUT_IDX + row * K
    tl.store(out_row + gt_dst, offs.to(tl.int64), mask=is_gt)
    tl.store(out_row + total_gt + eq_rank, offs.to(tl.int64), mask=take_eq)


# ---------------------------------------------------------------------------
# Fused owned candidate base logit gather (replaces 8 eager ops + transpose)
# ---------------------------------------------------------------------------


@triton.jit
def _gather_owned_candidate_base_kernel(
    LOGITS,  # [num_steps, bs, local_vocab]
    CAND_IDS,  # [bs, K] int64
    OUT,  # [bs, num_steps, K] (OUT_BS_FIRST=True) or [num_steps, bs, K]
    org_vocab_start,
    num_org,
    logits_s0,
    logits_s1,
    cand_s0,
    num_steps,
    bs,
    K,
    OUT_BS_FIRST: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    step = tl.program_id(0)
    b = tl.program_id(1)
    k_tile = tl.program_id(2)
    offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < K
    cid = tl.load(CAND_IDS + b * cand_s0 + offs, mask=mask, other=0)
    local_pos = cid - org_vocab_start
    owned = mask & (local_pos >= 0) & (local_pos < num_org)
    val = tl.load(
        LOGITS + step * logits_s0 + b * logits_s1 + tl.where(owned, local_pos, 0),
        mask=owned,
        other=0.0,
    )
    if OUT_BS_FIRST:
        out_off = (b * num_steps + step) * K + offs
    else:
        out_off = (step * bs + b) * K + offs
    tl.store(OUT + out_off, val, mask=mask)


# ---------------------------------------------------------------------------
# Python entrypoints
# ---------------------------------------------------------------------------


def bf16_deterministic_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Deterministic top-K indices ``[bs, k]`` (int64) for 2-D CUDA BF16 ``scores``.

    Matches the top-K element set and lowest-index tie-breaking of
    ``scores.sort(dim=-1, descending=True, stable=True).indices[:, :k]``, in a
    fixed deterministic order independent of GPU threadblock scheduling.
    """
    bs, n = scores.shape
    assert scores.is_cuda and scores.dtype == torch.bfloat16 and scores.stride(1) == 1
    assert 0 < k <= n
    out = torch.empty((bs, k), dtype=torch.int64, device=scores.device)
    if bs == 0:
        return out
    scores_u16 = scores.view(torch.uint16)
    if n <= 32768:
        if _IS_HIP:
            _jit_domino_pool_topk().run_local(scores_u16, out, n, k, False)
            return out
        _bf16_topk_1blk_kernel[(bs,)](
            scores_u16,
            out,
            scores_u16.stride(0),
            n,
            n,
            k,
            PACK_F32=False,
            BLOCK=2048,
            num_warps=8,
        )
        return out

    chunk = 2048
    num_chunks = triton.cdiv(n, chunk)
    num_chunks_p2 = triton.next_power_of_2(num_chunks)
    hists = torch.zeros((2, bs, 256), dtype=torch.int32, device=scores.device)
    coarse_hist, fine_hist = hists[0], hists[1]
    chunk_counts = torch.empty(
        (2, bs, num_chunks_p2), dtype=torch.int32, device=scores.device
    )
    chunk_gt, chunk_eq = chunk_counts[0], chunk_counts[1]
    grid = (bs, num_chunks)
    _bf16_topk_coarse_kernel[grid](
        scores_u16, coarse_hist, scores_u16.stride(0), n, CHUNK=chunk, num_warps=4
    )
    _bf16_topk_fine_kernel[grid](
        scores_u16,
        coarse_hist,
        fine_hist,
        scores_u16.stride(0),
        n,
        k,
        CHUNK=chunk,
        num_warps=4,
    )
    _bf16_topk_count_chunks_kernel[grid](
        scores_u16,
        coarse_hist,
        fine_hist,
        chunk_gt,
        chunk_eq,
        scores_u16.stride(0),
        n,
        k,
        NUM_CHUNKS_P2=num_chunks_p2,
        CHUNK=chunk,
        num_warps=4,
    )
    _bf16_topk_emit_chunks_kernel[grid](
        scores_u16,
        coarse_hist,
        fine_hist,
        chunk_gt,
        chunk_eq,
        out,
        scores_u16.stride(0),
        n,
        k,
        num_chunks,
        NUM_CHUNKS_P2=num_chunks_p2,
        CHUNK=chunk,
        num_warps=8,
    )
    return out


def bf16_local_topk_pack_f32(
    pool_scores: torch.Tensor, num_org: int, local_k: int
) -> torch.Tensor:
    """Select top ``local_k`` entries from ``pool_scores`` ``[bs, local_vocab]``
    (masking cols >= ``num_org`` to -inf) and pack ``(bf16_u16, pos_u16)`` into
    one contiguous ``[bs, local_k]`` float32-viewed tensor for AITER custom AG.
    """
    bs, local_vocab = pool_scores.shape
    assert (
        pool_scores.is_cuda
        and pool_scores.dtype == torch.bfloat16
        and pool_scores.stride(1) == 1
        and local_vocab <= 65535
        and 0 < local_k <= local_vocab
    )
    packed_i32 = torch.empty((bs, local_k), dtype=torch.int32, device=pool_scores.device)
    if bs:
        scores_u16 = pool_scores.view(torch.uint16)
        if _IS_HIP and local_vocab <= 32768:
            _jit_domino_pool_topk().run_local(scores_u16, packed_i32, num_org, local_k, True)
        else:
            _bf16_topk_1blk_kernel[(bs,)](
                scores_u16,
                packed_i32,
                scores_u16.stride(0),
                local_vocab,
                num_org,
                local_k,
                PACK_F32=True,
                BLOCK=2048,
                num_warps=8,
            )
    return packed_i32.view(torch.float32)


def bf16_tp_packed_topk_ids(
    gathered_packed_f32: torch.Tensor,
    *,
    tp_size: int,
    batch_size: int,
    local_k: int,
    local_vocab_size: int,
    pool_size: int,
) -> torch.Tensor:
    """Select global top ``pool_size`` token ids ``[batch_size, pool_size]`` (int64)
    directly from the gathered ``[tp_size * batch_size, local_k]`` packed float32
    buffer without permuting or copying.
    """
    n = tp_size * local_k
    assert gathered_packed_f32.is_cuda and gathered_packed_f32.is_contiguous()
    assert 0 < pool_size <= n
    out = torch.empty(
        (batch_size, pool_size), dtype=torch.int64, device=gathered_packed_f32.device
    )
    if batch_size:
        if _IS_HIP and n <= 32768:
            _jit_domino_pool_topk().run_tp_packed(
                gathered_packed_f32.view(torch.int32),
                out,
                batch_size,
                local_k,
                local_vocab_size,
                n,
                pool_size,
            )
        else:
            _bf16_tp_packed_topk_1blk_kernel[(batch_size,)](
                gathered_packed_f32.view(torch.int32),
                out,
                batch_size,
                local_k,
                local_vocab_size,
                n,
                pool_size,
                BLOCK=2048,
                num_warps=8,
            )
    return out


def gather_owned_candidate_base(
    local_feedback_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    org_vocab_start: int,
    num_org: int,
    out_bs_first: bool = True,
) -> torch.Tensor:
    """Gather each rank's owned candidate base logits (0 for non-owned ids) in
    one launch, returning contiguous ``[bs, num_steps, K]`` (``out_bs_first=True``)
    or ``[num_steps, bs, K]``.
    """
    num_steps, bs, _ = local_feedback_logits.shape
    k = candidate_ids.shape[1]
    assert local_feedback_logits.is_cuda and local_feedback_logits.stride(2) == 1
    assert candidate_ids.is_cuda and candidate_ids.stride(1) == 1
    out_shape = (bs, num_steps, k) if out_bs_first else (num_steps, bs, k)
    out = torch.empty(
        out_shape,
        dtype=local_feedback_logits.dtype,
        device=local_feedback_logits.device,
    )
    if num_steps and bs and k:
        block_k = 256
        _gather_owned_candidate_base_kernel[(num_steps, bs, triton.cdiv(k, block_k))](
            local_feedback_logits,
            candidate_ids,
            out,
            org_vocab_start,
            num_org,
            local_feedback_logits.stride(0),
            local_feedback_logits.stride(1),
            candidate_ids.stride(0),
            num_steps,
            bs,
            k,
            OUT_BS_FIRST=out_bs_first,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return out
